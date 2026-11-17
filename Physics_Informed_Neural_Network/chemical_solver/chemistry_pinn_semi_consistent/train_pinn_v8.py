"""
ChemistryPINN v8 training.

Changes from v7
---------------
1. Precomputed value and PDE datasets are normalised once and kept on the
   selected device for the whole training run.
2. Mini-batches are formed by device-side random permutation / indexing.
   There is no per-batch CPU -> GPU/MPS transfer.
3. IC, PDE and physical-fraction losses are controlled from config.py.
4. Physical loss is applied only to HI, HeI and HeII fractions. Internal
   energy remains normalized-space only.
5. Validation reports both normalized value loss and physical species loss.

The PDE formulation itself is unchanged from v7.
"""

import gc
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.func import jvp
from tqdm.auto import tqdm

from pinn_model import ChemistryPINN_residual
from normalisation import (
    normalise_inputs,
    normalise_outputs,
)
from grackle_data import load_precomputed_dataset
from config import (
    RANDOM_SEED,
    N_EPOCHS,
    LEARNING_RATE,
    COSINE_ETA_MIN,
    BATCH_SIZE,
    PDE_BATCH_SIZE,
    VALIDATION_INTERVAL,
    OUTPUT_DIR,
    ALLOW_DEVICE,
    DATA_MODE,
    PRECOMPUTED_DATA_FILE,
    VALIDATION_DATA_FILE,
    DENSITY_REF,
    HYDROGEN_FRACTION_BY_MASS,
    GAMMA_HI_REF,
    GAMMA_HEI_REF,
    GAMMA_HEII_REF,
    FRACTION_FLOOR,
    FRACTION_NORM_MIN,
    FRACTION_NORM_MAX,
    INTERPOLATION_KWARGS,
    VALIDATION_PLOT_N_SAMPLES,
    VALIDATION_PLOT_LOGY,
    PRIMARY_HIDDEN_DIM,
    PRIMARY_N_HIDDEN_LAYERS,
    IC_LOSS_ENABLED,
    IC_LOSS_WEIGHT,
    PDE_ENABLED,
    PDE_LOSS_WEIGHT,
    PDE_START_EPOCH,
    PDE_WEIGHT_WARMUP_EPOCHS,
    PHYSICAL_LOSS_ENABLED,
    PHYSICAL_LOSS_WEIGHT,
    PHYSICAL_LOSS_START_EPOCH,
    PHYSICAL_LOSS_WARMUP_EPOCHS,
)


random_seed = RANDOM_SEED
np.random.seed(random_seed)
torch.manual_seed(random_seed)
torch.set_default_dtype(torch.float32)

run_in_background = True
show_model_summary = True

n_epochs = N_EPOCHS
batch_size = BATCH_SIZE
pde_batch_size = PDE_BATCH_SIZE
validation_interval = VALIDATION_INTERVAL
output_dir = OUTPUT_DIR

FEATURE_NAMES = ("HI", "HeI", "HeII", "u")
PHYSICAL_FEATURE_NAMES = ("HI", "HeI", "HeII")

MAX_GRAD_NORM = 1.0

loss_weights = {
    "HI": 1.0,
    "HeI": 1.0,
    "HeII": 1.0,
    "u": 1.0,
}


# -----------------------------------------------------------------------------
# Fraction-normalisation constants used by the unchanged v7 PDE residual.
# -----------------------------------------------------------------------------
_LOG_FRACTION_FLOOR = np.log10(FRACTION_FLOOR)

FRACTION_LOG_A = (
    (FRACTION_NORM_MAX - FRACTION_NORM_MIN)
    / (0.0 - _LOG_FRACTION_FLOOR)
)

FRACTION_LOG_C = (
    FRACTION_NORM_MIN
    - FRACTION_LOG_A * _LOG_FRACTION_FLOOR
)

FRACTION_CHAIN_FACTOR = np.log(10.0) / FRACTION_LOG_A


def select_device():
    if ALLOW_DEVICE and torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
        print("Using CUDA")
        return torch.device("cuda")

    if ALLOW_DEVICE and torch.backends.mps.is_available():
        print("Using MPS")
        return torch.device("mps")

    print("Using CPU")
    return torch.device("cpu")


def calculate_feature_losses(prediction, target, criterion):
    return {
        name: criterion(
            prediction[:, index],
            target[:, index],
        )
        for index, name in enumerate(FEATURE_NAMES)
    }


def combine_feature_losses(feature_losses):
    return sum(
        loss_weights[name] * feature_losses[name]
        for name in FEATURE_NAMES
    )


def denormalise_fraction_outputs(values):
    """Invert only the normalized HI/HeI/HeII fraction columns.

    This stays entirely inside the PyTorch computational graph and does not
    evaluate or transform the internal-energy output.
    """
    ten = torch.as_tensor(
        10.0,
        dtype=values.dtype,
        device=values.device,
    )

    return torch.pow(
        ten,
        (values - FRACTION_LOG_C)
        / FRACTION_LOG_A,
    )


def calculate_physical_fraction_losses(
    prediction,
    target,
    criterion,
):
    """Physical-coordinate MSE for HI, HeI and HeII only."""
    prediction_phys = denormalise_fraction_outputs(
        prediction[:, :3]
    )
    target_phys = denormalise_fraction_outputs(
        target[:, :3]
    )

    return {
        name: criterion(
            prediction_phys[:, index],
            target_phys[:, index],
        )
        for index, name in enumerate(PHYSICAL_FEATURE_NAMES)
    }


def combine_physical_fraction_losses(feature_losses):
    return sum(
        feature_losses[name]
        for name in PHYSICAL_FEATURE_NAMES
    )


def calculate_initial_condition_loss(
    prediction,
    target,
    input_batch,
    criterion,
):
    """Extra normalized-space loss for t=0 samples.

    t=0 samples are already included once in the ordinary value loss.
    IC_LOSS_WEIGHT controls the additional copy.
    """
    initial_mask = input_batch[:, 0] == 0.0

    if not torch.any(initial_mask):
        return prediction.new_zeros(()), 0

    initial_feature_losses = calculate_feature_losses(
        prediction[initial_mask],
        target[initial_mask],
        criterion,
    )

    return (
        combine_feature_losses(initial_feature_losses),
        int(initial_mask.sum().item()),
    )


def scheduled_weight(
    enabled,
    final_weight,
    start_epoch,
    warmup_epochs,
    epoch,
):
    """Return one manually scheduled loss weight.

    Before start_epoch: 0
    During warm-up:     linear ramp
    After warm-up:      final_weight

    This keeps the same convention as the previous PDE schedule: at exactly
    start_epoch the ramp starts from zero when warmup_epochs > 0.
    """
    if not enabled:
        return 0.0

    if epoch < start_epoch:
        return 0.0

    if warmup_epochs is None or warmup_epochs <= 0:
        return float(final_weight)

    phase_epoch = epoch - start_epoch

    if phase_epoch >= warmup_epochs:
        return float(final_weight)

    return (
        float(final_weight)
        * phase_epoch
        / warmup_epochs
    )


def device_randperm(n, device):
    """Create permutation on device when supported.

    The CPU fallback is only for backends that do not implement randperm.
    """
    try:
        return torch.randperm(
            n,
            device=device,
        )
    except (RuntimeError, NotImplementedError):
        return torch.randperm(
            n,
            device="cpu",
        ).to(device)


def load_value_tensors_to_device(
    path,
    dtype,
    device,
):
    """Load, normalize and keep the whole value dataset on device."""
    X_np, Y_np = load_precomputed_dataset(path)

    X_np = normalise_inputs(X_np)
    Y_np = normalise_outputs(Y_np)

    X = torch.as_tensor(
        X_np,
        dtype=dtype,
        device=device,
    )
    Y = torch.as_tensor(
        Y_np,
        dtype=dtype,
        device=device,
    )

    del X_np, Y_np
    gc.collect()

    return X, Y


def load_training_tensors_to_device(
    path,
    dtype,
    device,
):
    """Load value + optional PDE arrays and keep them on device."""
    if PDE_ENABLED:
        (
            X_np,
            Y_np,
            X_pde_np,
            PDE_aux_np,
        ) = load_precomputed_dataset(
            path,
            include_pde=True,
        )
    else:
        X_np, Y_np = load_precomputed_dataset(path)
        X_pde_np = None
        PDE_aux_np = None

    X_np = normalise_inputs(X_np)
    Y_np = normalise_outputs(Y_np)

    X = torch.as_tensor(
        X_np,
        dtype=dtype,
        device=device,
    )
    Y = torch.as_tensor(
        Y_np,
        dtype=dtype,
        device=device,
    )

    if PDE_ENABLED:
        X_pde_np = normalise_inputs(
            X_pde_np
        )

        X_pde = torch.as_tensor(
            X_pde_np,
            dtype=dtype,
            device=device,
        )

        PDE_aux = torch.as_tensor(
            PDE_aux_np,
            dtype=dtype,
            device=device,
        )
    else:
        X_pde = None
        PDE_aux = None

    del X_np, Y_np, X_pde_np, PDE_aux_np
    gc.collect()

    return X, Y, X_pde, PDE_aux


class DeviceBatchCycler:
    """Independent shuffled mini-batches from device-resident tensors."""

    def __init__(
        self,
        X,
        Y,
        batch_size,
        device,
    ):
        self.X = X
        self.Y = Y
        self.batch_size = int(batch_size)
        self.device = device
        self.n_samples = X.shape[0]
        self.permutation = None
        self.position = 0

    def reshuffle(self):
        self.permutation = device_randperm(
            self.n_samples,
            self.device,
        )
        self.position = 0

    def next(self):
        if (
            self.permutation is None
            or self.position >= self.n_samples
        ):
            self.reshuffle()

        stop = min(
            self.position + self.batch_size,
            self.n_samples,
        )

        indices = self.permutation[
            self.position:stop
        ]

        self.position = stop

        return (
            self.X.index_select(0, indices),
            self.Y.index_select(0, indices),
        )


def frozen_coefficient_species_loss(
    model,
    input_batch,
    aux_batch,
    criterion,
):
    """Unchanged v7 frozen-coefficient H/He PDE residual."""
    x = input_batch.detach().clone()

    time_tangent = torch.zeros_like(x)
    time_tangent[:, 0] = 1.0

    prediction_norm, d_prediction_dt = jvp(
        model,
        (x,),
        (time_tangent,),
    )

    f_HI = prediction_norm[:, 0]
    f_HeI = prediction_norm[:, 1]
    f_HeII = prediction_norm[:, 2]

    grad_f_HI = d_prediction_dt[:, 0]
    grad_f_HeI = d_prediction_dt[:, 1]
    grad_f_HeII = d_prediction_dt[:, 2]

    ten = torch.as_tensor(
        10.0,
        dtype=x.dtype,
        device=x.device,
    )

    HI = torch.pow(
        ten,
        (f_HI - FRACTION_LOG_C)
        / FRACTION_LOG_A,
    )
    HeI = torch.pow(
        ten,
        (f_HeI - FRACTION_LOG_C)
        / FRACTION_LOG_A,
    )
    HeII = torch.pow(
        ten,
        (f_HeII - FRACTION_LOG_C)
        / FRACTION_LOG_A,
    )

    HII = 1.0 - HI
    HeIII = 1.0 - HeI - HeII

    chain_factor = torch.as_tensor(
        FRACTION_CHAIN_FACTOR,
        dtype=x.dtype,
        device=x.device,
    )

    grad_HI = (
        chain_factor
        * HI
        * grad_f_HI
    )
    grad_HeI = (
        chain_factor
        * HeI
        * grad_f_HeI
    )
    grad_HeII = (
        chain_factor
        * HeII
        * grad_f_HeII
    )

    k1, k2, k3, k4, k5, k6 = [
        aux_batch[:, i]
        for i in range(6)
    ]

    density = (
        DENSITY_REF
        * torch.pow(
            ten,
            x[:, 1],
        )
    )

    rho_H = (
        HYDROGEN_FRACTION_BY_MASS
        * density
    )
    rho_He = (
        1.0
        - HYDROGEN_FRACTION_BY_MASS
    ) * density

    e_nn = (
        rho_H * HII
        + 0.25 * rho_He * HeII
        + 0.50 * rho_He * HeIII
    )

    Gamma_HI = (
        GAMMA_HI_REF
        * torch.pow(
            ten,
            x[:, 6],
        )
    )
    Gamma_HeI = (
        GAMMA_HEI_REF
        * torch.pow(
            ten,
            x[:, 7],
        )
    )
    Gamma_HeII = (
        GAMMA_HEII_REF
        * torch.pow(
            ten,
            x[:, 8],
        )
    )

    rhs_HI = (
        -(k1 * e_nn + Gamma_HI) * HI
        + k2 * e_nn * HII
    )

    rhs_HeI = (
        -(k3 * e_nn + Gamma_HeI) * HeI
        + k4 * e_nn * HeII
    )

    rhs_HeII = (
        (k3 * e_nn + Gamma_HeI) * HeI
        - (
            (k4 + k5) * e_nn
            + Gamma_HeII
        ) * HeII
        + k6 * e_nn * HeIII
    )

    residual_HI = grad_HI - rhs_HI
    residual_HeI = grad_HeI - rhs_HeI
    residual_HeII = (
        grad_HeII - rhs_HeII
    )

    return (
        criterion(
            residual_HI,
            torch.zeros_like(residual_HI),
        )
        + criterion(
            residual_HeI,
            torch.zeros_like(residual_HeI),
        )
        + criterion(
            residual_HeII,
            torch.zeros_like(residual_HeII),
        )
    )


def train_one_epoch(
    model,
    X_train,
    Y_train,
    optimizer,
    criterion,
    device,
    *,
    X_pde=None,
    PDE_aux=None,
    pde_weight=0.0,
    physical_weight=0.0,
):
    model.train()

    total_losses = {
        name: 0.0
        for name in FEATURE_NAMES
    }
    total_physical_losses = {
        name: 0.0
        for name in PHYSICAL_FEATURE_NAMES
    }

    sample_count = 0

    pde_loss_sum = 0.0
    pde_batch_count = 0

    ic_loss_sum = 0.0
    ic_sample_count = 0

    n_train = X_train.shape[0]

    value_permutation = device_randperm(
        n_train,
        device,
    )

    if (
        X_pde is not None
        and PDE_aux is not None
        and pde_weight > 0.0
    ):
        pde_cycler = DeviceBatchCycler(
            X_pde,
            PDE_aux,
            pde_batch_size,
            device,
        )
    else:
        pde_cycler = None

    for start in range(
        0,
        n_train,
        batch_size,
    ):
        stop = min(
            start + batch_size,
            n_train,
        )

        indices = value_permutation[
            start:stop
        ]

        input_batch = X_train.index_select(
            0,
            indices,
        )
        target_batch = Y_train.index_select(
            0,
            indices,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        prediction = model(
            input_batch
        )

        feature_losses = (
            calculate_feature_losses(
                prediction,
                target_batch,
                criterion,
            )
        )

        value_loss = (
            combine_feature_losses(
                feature_losses
            )
        )

        loss = value_loss

        physical_losses = None
        physical_loss = prediction.new_zeros(())

        if (
            PHYSICAL_LOSS_ENABLED
            and physical_weight > 0.0
        ):
            physical_losses = (
                calculate_physical_fraction_losses(
                    prediction,
                    target_batch,
                    criterion,
                )
            )

            physical_loss = (
                combine_physical_fraction_losses(
                    physical_losses
                )
            )

            loss = (
                loss
                + physical_weight
                * physical_loss
            )

        if (
            IC_LOSS_ENABLED
            and IC_LOSS_WEIGHT is not None
            and IC_LOSS_WEIGHT >= 0.0
        ):
            (
                ic_loss,
                n_ic,
            ) = calculate_initial_condition_loss(
                prediction,
                target_batch,
                input_batch,
                criterion,
            )

            if n_ic > 0:
                loss = (
                    loss
                    + IC_LOSS_WEIGHT
                    * ic_loss
                )

                ic_loss_sum += (
                    ic_loss.item()
                    * n_ic
                )
                ic_sample_count += n_ic

        if pde_cycler is not None:
            (
                pde_input_batch,
                pde_aux_batch,
            ) = pde_cycler.next()

            pde_loss = (
                frozen_coefficient_species_loss(
                    model,
                    pde_input_batch,
                    pde_aux_batch,
                    criterion,
                )
            )

            loss = (
                loss
                + pde_weight
                * pde_loss
            )

            pde_loss_sum += (
                pde_loss.item()
            )
            pde_batch_count += 1

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            MAX_GRAD_NORM,
        )

        optimizer.step()

        batch_size_actual = (
            input_batch.size(0)
        )

        for name in FEATURE_NAMES:
            total_losses[name] += (
                feature_losses[name].item()
                * batch_size_actual
            )

        if physical_losses is not None:
            for name in PHYSICAL_FEATURE_NAMES:
                total_physical_losses[name] += (
                    physical_losses[name].item()
                    * batch_size_actual
                )

        sample_count += batch_size_actual

    feature_mean = {
        name: value / sample_count
        for name, value
        in total_losses.items()
    }

    if physical_weight > 0.0:
        physical_feature_mean = {
            name: value / sample_count
            for name, value
            in total_physical_losses.items()
        }
    else:
        physical_feature_mean = {
            name: 0.0
            for name in PHYSICAL_FEATURE_NAMES
        }

    mean_pde_loss = (
        pde_loss_sum / pde_batch_count
        if pde_batch_count
        else 0.0
    )

    mean_ic_loss = (
        ic_loss_sum / ic_sample_count
        if ic_sample_count
        else 0.0
    )

    return (
        feature_mean,
        physical_feature_mean,
        mean_pde_loss,
        mean_ic_loss,
    )


@torch.no_grad()
def evaluate_model(
    model,
    X_validation,
    Y_validation,
    criterion,
):
    model.eval()

    total_losses = {
        name: 0.0
        for name in FEATURE_NAMES
    }

    total_physical_losses = {
        name: 0.0
        for name in PHYSICAL_FEATURE_NAMES
    }

    sample_count = 0
    predictions = []
    targets = []
    inputs = []

    n_validation = (
        X_validation.shape[0]
    )

    for start in range(
        0,
        n_validation,
        batch_size,
    ):
        stop = min(
            start + batch_size,
            n_validation,
        )

        input_batch = (
            X_validation[start:stop]
        )
        target_batch = (
            Y_validation[start:stop]
        )

        prediction = model(
            input_batch
        )

        feature_losses = (
            calculate_feature_losses(
                prediction,
                target_batch,
                criterion,
            )
        )

        physical_losses = (
            calculate_physical_fraction_losses(
                prediction,
                target_batch,
                criterion,
            )
        )

        batch_size_actual = (
            input_batch.size(0)
        )

        for name in FEATURE_NAMES:
            total_losses[name] += (
                feature_losses[name].item()
                * batch_size_actual
            )

        for name in PHYSICAL_FEATURE_NAMES:
            total_physical_losses[name] += (
                physical_losses[name].item()
                * batch_size_actual
            )

        sample_count += batch_size_actual

        # Only validation plotting needs CPU copies.
        predictions.append(
            prediction.cpu()
        )
        targets.append(
            target_batch.cpu()
        )
        inputs.append(
            input_batch.cpu()
        )

    losses = {
        name: value / sample_count
        for name, value
        in total_losses.items()
    }

    physical_losses = {
        name: value / sample_count
        for name, value
        in total_physical_losses.items()
    }

    return (
        losses,
        physical_losses,
        torch.cat(inputs),
        torch.cat(predictions),
        torch.cat(targets),
    )


def _validation_trajectories_for_plot(
    validation_results,
):
    n_times = int(
        INTERPOLATION_KWARGS["n_times"]
    )

    trajectories = []

    for (
        inputs,
        predictions,
        targets,
    ) in validation_results:
        n_rows = inputs.shape[0]

        if n_rows % n_times != 0:
            raise ValueError(
                "Validation rows ({}) are not divisible by "
                "n_times={}.".format(
                    n_rows,
                    n_times,
                )
            )

        for start in range(
            0,
            n_rows,
            n_times,
        ):
            stop = start + n_times

            trajectories.append(
                (
                    inputs[start:stop],
                    predictions[start:stop],
                    targets[start:stop],
                )
            )

            if (
                len(trajectories)
                >= VALIDATION_PLOT_N_SAMPLES
            ):
                return trajectories

    return trajectories


def save_validation_plot(
    epoch,
    validation_results,
):
    trajectories = (
        _validation_trajectories_for_plot(
            validation_results
        )
    )

    if not trajectories:
        return

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        sharex=True,
        squeeze=False,
    )

    axes = axes.ravel()

    for feature_index, (
        axis,
        feature_name,
    ) in enumerate(
        zip(
            axes,
            FEATURE_NAMES,
        )
    ):
        for sample_index, (
            inputs,
            predictions,
            targets,
        ) in enumerate(
            trajectories
        ):
            time_values = (
                inputs[:, 0].numpy()
            )
            target_values = (
                targets[
                    :,
                    feature_index,
                ].numpy()
            )
            prediction_values = (
                predictions[
                    :,
                    feature_index,
                ].numpy()
            )

            if VALIDATION_PLOT_LOGY:
                target_line, = (
                    axis.semilogy(
                        time_values,
                        target_values,
                        linewidth=1.2,
                        alpha=0.85,
                        label=(
                            "Grackle"
                            if sample_index == 0
                            else None
                        ),
                    )
                )

                axis.semilogy(
                    time_values,
                    prediction_values,
                    "o",
                    color=target_line.get_color(),
                    linewidth=1.2,
                    alpha=0.85,
                    markersize=1,
                    label=(
                        "PINN"
                        if sample_index == 0
                        else None
                    ),
                )

            else:
                target_line, = axis.plot(
                    time_values,
                    target_values,
                    linewidth=1.2,
                    alpha=0.85,
                    label=(
                        "Grackle"
                        if sample_index == 0
                        else None
                    ),
                )

                axis.plot(
                    time_values,
                    prediction_values,
                    "o",
                    color=target_line.get_color(),
                    linewidth=1.2,
                    alpha=0.85,
                    markersize=1,
                    label=(
                        "PINN"
                        if sample_index == 0
                        else None
                    ),
                )

        axis.set_title(
            feature_name
        )
        axis.set_ylabel(
            feature_name
        )
        axis.grid(
            True,
            which="both",
            alpha=0.25,
        )
        axis.legend(
            loc="best"
        )

    axes[2].set_xlabel(
        "Time [code units]"
    )
    axes[3].set_xlabel(
        "Time [code units]"
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        / "validation_epoch_{:05d}.png".format(
            epoch
        ),
        dpi=150,
    )

    plt.close(
        figure
    )


def save_loss_history(history):
    if not history["epoch"]:
        return

    arrays = {
        key: np.asarray(
            values,
            dtype=np.float64,
        )
        for key, values
        in history.items()
    }

    columns = (
        "epoch",
        "train_value",
        "train_physical",
        "train_pde",
        "train_ic",
        "physical_weight",
        "pde_weight",
        "ic_weight",
        "train_total",
        "validation_value",
        "validation_physical",
    )

    table = np.column_stack(
        [
            arrays[name]
            for name in columns
        ]
    )

    np.save(
        output_dir / "loss_history.npy",
        table,
    )

    np.savetxt(
        output_dir / "loss_history.csv",
        table,
        delimiter=",",
        header=",".join(columns),
        comments="",
    )

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    axis.semilogy(
        arrays["epoch"],
        arrays["train_value"],
        linewidth=1.2,
        label="Training normalized value",
    )

    axis.semilogy(
        arrays["epoch"],
        arrays["validation_value"],
        linewidth=1.2,
        label="Validation normalized value",
    )

    physical_mask = (
        arrays["physical_weight"] > 0.0
    )

    if np.any(physical_mask):
        axis.semilogy(
            arrays["epoch"][physical_mask],
            arrays["train_physical"][physical_mask],
            linewidth=1.0,
            label="Training physical species",
        )

    axis.semilogy(
        arrays["epoch"],
        arrays["validation_physical"],
        linewidth=1.0,
        label="Validation physical species",
    )

    pde_mask = (
        arrays["pde_weight"] > 0.0
    )

    if np.any(pde_mask):
        axis.semilogy(
            arrays["epoch"][pde_mask],
            arrays["train_pde"][pde_mask],
            linewidth=1.0,
            label="Training PDE",
        )

    axis.set_xlabel(
        "Epoch"
    )
    axis.set_ylabel(
        "Loss"
    )
    axis.grid(
        True,
        which="both",
        alpha=0.25,
    )
    axis.legend(
        loc="best"
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        / "loss_history_semilogy.png",
        dpi=180,
    )

    plt.close(
        figure
    )


def make_checkpoint(
    epoch,
    model,
    optimizer,
    scheduler,
    best_validation_loss,
    best_physical_objective,
    loss_history,
):
    return {
        "epoch": epoch,
        "model_state_dict": (
            model.state_dict()
        ),
        "optimizer_state_dict": (
            optimizer.state_dict()
        ),
        "scheduler_state_dict": (
            scheduler.state_dict()
        ),
        "best_validation_loss": (
            best_validation_loss
        ),
        "best_physical_objective": (
            best_physical_objective
        ),
        "loss_history": loss_history,
    }


def main():
    dtype = torch.float32
    device = select_device()

    if DATA_MODE != "precomputed":
        raise ValueError(
            "train_pinn_v8.py is optimized for "
            "DATA_MODE='precomputed'."
        )

    if VALIDATION_DATA_FILE is None:
        raise ValueError(
            "VALIDATION_DATA_FILE must be set."
        )

    if not VALIDATION_DATA_FILE.exists():
        raise FileNotFoundError(
            "Missing validation dataset: {}".format(
                VALIDATION_DATA_FILE
            )
        )

    if not PRECOMPUTED_DATA_FILE.exists():
        raise FileNotFoundError(
            "Missing training dataset: {}".format(
                PRECOMPUTED_DATA_FILE
            )
        )

    print(
        "Loading training data to {}...".format(
            device
        )
    )

    (
        X_train,
        Y_train,
        X_pde,
        PDE_aux,
    ) = load_training_tensors_to_device(
        PRECOMPUTED_DATA_FILE,
        dtype,
        device,
    )

    print(
        "Training value tensors: X={}, Y={}".format(
            tuple(X_train.shape),
            tuple(Y_train.shape),
        )
    )

    if X_pde is not None:
        print(
            "Training PDE tensors: X={}, aux={}".format(
                tuple(X_pde.shape),
                tuple(PDE_aux.shape),
            )
        )

    print(
        "Loading validation data to {}...".format(
            device
        )
    )

    (
        X_validation,
        Y_validation,
    ) = load_value_tensors_to_device(
        VALIDATION_DATA_FILE,
        dtype,
        device,
    )

    model = ChemistryPINN_residual(
        input_dim=12,
        output_dim=4,
        hidden_dim=PRIMARY_HIDDEN_DIM,
        n_blocks=PRIMARY_N_HIDDEN_LAYERS,
    ).to(
        device=device,
        dtype=dtype,
    )

    if show_model_summary:
        print(model)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=n_epochs,
            eta_min=COSINE_ETA_MIN,
        )
    )

    criterion = torch.nn.MSELoss()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_validation_loss = float("inf")
    best_physical_objective = float("inf")

    loss_history = {
        "epoch": [],
        "train_value": [],
        "train_physical": [],
        "train_pde": [],
        "train_ic": [],
        "physical_weight": [],
        "pde_weight": [],
        "ic_weight": [],
        "train_total": [],
        "validation_value": [],
        "validation_physical": [],
    }

    time_start = time.time()

    for epoch in tqdm(
        range(n_epochs),
        desc="Training",
        disable=run_in_background,
    ):
        current_pde_weight = scheduled_weight(
            PDE_ENABLED,
            PDE_LOSS_WEIGHT,
            PDE_START_EPOCH,
            PDE_WEIGHT_WARMUP_EPOCHS,
            epoch,
        )

        current_physical_weight = scheduled_weight(
            PHYSICAL_LOSS_ENABLED,
            PHYSICAL_LOSS_WEIGHT,
            PHYSICAL_LOSS_START_EPOCH,
            PHYSICAL_LOSS_WARMUP_EPOCHS,
            epoch,
        )

        (
            train_losses,
            train_physical_losses,
            train_pde_loss,
            train_ic_loss,
        ) = train_one_epoch(
            model,
            X_train,
            Y_train,
            optimizer,
            criterion,
            device,
            X_pde=X_pde,
            PDE_aux=PDE_aux,
            pde_weight=current_pde_weight,
            physical_weight=current_physical_weight,
        )

        train_value_total = sum(
            loss_weights[name]
            * train_losses[name]
            for name in FEATURE_NAMES
        )

        train_physical_total = sum(
            train_physical_losses[name]
            for name in PHYSICAL_FEATURE_NAMES
        )

        effective_ic_weight = (
            IC_LOSS_WEIGHT
            if (
                IC_LOSS_ENABLED
                and IC_LOSS_WEIGHT is not None
                and IC_LOSS_WEIGHT >= 0.0
            )
            else 0.0
        )

        train_total = (
            train_value_total
            + current_physical_weight
            * train_physical_total
            + current_pde_weight
            * train_pde_loss
            + effective_ic_weight
            * train_ic_loss
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        tqdm.write(
            "Epoch {}/{}, Loss: {:.6e}, "
            "Value: {:.6e}, Phys: {:.3e}, "
            "lambda_phys: {:.3e}, "
            "IC: {:.3e}, "
            "PDE: {:.3e}, "
            "lambda_PDE: {:.3e}, "
            "LR: {:.3e}".format(
                epoch + 1,
                n_epochs,
                train_total,
                train_value_total,
                train_physical_total,
                current_physical_weight,
                train_ic_loss,
                train_pde_loss,
                current_pde_weight,
                current_lr,
            )
        )

        scheduler.step()

        if (
            (epoch + 1) % validation_interval == 0
            or epoch == n_epochs - 1
        ):
            (
                validation_losses,
                validation_physical_losses,
                validation_inputs_cpu,
                predictions_cpu,
                targets_cpu,
            ) = evaluate_model(
                model,
                X_validation,
                Y_validation,
                criterion,
            )

            validation_value_total = sum(
                loss_weights[name]
                * validation_losses[name]
                for name in FEATURE_NAMES
            )

            validation_physical_total = sum(
                validation_physical_losses[name]
                for name in PHYSICAL_FEATURE_NAMES
            )

            tqdm.write(
                "Epoch {}, Validation: "
                "Norm={:.6e}, Phys={:.6e}, "
                "HI_phys={:.3e}, "
                "HeI_phys={:.3e}, "
                "HeII_phys={:.3e}".format(
                    epoch + 1,
                    validation_value_total,
                    validation_physical_total,
                    validation_physical_losses["HI"],
                    validation_physical_losses["HeI"],
                    validation_physical_losses["HeII"],
                )
            )

            loss_history["epoch"].append(
                epoch + 1
            )
            loss_history["train_value"].append(
                train_value_total
            )
            loss_history["train_physical"].append(
                train_physical_total
            )
            loss_history["train_pde"].append(
                train_pde_loss
            )
            loss_history["train_ic"].append(
                train_ic_loss
            )
            loss_history["physical_weight"].append(
                current_physical_weight
            )
            loss_history["pde_weight"].append(
                current_pde_weight
            )
            loss_history["ic_weight"].append(
                effective_ic_weight
            )
            loss_history["train_total"].append(
                train_total
            )
            loss_history["validation_value"].append(
                validation_value_total
            )
            loss_history["validation_physical"].append(
                validation_physical_total
            )

            validation_results = [
                (
                    validation_inputs_cpu,
                    predictions_cpu,
                    targets_cpu,
                )
            ]

            save_validation_plot(
                epoch + 1,
                validation_results,
            )

            if (
                validation_value_total
                < best_validation_loss
            ):
                best_validation_loss = (
                    validation_value_total
                )

                checkpoint = make_checkpoint(
                    epoch + 1,
                    model,
                    optimizer,
                    scheduler,
                    best_validation_loss,
                    best_physical_objective,
                    loss_history,
                )

                torch.save(
                    checkpoint,
                    output_dir
                    / "chemistry_pinn_best_norm_epoch_{}.pt".format(
                        epoch + 1
                    ),
                )

            if (
                PHYSICAL_LOSS_ENABLED
                and epoch >= PHYSICAL_LOSS_START_EPOCH
            ):
                physical_objective = (
                    validation_value_total
                    + PHYSICAL_LOSS_WEIGHT
                    * validation_physical_total
                )

                if (
                    physical_objective
                    < best_physical_objective
                ):
                    best_physical_objective = (
                        physical_objective
                    )

                    checkpoint = make_checkpoint(
                        epoch + 1,
                        model,
                        optimizer,
                        scheduler,
                        best_validation_loss,
                        best_physical_objective,
                        loss_history,
                    )

                    torch.save(
                        checkpoint,
                        output_dir
                        / "chemistry_pinn_best_physical_epoch_{}.pt".format(
                            epoch + 1
                        ),
                    )

        if (
            (epoch + 1) % 100 == 0
            or epoch == n_epochs - 1
        ):
            checkpoint = make_checkpoint(
                epoch + 1,
                model,
                optimizer,
                scheduler,
                best_validation_loss,
                best_physical_objective,
                loss_history,
            )

            torch.save(
                checkpoint,
                output_dir
                / "chemistry_pinn_epoch_{}.pt".format(
                    epoch + 1
                ),
            )

    save_loss_history(
        loss_history
    )

    checkpoint = make_checkpoint(
        epoch + 1,
        model,
        optimizer,
        scheduler,
        best_validation_loss,
        best_physical_objective,
        loss_history,
    )

    torch.save(
        checkpoint,
        output_dir
        / "chemistry_pinn_final_epoch_{}.pt".format(
            epoch + 1
        ),
    )

    elapsed_time = (
        time.time()
        - time_start
    )

    print(
        "Training completed in {:.2f} seconds "
        "({:.2f} minutes).".format(
            elapsed_time,
            elapsed_time / 60.0,
        )
    )


if __name__ == "__main__":
    main()
