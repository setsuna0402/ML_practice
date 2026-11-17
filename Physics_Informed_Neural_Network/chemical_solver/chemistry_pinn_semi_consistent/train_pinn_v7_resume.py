"""
Minimal training draft for ChemistryPINN_no_constraint.

This is intentionally only a baseline:
- precomputed or random-per-epoch Grackle datasets
- centralized parameter ranges/configuration
- log10 input/output normalization
- supervised trajectory loss plus v5 JVP physical-fraction PINN residual
- v6 soft initial-condition constraint: t=0 samples receive one extra copy of the same value loss

The model and data generator are already separated so that the next step
can add PINN residual terms and a proper parameter sampler without
rewriting the basic project structure.

v7_resume: resume v7 from a full checkpoint; restore model/optimizer/history, reset LR, and start a fresh cosine schedule

"""

import time
import numpy as np
import torch
from torch.func import jvp
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from pathlib import Path

from pinn_model import ChemistryPINN_residual
from normalisation import normalise_inputs, normalise_outputs, denormalise_outputs
from grackle_data import (
    generate_random_dataset,
    load_precomputed_dataset,
)
from config import (
    RANDOM_SEED, N_EPOCHS, PDE_WEIGHT_WARMUP_EPOCHS,LEARNING_RATE, COSINE_ETA_MIN,
    BATCH_SIZE, VALIDATION_INTERVAL, OUTPUT_DIR,
    NUM_WORKERS, USE_PIN_MEMORY, ALLOW_DEVICE,
    DATA_MODE, PRECOMPUTED_DATA_FILE, VALIDATION_DATA_FILE,
    N_RANDOM_TRAJECTORIES_PER_EPOCH,
    DENSITY_UNIT, DENSITY_REF, HYDROGEN_FRACTION_BY_MASS,
    GAMMA_HI_REF, GAMMA_HEI_REF, GAMMA_HEII_REF,
    FRACTION_FLOOR, FRACTION_NORM_MIN, FRACTION_NORM_MAX,
    INTERPOLATION_KWARGS,
    VALIDATION_PLOT_N_SAMPLES, VALIDATION_PLOT_LOGY,
    PDE_ENABLED, PDE_LOSS_WEIGHT,
    PDE_START_EPOCH, PDE_BATCH_SIZE,
    PRIMARY_HIDDEN_DIM, PRIMARY_N_HIDDEN_LAYERS,
)

random_seed = RANDOM_SEED
np.random.seed(random_seed)
torch.manual_seed(random_seed)
torch.set_default_dtype(torch.float32)

run_in_background = True
show_model_summary = False
allow_device = ALLOW_DEVICE
use_pin_memory = USE_PIN_MEMORY
n_epochs = N_EPOCHS
batch_size = BATCH_SIZE
pde_batch_size = PDE_BATCH_SIZE
validation_interval = VALIDATION_INTERVAL
output_dir = OUTPUT_DIR
num_workers = NUM_WORKERS

# -----------------------------------------------------------------------------
# v7 resume settings
# -----------------------------------------------------------------------------
# Continue from an existing full checkpoint. The old scheduler state is
# intentionally NOT restored; a fresh cosine schedule is started instead.
RESUME_CHECKPOINT = Path("./trained_results_v7_a_resume/chemistry_pinn_epoch_14200.pt")
RESUME_N_EPOCHS = 2000
RESUME_LEARNING_RATE = 1.0e-7

FEATURE_NAMES = ("HI", "HeI", "HeII", "u")

# Gradient clipping limits one optimizer step from being dominated by a
# transiently large PINN gradient.
MAX_GRAD_NORM = 1.0

# v6 soft initial-condition constraint.
# The t=0 samples are already included once in the ordinary supervised value
# loss. This adds the same loss one more time, so the first point is
# effectively counted twice.
IC_LOSS_WEIGHT = 5.0  # None or negative disables the extra IC loss

# Fraction normalisation:
#     f = A * log10(x) + C
# so that:
#     x = 10 ** ((f - C) / A)
#
# v5 obtains df/dt with a time-direction JVP, then converts it to the physical-fraction
# derivative through:
#     dx/dt = (ln(10) / A) * x * df/dt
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
loss_weights = {
    "HI": 1.0,
    "HeI": 1.0,
    "HeII": 1.0,
    "u": 1.0,
}

def select_device():
    """Select the fastest supported device and matching loader settings."""
    global num_workers, use_pin_memory

    if allow_device and torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
        print("Using GPU")
        return torch.device("cuda")

    if allow_device and torch.backends.mps.is_available():
        use_pin_memory = False
        num_workers = 0
        print("Using MPS")
        return torch.device("mps")

    use_pin_memory = False
    num_workers = 0
    print("Using CPU")
    return torch.device("cpu")


def calculate_feature_losses(prediction, target, criterion):
    """Return one loss tensor for each predicted feature."""
    return {
        name: criterion(prediction[:, index], target[:, index])
        for index, name in enumerate(FEATURE_NAMES)
    }


def combine_feature_losses(feature_losses):
    """Combine independently calculated feature losses using configured weights."""
    return sum(loss_weights[name] * feature_losses[name] for name in FEATURE_NAMES)


def calculate_initial_condition_loss(prediction, target, input_batch, criterion):
    """Extra v6 soft-IC loss for t=0 samples in this shuffled batch.

    The ordinary value loss already contains these samples once. This returns
    a second copy of the same feature loss for the initial-condition samples.
    """
    initial_mask = input_batch[:, 0] == 0.0

    if not torch.any(initial_mask):
        return prediction.new_zeros(())

    initial_feature_losses = calculate_feature_losses(
        prediction[initial_mask],
        target[initial_mask],
        criterion,
    )
    return combine_feature_losses(initial_feature_losses)


def load_validation_datasets(path, dtype):
    """Load one precomputed dataset for validation."""
    X_np, Y_np = load_precomputed_dataset(path)
    dataset, _ = make_tensor_dataloader(X_np, Y_np, dtype, shuffle=False)
    return [(None, dataset)]


def make_tensor_dataloader(X_np, Y_np, dtype, *, shuffle=True):
    """Build a normalized TensorDataset/DataLoader pair from NumPy arrays."""
    X_np = normalise_inputs(X_np)
    Y_np = normalise_outputs(Y_np)

    dataset = torch.utils.data.TensorDataset(
        torch.as_tensor(X_np, dtype=dtype),
        torch.as_tensor(Y_np, dtype=dtype),
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    return dataset, dataloader


def make_pde_dataloader(X_pde_np, PDE_aux_np, dtype, *, shuffle=True):
    """Build a DataLoader for frozen-coefficient H/He midpoint physics points.

    X_pde uses the normal model-input normalisation. PDE_aux stays in Grackle
    code units with columns [k1, k2, k3, k4, k5, k6].
    """
    X_pde_np = normalise_inputs(X_pde_np)
    dataset = torch.utils.data.TensorDataset(
        torch.as_tensor(X_pde_np, dtype=dtype),
        torch.as_tensor(PDE_aux_np, dtype=dtype),
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=pde_batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    return dataset, dataloader


def frozen_coefficient_species_loss(model, input_batch, aux_batch, criterion):
    """Semi-consistent physical-fraction residual with frozen Grackle k1..k6.

    v4 keeps the network output and autograd derivative in normalized fraction
    space, but evaluates the chemistry residual in physical fraction space.

    If

        f = A log10(X) + C,

    then

        dX/dt = [ln(10) / A] X df/dt.

    This avoids differentiating through ``denormalise_outputs`` while also
    avoiding the 1/X terms that appear when the entire chemistry equation is
    rewritten in log-normalized fraction space.

    Reaction coefficients k1..k6 are frozen to the reference Grackle
    trajectory at the midpoint collocation times. Electron density is
    reconstructed self-consistently from the NN-predicted physical fractions.
    """
    x = input_batch.detach().clone()

    # -------------------------------------------------------------
    # v5: one forward-mode JVP along the time direction.
    # tangent = (1, 0, ..., 0), so this returns d(output)/dt for
    # every network output in one pass.
    # -------------------------------------------------------------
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

    ten = torch.as_tensor(10.0, dtype=x.dtype, device=x.device)

    # -------------------------------------------------------------
    # Physical species fractions reconstructed algebraically from
    # normalized outputs. No in-place operation is used.
    # -------------------------------------------------------------
    HI = torch.pow(
        ten, (f_HI - FRACTION_LOG_C) / FRACTION_LOG_A
    )
    HeI = torch.pow(
        ten, (f_HeI - FRACTION_LOG_C) / FRACTION_LOG_A
    )
    HeII = torch.pow(
        ten, (f_HeII - FRACTION_LOG_C) / FRACTION_LOG_A
    )

    HII = 1.0 - HI
    HeIII = 1.0 - HeI - HeII

    # -------------------------------------------------------------
    # Chain rule: convert df/dt to physical-fraction dX/dt.
    # -------------------------------------------------------------
    chain_factor = torch.as_tensor(
        FRACTION_CHAIN_FACTOR,
        dtype=x.dtype,
        device=x.device,
    )

    grad_HI = chain_factor * HI * grad_f_HI
    grad_HeI = chain_factor * HeI * grad_f_HeI
    grad_HeII = chain_factor * HeII * grad_f_HeII

    # Frozen Grackle rate coefficients.
    k1, k2, k3, k4, k5, k6 = [
        aux_batch[:, i] for i in range(6)
    ]

    # -------------------------------------------------------------
    # Reconstruct Grackle e_density from the NN state.
    #
    # For Grackle's mass-density convention:
    #   e_density =
    #       rho_HII
    #       + 1/4 rho_HeII
    #       + 1/2 rho_HeIII
    # -------------------------------------------------------------
    density = DENSITY_REF * torch.pow(ten, x[:, 1])
    rho_H = HYDROGEN_FRACTION_BY_MASS * density
    rho_He = (1.0 - HYDROGEN_FRACTION_BY_MASS) * density

    e_nn = (
        rho_H * HII
        + 0.25 * rho_He * HeII
        + 0.50 * rho_He * HeIII
    )

    # Recover physical/code-time photoionisation rates from normalized inputs.
    Gamma_HI = GAMMA_HI_REF * torch.pow(ten, x[:, 6])
    Gamma_HeI = GAMMA_HEI_REF * torch.pow(ten, x[:, 7])
    Gamma_HeII = GAMMA_HEII_REF * torch.pow(ten, x[:, 8])

    # -------------------------------------------------------------
    # Physical fraction chemistry equations.
    # -------------------------------------------------------------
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
        - ((k4 + k5) * e_nn + Gamma_HeII) * HeII
        + k6 * e_nn * HeIII
    )

    # v4 deliberately uses raw physical-fraction residuals. There is no
    # species-dependent division by PDE_*_RATE_REF.
    residual_HI = grad_HI - rhs_HI
    residual_HeI = grad_HeI - rhs_HeI
    residual_HeII = grad_HeII - rhs_HeII

    zero_H = torch.zeros_like(residual_HI)
    zero_HeI = torch.zeros_like(residual_HeI)
    zero_HeII = torch.zeros_like(residual_HeII)

    return (
        criterion(residual_HI, zero_H)
        + criterion(residual_HeI, zero_HeI)
        + criterion(residual_HeII, zero_HeII)
    )

def build_epoch_training_data(dtype, rng):
    """Return value-loss and optional PDE DataLoaders for the selected mode."""
    pde_dataset = None
    pde_dataloader = None

    if DATA_MODE == "precomputed":
        if PDE_ENABLED:
            X_np, Y_np, X_pde_np, PDE_aux_np = load_precomputed_dataset(
                PRECOMPUTED_DATA_FILE, include_pde=True
            )
            pde_dataset, pde_dataloader = make_pde_dataloader(
                X_pde_np, PDE_aux_np, dtype, shuffle=True
            )
        else:
            X_np, Y_np = load_precomputed_dataset(PRECOMPUTED_DATA_FILE)

    elif DATA_MODE == "random_epoch":
        # Keep the first frozen-coefficient prototype focused on the fixed
        # precomputed dataset. This avoids regenerating Grackle PDE auxiliaries
        # inside every training epoch.
        if PDE_ENABLED:
            raise NotImplementedError(
                "PDE_ENABLED=True currently requires DATA_MODE='precomputed'."
            )
        X_np, Y_np, _ = generate_random_dataset(
            N_RANDOM_TRAJECTORIES_PER_EPOCH,
            code_density=DENSITY_UNIT,
            rng=rng,
            interpolation_kwargs=INTERPOLATION_KWARGS,
        )
    else:
        raise ValueError(
            f"Unknown DATA_MODE={DATA_MODE!r}. Use 'precomputed' or 'random_epoch'."
        )

    value_dataset, value_dataloader = make_tensor_dataloader(
        X_np, Y_np, dtype, shuffle=True
    )
    return value_dataset, value_dataloader, pde_dataset, pde_dataloader


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    *,
    pde_dataloader=None,
    pde_weight=0.0,
):
    """Run one epoch with supervised value loss plus optional frozen H/He PDE loss."""
    model.train()
    total_losses = {name: 0.0 for name in FEATURE_NAMES}
    sample_count = 0
    pde_loss_sum = 0.0
    pde_batch_count = 0
    ic_loss_sum = 0.0
    ic_sample_count = 0

    pde_iterator = iter(pde_dataloader) if pde_dataloader is not None else None

    for batch_index, (input_batch, target_batch) in enumerate(dataloader):
        input_batch = input_batch.to(device, non_blocking=use_pin_memory)
        target_batch = target_batch.to(device, non_blocking=use_pin_memory)

        optimizer.zero_grad(set_to_none=True)
        prediction = model(input_batch)
        feature_losses = calculate_feature_losses(prediction, target_batch, criterion)
        value_loss = combine_feature_losses(feature_losses)
        loss = value_loss

        # v6 soft IC: t=0 is already included once in value_loss above.
        # IC_LOSS_WEIGHT alone controls whether the extra IC term is enabled.
        if IC_LOSS_WEIGHT is not None and IC_LOSS_WEIGHT >= 0.0:
            initial_mask = input_batch[:, 0] == 0.0
            n_ic = int(initial_mask.sum().item())

            if n_ic > 0:
                ic_loss = calculate_initial_condition_loss(
                    prediction, target_batch, input_batch, criterion
                )
                loss = loss + IC_LOSS_WEIGHT * ic_loss

                # Sample-weighted epoch mean IC loss.
                ic_loss_sum += ic_loss.item() * n_ic
                ic_sample_count += n_ic

        if (pde_iterator is not None) and (pde_weight > 0.0):
            try:
                pde_input_batch, pde_aux_batch = next(pde_iterator)
            except StopIteration:
                pde_iterator = iter(pde_dataloader)
                pde_input_batch, pde_aux_batch = next(pde_iterator)

            pde_input_batch = pde_input_batch.to(device, non_blocking=use_pin_memory)
            pde_aux_batch = pde_aux_batch.to(device, non_blocking=use_pin_memory)

            pde_loss = frozen_coefficient_species_loss(
                model, pde_input_batch, pde_aux_batch, criterion
            )
            loss = loss + pde_weight * pde_loss
            pde_loss_sum += pde_loss.item()
            pde_batch_count += 1

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()

        batch_size_actual = input_batch.size(0)
        for name in FEATURE_NAMES:
            total_losses[name] += feature_losses[name].item() * batch_size_actual
        sample_count += batch_size_actual

    feature_mean = {
        name: value / sample_count for name, value in total_losses.items()
    }
    mean_pde_loss = pde_loss_sum / pde_batch_count if pde_batch_count else 0.0
    mean_ic_loss = ic_loss_sum / ic_sample_count if ic_sample_count else 0.0
    return feature_mean, mean_pde_loss, mean_ic_loss


def evaluate_model(model, dataloader, criterion, device):
    """Evaluate one ordered validation trajectory."""
    model.eval()
    total_losses = {name: 0.0 for name in FEATURE_NAMES}
    sample_count = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for input_batch, target_batch in dataloader:
            input_batch = input_batch.to(device, non_blocking=use_pin_memory)
            target_batch = target_batch.to(device, non_blocking=use_pin_memory)
            prediction = model(input_batch)
            feature_losses = calculate_feature_losses(prediction, target_batch, criterion)

            batch_size_actual = input_batch.size(0)
            for name in FEATURE_NAMES:
                total_losses[name] += feature_losses[name].item() * batch_size_actual
            sample_count += batch_size_actual
            predictions.append(prediction.cpu())
            targets.append(target_batch.cpu())

    losses = {name: value / sample_count for name, value in total_losses.items()}

    # Losses are intentionally measured in normalized space.  Convert the
    # stored arrays back to physical/code units for validation plots/output.
    # predictions = denormalise_outputs(torch.cat(predictions))
    # targets = denormalise_outputs(torch.cat(targets))
    predictions = torch.cat(predictions)
    targets = torch.cat(targets)
    return losses, predictions, targets


def _validation_trajectories_for_plot(validation_results):
    """Return up to N complete trajectories for plotting only.

    Validation loss is computed before this function is called and always uses
    every validation row.  Here we only split the already-evaluated arrays into
    fixed-length trajectories and retain a small deterministic subset for the
    figure.
    """
    n_times = int(INTERPOLATION_KWARGS["n_times"])
    trajectories = []

    for _, inputs, predictions, targets in validation_results:
        n_rows = inputs.shape[0]
        if n_rows % n_times != 0:
            raise ValueError(
                f"Validation rows ({n_rows}) are not divisible by n_times={n_times}. "
                "The plotting code assumes fixed-length interpolated trajectories."
            )

        for start in range(0, n_rows, n_times):
            stop = start + n_times
            trajectories.append((
                inputs[start:stop],
                predictions[start:stop],
                targets[start:stop],
            ))

            if len(trajectories) >= VALIDATION_PLOT_N_SAMPLES:
                return trajectories

    return trajectories


def save_validation_plot(epoch, validation_results):
    """Plot up to ten validation trajectories in four quantity panels.

    Each trajectory uses one colour.  Grackle is solid and PINN is dashed.
    The plotting subset does not affect validation-loss calculation.
    """
    trajectories = _validation_trajectories_for_plot(validation_results)
    if not trajectories:
        return

    figure, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        sharex=True,
        squeeze=False,
    )
    axes = axes.ravel()

    for feature_index, (axis, feature_name) in enumerate(zip(axes, FEATURE_NAMES)):
        for sample_index, (inputs, predictions, targets) in enumerate(trajectories):
            time_values = inputs[:, 0].numpy()
            target_values = targets[:, feature_index].numpy()
            prediction_values = predictions[:, feature_index].numpy()

            # Use the target line to obtain one colour, then reuse it for the
            # matching PINN trajectory.  Non-positive predictions are left
            # unmodified; matplotlib simply cannot draw them on a log y-axis.
            if VALIDATION_PLOT_LOGY:
                target_line, = axis.semilogy(
                    time_values, target_values,
                    linewidth=1.2, alpha=0.85,
                    label="Grackle" if sample_index == 0 else None,
                )
                axis.semilogy(
                    time_values, prediction_values, "o",
                    color=target_line.get_color(),
                    linewidth=1.2, alpha=0.85,
                    markersize=1,
                    label="PINN" if sample_index == 0 else None,
                )
            else:
                target_line, = axis.plot(
                    time_values, target_values,
                    linewidth=1.2, alpha=0.85,
                    label="Grackle" if sample_index == 0 else None,
                )
                axis.plot(
                    time_values, prediction_values, "o",
                    color=target_line.get_color(),
                    linewidth=1.2, alpha=0.85,
                    markersize=1,
                    label="PINN" if sample_index == 0 else None,
                )

        axis.set_title(feature_name)
        axis.set_ylabel(feature_name)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(loc="best")

    axes[2].set_xlabel("Time [code units]")
    axes[3].set_xlabel("Time [code units]")

    scale_name = "log y-scale" if VALIDATION_PLOT_LOGY else "linear y-scale"
    figure.suptitle(
        f"Validation trajectories, epoch {epoch} "
        f"({len(trajectories)} samples, {scale_name})"
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    figure.savefig(output_dir / f"validation_epoch_{epoch:05d}.png", dpi=150)
    plt.close(figure)



def save_loss_history(history):
    """Save validation-epoch loss history and a semilog-y plot."""
    if not history["epoch"]:
        return

    arrays = {
        key: np.asarray(values, dtype=np.float64)
        for key, values in history.items()
    }

    # np.savez(output_dir / "loss_history.npz", **arrays)

    table = np.column_stack([
        arrays["epoch"],
        arrays["train_value"],
        arrays["train_pde"],
        arrays["train_ic"],
        arrays["pde_weight"],
        arrays["ic_weight"],
        arrays["train_total"],
        arrays["validation_value"],
    ])
    np.save(output_dir / "loss_history.npy", table)

    np.savetxt(
        output_dir / "loss_history.csv",
        table,
        delimiter=",",
        header=(
            "epoch,train_value,train_pde,train_ic,pde_weight,ic_weight,"
            "train_total,validation_value"
        ),
        comments="",
    )

    figure, axis = plt.subplots(figsize=(9, 6))

    axis.semilogy(
        arrays["epoch"],
        arrays["train_value"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        label="Training value loss",
    )
    axis.semilogy(
        arrays["epoch"],
        arrays["validation_value"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        label="Validation value loss",
    )
    axis.semilogy(
        arrays["epoch"],
        arrays["train_total"],
        linewidth=1.0,
        alpha=0.8,
        label="Training total loss",
    )

    pde_mask = (
        np.isfinite(arrays["train_pde"])
        & (arrays["train_pde"] > 0.0)
        & (arrays["pde_weight"] > 0.0)
    )
    if np.any(pde_mask):
        axis.semilogy(
            arrays["epoch"][pde_mask],
            arrays["train_pde"][pde_mask],
            linewidth=1.0,
            alpha=0.8,
            label="Training PDE loss (raw)",
        )

    ic_mask = (
        np.isfinite(arrays["train_ic"])
        & (arrays["train_ic"] > 0.0)
        & (arrays["ic_weight"] >= 0.0)
    )
    if np.any(ic_mask):
        axis.semilogy(
            arrays["epoch"][ic_mask],
            arrays["train_ic"][ic_mask],
            linewidth=1.0,
            alpha=0.8,
            label="Training IC loss (raw)",
        )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title("Training / validation loss history")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_dir / "loss_history_semilogy.png", dpi=180)
    plt.close(figure)



def main():
    # -------------------------------------------------------------
    # Generate one reference trajectory.
    # -------------------------------------------------------------
    dtype = torch.float32
    device = select_device()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if VALIDATION_DATA_FILE is None:
        raise ValueError(
            "VALIDATION_DATA_FILE must be set to a precomputed validation HDF5 file. "
            "On-the-fly validation generation is not supported."
        )
    if not VALIDATION_DATA_FILE.exists():
        raise FileNotFoundError(f"Missing validation dataset: {VALIDATION_DATA_FILE}")
    validation_datasets = load_validation_datasets(VALIDATION_DATA_FILE, dtype)

    # Keep validation fixed.  Only the training set changes in random_epoch mode.
    data_rng = np.random.default_rng(random_seed)

    if DATA_MODE == "precomputed":
        if not PRECOMPUTED_DATA_FILE.exists():
            raise FileNotFoundError(
                f"Missing {PRECOMPUTED_DATA_FILE}. "
                "Run precompute_grackle_data.py first."
            )
        train_dataset, train_dataloader, pde_dataset, pde_dataloader = build_epoch_training_data(dtype, data_rng)
    elif DATA_MODE == "random_epoch":
        train_dataset = None
        train_dataloader = None
        pde_dataset = None
        pde_dataloader = None
    else:
        raise ValueError(
            f"Unknown DATA_MODE={DATA_MODE!r}. "
            "Use 'precomputed' or 'random_epoch'."
        )

    # time_scale [code_time_units]
    # model = ChemistryPINN_no_constraint(hidden_dim=64, n_hidden_layers=4).to(device=device, dtype=dtype)
    model = ChemistryPINN_residual(input_dim=12, output_dim=4,
                 hidden_dim=PRIMARY_HIDDEN_DIM, n_blocks=PRIMARY_N_HIDDEN_LAYERS).to(device=device, dtype=dtype)

    if show_model_summary:
        print(model)
        if train_dataloader is not None:
            print(f"Training batches per epoch: {len(train_dataloader)}")
        else:
            print("Training batches per epoch: generated dynamically")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.MSELoss()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not RESUME_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Missing resume checkpoint: {RESUME_CHECKPOINT}"
        )

    checkpoint = torch.load(RESUME_CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Start stage 2 with a fresh learning rate. Loading the optimizer restores
    # Adam's moments, then we explicitly overwrite its old LR.
    for param_group in optimizer.param_groups:
        param_group["lr"] = RESUME_LEARNING_RATE

    start_epoch = int(checkpoint["epoch"])
    best_validation_loss = checkpoint.get(
        "best_validation_loss", float("inf")
    )
    loss_history = checkpoint.get(
        "loss_history",
        {
            "epoch": [],
            "train_value": [],
            "train_pde": [],
            "train_ic": [],
            "pde_weight": [],
            "ic_weight": [],
            "train_total": [],
            "validation_value": [],
        },
    )

    # Deliberately start a new cosine schedule for the resumed stage.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=RESUME_N_EPOCHS,
        eta_min=COSINE_ETA_MIN,
    )

    tqdm.write(
        f"Resuming from epoch {start_epoch}: {RESUME_CHECKPOINT}"
    )
    tqdm.write(
        f"Stage-2 LR={RESUME_LEARNING_RATE:.3e}, "
        f"additional epochs={RESUME_N_EPOCHS}"
    )

    time_start = time.time()
    epoch = start_epoch - 1

    for local_epoch in tqdm(
        range(RESUME_N_EPOCHS),
        desc="Training",
        disable=run_in_background,
    ):
        epoch = start_epoch + local_epoch
        if DATA_MODE == "random_epoch":
            train_dataset, train_dataloader, pde_dataset, pde_dataloader = build_epoch_training_data(dtype, data_rng)

        if not PDE_ENABLED or epoch < PDE_START_EPOCH:
            current_pde_weight = -1.0
        else:
            pde_epoch = epoch - PDE_START_EPOCH
            if pde_epoch < PDE_WEIGHT_WARMUP_EPOCHS:
                current_pde_weight = (
                    PDE_LOSS_WEIGHT
                    * pde_epoch
                    / PDE_WEIGHT_WARMUP_EPOCHS
                )
            else:
                current_pde_weight = PDE_LOSS_WEIGHT

        train_losses, train_pde_loss, train_ic_loss = train_one_epoch(
            model,
            train_dataloader,
            optimizer,
            criterion,
            device,
            pde_dataloader=pde_dataloader,
            pde_weight=current_pde_weight,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        # if epoch % 250 == 0 or epoch == n_epochs - 1:
        train_total = sum(loss_weights[name] * train_losses[name] for name in FEATURE_NAMES)
        effective_pde_weight = max(current_pde_weight, 0.0)
        total_with_pde = train_total + effective_pde_weight * train_pde_loss
        effective_ic_weight = (
            IC_LOSS_WEIGHT
            if IC_LOSS_WEIGHT is not None and IC_LOSS_WEIGHT >= 0.0
            else 0.0
        )
        objective_with_ic = total_with_pde + effective_ic_weight * train_ic_loss
        tqdm.write(
            f"Epoch {epoch + 1}/{start_epoch + RESUME_N_EPOCHS}, Loss: {objective_with_ic:.6e}, "
            f"Value: {train_total:.6e}, IC: {train_ic_loss:.3e}, "
            f"Species_PDE: {train_pde_loss:.3e}, "
            f"lambda_PDE: {current_pde_weight:.3e}, LR: {current_lr:.3e}, "
            + ", ".join(f"{name}={train_losses[name]:.3e}" for name in FEATURE_NAMES)
        )

        # Update the learning rate for the next epoch.
        # scheduler.step()

        if (epoch + 1) % validation_interval == 0 or local_epoch == RESUME_N_EPOCHS - 1:
            all_validation_losses = []
            validation_results = []
            for parameters, validation_dataset in validation_datasets:
                validation_dataloader = torch.utils.data.DataLoader(
                    validation_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=use_pin_memory,
                )
                validation_losses, predictions, targets = evaluate_model(
                    model, validation_dataloader, criterion, device
                )
                all_validation_losses.append(validation_losses)
                validation_results.append(
                    (
                        parameters,
                        validation_dataset.tensors[0],
                        predictions,
                        targets,
                    )
                )

            mean_validation_losses = {
                name: sum(losses[name] for losses in all_validation_losses)
                / len(all_validation_losses)
                for name in FEATURE_NAMES
            }
            validation_total = sum(
                loss_weights[name] * mean_validation_losses[name]
                for name in FEATURE_NAMES
            )
            tqdm.write(
                f"Epoch {epoch + 1}/{start_epoch + RESUME_N_EPOCHS}, Validation Loss: {validation_total:.6e}, "
                + ", ".join(
                    f"{name}={mean_validation_losses[name]:.3e}"
                    for name in FEATURE_NAMES
                )
            )
            loss_history["epoch"].append(epoch + 1)
            loss_history["train_value"].append(train_total)
            loss_history["train_pde"].append(train_pde_loss)
            loss_history["train_ic"].append(train_ic_loss)
            loss_history["pde_weight"].append(effective_pde_weight)
            loss_history["ic_weight"].append(effective_ic_weight)
            loss_history["train_total"].append(objective_with_ic)
            loss_history["validation_value"].append(validation_total)

            save_validation_plot(epoch + 1, validation_results)
            if validation_total < best_validation_loss:
                best_validation_loss = validation_total
                checkpoint = {
                              "epoch": epoch + 1,
                              "model_state_dict": model.state_dict(),
                              "optimizer_state_dict": optimizer.state_dict(),
                              "scheduler_state_dict": scheduler.state_dict(),
                              "best_validation_loss": best_validation_loss,
                              "loss_history": loss_history,
                             }
                torch.save(checkpoint, output_dir / f"chemistry_pinn_best_epoch_{epoch + 1}.pt")
        # save model state every 100 epochs and at the last epoch
        if (epoch + 1) % 100 == 0 or local_epoch == RESUME_N_EPOCHS - 1:
            checkpoint = {
                          "epoch": epoch + 1,
                          "model_state_dict": model.state_dict(),
                          "optimizer_state_dict": optimizer.state_dict(),
                          "scheduler_state_dict": scheduler.state_dict(),
                          "best_validation_loss": best_validation_loss,
                          "loss_history": loss_history,
                         }
            
            torch.save(checkpoint, output_dir / f"chemistry_pinn_epoch_{epoch + 1}.pt")

    save_loss_history(loss_history)
    checkpoint = {
                  "epoch": epoch + 1,
                  "model_state_dict": model.state_dict(),
                  "optimizer_state_dict": optimizer.state_dict(),
                  "scheduler_state_dict": scheduler.state_dict(),
                  "best_validation_loss": best_validation_loss,
                  "loss_history": loss_history,
                 }
 
    torch.save(checkpoint, output_dir / f"chemistry_pinn_final_epoch_{epoch + 1}.pt")
    time_end = time.time()
    elapsed_time = time_end - time_start
    
    print(f"Training completed in {elapsed_time:.2f} seconds ({elapsed_time /60:.2f} minutes).")

if __name__ == "__main__":
    main()
