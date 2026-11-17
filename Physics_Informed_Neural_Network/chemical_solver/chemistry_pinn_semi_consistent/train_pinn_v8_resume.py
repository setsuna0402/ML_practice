#!/usr/bin/env python3
"""
Resume ChemistryPINN v8 training.

Important
---------
- This script imports the training/loss/data functions from train_pinn_v8.py,
  so keep both files in the same directory.
- N_EPOCHS in config.py is interpreted as the FINAL absolute epoch.
  Example:
      checkpoint epoch = 9000
      N_EPOCHS = 14000
      -> resume epochs 9001 ... 14000
- PDE / physical-loss schedules use the ABSOLUTE epoch number, so they do not
  restart after resume.
- Adam state is restored from the checkpoint.
- The OLD scheduler is intentionally discarded.
- A NEW cosine schedule starts at NEW_LR and decays to NEW_ETA_MIN over the
  remaining epochs (N_EPOCHS - checkpoint_epoch).
"""

from pathlib import Path
import time

import torch
from tqdm.auto import tqdm

import train_pinn_v8 as v8

from config import (
    N_EPOCHS,
    LEARNING_RATE,
    OUTPUT_DIR,
    PRECOMPUTED_DATA_FILE,
    VALIDATION_DATA_FILE,
    DATA_MODE,
    VALIDATION_INTERVAL,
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
    PRIMARY_HIDDEN_DIM,
    PRIMARY_N_HIDDEN_LAYERS,
)


# =============================================================================
# Resume settings -- edit these manually
# =============================================================================

RESUME_CHECKPOINT = Path(
    "./trained_results_v8_b_lhs/chemistry_pinn_final_epoch_10000.pt"
)

# Fine-tuning resume:
# - keep Adam first/second moment estimates
# - discard the old LR scheduler
RESTORE_OPTIMIZER = True

# New cosine schedule after resume.
NEW_LR = 1.0e-6
NEW_ETA_MIN = 1.0e-7

PHYSICAL_FEATURE_WEIGHTS = {
    "HI": 1.0,
    "HeI": 1.0,
    "HeII": 1.0,
}

def move_optimizer_state_to_device(optimizer, device):
    """Ensure restored Adam state tensors are on the active device."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def make_empty_history():
    return {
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


def ensure_history_keys(history):
    """Allow resume from an early v8 checkpoint with missing history keys."""
    template = make_empty_history()

    if not isinstance(history, dict):
        return template

    n = len(history.get("epoch", []))

    for key in template:
        if key not in history:
            if key == "epoch":
                history[key] = []
            else:
                history[key] = [float("nan")] * n

    return history


def main():
    if DATA_MODE != "precomputed":
        raise ValueError(
            "train_pinn_v8_resume.py requires DATA_MODE='precomputed'."
        )

    if not RESUME_CHECKPOINT.exists():
        raise FileNotFoundError(
            "Missing checkpoint: {}".format(RESUME_CHECKPOINT)
        )

    dtype = torch.float32
    device = v8.select_device()

    # -------------------------------------------------------------------------
    # Load the full datasets once and keep them on device, exactly as in v8.
    # -------------------------------------------------------------------------
    print(
        "Loading training data to {}...".format(device)
    )

    (
        X_train,
        Y_train,
        X_pde,
        PDE_aux,
    ) = v8.load_training_tensors_to_device(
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
        "Loading validation data to {}...".format(device)
    )

    (
        X_validation,
        Y_validation,
    ) = v8.load_value_tensors_to_device(
        VALIDATION_DATA_FILE,
        dtype,
        device,
    )

    # -------------------------------------------------------------------------
    # Rebuild model / optimizer / scheduler, then restore checkpoint state.
    # -------------------------------------------------------------------------
    model = v8.ChemistryPINN_residual(
        input_dim=12,
        output_dim=4,
        hidden_dim=PRIMARY_HIDDEN_DIM,
        n_blocks=PRIMARY_N_HIDDEN_LAYERS,
    ).to(
        device=device,
        dtype=dtype,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    checkpoint = torch.load(
        RESUME_CHECKPOINT,
        map_location=device,
    )

    if (
        not isinstance(checkpoint, dict)
        or "model_state_dict" not in checkpoint
    ):
        raise ValueError(
            "Resume checkpoint must be a v8 checkpoint dictionary "
            "containing model_state_dict."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    if (
        RESTORE_OPTIMIZER
        and "optimizer_state_dict" in checkpoint
    ):
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )
        move_optimizer_state_to_device(
            optimizer,
            device,
        )
    else:
        print(
            "Optimizer state not restored; using a fresh Adam optimizer."
        )

    start_epoch = int(
        checkpoint.get("epoch", 0)
    )

    if start_epoch >= N_EPOCHS:
        raise ValueError(
            "Checkpoint is already at epoch {}, but N_EPOCHS={}.".format(
                start_epoch,
                N_EPOCHS,
            )
        )


    # -------------------------------------------------------------------------
    # Fine-tuning LR schedule
    # -------------------------------------------------------------------------
    # optimizer.load_state_dict() restores Adam's moment estimates AND the old
    # learning rate.  We deliberately overwrite only the learning rate here,
    # while keeping the restored Adam state.
    for param_group in optimizer.param_groups:
        param_group["lr"] = NEW_LR

    remaining_epochs = N_EPOCHS - start_epoch

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=remaining_epochs,
        eta_min=NEW_ETA_MIN,
    )

    best_validation_loss = float(
        checkpoint.get(
            "best_validation_loss",
            float("inf"),
        )
    )

    best_physical_objective = float(
        checkpoint.get(
            "best_physical_objective",
            float("inf"),
        )
    )

    loss_history = ensure_history_keys(
        checkpoint.get(
            "loss_history",
            {},
        )
    )

    criterion = torch.nn.MSELoss()

    output_dir = OUTPUT_DIR
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(
        "Resume checkpoint: {}".format(
            RESUME_CHECKPOINT
        )
    )
    print(
        "Checkpoint epoch:  {}".format(
            start_epoch
        )
    )
    print(
        "Final epoch:       {}".format(
            N_EPOCHS
        )
    )
    print(
        "Fine-tune LR:      {:.6e}".format(
            optimizer.param_groups[0]["lr"]
        )
    )
    print(
        "Cosine eta_min:    {:.6e}".format(
            NEW_ETA_MIN
        )
    )
    print(
        "Cosine T_max:      {} epochs".format(
            remaining_epochs
        )
    )
    print()

    time_start = time.time()

    # checkpoint epoch is one-based, while v8 schedule uses zero-based epoch.
    # range(start_epoch, N_EPOCHS) therefore resumes at the correct next epoch.
    for epoch in tqdm(
        range(start_epoch, N_EPOCHS),
        desc="Resume training",
        disable=v8.run_in_background,
    ):
        current_pde_weight = v8.scheduled_weight(
            PDE_ENABLED,
            PDE_LOSS_WEIGHT,
            PDE_START_EPOCH,
            PDE_WEIGHT_WARMUP_EPOCHS,
            epoch,
        )

        current_physical_weight = v8.scheduled_weight(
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
        ) = v8.train_one_epoch(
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
            v8.loss_weights[name]
            * train_losses[name]
            for name in v8.FEATURE_NAMES
        )

        train_physical_total = sum(
            PHYSICAL_FEATURE_WEIGHTS[name] *
            train_physical_losses[name]
            for name in v8.PHYSICAL_FEATURE_NAMES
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
                N_EPOCHS,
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

        # ---------------------------------------------------------------------
        # Validation -- same metrics and checkpoint rules as v8.
        # ---------------------------------------------------------------------
        if (
            (epoch + 1) % VALIDATION_INTERVAL == 0
            or epoch == N_EPOCHS - 1
        ):
            (
                validation_losses,
                validation_physical_losses,
                validation_inputs_cpu,
                predictions_cpu,
                targets_cpu,
            ) = v8.evaluate_model(
                model,
                X_validation,
                Y_validation,
                criterion,
            )

            validation_value_total = sum(
                v8.loss_weights[name]
                * validation_losses[name]
                for name in v8.FEATURE_NAMES
            )

            validation_physical_total = sum(
                validation_physical_losses[name]
                for name in v8.PHYSICAL_FEATURE_NAMES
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

            v8.save_validation_plot(
                epoch + 1,
                validation_results,
            )

            # Best normalized-space validation checkpoint.
            if (
                validation_value_total
                < best_validation_loss
            ):
                best_validation_loss = (
                    validation_value_total
                )

                best_checkpoint = v8.make_checkpoint(
                    epoch + 1,
                    model,
                    optimizer,
                    scheduler,
                    best_validation_loss,
                    best_physical_objective,
                    loss_history,
                )

                torch.save(
                    best_checkpoint,
                    output_dir
                    / "chemistry_pinn_best_norm_epoch_{}.pt".format(
                        epoch + 1
                    ),
                )

            # Same v8 "best physical" criterion:
            # normalized validation + final physical weight * physical validation.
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

                    best_checkpoint = v8.make_checkpoint(
                        epoch + 1,
                        model,
                        optimizer,
                        scheduler,
                        best_validation_loss,
                        best_physical_objective,
                        loss_history,
                    )

                    torch.save(
                        best_checkpoint,
                        output_dir
                        / "chemistry_pinn_best_physical_epoch_{}.pt".format(
                            epoch + 1
                        ),
                    )

        # Regular checkpoint.
        if (
            (epoch + 1) % 100 == 0
            or epoch == N_EPOCHS - 1
        ):
            regular_checkpoint = v8.make_checkpoint(
                epoch + 1,
                model,
                optimizer,
                scheduler,
                best_validation_loss,
                best_physical_objective,
                loss_history,
            )

            torch.save(
                regular_checkpoint,
                output_dir
                / "chemistry_pinn_epoch_{}.pt".format(
                    epoch + 1
                ),
            )

    v8.save_loss_history(
        loss_history
    )

    final_checkpoint = v8.make_checkpoint(
        N_EPOCHS,
        model,
        optimizer,
        scheduler,
        best_validation_loss,
        best_physical_objective,
        loss_history,
    )

    torch.save(
        final_checkpoint,
        output_dir
        / "chemistry_pinn_final_epoch_{}.pt".format(
            N_EPOCHS
        ),
    )

    elapsed_time = (
        time.time()
        - time_start
    )

    print(
        "Resume training completed in {:.2f} seconds "
        "({:.2f} minutes).".format(
            elapsed_time,
            elapsed_time / 60.0,
        )
    )


if __name__ == "__main__":
    main()
