#!/usr/bin/env python3
"""
Calculate ChemistryPINN relative-error statistics.

Features
--------
- Uses original precomputed validation time points only.
- Evaluates all requested points in large batches.
- Supports physical or normalized space.
- Prints statistics only; does not save files or make plots.
- For each quantity, also reports the point with the largest relative error:
    * PINN value
    * Grackle value
    * flat index
    * trajectory index
    * time index
    * time

Relative error
--------------
    |PINN - Grackle| / max(|Grackle|, floor)

A denominator floor is used to avoid meaningless divergence when the
reference value is extremely close to zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from config import VALIDATION_DATA_FILE, INTERPOLATION_KWARGS
from grackle_data import load_precomputed_dataset
from normalisation import (
    normalise_inputs,
    normalise_outputs,
    denormalise_outputs,
)
from pinn_model import ChemistryPINN_residual


FEATURE_NAMES = ("HI", "HeI", "HeII", "u")

MODEL_HIDDEN_DIM = 128
MODEL_N_HIDDEN_LAYERS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate ChemistryPINN relative-error statistics "
            "at original precomputed validation times."
        )
    )

    parser.add_argument("-I", "--checkpoint", type=Path, required=True)
    parser.add_argument("-D", "--data", type=Path, default=VALIDATION_DATA_FILE)

    parser.add_argument(
        "--space",
        choices=("physical", "normalized"),
        default="physical",
        help="Space used for relative-error calculation.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16384,
    )

    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--fraction-floor",
        type=float,
        default=1.0e-10,
    )

    parser.add_argument(
        "--u-floor",
        type=float,
        default=1.0e-30,
    )

    parser.add_argument(
        "--normalized-floor",
        type=float,
        default=1.0e-8,
    )

    return parser.parse_args()


def select_device() -> torch.device:
    if torch.cuda.is_available():
        print("Using CUDA")
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        print("Using MPS")
        return torch.device("mps")

    print("Using CPU")
    return torch.device("cpu")


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> ChemistryPINN_residual:
    model = ChemistryPINN_residual(
        hidden_dim=MODEL_HIDDEN_DIM,
        n_blocks=MODEL_N_HIDDEN_LAYERS,
    ).to(device)

    state = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if isinstance(state, dict) and "model_state_dict" in state:
        state_dict = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state_dict = state["state_dict"]
    else:
        state_dict = state

    model.load_state_dict(state_dict)
    model.eval()

    return model


@torch.inference_mode()
def predict_all_normalized(
    model: ChemistryPINN_residual,
    X_raw: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    X_norm = normalise_inputs(X_raw)

    X_tensor = torch.as_tensor(
        X_norm,
        dtype=torch.float32,
        device=device,
    )

    Y_norm = np.empty(
        (len(X_raw), 4),
        dtype=np.float32,
    )

    for start in range(0, len(X_raw), batch_size):
        stop = min(start + batch_size, len(X_raw))

        Y_norm[start:stop] = (
            model(X_tensor[start:stop])
            .cpu()
            .numpy()
        )

    return Y_norm


def calculate_relative_error(
    prediction: np.ndarray,
    target: np.ndarray,
    space: str,
    fraction_floor: float,
    u_floor: float,
    normalized_floor: float,
) -> np.ndarray:
    denominator = np.abs(target).copy()

    if space == "physical":
        denominator[:, :3] = np.maximum(
            denominator[:, :3],
            fraction_floor,
        )

        denominator[:, 3] = np.maximum(
            denominator[:, 3],
            u_floor,
        )
    else:
        denominator = np.maximum(
            denominator,
            normalized_floor,
        )

    return (
        np.abs(prediction - target)
         # / denominator
    )


def print_statistics(
    relative_error: np.ndarray,
    prediction: np.ndarray,
    target: np.ndarray,
    X_raw: np.ndarray,
    n_times: int,
    space: str,
) -> None:
    print()
    print("=" * 90)
    print(
        "Relative-error statistics ({})".format(
            space
        )
    )
    print(
        "relative error = |PINN - Grackle| / max(|Grackle|, floor)"
    )
    print("=" * 90)

    for i, name in enumerate(FEATURE_NAMES):
        r = relative_error[:, i]

        mean_value = np.mean(r)
        median_value = np.median(r)
        std_value = np.std(r)

        p90 = np.percentile(r, 90.0)
        p95 = np.percentile(r, 95.0)
        p99 = np.percentile(r, 99.0)
        p9999 = np.percentile(r, 99.99)

        max_index = int(np.argmax(r))
        max_error = r[max_index]

        pinn_value = prediction[max_index, i]
        grackle_value = target[max_index, i]

        trajectory_index = max_index // n_times
        time_index = max_index % n_times
        time_value = X_raw[max_index, 0]

        absolute_error = abs(
            pinn_value - grackle_value
        )

        print()
        print(name)

        print(
            "  mean       = {:.6e}  ({:.6f} %)".format(
                mean_value,
                100.0 * mean_value,
            )
        )

        print(
            "  median     = {:.6e}  ({:.6f} %)".format(
                median_value,
                100.0 * median_value,
            )
        )

        print(
            "  std        = {:.6e}".format(
                std_value
            )
        )

        print(
            "  p90        = {:.6e}  ({:.6f} %)".format(
                p90,
                100.0 * p90,
            )
        )

        print(
            "  p95        = {:.6e}  ({:.6f} %)".format(
                p95,
                100.0 * p95,
            )
        )

        print(
            "  p99        = {:.6e}  ({:.6f} %)".format(
                p99,
                100.0 * p99,
            )
        )

        print(
            "  p9999        = {:.6e}  ({:.6f} %)".format(
                p9999,
                100.0 * p9999,
            )
        )

        print(
            "  max        = {:.6e}  ({:.6f} %)".format(
                max_error,
                100.0 * max_error,
            )
        )

        print(
            "  absolute error at max relative error = {:.8e}".format(
                absolute_error
            )
        )

        print(
            "  PINN value                        = {:.8e}".format(
                pinn_value
            )
        )

        print(
            "  Grackle value                     = {:.8e}".format(
                grackle_value
            )
        )

        print(
            "  flat index                        = {}".format(
                max_index
            )
        )

        print(
            "  trajectory index                  = {}".format(
                trajectory_index
            )
        )

        print(
            "  time index                        = {}".format(
                time_index
            )
        )

        print(
            "  time                              = {:.8e}".format(
                time_value
            )
        )


def main() -> None:
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            "Checkpoint not found: {}".format(
                args.checkpoint
            )
        )

    if not args.data.exists():
        raise FileNotFoundError(
            "Validation data not found: {}".format(
                args.data
            )
        )

    device = select_device()

    model = load_model(
        args.checkpoint,
        device,
    )

    X_raw, Y_physical = load_precomputed_dataset(
        args.data
    )

    n_times = int(
        INTERPOLATION_KWARGS["n_times"]
    )

    if len(X_raw) % n_times != 0:
        raise ValueError(
            "Validation rows ({}) are not divisible by n_times={}.".format(
                len(X_raw),
                n_times,
            )
        )

    total_trajectories = len(X_raw) // n_times

    if args.max_trajectories is None:
        n_trajectories = total_trajectories
    else:
        n_trajectories = min(
            total_trajectories,
            args.max_trajectories,
        )

    n_rows = n_trajectories * n_times

    X_use = X_raw[:n_rows]
    Y_physical = Y_physical[:n_rows]

    print()
    print("Checkpoint:         {}".format(args.checkpoint))
    print("Validation data:    {}".format(args.data))
    print("Space:              {}".format(args.space))
    print("Trajectories:       {}".format(n_trajectories))
    print("Times / trajectory: {}".format(n_times))
    print("Total points:       {}".format(n_rows))

    print()
    print("Running batch inference...")

    Y_pinn_norm = predict_all_normalized(
        model,
        X_use,
        device,
        args.batch_size,
    )

    if args.space == "physical":
        Y_prediction = denormalise_outputs(
            Y_pinn_norm
        )
        Y_prediction[:, :3] = np.maximum(Y_prediction[:, :3], args.fraction_floor)
        # Y_target = Y_physical
        
        Y_target = Y_physical.copy()
        Y_target[:, :3] = np.maximum(Y_target[:, :3], args.fraction_floor)

        print(
            "Fraction denominator floor: {:.3e}".format(
                args.fraction_floor
            )
        )
        print(
            "u denominator floor:        {:.3e}".format(
                args.u_floor
            )
        )
    else:
        Y_prediction = Y_pinn_norm
        Y_target = normalise_outputs(
            Y_physical
        )

        print(
            "Normalized denominator floor: {:.3e}".format(
                args.normalized_floor
            )
        )

    relative_error = calculate_relative_error(
        Y_prediction,
        Y_target,
        args.space,
        args.fraction_floor,
        args.u_floor,
        args.normalized_floor,
    )

    print_statistics(
        relative_error,
        Y_prediction,
        Y_target,
        X_use,
        n_times,
        args.space,
    )


if __name__ == "__main__":
    main()
