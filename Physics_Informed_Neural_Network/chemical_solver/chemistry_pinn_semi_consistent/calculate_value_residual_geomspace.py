#!/usr/bin/env python3
"""
Calculate dense value residuals only for ChemistryPINN.

No PDE residuals, JVP, autograd time derivatives, or /pde data are used.

Residual = PINN - Grackle.

TIME_SPACING can be either:
- "linspace": np.linspace(0, t_end, N)
- "geomspace": [0, np.geomspace(GEOM_T_MIN, t_end, N - 1)]

For geomspace, t=0 is always retained explicitly and GEOM_T_MIN is chosen manually.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from config import VALIDATION_DATA_FILE, INTERPOLATION_KWARGS
from grackle_data import load_precomputed_dataset
from normalisation import normalise_inputs, normalise_outputs, denormalise_outputs
from pinn_model import ChemistryPINN

FEATURE_NAMES = ("HI", "HeI", "HeII", "u")

MODEL_HIDDEN_DIM = 64
MODEL_N_HIDDEN_LAYERS = 4
MODEL_TIME_SCALE = 1.0

N_RESIDUAL_TIMES = 1024
TIME_SPACING = "geomspace"   # "geomspace" or "linspace"
GEOM_T_MIN = 1.0e-5          # manually choose the first positive time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate dense HI/HeI/HeII/u value residuals only."
    )
    parser.add_argument("-I", "--checkpoint", type=Path, required=True)
    parser.add_argument("-D", "--data", type=Path, default=VALIDATION_DATA_FILE)
    parser.add_argument(
        "-O", "--output-dir", type=Path, default=Path("./trained_results_v5_b/residual_results_epoch_6240")
    )
    parser.add_argument("--max-trajectories", type=int, default=None)
    parser.add_argument(
        "--physical",
        action="store_true",
        help="Calculate residuals in physical space instead of normalized space.",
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


def load_model(checkpoint_path: Path, device: torch.device) -> ChemistryPINN:
    model = ChemistryPINN(
        hidden_dim=MODEL_HIDDEN_DIM,
        n_hidden_layers=MODEL_N_HIDDEN_LAYERS,
        time_scale=MODEL_TIME_SCALE,
    ).to(device)

    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state_dict = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state_dict = state["state_dict"]
    else:
        state_dict = state

    model.load_state_dict(state_dict)
    model.eval()
    return model


def build_time_grid(t_start: float, t_end: float) -> np.ndarray:
    if TIME_SPACING == "linspace":
        return np.linspace(t_start, t_end, N_RESIDUAL_TIMES, dtype=np.float64)

    if TIME_SPACING == "geomspace":
        if not (0.0 < GEOM_T_MIN < t_end):
            raise ValueError(
                "GEOM_T_MIN must satisfy 0 < GEOM_T_MIN < t_end; "
                f"got GEOM_T_MIN={GEOM_T_MIN}, t_end={t_end}"
            )
        positive_times = np.geomspace(
            t_start + GEOM_T_MIN,
            t_end,
            N_RESIDUAL_TIMES,
            dtype=np.float64,
        )
        # return np.concatenate(([0.0], positive_times))
        return positive_times

    raise ValueError(
        f"Unknown TIME_SPACING={TIME_SPACING!r}; use 'linspace' or 'geomspace'."
    )


def interpolate_grackle(
    source_time: np.ndarray,
    source_values: np.ndarray,
    target_time: np.ndarray,
) -> np.ndarray:
    output = np.empty((target_time.size, source_values.shape[1]), dtype=np.float64)
    for i in range(source_values.shape[1]):
        interp = PchipInterpolator(source_time, source_values[:, i], extrapolate=False)
        output[:, i] = interp(target_time)

    if not np.all(np.isfinite(output)):
        raise ValueError("Non-finite value produced by PCHIP interpolation.")
    return output


def make_dense_inputs(
    source_inputs: np.ndarray,
    dense_time: np.ndarray,
) -> np.ndarray:
    dense_inputs = np.repeat(source_inputs[0:1], dense_time.size, axis=0)
    dense_inputs[:, 0] = dense_time
    return dense_inputs


@torch.no_grad()
def predict(
    model: ChemistryPINN,
    dense_inputs_phys: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    x_norm = normalise_inputs(dense_inputs_phys)
    x = torch.as_tensor(x_norm, dtype=torch.float32, device=device)

    y_norm_t = model(x)
    y_phys_t = denormalise_outputs(y_norm_t)

    return y_norm_t.cpu().numpy(), y_phys_t.cpu().numpy()


def print_statistics(residuals: np.ndarray) -> None:
    print()
    print("=" * 90)
    print("Value residual statistics")
    print("=" * 90)

    for i, name in enumerate(FEATURE_NAMES):
        r = residuals[:, i]
        a = np.abs(r)
        print(f"\n{name}")
        print(f"  mean      = {np.mean(r):.6e}")
        print(f"  std       = {np.std(r):.6e}")
        print(f"  min       = {np.min(r):.6e}")
        print(f"  max       = {np.max(r):.6e}")
        print(f"  mean|r|   = {np.mean(a):.6e}")
        print(f"  std|r|    = {np.std(a):.6e}")
        print(f"  min|r|    = {np.min(a):.6e}")
        print(f"  max|r|    = {np.max(a):.6e}")


def save_trajectory_plot(
    trajectory_index: int,
    time: np.ndarray,
    residual: np.ndarray,
    output_dir: Path,
    residual_space: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    axes = axes.ravel()

    for i, (axis, name) in enumerate(zip(axes, FEATURE_NAMES)):
        axis.plot(time, residual[:, i], 'o', markersize=1.0)
        axis.axhline(0.0, linewidth=0.8)
        axis.set_title(f"{name} residual")
        axis.set_ylabel("PINN - Grackle")
        axis.grid(True, alpha=0.25)

        if TIME_SPACING == "geomspace":
            axis.set_xscale("symlog", linthresh=1e-3)

    axes[2].set_xlabel("Time [code units]")
    axes[3].set_xlabel("Time [code units]")

    fig.suptitle(
        f"Trajectory {trajectory_index} value residuals ({residual_space} space)"
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_dir / f"trajectory_{trajectory_index:05d}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    if args.data is None:
        raise ValueError("Validation data path must be provided.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir = args.output_dir / "trajectory_residuals"
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    device = select_device()
    model = load_model(args.checkpoint, device)

    # Value data only. No include_pde=True.
    X_raw, Y_raw = load_precomputed_dataset(args.data)

    n_value_times = int(INTERPOLATION_KWARGS["n_times"])
    if X_raw.shape[0] % n_value_times != 0:
        raise ValueError(
            f"Number of rows ({X_raw.shape[0]}) is not divisible by "
            f"n_times={n_value_times}."
        )

    n_trajectories = X_raw.shape[0] // n_value_times
    if args.max_trajectories is not None:
        n_trajectories = min(n_trajectories, args.max_trajectories)

    all_residuals = []
    all_times = []

    for traj in range(n_trajectories):
        start = traj * n_value_times
        stop = start + n_value_times

        X_traj = X_raw[start:stop]
        Y_traj_phys = Y_raw[start:stop]
        source_time = X_traj[:, 0]

        dense_time = build_time_grid(source_time[0], source_time[-1])
        Y_grackle_phys = interpolate_grackle(
            source_time,
            Y_traj_phys,
            dense_time,
        )

        X_dense_phys = make_dense_inputs(X_traj, dense_time)
        Y_pinn_norm, Y_pinn_phys = predict(model, X_dense_phys, device)

        if args.physical:
            Y_grackle = Y_grackle_phys
            Y_pinn = Y_pinn_phys
            residual_space = "physical"
        else:
            Y_grackle = normalise_outputs(Y_grackle_phys)
            Y_pinn = Y_pinn_norm
            residual_space = "normalized"

        residual = Y_pinn - Y_grackle
        all_residuals.append(residual)
        all_times.append(dense_time)

        save_trajectory_plot(
            traj,
            dense_time,
            residual,
            trajectory_dir,
            residual_space,
        )

    residuals = np.concatenate(all_residuals, axis=0)
    times = np.stack(all_times, axis=0)

    print_statistics(residuals)

    np.save(args.output_dir / "value_residuals.npy", residuals)
    np.save(args.output_dir / "residual_times.npy", times)

    print()
    print(f"Processed trajectories: {n_trajectories}")
    print(f"Times per trajectory:   {N_RESIDUAL_TIMES}")
    print(f"Time spacing:           {TIME_SPACING}")
    if TIME_SPACING == "geomspace":
        print(f"First positive time:    {GEOM_T_MIN:g}")
    print(f"Saved to:               {args.output_dir}")


if __name__ == "__main__":
    main()
