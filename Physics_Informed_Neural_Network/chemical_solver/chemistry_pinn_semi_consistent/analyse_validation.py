#!/usr/bin/env python3
"""
Fast validation analysis for ChemistryPINN.

This version keeps the plotting choices from:
    visualise_validation_dense_v7.py
    calculate_value_residual_precomputed_times_v7.py

Main speed change:
- Residual predictions at the original validation times are calculated for
  ALL requested trajectories in large batches before any plotting.
- Dense PINN predictions for visualisation are also calculated in large
  batches before any plotting.
- No prediction cache is written to disk.

Residual definition:
    residual = PINN - Grackle
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

# Same dense plotting resolution as visualise_validation_dense_v7.py
N_PINN_PLOT_TIMES = 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-calculate validation predictions first, then make "
            "trajectory plots / residual plots / statistics."
        )
    )

    parser.add_argument(
        "-I",
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "-D",
        "--data",
        type=Path,
        default=VALIDATION_DATA_FILE,
    )

    parser.add_argument(
        "-O",
        "--output-dir",
        type=Path,
        default=Path("./trained_results_v8_b_lhs_resume/validation_analysis_physical_epoch_15000"),
    )

    parser.add_argument(
        "--space",
        choices=("physical", "normalised"),
        default="physical",
        help="Space used for residual calculation and residual plots.",
    )

    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=None,
        help="Limit number of trajectories. Default: use all.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16384,
        help="Inference batch size.",
    )

    parser.add_argument(
        "--stats-only",
        action="store_true",
        help=(
            "Only calculate residual statistics and the absolute-residual "
            "histogram. Skip all per-trajectory plots."
        ),
    )

    parser.add_argument(
        "--plot",
        choices=("none", "visual", "residual", "both"),
        default="both",
        help=(
            "Per-trajectory plotting mode. "
            "'visual' = Grackle + dense PINN trajectory; "
            "'residual' = residual at original validation times."
        ),
    )

    parser.add_argument(
        "--n-pinn-times",
        type=int,
        default=N_PINN_PLOT_TIMES,
        help="Number of uniform time points for dense PINN visualisation.",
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
def predict_norm_batched(
    model: ChemistryPINN_residual,
    X_phys: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Predict normalized outputs for all supplied points in large batches."""
    X_norm = normalise_inputs(X_phys)

    X_device = torch.as_tensor(
        X_norm,
        dtype=torch.float32,
        device=device,
    )

    Y_norm = np.empty(
        (len(X_phys), 4),
        dtype=np.float32,
    )

    for start in range(0, len(X_phys), batch_size):
        stop = min(
            start + batch_size,
            len(X_phys),
        )

        Y_norm[start:stop] = (
            model(X_device[start:stop])
            .cpu()
            .numpy()
        )

    return Y_norm


def print_statistics(
    residuals: np.ndarray,
    residual_space: str,
) -> None:
    print()
    print("=" * 90)
    print(
        "Value residual statistics ({})".format(
            residual_space
        )
    )
    print("=" * 90)

    for i, name in enumerate(FEATURE_NAMES):
        r = residuals[:, i]
        a = np.abs(r)

        print("\n{}".format(name))
        print("  mean      = {:.6e}".format(np.mean(r)))
        print("  std       = {:.6e}".format(np.std(r)))
        print("  min       = {:.6e}".format(np.min(r)))
        print("  max       = {:.6e}".format(np.max(r)))
        print("  mean|r|   = {:.6e}".format(np.mean(a)))
        print("  std|r|    = {:.6e}".format(np.std(a)))
        print("  min|r|    = {:.6e}".format(np.min(a)))
        print("  max|r|    = {:.6e}".format(np.max(a)))


def save_statistics(
    residuals: np.ndarray,
    output_dir: Path,
    residual_space: str,
) -> None:
    path = (
        output_dir
        / "residual_statistics_{}.txt".format(
            residual_space
        )
    )

    with path.open("w") as f:
        f.write("Residual = PINN - Grackle\n")
        f.write(
            "Space = {}\n\n".format(
                residual_space
            )
        )

        for i, name in enumerate(FEATURE_NAMES):
            r = residuals[:, i]
            a = np.abs(r)

            f.write("{}\n".format(name))
            f.write(
                "  mean      = {:.6e}\n".format(
                    np.mean(r)
                )
            )
            f.write(
                "  std       = {:.6e}\n".format(
                    np.std(r)
                )
            )
            f.write(
                "  min       = {:.6e}\n".format(
                    np.min(r)
                )
            )
            f.write(
                "  max       = {:.6e}\n".format(
                    np.max(r)
                )
            )
            f.write(
                "  mean|r|   = {:.6e}\n".format(
                    np.mean(a)
                )
            )
            f.write(
                "  std|r|    = {:.6e}\n".format(
                    np.std(a)
                )
            )
            f.write(
                "  min|r|    = {:.6e}\n".format(
                    np.min(a)
                )
            )
            f.write(
                "  max|r|    = {:.6e}\n\n".format(
                    np.max(a)
                )
            )


def save_absolute_residual_histograms(
    residuals: np.ndarray,
    output_dir: Path,
    residual_space: str,
) -> None:
    """Same log-log histogram style as the v7 residual script."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
    )
    axes = axes.ravel()

    for i, (axis, name) in enumerate(
        zip(axes, FEATURE_NAMES)
    ):
        abs_residual = np.abs(
            residuals[:, i]
        )

        positive = abs_residual[
            abs_residual > 0.0
        ]

        if len(positive) > 0:
            bins = np.geomspace(
                positive.min(),
                positive.max(),
                50,
            )

            axis.hist(
                positive,
                bins=bins,
                density=True,
                alpha=0.8,
            )

            axis.set_xscale("log")
            axis.set_yscale("log")

        axis.set_title(
            "{} absolute residual".format(
                name
            )
        )
        axis.set_xlabel(
            "|PINN - Grackle|"
        )
        axis.set_ylabel(
            "Probability density"
        )
        axis.grid(
            True,
            alpha=0.25,
        )

    fig.suptitle(
        "Absolute residual distributions ({} space)".format(
            residual_space
        )
    )

    fig.tight_layout(
        rect=(0.0, 0.0, 1.0, 0.96)
    )

    fig.savefig(
        output_dir
        / "histogram_absolute_residuals.png",
        dpi=180,
    )

    plt.close(fig)


def save_residual_trajectory_plot(
    trajectory_index: int,
    time: np.ndarray,
    residual: np.ndarray,
    output_dir: Path,
    residual_space: str,
) -> None:
    """Same trajectory residual style as the v7 residual script."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        sharex=True,
    )
    axes = axes.ravel()

    for i, (axis, name) in enumerate(
        zip(axes, FEATURE_NAMES)
    ):
        axis.plot(
            time,
            residual[:, i],
            "o",
            markersize=1.0,
        )

        axis.axhline(
            0.0,
            linewidth=0.8,
        )

        axis.set_title(
            "{} residual".format(
                name
            )
        )
        axis.set_ylabel(
            "PINN - Grackle"
        )
        axis.grid(
            True,
            alpha=0.25,
        )

    axes[2].set_xlabel(
        "Time [code units]"
    )
    axes[3].set_xlabel(
        "Time [code units]"
    )

    fig.suptitle(
        "Trajectory {} value residuals ({} space)".format(
            trajectory_index,
            residual_space,
        )
    )

    fig.tight_layout(
        rect=(0.0, 0.0, 1.0, 0.96)
    )

    fig.savefig(
        output_dir
        / "trajectory_{:05d}.png".format(
            trajectory_index
        ),
        dpi=160,
    )

    plt.close(fig)


def build_dense_inputs(
    X_raw: np.ndarray,
    n_trajectories: int,
    n_times: int,
    n_pinn_times: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build all dense trajectory inputs before any plotting."""
    dense_time = np.empty(
        (n_trajectories, n_pinn_times),
        dtype=np.float64,
    )

    X_dense = np.empty(
        (
            n_trajectories,
            n_pinn_times,
            X_raw.shape[1],
        ),
        dtype=np.float64,
    )

    for traj in range(n_trajectories):
        start = traj * n_times
        stop = start + n_times

        X_traj = X_raw[start:stop]

        t_pinn = np.linspace(
            X_traj[0, 0],
            X_traj[-1, 0],
            n_pinn_times,
        )

        dense_time[traj] = t_pinn

        X_dense[traj] = np.repeat(
            X_traj[0:1],
            n_pinn_times,
            axis=0,
        )

        X_dense[traj, :, 0] = t_pinn

    return (
        dense_time,
        X_dense.reshape(
            -1,
            X_raw.shape[1],
        ),
    )


def save_visualisation_plot(
    trajectory_index: int,
    X_raw: np.ndarray,
    Y_grackle: np.ndarray,
    t_pinn: np.ndarray,
    Y_pinn: np.ndarray,
    output_dir: Path,
) -> None:
    """Plot style copied from visualise_validation_dense_v7.py."""
    t = X_raw[:, 0]

    density = X_raw[0, 1]
    HI0 = X_raw[0, 2]
    HeI0 = X_raw[0, 3]
    HeII0 = X_raw[0, 4]
    u0 = X_raw[0, 5]

    Gamma_HI = X_raw[0, 6]
    Gamma_HeI = X_raw[0, 7]
    Gamma_HeII = X_raw[0, 8]

    pi_HI = X_raw[0, 9]
    pi_HeI = X_raw[0, 10]
    pi_HeII = X_raw[0, 11]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        sharex=True,
    )

    axes = axes.ravel()

    ylabels = (
        "HI fraction",
        "HeI fraction",
        "HeII fraction",
        "Specific internal energy",
    )

    for i, (
        ax,
        feature_name,
        ylabel,
    ) in enumerate(
        zip(
            axes,
            FEATURE_NAMES,
            ylabels,
        )
    ):
        ax.semilogy(
            t,
            Y_grackle[:, i],
            "-",
            label="Grackle",
        )

        ax.semilogy(
            t_pinn,
            Y_pinn[:, i],
            "o",
            markersize=0.75,
            linewidth=1.2,
            label="PINN",
        )

        ax.vlines(
            t[1],
            np.min(Y_grackle[1:, i]),
            np.max(Y_grackle[:, i]),
            "r",
        )

        ax.set_title(
            feature_name
        )

        ax.set_ylabel(
            ylabel
        )

        # Same y-limit rule as visualise_validation_dense_v7.py
        ymin = np.min(
            Y_grackle[1:, i]
        ) * 0.95

        ymax = np.max(
            Y_grackle[:, i]
        ) * 1.05

        if (
            np.isfinite(ymin)
            and np.isfinite(ymax)
            and ymin > 0.0
            and ymax > ymin
        ):
            ax.set_ylim(
                ymin,
                ymax,
            )

        ax.grid(
            True,
            which="both",
            alpha=0.25,
        )

        ax.legend(
            loc="best"
        )

    axes[2].set_xlabel(
        "Time [Myr]"
    )
    axes[3].set_xlabel(
        "Time [Myr]"
    )

    parameter_text = (
        "density = {:.4e}\n"
        "HI0 = {:.4e}, "
        "HeI0 = {:.4e}, "
        "HeII0 = {:.4e}, "
        "u0 = {:.4e}\n"
        "Gamma_HI = {:.4e} /Myr, "
        "Gamma_HeI = {:.4e} /Myr, "
        "Gamma_HeII = {:.4e} /Myr\n"
        "pi_HI = {:.4e}, "
        "pi_HeI = {:.4e}, "
        "pi_HeII = {:.4e}"
    ).format(
        density,
        HI0,
        HeI0,
        HeII0,
        u0,
        Gamma_HI,
        Gamma_HeI,
        Gamma_HeII,
        pi_HI,
        pi_HeI,
        pi_HeII,
    )

    fig.suptitle(
        "Validation trajectory {}".format(
            trajectory_index
        ),
        fontsize=14,
    )

    fig.text(
        0.5,
        0.015,
        parameter_text,
        ha="center",
        va="bottom",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0.0, 0.13, 1.0, 0.95]
    )

    fig.savefig(
        output_dir
        / "trajectory_{:04d}.png".format(
            trajectory_index
        ),
        dpi=180,
    )

    plt.close(fig)


def main() -> None:
    args = parse_args()

    if args.data is None:
        raise ValueError(
            "Validation data path must be provided."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = select_device()

    model = load_model(
        args.checkpoint,
        device,
    )

    X_raw, Y_raw = load_precomputed_dataset(
        args.data
    )

    n_times = int(
        INTERPOLATION_KWARGS["n_times"]
    )

    if X_raw.shape[0] % n_times != 0:
        raise ValueError(
            "Number of rows ({}) is not divisible by "
            "n_times={}.".format(
                X_raw.shape[0],
                n_times,
            )
        )

    total_trajectories = (
        X_raw.shape[0] // n_times
    )

    if args.max_trajectories is None:
        n_trajectories = total_trajectories
    else:
        n_trajectories = min(
            total_trajectories,
            args.max_trajectories,
        )

    n_rows = (
        n_trajectories * n_times
    )

    X_use = X_raw[:n_rows]
    Y_use = Y_raw[:n_rows]

    print(
        "Loaded checkpoint: {}".format(
            args.checkpoint
        )
    )
    print(
        "Validation data:   {}".format(
            args.data
        )
    )
    print(
        "Trajectories:      {}".format(
            n_trajectories
        )
    )
    print(
        "Original points:   {}".format(
            n_rows
        )
    )

    # ------------------------------------------------------------------
    # 1. Calculate ALL original-time predictions first.
    # ------------------------------------------------------------------
    print()
    print(
        "Calculating all original-time predictions..."
    )

    Y_pinn_norm = predict_norm_batched(
        model,
        X_use,
        device,
        args.batch_size,
    )

    if args.space == "physical":
        Y_grackle_residual = Y_use
        Y_pinn_residual = denormalise_outputs(
            Y_pinn_norm
        )
        residual_space = "physical"
    else:
        Y_grackle_residual = normalise_outputs(
            Y_use
        )
        Y_pinn_residual = Y_pinn_norm
        residual_space = "normalized"

    residuals = (
        Y_pinn_residual
        - Y_grackle_residual
    )

    # ------------------------------------------------------------------
    # 2. Statistics + histogram.
    # ------------------------------------------------------------------
    print_statistics(
        residuals,
        residual_space,
    )

    save_statistics(
        residuals,
        args.output_dir,
        residual_space,
    )

    save_absolute_residual_histograms(
        residuals,
        args.output_dir,
        residual_space,
    )

    if args.stats_only:
        print()
        print(
            "Statistics-only mode: "
            "skipping per-trajectory plots."
        )
        return

    if args.plot == "none":
        return

    # ------------------------------------------------------------------
    # 3. If visualisation is requested, calculate ALL dense PINN curves
    #    before plotting any trajectory.
    # ------------------------------------------------------------------
    dense_time = None
    Y_dense_phys = None

    if args.plot in (
        "visual",
        "both",
    ):
        print()
        print(
            "Building dense inputs: {} trajectories x {} points...".format(
                n_trajectories,
                args.n_pinn_times,
            )
        )

        (
            dense_time,
            X_dense,
        ) = build_dense_inputs(
            X_use,
            n_trajectories,
            n_times,
            args.n_pinn_times,
        )

        print(
            "Calculating all dense PINN trajectories..."
        )

        Y_dense_norm = predict_norm_batched(
            model,
            X_dense,
            device,
            args.batch_size,
        )

        Y_dense_phys = denormalise_outputs(
            Y_dense_norm
        ).reshape(
            n_trajectories,
            args.n_pinn_times,
            4,
        )

        del X_dense, Y_dense_norm

    # ------------------------------------------------------------------
    # 4. Only now start slow matplotlib work.
    # ------------------------------------------------------------------
    if args.plot in (
        "visual",
        "both",
    ):
        visual_dir = (
            args.output_dir
            / "validation_visualisation"
        )
        visual_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
    else:
        visual_dir = None

    if args.plot in (
        "residual",
        "both",
    ):
        residual_dir = (
            args.output_dir
            / "trajectory_residuals"
        )
        residual_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
    else:
        residual_dir = None

    residual_3d = residuals.reshape(
        n_trajectories,
        n_times,
        4,
    )

    print()
    print(
        "Model calculations complete. "
        "Starting trajectory plotting..."
    )

    for traj in range(
        n_trajectories
    ):
        start = (
            traj * n_times
        )
        stop = (
            start + n_times
        )

        X_traj = X_use[
            start:stop
        ]

        Y_traj = Y_use[
            start:stop
        ]

        if visual_dir is not None:
            save_visualisation_plot(
                traj,
                X_traj,
                Y_traj,
                dense_time[traj],
                Y_dense_phys[traj],
                visual_dir,
            )

        if residual_dir is not None:
            save_residual_trajectory_plot(
                traj,
                X_traj[:, 0],
                residual_3d[traj],
                residual_dir,
                residual_space,
            )

    print()
    print(
        "Processed trajectories: {}".format(
            n_trajectories
        )
    )
    print(
        "Times per trajectory:   {}".format(
            n_times
        )
    )
    print(
        "Dense PINN plot points: {}".format(
            args.n_pinn_times
        )
    )
    print(
        "Saved to:              {}".format(
            args.output_dir
        )
    )


if __name__ == "__main__":
    main()
