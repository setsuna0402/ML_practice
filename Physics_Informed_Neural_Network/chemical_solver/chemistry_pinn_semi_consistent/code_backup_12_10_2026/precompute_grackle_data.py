#!/usr/bin/env python3
"""Precompute v5 ChemistryPINN HDF5 data.

The time-sampling scheme is controlled entirely by
config.INTERPOLATION_KWARGS.

Examples
--------
Uniform:
    {
        "n_times": 128,
        "spacing": "uniform",
        "method": "pchip",
    }

Piecewise-uniform:
    {
        "n_times": 128,
        "spacing": "piecewise-uniform",
        "method": "pchip",
        "split_time": 0.05,
        "n_early": 64,
    }

For piecewise-uniform sampling, split_time and n_early are required.
For every other spacing mode, they are ignored.

The semantic HDF5 layout is unchanged:
/initial_condition
/value
/pde
/meta
"""

from __future__ import annotations

import argparse
from pathlib import Path

from config import (
    PRECOMPUTED_DATA_FILE,
    VALIDATION_DATA_FILE,
    PRECOMPUTE_N_TRAJECTORIES,
    PRECOMPUTE_SEED,
    DENSITY_UNIT,
    INTERPOLATION_KWARGS,
)
from grackle_data import generate_precomputed_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate v5 precomputed ChemistryPINN HDF5 data."
    )
    parser.add_argument(
        "-O",
        "--output",
        type=Path,
        default=PRECOMPUTED_DATA_FILE,
        help="Output HDF5 file.",
    )
    parser.add_argument(
        "-N",
        "--n-trajectories",
        type=int,
        default=PRECOMPUTE_N_TRAJECTORIES,
        help="Number of trajectories.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=PRECOMPUTE_SEED,
        help="Random seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.n_trajectories < 1:
        raise ValueError("--n-trajectories must be >= 1")

    print("v5 interpolation settings:")
    for key, value in INTERPOLATION_KWARGS.items():
        print(f"  {key}: {value}")

    X, Y, X_pde, PDE_aux = generate_precomputed_dataset(
        # args.output,
        VALIDATION_DATA_FILE,
        args.n_trajectories,
        code_density=DENSITY_UNIT,
        seed=args.seed,
        interpolation_kwargs=INTERPOLATION_KWARGS,
        include_pde=True,
    )

    print()
    print(f"Saved: {args.output}")
    print(f"Trajectories: {args.n_trajectories}")
    print(f"X shape: {X.shape}")
    print(f"Y shape: {Y.shape}")
    print(f"X_pde shape: {X_pde.shape}")
    print(f"PDE_aux shape: {PDE_aux.shape}")


if __name__ == "__main__":
    main()
