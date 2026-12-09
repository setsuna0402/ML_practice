"""Step 1: generate un-interpolated Grackle trajectories for an IC-state pool.

This intentionally reuses the existing *neutral + optional relaxation* Grackle
initialisation and adaptive integrator. No PINN value/PDE grid is constructed.

Run from the project directory (where config.py and the Cloudy file live):

    python generate_ic_source_trajectories.py --n-trajectories 100 --final-time 0.05

Each trajectory has its own HDF5 group because the number of adaptive steps
varies. Step 2 can inspect /trajectories/<id>/state and the source parameters.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import h5py
import numpy as np

from config import DENSITY_UNIT, PRECOMPUTE_SEED, TRAJECTORY_KWARGS
from grackle_data import generate_grackle_trajectory, generate_parameter_sets


# Smallest useful set of state quantities for selecting and restarting a gas.
# Keep both the hydrogen/helium neutral and ionised fractions for auditing.
STATE_FIELDS = (
    "time", "dt", "density", "temperature", "internal_energy",
    "HI_frac", "HII_frac", "HeI_frac", "HeII_frac", "HeIII_frac",
)

# Provenance of the source trajectory. Radiation will be independently sampled
# in Step 3, but retaining the original radiation is useful for diagnostics.
SOURCE_PARAMETER_FIELDS = (
    "density", "temperature", "Gamma_HI", "Gamma_HeI", "Gamma_HeII",
    "pi_HI", "pi_HeI", "pi_HeII",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("ic_source_trajectories_test_1000.h5"))
    parser.add_argument("--n-trajectories", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=PRECOMPUTE_SEED)
    parser.add_argument("--sampling-method", choices=("lhs", "random"), default="lhs")
    parser.add_argument(
        "--final-time", type=float, default=0.05,
        help="Short source integration time, in Grackle code time units (Myr)",
    )
    parser.add_argument(
        "--max-timestep", type=float, default=None,
        help="Optional override of TRAJECTORY_KWARGS['max_timestep'] (Myr)",
    )
    parser.add_argument("--compression", choices=("gzip", "none"), default="gzip")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _write_one(group: h5py.Group, data: dict, parameters: dict, compression: str | None) -> None:
    n = len(data["time"])
    if n < 2:
        raise ValueError("Trajectory must have at least t=0 and a final state")

    times = np.asarray(data["time"], dtype=np.float64)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0.0):
        raise ValueError("Source trajectory times must be finite and strictly increasing")

    state = group.create_group("state")
    for field in STATE_FIELDS:
        values = np.asarray(data[field], dtype=np.float64)
        if values.shape != (n,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid field {field}: expected ({n},), got {values.shape}")
        state.create_dataset(field, data=values, compression=compression)

    # All relevant parameters are stored separately from trajectory states.
    params = group.create_group("source_parameters")
    for field in SOURCE_PARAMETER_FIELDS:
        params.attrs[field] = float(parameters[field])

    group.attrs["n_adaptive_points"] = n
    group.attrs["source_final_time"] = float(times[-1])
    group.attrs["source_initialisation"] = "initially_neutral"
    group.attrs["relaxation"] = bool(parameters["relaxation"])


def generate_source_dataset(
    output_path: Path,
    n_trajectories: int,
    seed: int,
    sampling_method: str,
    final_time: float,
    max_timestep: float | None = None,
    compression: str | None = "gzip",
    overwrite: bool = False,
) -> None:
    if n_trajectories < 1:
        raise ValueError("n_trajectories must be >= 1")
    if not np.isfinite(final_time) or final_time <= 0.0:
        raise ValueError("final_time must be finite and positive")
    if max_timestep is not None and (not np.isfinite(max_timestep) or max_timestep <= 0.0):
        raise ValueError("max_timestep must be finite and positive")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output_path} (pass --overwrite to replace)")

    # Reuse exactly the project's 8D random/LHS parameter sampler. Override
    # only trajectory duration and (optionally) maximum adaptive timestep.
    trajectory_overrides = {"final_time": final_time}
    if max_timestep is not None:
        trajectory_overrides["max_timestep"] = max_timestep
    parameter_sets = generate_parameter_sets(
        n_trajectories,
        code_density=DENSITY_UNIT,
        seed=seed,
        sampling_method=sampling_method,
        sampler_kwargs=trajectory_overrides,
    )

    # Exclusive create by default. An interrupted run is explicitly tagged
    # generation_incomplete so it cannot be confused with a full dataset.
    file_mode = "w" if overwrite else "x"
    start = time.perf_counter()
    with h5py.File(output_path, file_mode) as h5:
        h5.attrs["format"] = "chemistry_pinn_ic_source_trajectories"
        h5.attrs["format_version"] = 1
        h5.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
        h5.attrs["n_trajectories_requested"] = n_trajectories
        h5.attrs["seed"] = seed
        h5.attrs["sampling_method"] = sampling_method
        h5.attrs["final_time"] = final_time
        h5.attrs["code_density_unit_g_cm3"] = float(DENSITY_UNIT)
        h5.attrs["initialisation_mode"] = "neutral_plus_optional_fixed_temperature_relaxation"
        h5.attrs["interpolated"] = False
        h5.attrs["contains_pde_midpoints"] = False
        for key, value in TRAJECTORY_KWARGS.items():
            h5.attrs[f"trajectory_{key}"] = (
                final_time if key == "final_time" else
                max_timestep if key == "max_timestep" and max_timestep is not None else
                value
            )

        trajectories = h5.create_group("trajectories")
        n_points_total = 0
        try:
            for i, params in enumerate(parameter_sets):
                trajectory = generate_grackle_trajectory(**params)
                group = trajectories.create_group(f"{i:08d}")
                group.attrs["source_trajectory_id"] = i
                _write_one(group, trajectory, params, compression)
                n_points_total += len(trajectory["time"])

                if i == 0 or (i + 1) % max(1, min(100, n_trajectories // 10)) == 0:
                    elapsed = time.perf_counter() - start
                    print(
                        f"Generated {i + 1}/{n_trajectories} trajectories; "
                        f"adaptive points: {n_points_total:,}; elapsed: {elapsed:.1f}s",
                        flush=True,
                    )
            h5.attrs["n_trajectories_completed"] = n_trajectories
            h5.attrs["n_adaptive_points_total"] = n_points_total
        except Exception:
            h5.attrs["n_trajectories_completed"] = len(trajectories)
            h5.attrs["generation_incomplete"] = True
            raise

    print(f"Saved {n_trajectories} adaptive trajectories to {output_path}")


def main() -> None:
    args = _parse_args()
    generate_source_dataset(
        output_path=args.output,
        n_trajectories=args.n_trajectories,
        seed=args.seed,
        sampling_method=args.sampling_method,
        final_time=args.final_time,
        max_timestep=args.max_timestep,
        compression=None if args.compression == "none" else args.compression,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
