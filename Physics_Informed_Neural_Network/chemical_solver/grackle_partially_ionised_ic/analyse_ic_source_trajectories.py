"""Statistical analysis of Step-1 Grackle IC source trajectories HDF5 files.

Reads the HDF5 layout produced by ``generate_ic_source_trajectories.py``:
    /trajectories/<ID>/state/{time,dt,density,temperature,internal_energy,
                              HI_frac,HII_frac,HeI_frac,HeII_frac,HeIII_frac}
    /trajectories/<ID>/source_parameters (HDF5 group attributes)

Computes summary statistics (min, smallest positive value, max, mean, std,
percentiles, non-finite/zero/negative counts, and argmin/argmax trajectory
locations) across all adaptive snapshots, at initial/final snapshots, and for
per-trajectory source parameters and adaptive step counts.

Memory efficiency:
  - By default, processes one state field at a time using a preallocated buffer
    and in-place sorting for exact percentiles, decompressing each HDF5 dataset
    only once while holding at most one field in memory.
  - Pass ``--no-percentiles`` for pure O(1)-memory streaming statistics.

Examples:
    python analyse_ic_source_trajectories.py
    python analyse_ic_source_trajectories.py -I ic_source_trajectories_test_1000.h5
    python analyse_ic_source_trajectories.py --output-csv stats.csv --output-json stats.json
    python analyse_ic_source_trajectories.py --no-percentiles
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

DEFAULT_STATE_ORDER = (
    "time",
    "dt",
    "density",
    "temperature",
    "internal_energy",
    "HI_frac",
    "HII_frac",
    "HeI_frac",
    "HeII_frac",
    "HeIII_frac",
)

DEFAULT_SOURCE_PARAM_ORDER = (
    "density",
    "temperature",
    "Gamma_HI",
    "Gamma_HeI",
    "Gamma_HeII",
    "pi_HI",
    "pi_HeI",
    "pi_HeII",
)

FIELD_UNITS = {
    "time": "Myr",
    "dt": "Myr",
    "density": "code",
    "temperature": "K",
    "internal_energy": "erg/g",
    "HI_frac": "frac",
    "HII_frac": "frac",
    "HeI_frac": "frac",
    "HeII_frac": "frac",
    "HeIII_frac": "frac",
    "Gamma_HI": "1/s",
    "Gamma_HeI": "1/s",
    "Gamma_HeII": "1/s",
    "pi_HI": "eV/s",
    "pi_HeI": "eV/s",
    "pi_HeII": "eV/s",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-I", "--input",
        type=Path,
        default=Path("ic_source_trajectories_test_1000.h5"),
        help="Input Step-1 source trajectories HDF5 file",
    )
    parser.add_argument(
        "--percentiles",
        type=str,
        default="1,5,25,50,75,95,99",
        help="Comma-separated percentiles in [0, 100] to compute (default: 1,5,25,50,75,95,99)",
    )
    parser.add_argument(
        "--no-percentiles",
        action="store_true",
        help="Skip percentiles and compute streaming O(1)-memory stats only",
    )
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=None,
        help="Optional limit on number of trajectories to inspect (for quick checks)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to save the summary statistics table as CSV",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full structured statistics as JSON",
    )
    return parser.parse_args()


def _parse_percentiles(spec: str) -> list[float]:
    if not spec.strip():
        return []
    values: list[float] = []
    for token in spec.split(","):
        q = float(token.strip())
        if not (0.0 <= q <= 100.0):
            raise ValueError(f"Percentile must be in [0, 100], got {q}")
        values.append(q)
    return values


def _ordered_names(discovered: Sequence[str], preferred: Sequence[str]) -> list[str]:
    discovered_set = set(discovered)
    ordered = [name for name in preferred if name in discovered_set]
    extras = sorted(discovered_set - set(ordered))
    return ordered + extras


def _combine_moments(
    n_a: int, mean_a: float, m2_a: float,
    n_b: int, mean_b: float, m2_b: float,
) -> tuple[int, float, float]:
    """Numerically stable parallel combination of (count, mean, sum_sq_dev)."""
    if n_b == 0:
        return n_a, mean_a, m2_a
    if n_a == 0:
        return n_b, mean_b, m2_b
    n = n_a + n_b
    delta = mean_b - mean_a
    mean = mean_a + delta * (n_b / n)
    m2 = m2_a + m2_b + delta * delta * (n_a * n_b / n)
    return n, mean, m2


def _percentiles_from_sorted(
    sorted_vals: np.ndarray,
    qs: Sequence[float],
) -> dict[str, float]:
    """Compute exact linear-interpolated percentiles from an ascending 1D array."""
    n = sorted_vals.size
    out: dict[str, float] = {}
    for q in qs:
        key = _pct_key(q)
        if n == 0:
            out[key] = float("nan")
            continue
        pos = (q / 100.0) * (n - 1)
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        frac = pos - lo
        out[key] = float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)
    return out


def _pct_key(q: float) -> str:
    if float(q).is_integer():
        return f"p{int(q):02d}"
    return f"p{q:g}"


def _array_summary(
    values: np.ndarray,
    percentiles: Sequence[float],
) -> dict[str, Any]:
    """Compute summary statistics for a small in-memory 1D array."""
    arr = np.asarray(values, dtype=np.float64)
    total = int(arr.size)
    finite_mask = np.isfinite(arr)
    finite = arr[finite_mask]
    n_finite = int(finite.size)
    n_nonfinite = total - n_finite
    n_zero = int(np.count_nonzero(finite == 0.0))
    n_negative = int(np.count_nonzero(finite < 0.0))

    if n_finite == 0:
        return {
            "count": total,
            "n_finite": 0,
            "n_nonfinite": n_nonfinite,
            "n_zero": 0,
            "n_negative": 0,
            "min": float("nan"),
            "min_positive": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "std": float("nan"),
            "percentiles": {_pct_key(q): float("nan") for q in percentiles},
        }

    pos = finite[finite > 0.0]
    min_pos = float(pos.min()) if pos.size > 0 else float("nan")
    sorted_finite = np.sort(finite)

    return {
        "count": total,
        "n_finite": n_finite,
        "n_nonfinite": n_nonfinite,
        "n_zero": n_zero,
        "n_negative": n_negative,
        "min": float(sorted_finite[0]),
        "min_positive": min_pos,
        "max": float(sorted_finite[-1]),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "percentiles": _percentiles_from_sorted(sorted_finite, percentiles),
    }


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    return obj


def _fmt(val: float | None, width: int = 12) -> str:
    if val is None or not np.isfinite(val):
        return f"{'nan':>{width}}"
    return f"{val:>{width}.4e}"


def analyse_hdf5(
    path: Path,
    *,
    percentiles: Sequence[float] = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0),
    compute_percentiles: bool = True,
    max_trajectories: int | None = None,
) -> dict[str, Any]:
    """Run statistical analysis on a Step-1 IC source trajectory HDF5 file."""
    with h5py.File(path, "r") as h5:
        if "trajectories" not in h5:
            raise KeyError(f"Expected HDF5 group '/trajectories' in {path}")

        file_attrs = {k: _to_json_safe(v) for k, v in h5.attrs.items()}
        trajectories = h5["trajectories"]
        traj_ids = sorted(trajectories.keys())
        if max_trajectories is not None:
            if max_trajectories < 1:
                raise ValueError("--max-trajectories must be >= 1")
            traj_ids = traj_ids[:max_trajectories]

        n_traj = len(traj_ids)
        if n_traj == 0:
            raise ValueError(f"No trajectories found under '/trajectories' in {path}")

        # Pass 0: Lightweight metadata & source parameter scan (no dataset reads).
        first_group = trajectories[traj_ids[0]]
        state_fields = _ordered_names(
            list(first_group["state"].keys()),
            DEFAULT_STATE_ORDER,
        )
        source_param_names: list[str] = []
        if "source_parameters" in first_group:
            source_param_names = _ordered_names(
                list(first_group["source_parameters"].attrs.keys()),
                DEFAULT_SOURCE_PARAM_ORDER,
            )

        n_points_per_traj = np.empty(n_traj, dtype=np.int64)
        final_times = np.full(n_traj, np.nan, dtype=np.float64)
        relaxation_flags = np.zeros(n_traj, dtype=bool)
        has_relaxation_attr = False
        source_params: dict[str, np.ndarray] = {
            name: np.full(n_traj, np.nan, dtype=np.float64)
            for name in source_param_names
        }

        for idx, tid in enumerate(traj_ids):
            grp = trajectories[tid]
            if "n_adaptive_points" in grp.attrs:
                n_pts = int(grp.attrs["n_adaptive_points"])
            else:
                n_pts = int(grp["state"][state_fields[0]].shape[0])
            n_points_per_traj[idx] = n_pts

            if "source_final_time" in grp.attrs:
                final_times[idx] = float(grp.attrs["source_final_time"])
            if "relaxation" in grp.attrs:
                has_relaxation_attr = True
                relaxation_flags[idx] = bool(grp.attrs["relaxation"])

            if "source_parameters" in grp:
                sp_attrs = grp["source_parameters"].attrs
                for name in source_param_names:
                    if name in sp_attrs:
                        source_params[name][idx] = float(sp_attrs[name])

        total_points = int(n_points_per_traj.sum())

        # Analyse each state field one at a time so every compressed dataset is
        # decompressed exactly once while holding at most one field in memory.
        state_stats: dict[str, dict[str, Any]] = {}
        initial_stats: dict[str, dict[str, Any]] = {}
        final_stats: dict[str, dict[str, Any]] = {}

        for field in state_fields:
            buf = (
                np.empty(total_points, dtype=np.float64)
                if compute_percentiles and percentiles
                else None
            )
            write_pos = 0

            init_vals = np.empty(n_traj, dtype=np.float64)
            end_vals = np.empty(n_traj, dtype=np.float64)

            n_finite_total = 0
            n_nonfinite_total = 0
            n_zero_total = 0
            n_negative_total = 0
            mean_acc = 0.0
            m2_acc = 0.0

            global_min = float("inf")
            global_max = float("-inf")
            global_min_pos = float("inf")
            min_loc: dict[str, Any] | None = None
            max_loc: dict[str, Any] | None = None

            for idx, tid in enumerate(traj_ids):
                arr = np.asarray(trajectories[tid]["state"][field][:], dtype=np.float64)
                n_here = arr.size
                if n_here > 0:
                    init_vals[idx] = arr[0]
                    end_vals[idx] = arr[-1]
                else:
                    init_vals[idx] = np.nan
                    end_vals[idx] = np.nan

                finite_mask = np.isfinite(arr)
                n_fin = int(np.count_nonzero(finite_mask))
                n_nonfinite_total += n_here - n_fin

                if n_fin == 0:
                    continue

                if n_fin == n_here:
                    fin = arr
                else:
                    fin = arr[finite_mask]

                if buf is not None:
                    buf[write_pos : write_pos + n_fin] = fin
                    write_pos += n_fin

                n_zero_total += int(np.count_nonzero(fin == 0.0))
                n_negative_total += int(np.count_nonzero(fin < 0.0))

                local_mean = float(np.mean(fin))
                local_m2 = float(np.sum((fin - local_mean) ** 2))
                n_finite_total, mean_acc, m2_acc = _combine_moments(
                    n_finite_total, mean_acc, m2_acc,
                    n_fin, local_mean, local_m2,
                )

                local_min = float(fin.min())
                if local_min < global_min:
                    global_min = local_min
                    if n_fin == n_here:
                        snap_idx = int(np.argmin(arr))
                    else:
                        snap_idx = int(np.flatnonzero(finite_mask)[int(np.argmin(fin))])
                    min_loc = {"trajectory_id": tid, "snapshot_index": snap_idx}

                local_max = float(fin.max())
                if local_max > global_max:
                    global_max = local_max
                    if n_fin == n_here:
                        snap_idx = int(np.argmax(arr))
                    else:
                        snap_idx = int(np.flatnonzero(finite_mask)[int(np.argmax(fin))])
                    max_loc = {"trajectory_id": tid, "snapshot_index": snap_idx}

                pos = fin[fin > 0.0]
                if pos.size > 0:
                    local_min_pos = float(pos.min())
                    if local_min_pos < global_min_pos:
                        global_min_pos = local_min_pos

            # Attach timestamp at global min/max locations if 'time' exists.
            if "time" in first_group["state"]:
                if min_loc is not None:
                    min_loc["time"] = float(
                        trajectories[min_loc["trajectory_id"]]["state"]["time"][
                            min_loc["snapshot_index"]
                        ]
                    )
                if max_loc is not None:
                    max_loc["time"] = float(
                        trajectories[max_loc["trajectory_id"]]["state"]["time"][
                            max_loc["snapshot_index"]
                        ]
                    )

            pct_dict: dict[str, float] = {}
            if buf is not None:
                valid_view = buf[:write_pos]
                valid_view.sort()  # In-place sort avoids duplicating memory.
                pct_dict = _percentiles_from_sorted(valid_view, percentiles)
                del valid_view
            del buf

            std_val = (
                float(np.sqrt(max(m2_acc / n_finite_total, 0.0)))
                if n_finite_total > 0
                else float("nan")
            )

            state_stats[field] = {
                "unit": FIELD_UNITS.get(field, ""),
                "count": total_points,
                "n_finite": n_finite_total,
                "n_nonfinite": n_nonfinite_total,
                "n_zero": n_zero_total,
                "n_negative": n_negative_total,
                "min": global_min if n_finite_total > 0 else float("nan"),
                "min_positive": global_min_pos if np.isfinite(global_min_pos) else float("nan"),
                "max": global_max if n_finite_total > 0 else float("nan"),
                "mean": mean_acc if n_finite_total > 0 else float("nan"),
                "std": std_val,
                "percentiles": pct_dict,
                "min_location": min_loc,
                "max_location": max_loc,
            }

            initial_stats[field] = _array_summary(
                init_vals, percentiles if compute_percentiles else (),
            )
            final_stats[field] = _array_summary(
                end_vals, percentiles if compute_percentiles else (),
            )

        source_param_stats = {
            name: {
                "unit": FIELD_UNITS.get(name, ""),
                **_array_summary(
                    source_params[name],
                    percentiles if compute_percentiles else (),
                ),
            }
            for name in source_param_names
        }

        traj_overview: dict[str, Any] = {
            "n_trajectories": n_traj,
            "total_adaptive_points": total_points,
            "adaptive_points_per_trajectory": _array_summary(
                n_points_per_traj,
                percentiles if compute_percentiles else (),
            ),
            "source_final_time": _array_summary(
                final_times,
                percentiles if compute_percentiles else (),
            ),
        }
        if has_relaxation_attr:
            n_relaxed = int(np.count_nonzero(relaxation_flags))
            traj_overview["relaxation_true"] = n_relaxed
            traj_overview["relaxation_false"] = n_traj - n_relaxed

    return {
        "file": str(path),
        "file_attrs": file_attrs,
        "overview": traj_overview,
        "percentiles_requested": list(percentiles) if compute_percentiles else [],
        "state_all_snapshots": state_stats,
        "state_initial_snapshot": initial_stats,
        "state_final_snapshot": final_stats,
        "source_parameters": source_param_stats,
    }


def print_report(report: dict[str, Any]) -> None:
    ov = report["overview"]
    pts = ov["adaptive_points_per_trajectory"]
    ft = ov["source_final_time"]
    pcts = report["percentiles_requested"]

    print("=" * 108)
    print(f"Dataset: {report['file']}")
    print("=" * 108)
    print(f"Trajectories analysed : {ov['n_trajectories']:,}")
    print(f"Total adaptive points : {ov['total_adaptive_points']:,}")
    print(
        f"Points / trajectory   : min={pts['min']:.0f}, mean={pts['mean']:.1f}, "
        f"std={pts['std']:.1f}, max={pts['max']:.0f}"
        + (f", median={pts['percentiles']['p50']:.0f}" if "p50" in pts["percentiles"] else "")
    )
    if np.isfinite(ft["min"]):
        print(f"Source final time     : min={ft['min']:.6g}, max={ft['max']:.6g} Myr")
    if "relaxation_true" in ov:
        print(
            f"Relaxation flag       : True={ov['relaxation_true']:,}, "
            f"False={ov['relaxation_false']:,}"
        )

    # Choose compact display percentiles for stdout table.
    display_pcts = [q for q in (5.0, 50.0, 95.0) if q in pcts]
    if not display_pcts and pcts:
        display_pcts = list(pcts[:3])
    pct_keys = [_pct_key(q) for q in display_pcts]

    def _print_table(title: str, stats_map: dict[str, dict[str, Any]]) -> None:
        header = (
            f"{'Field':<17} {'Unit':<6} {'Min':>12} {'Min(>0)':>12} "
            + "".join(f"{k:>12} " for k in pct_keys)
            + f"{'Max':>12} {'Mean':>12} {'Std':>12}"
        )
        sep = "-" * len(header)
        print()
        print(title)
        print(sep)
        print(header)
        print(sep)
        for field, st in stats_map.items():
            unit = st.get("unit", FIELD_UNITS.get(field, ""))
            pct_vals = st.get("percentiles", {})
            row = (
                f"{field:<17} {unit:<6} {_fmt(st['min'])} {_fmt(st['min_positive'])} "
                + "".join(f"{_fmt(pct_vals.get(k))} " for k in pct_keys)
                + f"{_fmt(st['max'])} {_fmt(st['mean'])} {_fmt(st['std'])}"
            )
            print(row)

    _print_table("State Fields (All Adaptive Snapshots)", report["state_all_snapshots"])

    # Print diagnostics & extremum locations for state fields.
    print()
    print("State Field Extrema Locations & Counts")
    print("-" * 108)
    print(
        f"{'Field':<17} {'Zeros':>10} {'Neg':>8} {'NonFin':>8}  "
        f"{'Min Location (traj@idx, t)':<32} {'Max Location (traj@idx, t)'}"
    )
    print("-" * 108)
    for field, st in report["state_all_snapshots"].items():
        min_loc = st.get("min_location")
        max_loc = st.get("max_location")
        min_str = (
            f"{min_loc['trajectory_id']}@{min_loc['snapshot_index']}"
            + (f" (t={min_loc['time']:.3e})" if "time" in min_loc else "")
            if min_loc
            else "-"
        )
        max_str = (
            f"{max_loc['trajectory_id']}@{max_loc['snapshot_index']}"
            + (f" (t={max_loc['time']:.3e})" if "time" in max_loc else "")
            if max_loc
            else "-"
        )
        print(
            f"{field:<17} {st['n_zero']:>10,} {st['n_negative']:>8,} "
            f"{st['n_nonfinite']:>8,}  {min_str:<32} {max_str}"
        )

    # Initial vs final snapshot min/max comparison.
    print()
    print("State Fields: Initial (t=0) vs Final (t_end) Snapshot Ranges")
    print("-" * 108)
    print(
        f"{'Field':<17} {'Unit':<6} {'Init Min':>12} {'Init Max':>12}  "
        f"{'Final Min':>12} {'Final Max':>12}"
    )
    print("-" * 108)
    for field in report["state_all_snapshots"]:
        unit = FIELD_UNITS.get(field, "")
        ini = report["state_initial_snapshot"][field]
        fin = report["state_final_snapshot"][field]
        print(
            f"{field:<17} {unit:<6} {_fmt(ini['min'])} {_fmt(ini['max'])}  "
            f"{_fmt(fin['min'])} {_fmt(fin['max'])}"
        )

    if report["source_parameters"]:
        _print_table("Source Parameters (Per Trajectory)", report["source_parameters"])


def save_csv(report: dict[str, Any], output_path: Path) -> None:
    pct_keys = [_pct_key(q) for q in report["percentiles_requested"]]
    fieldnames = [
        "section",
        "field",
        "unit",
        "count",
        "n_finite",
        "n_nonfinite",
        "n_zero",
        "n_negative",
        "min",
        "min_positive",
        *pct_keys,
        "max",
        "mean",
        "std",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        sections = (
            ("state_all_snapshots", report["state_all_snapshots"]),
            ("state_initial_snapshot", report["state_initial_snapshot"]),
            ("state_final_snapshot", report["state_final_snapshot"]),
            ("source_parameters", report["source_parameters"]),
        )
        for section_name, stats_map in sections:
            for field, st in stats_map.items():
                row = {
                    "section": section_name,
                    "field": field,
                    "unit": st.get("unit", FIELD_UNITS.get(field, "")),
                    "count": st["count"],
                    "n_finite": st["n_finite"],
                    "n_nonfinite": st["n_nonfinite"],
                    "n_zero": st["n_zero"],
                    "n_negative": st["n_negative"],
                    "min": st["min"],
                    "min_positive": st["min_positive"],
                    "max": st["max"],
                    "mean": st["mean"],
                    "std": st["std"],
                }
                for key in pct_keys:
                    row[key] = st.get("percentiles", {}).get(key, float("nan"))
                writer.writerow(row)


def main() -> None:
    args = parse_args()
    percentiles = [] if args.no_percentiles else _parse_percentiles(args.percentiles)
    report = analyse_hdf5(
        args.input,
        percentiles=percentiles,
        compute_percentiles=not args.no_percentiles,
        max_trajectories=args.max_trajectories,
    )
    print_report(report)

    if args.output_csv is not None:
        save_csv(report, args.output_csv)
        print(f"\nCSV summary saved: {args.output_csv}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w") as f:
            json.dump(_to_json_safe(report), f, indent=2)
        print(f"JSON summary saved: {args.output_json}")


if __name__ == "__main__":
    main()
