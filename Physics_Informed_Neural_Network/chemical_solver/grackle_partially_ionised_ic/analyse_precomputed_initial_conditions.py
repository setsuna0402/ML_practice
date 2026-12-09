"""Statistical analysis of /initial_condition in a precomputed Grackle HDF5 dataset.

Reads the semantic HDF5 layout produced by ``grackle_data.generate_precomputed_dataset``:
    /initial_condition/{total_density,HI_fraction,HeI_fraction,HeII_fraction,
                        internal_energy,Gamma_HI,Gamma_HeI,Gamma_HeII,
                        pi_HI,pi_HeI,pi_HeII}
    /meta (optional HDF5 group attributes)

Computes summary statistics (min, smallest positive value, percentiles, max,
mean, std, zero/negative/non-finite counts, and argmin/argmax trajectory
indices) for every dataset under ``/initial_condition``, plus derived initial
quantities (``HII_fraction``, ``HeIII_fraction``, and reconstructed
``temperature`` [K]).

Examples:
    python analyse_precomputed_initial_conditions.py
    python analyse_precomputed_initial_conditions.py -I grackle_piecewise_lhs_training_data_1000_test.h5
    python analyse_precomputed_initial_conditions.py --output-csv ic_stats.csv --output-json ic_stats.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

# Exact CGS constants used inside Grackle's compiled C/Fortran library
# (phys_constants.h: mh and kboltz).
GRACKLE_MH_CGS = 1.67262171e-24  # g
GRACKLE_KB_CGS = 1.3806504e-16   # erg / K

try:
    from config import GAMMA, HYDROGEN_FRACTION_BY_MASS
except ImportError:
    GAMMA = 5.0 / 3.0
    HYDROGEN_FRACTION_BY_MASS = 0.76

DEFAULT_IC_ORDER = (
    "total_density",
    "HI_fraction",
    "HeI_fraction",
    "HeII_fraction",
    "internal_energy",
    "Gamma_HI",
    "Gamma_HeI",
    "Gamma_HeII",
    "pi_HI",
    "pi_HeI",
    "pi_HeII",
)

FIELD_UNITS = {
    "total_density": "code",
    "HI_fraction": "frac",
    "HII_fraction": "frac",
    "HeI_fraction": "frac",
    "HeII_fraction": "frac",
    "HeIII_fraction": "frac",
    "internal_energy": "erg/g",
    "temperature": "K",
    "Gamma_HI": "1/Myr",
    "Gamma_HeI": "1/Myr",
    "Gamma_HeII": "1/Myr",
    "pi_HI": "eV/s",
    "pi_HeI": "eV/s",
    "pi_HeII": "eV/s",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-I", "--input",
        type=Path,
        default=Path("grackle_piecewise_lhs_training_data_1000_test.h5"),
        help="Input precomputed HDF5 file containing /initial_condition",
    )
    parser.add_argument(
        "--group",
        type=str,
        default="initial_condition",
        help="HDF5 group path containing initial conditions (default: initial_condition)",
    )
    parser.add_argument(
        "--percentiles",
        type=str,
        default="1,5,25,50,75,95,99",
        help="Comma-separated percentiles in [0, 100] (default: 1,5,25,50,75,95,99)",
    )
    parser.add_argument(
        "--no-derived",
        action="store_true",
        help="Do not compute derived HII_fraction, HeIII_fraction, and temperature",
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


def _pct_key(q: float) -> str:
    if float(q).is_integer():
        return f"p{int(q):02d}"
    return f"p{q:g}"


def _ordered_names(discovered: Sequence[str], preferred: Sequence[str]) -> list[str]:
    discovered_set = set(discovered)
    ordered = [name for name in preferred if name in discovered_set]
    extras = sorted(discovered_set - set(ordered))
    return ordered + extras


def _reconstruct_temperature(
    internal_energy: np.ndarray,
    hi_frac: np.ndarray,
    hei_frac: np.ndarray,
    heii_frac: np.ndarray,
    *,
    gamma: float = GAMMA,
    hydrogen_mass_fraction: float = HYDROGEN_FRACTION_BY_MASS,
) -> np.ndarray:
    """Reconstruct Grackle gas temperature [K] from internal_energy and fractions."""
    hi = np.clip(np.asarray(hi_frac, dtype=np.float64), 0.0, 1.0)
    hei = np.clip(np.asarray(hei_frac, dtype=np.float64), 0.0, 1.0)
    heii = np.clip(np.asarray(heii_frac, dtype=np.float64), 0.0, 1.0)
    hii = np.clip(1.0 - hi, 0.0, 1.0)
    heiii = np.clip(1.0 - hei - heii, 0.0, 1.0)

    x_h = float(hydrogen_mass_fraction)
    y_he = 1.0 - x_h
    inv_mu = x_h * (1.0 + hii) + 0.25 * y_he * (1.0 + heii + 2.0 * heiii)
    mu = 1.0 / inv_mu
    return (gamma - 1.0) * mu * (GRACKLE_MH_CGS / GRACKLE_KB_CGS) * np.asarray(
        internal_energy, dtype=np.float64
    )


def _array_stats(
    values: np.ndarray,
    percentiles: Sequence[float],
    *,
    unit: str = "",
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    total = int(arr.size)
    finite_mask = np.isfinite(arr)
    finite = arr[finite_mask]
    n_finite = int(finite.size)
    n_nonfinite = total - n_finite
    n_zero = int(np.count_nonzero(finite == 0.0))
    n_negative = int(np.count_nonzero(finite < 0.0))

    if n_finite == 0:
        return {
            "unit": unit,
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
            "min_index": None,
            "max_index": None,
        }

    pos = finite[finite > 0.0]
    min_pos = float(pos.min()) if pos.size > 0 else float("nan")

    if n_finite == total:
        min_idx = int(np.argmin(arr))
        max_idx = int(np.argmax(arr))
    else:
        finite_indices = np.flatnonzero(finite_mask)
        min_idx = int(finite_indices[int(np.argmin(finite))])
        max_idx = int(finite_indices[int(np.argmax(finite))])

    pct_values = (
        np.percentile(finite, list(percentiles)) if percentiles else np.array([], dtype=np.float64)
    )
    pct_dict = {
        _pct_key(q): float(v) for q, v in zip(percentiles, pct_values)
    }

    return {
        "unit": unit,
        "count": total,
        "n_finite": n_finite,
        "n_nonfinite": n_nonfinite,
        "n_zero": n_zero,
        "n_negative": n_negative,
        "min": float(arr[min_idx]),
        "min_positive": min_pos,
        "max": float(arr[max_idx]),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "percentiles": pct_dict,
        "min_index": min_idx,
        "max_index": max_idx,
    }


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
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


def analyse_initial_conditions(
    path: Path,
    *,
    group_path: str = "initial_condition",
    percentiles: Sequence[float] = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0),
    include_derived: bool = True,
) -> dict[str, Any]:
    """Compute statistical summary for /initial_condition datasets in an HDF5 file."""
    with h5py.File(path, "r") as h5:
        if group_path not in h5:
            raise KeyError(f"HDF5 group '/{group_path}' not found in {path}")
        ic_group = h5[group_path]
        if not isinstance(ic_group, h5py.Group):
            raise TypeError(f"'/{group_path}' in {path} is not an HDF5 group")

        dataset_names = _ordered_names(
            [k for k, obj in ic_group.items() if isinstance(obj, h5py.Dataset)],
            DEFAULT_IC_ORDER,
        )
        if not dataset_names:
            raise ValueError(f"No datasets found under '/{group_path}' in {path}")

        arrays = {
            name: np.asarray(ic_group[name][:], dtype=np.float64)
            for name in dataset_names
        }
        meta_attrs = {k: _to_json_safe(v) for k, v in h5["meta"].attrs.items()} if "meta" in h5 else {}
        root_attrs = {k: _to_json_safe(v) for k, v in h5.attrs.items()}

    counts = {name: int(arr.size) for name, arr in arrays.items()}
    unique_counts = sorted(set(counts.values()))
    n_trajectories = unique_counts[0] if len(unique_counts) == 1 else max(unique_counts)

    ic_stats = {
        name: _array_stats(
            arrays[name],
            percentiles,
            unit=FIELD_UNITS.get(name, ""),
        )
        for name in dataset_names
    }

    derived_stats: dict[str, dict[str, Any]] = {}
    if include_derived:
        if "HI_fraction" in arrays:
            hii = 1.0 - arrays["HI_fraction"]
            derived_stats["HII_fraction"] = _array_stats(
                hii, percentiles, unit=FIELD_UNITS["HII_fraction"]
            )
        if "HeI_fraction" in arrays and "HeII_fraction" in arrays:
            heiii = 1.0 - arrays["HeI_fraction"] - arrays["HeII_fraction"]
            derived_stats["HeIII_fraction"] = _array_stats(
                heiii, percentiles, unit=FIELD_UNITS["HeIII_fraction"]
            )
        if all(
            k in arrays
            for k in ("internal_energy", "HI_fraction", "HeI_fraction", "HeII_fraction")
        ):
            temp = _reconstruct_temperature(
                arrays["internal_energy"],
                arrays["HI_fraction"],
                arrays["HeI_fraction"],
                arrays["HeII_fraction"],
            )
            derived_stats["temperature"] = _array_stats(
                temp, percentiles, unit=FIELD_UNITS["temperature"]
            )

    return {
        "file": str(path),
        "group": f"/{group_path.lstrip('/')}",
        "n_trajectories": n_trajectories,
        "dataset_counts": counts,
        "root_attrs": root_attrs,
        "meta_attrs": meta_attrs,
        "percentiles_requested": list(percentiles),
        "initial_condition": ic_stats,
        "derived_initial_condition": derived_stats,
    }


def print_report(report: dict[str, Any]) -> None:
    meta = report["meta_attrs"]
    pcts = report["percentiles_requested"]
    display_pcts = [q for q in (5.0, 50.0, 95.0) if q in pcts]
    if not display_pcts and pcts:
        display_pcts = list(pcts[:3])
    pct_keys = [_pct_key(q) for q in display_pcts]

    header = (
        f"{'Field':<17} {'Unit':<6} {'Min':>12} {'Min(>0)':>12} "
        + "".join(f"{k:>12} " for k in pct_keys)
        + f"{'Max':>12} {'Mean':>12} {'Std':>12}"
    )
    sep = "-" * len(header)

    print("=" * len(header))
    print(f"Dataset : {report['file']} ({report['group']})")
    print("=" * len(header))
    print(f"Trajectories          : {report['n_trajectories']:,}")
    if "initial_condition_mode" in meta:
        print(f"Initial condition mode: {meta['initial_condition_mode']}")
    if "sampling_method" in meta:
        print(f"Sampling method       : {meta['sampling_method']}")
    if "seed" in meta:
        print(f"Seed                  : {meta['seed']}")

    def _print_stats_table(title: str, stats_map: dict[str, dict[str, Any]]) -> None:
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

    def _print_extrema_table(title: str, stats_map: dict[str, dict[str, Any]]) -> None:
        ext_header = (
            f"{'Field':<17} {'Zeros':>8} {'Neg':>8} {'NonFin':>8}  "
            f"{'Min Traj Idx':>12}  {'Max Traj Idx':>12}"
        )
        ext_sep = "-" * len(ext_header)
        print()
        print(title)
        print(ext_sep)
        print(ext_header)
        print(ext_sep)
        for field, st in stats_map.items():
            min_idx = "-" if st["min_index"] is None else str(st["min_index"])
            max_idx = "-" if st["max_index"] is None else str(st["max_index"])
            print(
                f"{field:<17} {st['n_zero']:>8,} {st['n_negative']:>8,} "
                f"{st['n_nonfinite']:>8,}  {min_idx:>12}  {max_idx:>12}"
            )

    _print_stats_table(
        f"Initial Conditions ({report['group']})",
        report["initial_condition"],
    )
    _print_extrema_table(
        "Initial Condition Extrema Locations & Counts",
        report["initial_condition"],
    )

    if report["derived_initial_condition"]:
        _print_stats_table(
            "Derived Initial Quantities (from HI, HeI, HeII, internal_energy)",
            report["derived_initial_condition"],
        )
        _print_extrema_table(
            "Derived Initial Quantity Extrema Locations & Counts",
            report["derived_initial_condition"],
        )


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
        "min_index",
        "max_index",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        sections = (
            ("initial_condition", report["initial_condition"]),
            ("derived_initial_condition", report["derived_initial_condition"]),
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
                    "min_index": st["min_index"],
                    "max_index": st["max_index"],
                }
                for key in pct_keys:
                    row[key] = st.get("percentiles", {}).get(key, float("nan"))
                writer.writerow(row)


def main() -> None:
    args = parse_args()
    percentiles = _parse_percentiles(args.percentiles)
    report = analyse_initial_conditions(
        args.input,
        group_path=args.group,
        percentiles=percentiles,
        include_derived=not args.no_derived,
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
