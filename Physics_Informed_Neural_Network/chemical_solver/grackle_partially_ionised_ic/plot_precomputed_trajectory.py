"""Plot HI, HeI, HeII, and reconstructed temperature for a precomputed trajectory.

Reads the semantic HDF5 layout produced by ``grackle_data.generate_precomputed_dataset``
(groups ``/value``, optional ``/initial_condition`` and ``/meta``).

Example:
  python plot_precomputed_trajectory.py --trajectory-index 0
  python plot_precomputed_trajectory.py -I grackle_piecewise_lhs_training_data_1000_test.h5 --trajectory-index 12 -O traj_12.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

# Exact CGS constants used inside Grackle's compiled C/Fortran library
# (phys_constants.h: mh and kboltz). Note that gracklepy.utilities.physical_constants
# exposes slightly different yt constants (mass_hydrogen_cgs = 1.67373522e-24,
# kboltz = 1.3806488e-16), which differ by ~0.067% from Grackle's temperature kernel.
GRACKLE_MH_CGS = 1.67262171e-24  # g
GRACKLE_KB_CGS = 1.3806504e-16   # erg / K

try:
    from config import GAMMA, HYDROGEN_FRACTION_BY_MASS
except ImportError:
    GAMMA = 5.0 / 3.0
    HYDROGEN_FRACTION_BY_MASS = 0.76


def compute_mean_molecular_weight(
    hi_frac: np.ndarray,
    hei_frac: np.ndarray,
    heii_frac: np.ndarray,
    hydrogen_mass_fraction: float = HYDROGEN_FRACTION_BY_MASS,
) -> np.ndarray:
    """Compute Grackle primordial 6-species mean molecular weight mu.

    With hydrogen mass fraction X = hydrogen_mass_fraction, helium mass fraction
    Y = 1 - X, and m_He = 4 m_H (matching Grackle's primordial_chemistry = 1):

        HII   = 1 - HI
        HeIII = 1 - HeI - HeII
        1 / mu = X * (1 + HII) + (Y / 4) * (1 + HeII + 2 * HeIII)
               = X * (2 - HI)  + (Y / 4) * (3 - 2 * HeI - HeII)
    """
    hi = np.clip(np.asarray(hi_frac, dtype=np.float64), 0.0, 1.0)
    hei = np.clip(np.asarray(hei_frac, dtype=np.float64), 0.0, 1.0)
    heii = np.clip(np.asarray(heii_frac, dtype=np.float64), 0.0, 1.0)

    hii = np.clip(1.0 - hi, 0.0, 1.0)
    heiii = np.clip(1.0 - hei - heii, 0.0, 1.0)

    x_h = float(hydrogen_mass_fraction)
    y_he = 1.0 - x_h

    inv_mu = x_h * (1.0 + hii) + 0.25 * y_he * (1.0 + heii + 2.0 * heiii)
    return 1.0 / inv_mu


def internal_energy_to_temperature(
    internal_energy: np.ndarray,
    hi_frac: np.ndarray,
    hei_frac: np.ndarray,
    heii_frac: np.ndarray,
    *,
    gamma: float = GAMMA,
    hydrogen_mass_fraction: float = HYDROGEN_FRACTION_BY_MASS,
) -> np.ndarray:
    """Convert specific internal energy [erg/g] to temperature [K].

    For an ideal gas in Grackle:
        u_cgs = k_B * T / ((gamma - 1) * mu * m_H)
        =>  T = (gamma - 1) * mu * (m_H / k_B) * u_cgs
    """
    u = np.asarray(internal_energy, dtype=np.float64)
    mu = compute_mean_molecular_weight(
        hi_frac, hei_frac, heii_frac,
        hydrogen_mass_fraction=hydrogen_mass_fraction,
    )
    return (gamma - 1.0) * mu * (GRACKLE_MH_CGS / GRACKLE_KB_CGS) * u


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-I", "--input",
        type=Path,
        default=Path("grackle_piecewise_lhs_training_data_1000_test.h5"),
        help="Precomputed HDF5 dataset containing /value group",
    )
    parser.add_argument(
        "--trajectory-index",
        type=int,
        default=0,
        help="0-based trajectory index to plot",
    )
    parser.add_argument(
        "-O", "--output",
        type=Path,
        default=None,
        help="Output image path (default: precomputed_trajectory_<index>.png)",
    )
    parser.add_argument(
        "--time-scale",
        choices=("linear", "log"),
        default="linear",
        help="Time axis scale (default: linear)",
    )
    parser.add_argument(
        "--fraction-scale",
        choices=("log", "linear"),
        default="log",
        help="Y-axis scale for HI, HeI, HeII fractions (default: log)",
    )
    parser.add_argument(
        "--temp-scale",
        choices=("linear", "log"),
        default="linear",
        help="Y-axis scale for temperature (default: linear)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive matplotlib window in addition to saving",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(args.input, "r") as h5:
        if "value" not in h5:
            raise KeyError(f"Group '/value' not found in {args.input}")

        value = h5["value"]
        n_trajectories, n_times = value["time"].shape
        idx = args.trajectory_index
        if idx < 0 or idx >= n_trajectories:
            raise IndexError(
                f"trajectory-index must be in [0, {n_trajectories - 1}], got {idx}"
            )

        t = np.asarray(value["time"][idx], dtype=np.float64)
        hi = np.asarray(value["HI_fraction"][idx], dtype=np.float64)
        hei = np.asarray(value["HeI_fraction"][idx], dtype=np.float64)
        heii = np.asarray(value["HeII_fraction"][idx], dtype=np.float64)
        u = np.asarray(value["internal_energy"][idx], dtype=np.float64)

        ic = {}
        if "initial_condition" in h5:
            ic_group = h5["initial_condition"]
            for key in ic_group.keys():
                ic[key] = float(ic_group[key][idx])

        meta = dict(h5["meta"].attrs) if "meta" in h5 else {}

    temperature = internal_energy_to_temperature(u, hi, hei, heii)

    if args.time_scale == "log" and not np.any(t > 0):
        raise ValueError("Logarithmic time scale requires at least one positive time")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax_hi, ax_hei, ax_heii, ax_t = axes.flat

    fraction_panels = [
        (ax_hi, hi, "HI fraction", "tab:blue"),
        (ax_hei, hei, "HeI fraction", "tab:orange"),
        (ax_heii, heii, "HeII fraction", "tab:green"),
    ]
    for ax, arr, ylabel, color in fraction_panels:
        y = np.maximum(arr, 1e-30) if args.fraction_scale == "log" else arr
        ax.plot(t, y, color=color, linewidth=1.8)
        ax.set_ylabel(ylabel)
        if args.fraction_scale == "log":
            ax.set_yscale("log")

    ax_t.plot(t, temperature, color="tab:red", linewidth=1.8)
    ax_t.set_ylabel("Temperature [K]")
    if args.temp_scale == "log":
        ax_t.set_yscale("log")

    for ax in axes.flat:
        ax.set_xlabel("Time [Myr]")
        ax.grid(True, which="both", alpha=0.25)
        if args.time_scale == "log":
            linthresh = max(float(t[t > 0].min()), 1e-12)
            ax.set_xscale("symlog", linthresh=linthresh)

    mode = meta.get("initial_condition_mode", "unknown")
    if isinstance(mode, bytes):
        mode = mode.decode("utf-8")
    subtitle = f"Trajectory {idx} ({n_times} grid points, mode={mode})"
    if "total_density" in ic:
        subtitle += f", rho={ic['total_density']:.3e}, T0={temperature[0]:.1f} K"
    fig.suptitle(f"{args.input.name} — {subtitle}")

    output = args.output or Path(f"precomputed_trajectory_{idx:05d}.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)

    if args.show:
        plt.show()
    plt.close(fig)

    print(f"File: {args.input}")
    print(f"Trajectory index: {idx} / {n_trajectories - 1} ({n_times} points)")
    print(f"Time span: {t[0]:.6g} to {t[-1]:.6g} Myr")
    print(f"HI_fraction:     {hi.min():.6e} to {hi.max():.6e}")
    print(f"HeI_fraction:    {hei.min():.6e} to {hei.max():.6e}")
    print(f"HeII_fraction:   {heii.min():.6e} to {heii.max():.6e}")
    print(f"internal_energy: {u.min():.6e} to {u.max():.6e} erg/g")
    print(f"Temperature:     {temperature.min():.6g} to {temperature.max():.6g} K")
    if ic:
        print("Initial condition & radiation parameters:")
        for key in sorted(ic):
            print(f"  {key}: {ic[key]:.6e}")
    print(f"Plot saved: {output}")


if __name__ == "__main__":
    main()
