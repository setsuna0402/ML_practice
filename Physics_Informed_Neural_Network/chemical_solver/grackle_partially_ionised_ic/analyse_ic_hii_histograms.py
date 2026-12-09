"""Histograms of source-pool gas states conditional on an HII fraction interval.

Input schema: /trajectories/<ID>/state/{HII_frac,internal_energy,temperature,
HeI_frac,HeII_frac,HeIII_frac}, as produced by generate_ic_source_trajectories.py.
No interpolation or Grackle installation is required.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIELDS = (
    ('internal_energy', 'Specific internal energy [erg/g]'),
    ('temperature', 'Temperature [K]'),
    ('HeI_frac', 'HeI fraction'),
    ('HeII_frac', 'HeII fraction'),
    ('HeIII_frac', 'HeIII fraction'),
)


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-I', '--input', type=Path, required=True, help='Step-1 source HDF5 file')
    p.add_argument('-O', '--output', type=Path, default=Path('ic_hii_histograms.png'))
    p.add_argument('--hii-min', type=float, default=1e-8)
    p.add_argument('--hii-max', type=float, default=1e-2)
    p.add_argument('--bins', type=int, default=60)
    p.add_argument('--scale', choices=['log', 'linear'], default='log',
                   help='Binning and x-axis scale (default: log)')
    p.add_argument('--fraction-floor', type=float, default=1e-10,
                   help='Floor for plotting zero/small fractions on log axis; values are NOT changed in stats')
    p.add_argument('--save-selected', type=Path, default=None,
                   help='Optional CSV with selected HII, u, T, HeI, HeII, HeIII')
    return p.parse_args()


def collect(path: Path, minimum: float, maximum: float):
    arrays = {k: [] for k in ['HII_frac'] + [f for f, _ in FIELDS]}
    selected_trajectories = 0
    total_trajectories = 0
    total_snapshots = 0
    with h5py.File(path, 'r') as h5:
        if 'trajectories' not in h5:
            raise ValueError('Expected HDF5 group /trajectories')
        trajectories = h5['trajectories']
        for traj_id in trajectories:
            total_trajectories += 1
            state = trajectories[traj_id]['state']
            hii = np.asarray(state['HII_frac'][:], dtype=np.float64)
            total_snapshots += hii.size
            valid = np.isfinite(hii) & (hii >= minimum) & (hii <= maximum)
            if not valid.any():
                continue
            selected_trajectories += 1
            arrays['HII_frac'].append(hii[valid])
            for field, _ in FIELDS:
                arr = np.asarray(state[field][:], dtype=np.float64)
                if arr.shape != hii.shape:
                    raise ValueError(f'{traj_id}/{field} length differs from HII_frac')
                arrays[field].append(arr[valid])
    return {key: np.concatenate(parts) if parts else np.array([], dtype=np.float64)
            for key, parts in arrays.items()}, (total_trajectories, selected_trajectories, total_snapshots)


def main():
    a = args_parser()
    if not (0 <= a.hii_min < a.hii_max <= 1):
        raise ValueError('Require 0 <= --hii-min < --hii-max <= 1')
    if a.bins < 2 or a.fraction_floor <= 0:
        raise ValueError('--bins must be >= 2 and --fraction-floor must be > 0')
    samples, (n_traj, n_selected_traj, n_total) = collect(a.input, a.hii_min, a.hii_max)
    n = len(samples['HII_frac'])
    print(f'File: {a.input}')
    print(f'HII interval (inclusive): [{a.hii_min:.3e}, {a.hii_max:.3e}]')
    print(f'Trajectories with matching snapshots: {n_selected_traj:,}/{n_traj:,}')
    print(f'Matching snapshots: {n:,}/{n_total:,}')
    if n == 0:
        print('No matching snapshots; no plot generated.')
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    axes = axes.ravel()
    for ax, (field, label) in zip(axes, FIELDS):
        arr = samples[field]
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            ax.text(0.5, 0.5, 'No finite values', transform=ax.transAxes, ha='center')
            continue
        print(f'{field:18s} min={finite.min():.6e} max={finite.max():.6e} '
              f'median={np.median(finite):.6e} p05={np.percentile(finite, 5):.6e} '
              f'p95={np.percentile(finite, 95):.6e}')
        if a.scale == 'log':
            if field.endswith('_frac'):
                # Log plotting alone: zeros are mapped to the declared plotting floor.
                values = np.maximum(finite, a.fraction_floor)
            else:
                values = finite[finite > 0]
            if values.size == 0:
                ax.text(0.5, 0.5, 'No positive values', transform=ax.transAxes, ha='center')
                continue
            vmin, vmax = values.min(), values.max()
            if vmin == vmax:
                vmin /= 1.2
                vmax *= 1.2
            edges = np.geomspace(vmin, vmax, a.bins + 1)
            ax.hist(values, bins=edges, edgecolor='none')
            ax.set_xscale('log')
        else:
            ax.hist(finite, bins=a.bins, edgecolor='none')
        ax.set_xlabel(label)
        ax.set_ylabel('Snapshot count')
        ax.grid(alpha=0.2)
        if field.endswith('_frac') and a.scale == 'log':
            ax.text(0.02, 0.96, f'floor for plot = {a.fraction_floor:.0e}',
                    fontsize=8, va='top', transform=ax.transAxes)
    axes[-1].axis('off')
    fig.suptitle(f'Source-pool states with {a.hii_min:.0e} ≤ HII ≤ {a.hii_max:.0e}\n'
                 f'{n:,} adaptive snapshots from {n_selected_traj:,} trajectories')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=200)
    plt.close(fig)
    print(f'Plot saved: {a.output}')
    if a.save_selected is not None:
        a.save_selected.parent.mkdir(parents=True, exist_ok=True)
        keys = ['HII_frac'] + [f for f, _ in FIELDS]
        table = np.column_stack([samples[k] for k in keys])
        np.savetxt(a.save_selected, table, delimiter=',', header=','.join(keys), comments='')
        print(f'CSV saved: {a.save_selected}')
    print('Note: counts are raw adaptive-timestep snapshots, not physical probabilities.')


if __name__ == '__main__':
    main()
