"""Plot raw Grackle adaptive trajectories generated in IC Step 1.

Example:
  python plot_ic_source_trajectories.py -I ic_source_trajectories.h5 --trajectory-index 0
  python plot_ic_source_trajectories.py -I ic_source_trajectories.h5 --trajectory-index 12 -O trajectory_12.png
"""
import argparse
from pathlib import Path
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIELDS = ('time','dt','density','temperature','internal_energy',
          'HI_frac','HII_frac','HeI_frac','HeII_frac','HeIII_frac')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-I','--input',type=Path,default=Path('ic_source_trajectories_test_1000.h5'))
    p.add_argument('--trajectory-index',type=int,default=0)
    p.add_argument('-O','--output',type=Path,default='test.png')
    p.add_argument('--time-scale',choices=('linear','log'),default='linear')
    args = p.parse_args()

    key = f'{args.trajectory_index:08d}'
    with h5py.File(args.input,'r') as h5:
        if 'trajectories' not in h5 or key not in h5['trajectories']:
            raise KeyError(f'Trajectory {key} not found; available IDs: {list(h5.get("trajectories",{}).keys())[:12]}')
        group = h5['trajectories'][key]
        state = group['state']
        arrays = {field: np.asarray(state[field][:], dtype=float) for field in FIELDS}
        source = dict(group['source_parameters'].attrs)
        metadata = dict(h5.attrs)

    t = arrays['time']
    if t.size == 0:
        raise ValueError(f'Empty trajectory: {key}')
    if args.time_scale == 'log' and not np.any(t > 0):
        raise ValueError('Logarithmic time scale needs at least one positive time')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axH, axHe, axT, axU = axes.flat
    for name, label in [('HI_frac','HI'), ('HII_frac','HII')]:
        axH.plot(t, np.maximum(arrays[name],1e-30), label=label)
    axH.set_yscale('log'); axH.set_ylabel('Hydrogen fractions'); axH.legend()
    for name, label in [('HeI_frac','HeI'),('HeII_frac','HeII'),('HeIII_frac','HeIII')]:
        axHe.plot(t, np.maximum(arrays[name],1e-30), label=label)
    axHe.set_yscale('log'); axHe.set_ylabel('Helium fractions'); axHe.legend()
    axT.plot(t, arrays['temperature']); axT.set_ylabel('Temperature [K]')
    axU.plot(t, arrays['internal_energy']); axU.set_ylabel('Internal energy [erg/g]')
    for ax in axes.flat:
        ax.set_xlabel('Time [Myr]')
        ax.grid(True, which='both', alpha=0.25)
        if args.time_scale == 'log':
            ax.set_xscale('symlog', linthresh=max(float(t[t>0].min()) if np.any(t>0) else 1e-12, 1e-12))
    fig.suptitle(f'Step 1 raw Grackle trajectory {args.trajectory_index} ({len(t)} adaptive points)')
    output = args.output or Path(f'ic_source_trajectory_{args.trajectory_index:08d}.png')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    print(f'Trajectory: {key}')
    print(f'Adaptive points: {len(t)}')
    print(f'Time span: {t[0]:.8g} to {t[-1]:.8g} Myr')
    print(f'Temperature range: {arrays["temperature"].min():.8g} to {arrays["temperature"].max():.8g} K')
    print('Fraction ranges:')
    for field in ['HI_frac','HII_frac','HeI_frac','HeII_frac','HeIII_frac']:
        v=arrays[field]
        print(f'  {field}: {v.min():.8e} to {v.max():.8e}')
    print('Original source parameters:')
    for name,val in sorted(source.items()):
        print(f'  {name}: {float(val):.8g}')
    print(f'Plot saved: {output}')

if __name__=='__main__':
    main()

