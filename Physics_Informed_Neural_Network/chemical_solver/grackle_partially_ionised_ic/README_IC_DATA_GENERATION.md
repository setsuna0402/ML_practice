# ChemistryPINN: Initial-Condition Sampling and Grackle Dataset Generation

> **Implementation note.** This document describes the code in `ChemistryPINN_ionised_ic_update` (December 2026), specifically `config.py`, `precompute_grackle_data.py`, `grackle_data.py`, and `initialise_grackle_fluid.py`. It documents **what the code does**, not an idealised alternative workflow. Both `neutral` and `ionised` modes are covered.

## 1. Overview

The precomputation pipeline generates trajectories of non-equilibrium primordial H/He chemistry using Grackle, then samples each adaptive-time trajectory onto a fixed grid suitable for supervised training and frozen-coefficient PINN residuals.

```text
config.py
  |  ranges, initial_condition_mode, trajectory settings,
  |  interpolation settings, random seed, output file
  v
precompute_grackle_data.py
  |  generate_precomputed_dataset(...)
  v
grackle_data.generate_parameter_sets(...)
  |  random log-uniform OR log-space Latin hypercube sampling
  |  neutral: 8 sampled coordinates
  |  ionised: 11 sampled coordinates
  v
grackle_data.generate_grackle_trajectory(...)
  |  build_chemistry()
  |  neutral -> initialise_fluid_container_neutral() -> optional relaxation
  |  ionised -> initialise_fluid_container_ionised() -> NO relaxation
  |  apply external ionisation/heating fields
  |  evolve Grackle on adaptive timesteps
  |  record original (nonuniform-time) trajectory and k1...k6
  +-------------------------------+
  |                               |
  v                               v
Value grid                     PDE grid (if enabled)
  |  interpolate_trajectory()       |  time midpoints between value samples
  |  fixed time sampling           |  interpolate_trajectory_at_times()
  |  interpolate raw Grackle       |  from the ORIGINAL adaptive trajectory
  |  state/coefficients            |  obtain frozen k1...k6
  v                               v
(value time, species, u)        (PDE time, k1...k6)
  +---------------+---------------+
                  v
           HDF5 output
  /initial_condition  /value  /pde  /meta
```

**Important distinction:** `neutral` and `ionised` refer to the *initialisation procedure*. After `t=0`, both modes evolve using the same Grackle chemistry, the same timestep algorithm and the same sampling/interpolation/output code.

## 2. Entry point and configuration

Run:

```bash
python precompute_grackle_data.py
```

The driver reads the following settings from `config.py`:

| Setting | Value in supplied code | Purpose |
|---|---|---|
| `INITIAL_CONDITION_MODE` | `"neutral"` | `"neutral"` or `"ionised"` |
| `PRECOMPUTE_N_TRAJECTORIES` | `80000` | Number of independent trajectories |
| `PRECOMPUTE_SEED` | `558644` | Sampling seed |
| `PRECOMPUTED_DATA_FILE` | `grackle_relaxed_piecewise_lhs_training_data_80000_e+f+g+h.h5` | Output HDF5 path |
| `SAMPLING_METHOD` | `"lhs"` (defined **in the driver**) | `"lhs"` or `"random"` |
| `INCLUDE_PDE` | `True` (defined **in the driver**) | Whether midpoint PDE data is generated |
| `INTERPOLATION_KWARGS` | See Section 6 | Target time grid and interpolation method |
| `TRAJECTORY_KWARGS` | See Section 5 | Grackle integration and neutral relaxation settings |

The driver calls `generate_precomputed_dataset(..., sampler_kwargs={"initial_condition_mode": INITIAL_CONDITION_MODE}, ...)`. The public functions also default to `neutral` when no new mode argument is provided; new configuration keys are therefore opt-in for legacy callers.

**File-naming caution:** `PRECOMPUTED_DATA_FILE` is not automatically renamed when switching to `ionised`. Change the output filename yourself before generating a new dataset, otherwise an existing HDF5 file can be overwritten (the writer uses HDF5 mode `"w"`).

## 3. Parameter sampling

### 3.1 Common sampled parameters (8D)

Both modes sample these **eight independent coordinates**. The values below are the current `SAMPLER_RANGES` in `config.py`, not hard-coded physical constraints:

| Sampled parameter | Range | Meaning / unit |
|---|---|---|
| `density` | `1e-2` to `1e2` | Grackle code density |
| `temperature` | `1e2` to `5e3` | Initial temperature [K] |
| `Gamma_HI` | `1e-15` to `1e-11` | HI photoionisation rate [s^-1 per absorbing atom] |
| `Gamma_HeI` | `1e-15` to `1e-11` | HeI photoionisation rate [s^-1 per absorbing atom] |
| `Gamma_HeII` | `1e-17` to `1e-12` | HeII photoionisation rate [s^-1 per absorbing atom] |
| `pi_HI` | `1e-14` to `1e-10` | HI photoheating rate [eV s^-1 per absorbing atom] |
| `pi_HeI` | `1e-14` to `1e-10` | HeI photoheating rate [eV s^-1 per absorbing atom] |
| `pi_HeII` | `1e-14` to `1e-12` | HeII photoheating rate [eV s^-1 per absorbing atom] |

Here the six radiation parameters are sampled **independently**: the code does **not** derive them from a common incident radiation spectrum or impose a spectral-consistency relationship between `Gamma_*` and `pi_*`. This is intentional for a broadly sampled numerical-solver training domain.

### 3.2 `sampling_method="random"`: independent log-uniform

For each parameter with a positive range `(low, high)`, draw

\[
z\sim\mathcal U(\log_{10}\mathrm{low},\log_{10}\mathrm{high}),\qquad x=10^z.
\]

`sample_parameter_set()` draws the eight common parameters in the order shown above. In `ionised` mode it then draws the three initial ionisation fractions; the original eight-draw order is preserved for neutral compatibility.

### 3.3 `sampling_method="lhs"`: Latin hypercube in log space

`generate_parameter_sets()` uses `scipy.stats.qmc.LatinHypercube` with:

- `d=8` for `neutral`;
- `d=11` for `ionised`.

For each unit-hypercube coordinate `s` in `[0,1)`, the physical sample is

\[
x=10^{\log_{10}(\mathrm{low})+s\,[\log_{10}(\mathrm{high})-\log_{10}(\mathrm{low})]}.
\]

Thus every parameter, **including density, temperature, ionisation rates, heating rates and (in ionised mode) initial ionisation fractions**, is sampled in `log10` space. LHS stratifies each coordinate across the full sample collection; it is not a regular Cartesian grid and does not guarantee a specific distribution of *derived* quantities such as internal energy.

### 3.4 Extra initial ionisation coordinates in `ionised` mode (3D)

The code samples the **ionised** fractions independently, then derives the fractions required by the initializer:

| Directly sampled | Current range | Derived species fraction |
|---|---|---|
| `HII_fraction_initial` | `1e-10` to `1e-3` | `HI_fraction = 1 - HII_fraction_initial` |
| `HeII_fraction_initial` | `1e-10` to `1e-3` | `HeII_fraction = HeII_fraction_initial` |
| `HeIII_fraction_initial` | `1e-10` to `1e-3` | `HeI_fraction = 1 - HeII_fraction_initial - HeIII_fraction_initial` |

Validation requires `max(HII)<=1` and `max(HeII)+max(HeIII)<=1`. These are **fractions of the respective element**, not mass fractions of the entire gas: `HI + HII = 1` and `HeI + HeII + HeIII = 1` within each elemental pool.

There is no initial ionisation-fraction sampling in `neutral` mode: its initial species abundances are set by the neutral initializer and may subsequently change during optional relaxation.

## 4. Fluid-container initialisation

Both modes create a one-cell Grackle `FluidContainer` after `build_chemistry()` sets up primordial chemistry (`primordial_chemistry=1`), non-cosmological units, RT fields, and radiative cooling/heating. Grackle is configured with `Gamma=5/3`, external radiation rates and no built-in UV background.

### 4.1 Neutral mode

`generate_grackle_trajectory()` calls:

```python
fc = initialise_fluid_container_neutral(
    chem, density, temperature,
    relaxation=relaxation,
    relax_fraction=relax_fraction,
    tolerance=tolerance,
    max_iterations=max_iterations,
    flag_debug=flag_debug,
)
```

The initializer first sets a nearly neutral state, using `tiny_number=1e-10`:

- `HI = 1 - tiny_number`, `HII = tiny_number`;
- `HeI = 1 - 2*tiny_number`, `HeII = tiny_number`, `HeIII = tiny_number`;
- similarly tiny ionised deuterium, and tiny metal/dust contributions.

It uses Grackle's `HydrogenFractionByMass` to turn elemental fractions into species **mass densities**, and reconstructs electron density as:

```python
e_density = HII_density + HeII_density / 4.0 + HeIII_density / 2.0
```

It calculates mean molecular weight with `fc.calculate_mean_molecular_weight()` and obtains code-unit internal energy from the specified temperature:

\[
u_{\mathrm{code}}=\frac{T}{T_{\mathrm{unit}}\,\mu\,(\gamma-1)}.
\]

**Optional neutral relaxation.** In the current `config.py`, `TRAJECTORY_KWARGS["relaxation"] = True`. The neutral initializer temporarily sets `with_radiative_cooling=0`, repeatedly selects

\[
\Delta t_{\mathrm{relax}}=\mathrm{relax\_fraction}\,|t_{\mathrm{cool}}|,
\]

calls `fc.solve_chemistry(dt)`, recalculates mean molecular weight and **resets internal energy to maintain the requested temperature**, then checks relative changes in density fields until the tolerance is met or the iteration cap is reached. Current settings: `relax_fraction=0.01`, `tolerance=0.01`, `max_iterations=10000`. The original `with_radiative_cooling` setting is restored afterward.

**Sequence matters:** this relaxation takes place **before** `_set_radiation_fields()` applies the sampled external `Gamma_*` and `pi_*` rates. Therefore it is not a relaxation to equilibrium under the newly sampled radiation field. The recorded `t=0` fractions are the actual **post-relaxation** fractions, not necessarily the initial `1e-10` fractions.

When `relaxation=False`, neutral mode keeps the nearly neutral state and skips this loop.

### 4.2 Ionised mode

`generate_grackle_trajectory()` calls:

```python
fc = initialise_fluid_container_ionised(
    chem, density, temperature,
    HI_fraction=HI_fraction,
    HeI_fraction=HeI_fraction,
    HeII_fraction=HeII_fraction,
)
```

It validates the specified fractions and derives `HII = 1 - HI`, `HeIII = 1 - HeI - HeII`. The initializer applies a `1e-10` floor to each hydrogen/helium state and then renormalises the respective elemental fractions to conserve the elemental totals. Consequently, a requested value may differ by a tiny amount from the actual initial value; the **actual** `t=0` value is what is recorded in the dataset.

As in neutral mode it converts elemental fractions to Grackle mass densities, computes `e_density` using the corrected helium number weighting, calculates mean molecular weight and derives initial internal energy from the requested temperature.

**There is no chemistry relaxation in ionised mode.** This remains true even if the caller passes `relaxation=True`; those neutral-relaxation arguments are not forwarded to `initialise_fluid_container_ionised()`.

### 4.3 Common internal energy and electron-density handling

Both modes use

\[
\rho_{e,\mathrm{Grackle}}=\rho_{\mathrm{HII}}+\frac{\rho_{\mathrm{HeII}}}{4}+\frac{\rho_{\mathrm{HeIII}}}{2}.
\]

This expresses electron abundance in hydrogen-mass-equivalent density units, accounting for helium nuclei of approximately four hydrogen masses.

`_current_state()` records internal energy after converting from Grackle code units via `chem.velocity_units**2`; the HDF5 `internal_energy` field therefore holds physical specific energy in **erg/g**, not the dimensionless Grackle `fc["internal_energy"]` value.

## 5. Radiation fields and adaptive Grackle evolution

After initialisation, `_set_radiation_fields()` applies the sampled external parameters:

- `RT_HI_ionization_rate`, `RT_HeI_ionization_rate`, `RT_HeII_ionization_rate` = physical `Gamma_*` multiplied by `chem.time_units` (Grackle code-time rates).
- `RT_heating_rate` = species-weighted heating, expressed in erg s^-1 per HI atom. The code implements:

\[
\mathrm{RT\_heating\_rate}
=\frac{\rho_{\mathrm{HI}}\pi_{\mathrm{HI}}+\tfrac14\rho_{\mathrm{HeI}}\pi_{\mathrm{HeI}}+\tfrac14\rho_{\mathrm{HeII}}\pi_{\mathrm{HeII}}}{\rho_{\mathrm{HI}}}\,C_{\mathrm{eV\rightarrow erg}},
\]

where `C_eV→erg = 1.602176634e-12`. The heating field is recalculated after **every** chemistry step because the species densities (and denominator) change.

**Adaptive time-stepping** uses:

1. Initial timestep: `get_HII_timestep(fc, max_change=initial_max_change_HII)` capped by `max_timestep` and remaining `final_time`.
2. Advance with `fc.solve_chemistry(dt)`.
3. Refresh photoheating, temperature and cooling time.
4. Choose each subsequent timestep as

\[
\Delta t=\min\bigl(\Delta t_{\rm HII},\ \mathrm{cooling\_fraction}\,|t_{\rm cooling}|,\ \mathrm{max\_timestep},\ t_{\rm final}-t\bigr).
\]

Current values in `TRAJECTORY_KWARGS`:

| Setting | Current value |
|---|---:|
| `final_time` | `1.0` (code time, Myr) |
| `initial_max_change_HII` | `1e-3` |
| `max_change_HII` | `1e-3` |
| `cooling_fraction` | `1e-3` |
| `max_timestep` | `1e-2` (code time, Myr) |

The recorded *raw adaptive trajectory* contains `time`, `dt`, density, temperature, specific internal energy, all five H/He fractions, the ionisation fields, aggregate `Heating_rate`, and reaction coefficients `k1` through `k6`. It also stores constant per-species input heating parameters `pi_*` as trajectory-length arrays.

At each recorded state, `get_primordial_reaction_rates(fc)` computes `k1...k6` at the **Grackle reference state/temperature**. These are later used as frozen coefficients in PINN chemistry residuals. Grackle evolves the state numerically; **no derivative of the reference trajectory is computed or stored for PDE training**.

## 6. Interpolation and time sampling

Grackle emits **variable-length, nonuniform-time** trajectories due to adaptive timesteps. The precomputation pipeline resamples each trajectory independently to ensure fixed array shapes.

### 6.1 Value grid: piecewise-uniform time + PCHIP

Current `INTERPOLATION_KWARGS`:

```python
INTERPOLATION_KWARGS = {
    "n_times": 160,
    "spacing": "piecewise-uniform",
    "method": "pchip",
    "split_time": 0.05,
    "n_early": 32,
}
```

`interpolate_trajectory()` generates **160 time samples**:

- **Early interval**: 32 uniformly spaced points in `[0, 0.05)` Myr, including `t=0`, excluding `t=0.05`.
- **Late interval**: 128 uniformly spaced points in `[0.05, 1.0]` Myr, including both endpoints.

Thus `t=0.05` is part of the late grid and the final time is included. Within each segment:

\[
\Delta t_{\rm early}=0.05/32=0.0015625\ \mathrm{Myr},\qquad
\Delta t_{\rm late}=(1.0-0.05)/(128-1)\approx0.00748\ \mathrm{Myr}.
\]

All raw trajectory arrays whose length matches the adaptive time array are interpolated on the selected time grid using `scipy.interpolate.PchipInterpolator` (piecewise cubic Hermite interpolation, chosen for shape preservation). This includes the target fractions and internal energy; the code also interpolates recorded rate fields and auxiliary arrays where applicable. The time array is then replaced with the exact target grid.

**Two independent choices:** `spacing` controls **where** time samples are placed; `method` controls **how** values are interpolated between raw times.

The helper also supports:

| `spacing` | Time grid |
|---|---|
| `uniform` | `np.linspace(t_start, t_final, n_times)` |
| `log-uniform` | initial time followed by logarithmically spaced positive times; `log_start_time` optional |
| `piecewise-uniform` | early `[t_start, split_time)` + late `[split_time, t_final]` |

And supports `method="linear"`, `"cubic"` (SciPy `CubicSpline`), or `"pchip"` (SciPy `PchipInterpolator`). The supplied driver uses **piecewise-uniform + PCHIP**, not logarithmic time sampling.

### 6.2 PDE grid: midpoint collocation + interpolation from *raw* Grackle data

When `INCLUDE_PDE=True`, the program creates a **staggered** collocation point between every pair of neighbouring value times:

\[
t^{\rm PDE}_j=\frac{t^{\rm value}_j+t^{\rm value}_{j+1}}2,
\qquad j=0,\ldots,158.
\]

There are therefore **159 PDE points per trajectory** for the current 160-point value grid.

`midpoint_pde_collocation_points(raw_data, value_times, method="pchip")` samples the **original adaptive Grackle trajectory**, *not* the already interpolated value trajectory, at those midpoint times. From this it extracts frozen `k1...k6` and builds the same 12-column model input features used for value training.

There is an important conditioning correction: although the helper initially constructs inputs from midpoint data, it explicitly replaces `HI0`, `HeI0`, `HeII0`, and `u0` with the **true raw `t=0` state**. PDE rows therefore refer to the same initial condition as value rows.

**No finite-difference or interpolated time derivative is saved.** The PINN computes its own time derivatives during training, while `k1...k6` come from interpolated Grackle reference coefficients.

If PDE generation is enabled, the code requires the fixed value-time grid (`interpolate=True`).

## 7. Final training arrays and HDF5 schema

For each selected value time the model input is:

```text
X (12 columns):
  [time, density, HI0, HeI0, HeII0, u0,
   Gamma_HI, Gamma_HeI, Gamma_HeII, pi_HI, pi_HeI, pi_HeII]

Y (4 columns):
  [HI(t), HeI(t), HeII(t), u(t)]
```

Here `HI0`, `HeI0`, `HeII0`, `u0` are **constant along one trajectory**, and are always taken from the actual initial Grackle state (after neutral relaxation, if enabled). `HII` and `HeIII` are implicit via conservation.

The HDF5 writer deliberately stores the invariant conditioning variables **once per trajectory** rather than duplicating them at every time sample.

```text
output.h5
├── initial_condition/             # 1D: [n_trajectories]
│   ├── total_density
│   ├── HI_fraction
│   ├── HeI_fraction
│   ├── HeII_fraction
│   ├── internal_energy
│   ├── Gamma_HI
│   ├── Gamma_HeI
│   ├── Gamma_HeII
│   ├── pi_HI
│   ├── pi_HeI
│   └── pi_HeII
├── value/                         # 2D: [n_trajectories, 160]
│   ├── time
│   ├── HI_fraction
│   ├── HeI_fraction
│   ├── HeII_fraction
│   └── internal_energy
├── pde/                           # 2D: [n_trajectories, 159]; optional
│   ├── time
│   ├── k1
│   ├── k2
│   ├── k3
│   ├── k4
│   ├── k5
│   └── k6
└── meta/                          # HDF5 attributes
    ├── seed
    ├── sampling_method
    ├── initial_condition_mode
    ├── n_trajectories
    ├── n_value_points_per_trajectory
    ├── initial_condition_names
    ├── value_names
    ├── value_spacing
    ├── interpolation_method
    ├── split_time
    ├── n_early
    ├── pde_sampling                 # only if INCLUDE_PDE=True
    ├── n_pde_points_per_trajectory  # only if INCLUDE_PDE=True
    └── pde_names                   # only if INCLUDE_PDE=True
```

Datasets use `float64` storage with GZIP compression and HDF5 shuffle filter. `load_precomputed_dataset()` reconstructs the flattened arrays by repeating the stored `/initial_condition` values over value and PDE time grids.

For `n_trajectories=N`, current array sizes are:

| Array | Shape |
|---|---|
| `X` | `(N * 160, 12)` |
| `Y` | `(N * 160, 4)` |
| `X_pde` | `(N * 159, 12)` |
| `PDE_aux` | `(N * 159, 6)` |

**No extra neural-network input dimension is introduced by ionised mode.** The difference is the *distribution of the initial fractions*, not the input/output schema.

## 8. Backward compatibility and practical checks

- With `INITIAL_CONDITION_MODE="neutral"`, parameter sampling remains 8D; the original neutral sampling order is retained. Explicit mode arguments are optional for the core functions.
- With `INITIAL_CONDITION_MODE="ionised"`, parameter sampling is 11D (the original eight quantities + three initial ionisation fractions). Ionised mode skips relaxation unconditionally.
- Both modes share the same chemistry solver, time integration, interpolation, HDF5 fields, and model input/target definitions.
- `e_density` is calculated using the corrected helium electron contribution in both initializers.
- The HDF5 metadata includes `initial_condition_mode`, **but does not currently store all eight/eleven sampling ranges or the full `TRAJECTORY_KWARGS`**. For strict provenance, archive the exact `config.py` and driver alongside the generated dataset.
- `interpolation` produces sampled values of the **reference numerical solution**; it does not replace or modify the underlying Grackle integration.
- The current implementation can produce physically unusual combinations of ionisation and photoheating rates because they are independently sampled. This is allowed by the sampling scheme but should be distinguished from spectrum-derived astrophysical models.
- It is worth checking extreme cases (very small neutral fractions, stiff steps, or rapid early-time changes) for numerical stability and adequate time resolution.

### Minimal smoke-test procedure

1. Choose a **new** `PRECOMPUTED_DATA_FILE` path and temporarily set `PRECOMPUTE_N_TRAJECTORIES` to a small value (e.g. 10).
2. Run once with `INITIAL_CONDITION_MODE="neutral"`, then once with `"ionised"` (separate output names).
3. Confirm each `/value/time` row starts at 0, ends at 1.0 and has 160 strictly increasing samples; each `/pde/time` row has 159 midpoint samples.
4. Confirm `HI + HII = 1` and `HeI + HeII + HeIII = 1` from source fractions, and that `u(t)>0`.
5. For ionised mode, verify the recorded t=0 fractions match sampled requests up to the small floor/renormalisation adjustments; **no relaxation should have occurred**.
6. Inspect metadata and ensure the output filename, mode and seed correspond to the run.

**Testing scope:** This note is based on inspection of the provided source code. It does not claim an executed Grackle chemistry integration in this environment.
