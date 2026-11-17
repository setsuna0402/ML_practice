# ChemistryPINN: Grackle-Based Primordial Chemistry Surrogate

ChemistryPINN is a proof-of-concept neural surrogate for the Grackle primordial six-species chemistry network. The project aims to replace repeated chemistry subcycling with a neural model while retaining information from the physical evolution equations.

The current workflow combines supervised fitting to Grackle trajectories with a soft initial-condition loss, a frozen-coefficient species PDE loss, and an optional physical-space species loss.

The present model is best described as a **semi-physics-informed / frozen-coefficient PINN**: the neural network predicts the chemical state, while the reaction coefficients used by the PDE residual are taken from the reference Grackle trajectory.

Implementation history is documented separately in:

- `PINN_v2_v3_v4_comparison.md`
- `PINN_v5_v6_v7_v8_comparison.md`

---

## 1. Physical problem

The model follows primordial hydrogen and helium chemistry with six species:

```text
HI
HII
HeI
HeII
HeIII
e-
```

Schematically,

\[
{\rm HI} \leftrightarrow {\rm HII}+e^-,
\]

\[
{\rm HeI} \leftrightarrow {\rm HeII}+e^-,
\]

\[
{\rm HeII} \leftrightarrow {\rm HeIII}+e^-.
\]

The chemical state evolves according to coupled rate equations,

\[
\frac{d\mathbf{X}}{dt}=F(\mathbf{X},T,\rho,\Gamma,\ldots),
\]

with thermal evolution represented by the specific internal energy,

\[
\frac{du}{dt}=\mathcal{H}-\mathcal{C}.
\]

---

## 2. Neural-network inputs and outputs

The network takes 12 inputs:

```text
time
density
HI0
HeI0
HeII0
u0
Gamma_HI
Gamma_HeI
Gamma_HeII
pi_HI
pi_HeI
pi_HeII
```

The initial-state quantities are the relaxed \(t=0\) state associated with each trajectory.

The model predicts four independent outputs:

```text
HI_fraction
HeI_fraction
HeII_fraction
internal_energy
```

The remaining ion fractions are reconstructed from conservation:

\[
{\rm HII}=1-{\rm HI},
\]

\[
{\rm HeIII}=1-{\rm HeI}-{\rm HeII}.
\]

Electron density is reconstructed from the NN-predicted ionisation state:

\[
e=\rho_H\,{\rm HII}+\frac14\rho_{\rm He}\,{\rm HeII}+\frac12\rho_{\rm He}\,{\rm HeIII}.
\]

---

## 3. Frozen-coefficient chemistry loss

The current PINN species residual uses Grackle reaction coefficients \(k_1,\ldots,k_6\) evaluated on the reference trajectory.

Hydrogen:

\[
\frac{d{\rm HI}}{dt}=-(k_1e+\Gamma_{\rm HI}){\rm HI}+k_2e\,{\rm HII}.
\]

Neutral helium:

\[
\frac{d{\rm HeI}}{dt}=-(k_3e+\Gamma_{\rm HeI}){\rm HeI}+k_4e\,{\rm HeII}.
\]

Singly ionised helium:

\[
\frac{d{\rm HeII}}{dt}=(k_3e+\Gamma_{\rm HeI}){\rm HeI}-[(k_4+k_5)e+\Gamma_{\rm HeII}]{\rm HeII}+k_6e\,{\rm HeIII}.
\]

The NN supplies the species fractions and reconstructed electron density. Grackle supplies the frozen \(k_1,\ldots,k_6\) values.

The present model is therefore not yet fully self-consistent: the PDE loss does not derive \(k_i(T)\) from the network-predicted thermal state.

---

## 4. Normalisation

Species fractions are floored at

\[
X_{\rm floor}=10^{-10}
\]

and transformed logarithmically:

\[
f=A\log_{10}X+C,
\]

with

\[
A=0.4,\qquad C=2.
\]

The inverse is

\[
X=10^{(f-C)/A}.
\]

Specific internal energy is normalized as

\[
u_{\rm norm}=\log_{10}(u/U_{\rm REF}).
\]

Positive dimensional inputs are normalized logarithmically relative to reference values defined in `config.py`. Time is kept as the trajectory time coordinate.

---

## 5. Training objective

The current objective is conceptually

\[
L_{\rm total}=L_{\rm value}+\lambda_{\rm IC}L_{\rm IC}+\lambda_{\rm PDE}L_{\rm PDE}+\lambda_{\rm phys}L_{\rm phys}.
\]

### Normalized value loss

`L_value` is the supervised MSE in normalized space for:

```text
HI
HeI
HeII
u
```

### Soft initial-condition loss

The \(t=0\) samples are already included in the ordinary supervised value loss. The soft IC term adds extra weight to those samples instead of enforcing the initial condition through the architecture.

### Species PDE loss

The PDE term uses HI, HeI, and HeII. Time derivatives are obtained with a time-direction Jacobian-vector product using `torch.func.jvp`.

For

\[
f=A\log_{10}X+C,
\]

the physical derivative is

\[
\frac{dX}{dt}=\frac{\ln10}{A}X\frac{df}{dt}.
\]

The residual is then

\[
R_X=\frac{dX}{dt}-RHS_X.
\]

The current formulation uses raw physical-fraction residuals rather than species-dependent reference-rate division.

### Physical-space species loss

The current training pipeline can also compare predicted and target physical fractions directly:

\[
L_{\rm phys}=L_{{\rm HI},phys}+L_{{\rm HeI},phys}+L_{{\rm HeII},phys}.
\]

Internal energy is not included in this physical-fraction term.

---

## 6. Grackle trajectory generation

The data backend:

1. samples physical parameters;
2. constructs a Grackle fluid container;
3. optionally relaxes the initial chemistry at fixed initial temperature;
4. applies the external photoionisation/photoheating parameters;
5. evolves the chemistry with adaptive Grackle timesteps;
6. interpolates the trajectory onto a fixed value grid;
7. constructs PDE collocation points;
8. interpolates \(k_1,\ldots,k_6\) to those points.

The relaxed state defines `HI0`, `HeI0`, `HeII0`, and `u0`.

Temperature is required internally to obtain the Grackle reaction coefficients, but it is not one of the four NN targets.

---

## 7. Time sampling

The current data pipeline supports piecewise-uniform sampling to resolve fast early-time evolution more densely.

A representative setup is:

```python
INTERPOLATION_KWARGS = {
    "n_times": 160,
    "spacing": "piecewise-uniform",
    "method": "pchip",
    "split_time": 0.05,
    "n_early": 32,
}
```

The rule is

```text
[start_time, split_time) : n_early points
[split_time, final_time] : n_times - n_early points
```

Exact values are experiment configuration rather than part of the model definition.

---

## 8. HDF5 dataset structure

Precomputed training and validation data use:

```text
/initial_condition
/value
/pde
/meta
```

### `/initial_condition`

One value per trajectory:

```text
total_density
HI_fraction
HeI_fraction
HeII_fraction
internal_energy
Gamma_HI
Gamma_HeI
Gamma_HeII
pi_HI
pi_HeI
pi_HeII
```

### `/value`

```text
time
HI_fraction
HeI_fraction
HeII_fraction
internal_energy
```

### `/pde`

```text
time
k1
k2
k3
k4
k5
k6
```

with

```text
k1 / k2 : HI   <-> HII
k3 / k4 : HeI  <-> HeII
k5 / k6 : HeII <-> HeIII
```

### `/meta`

Metadata includes the seed, trajectory count, point counts, interpolation method, sampling type, and piecewise-sampling parameters when relevant.

---

## 9. Core files

```text
config.py
    Central experiment configuration.

normalisation.py
    Input/output normalization and inverse transforms.

pinn_model.py
    Neural-network architectures.

grackle_data.py
    Grackle trajectory generation, interpolation, array construction,
    and HDF5 I/O.

initialise_grackle_fluid.py
    FluidContainer setup and optional chemistry relaxation.

grackle_timestep.py
    Adaptive chemistry timestep and reaction-rate handling.

precompute_grackle_data.py
    Generates precomputed HDF5 datasets.

combine_precomputed_hdf5_data.py
    Current utility for combining multiple precomputed HDF5 datasets.
```

Older dataset-combination scripts such as `combine_precomputed_data.py` and `merge_precomputed_hdf5.py` are legacy utilities.

---

## 10. Training scripts

Historical main trainers:

```text
train_pinn_v2.py
train_pinn_v3.py
train_pinn_v4.py
train_pinn_v5.py
train_pinn_v6.py
train_pinn_v7.py
train_pinn_v8.py
```

Early PDE-formulation changes are described in `PINN_v2_v3_v4_comparison.md`.

Later implementation changes are described in `PINN_v5_v6_v7_v8_comparison.md`.

The current main training path is:

```text
train_pinn_v8.py
```

For continuation or fine-tuning from a v8 checkpoint:

```text
train_pinn_v8_resume.py
```

---

## 11. Current large-dataset training flow

The current v8 path loads and normalizes the training tensors once and keeps them on the selected compute device.

Instead of a `DataLoader` for the main value dataset, each epoch creates one random permutation and slices it into minibatches with device-side indexing.

```text
precomputed HDF5
      |
      v
load + normalize once
      |
      v
keep tensors on device
      |
      v
one randperm per epoch
      |
      v
index_select minibatches
```

Each value sample is used once per epoch without replacement.

The PDE data are kept separately and sampled independently with their own batch size.

---

## 12. Validation and analysis

A fixed, independent precomputed validation HDF5 file is recommended.

### `analyse_validation.py`

Current general-purpose validation tool. It performs batched inference first and then produces analysis from the in-memory predictions.

Typical functions include:

- trajectory plots;
- PINN-minus-Grackle residual plots;
- residual statistics;
- absolute-residual histograms;
- physical or normalized analysis;
- statistics-only mode.

This supersedes most older per-trajectory analysis scripts.

### `calculate_relative_error.py`

Computes relative errors at the original precomputed validation times and reports:

```text
mean
median
std
p90
p95
p99
max
```

It also reports the PINN value, Grackle value, absolute error, trajectory index, time index, and time associated with the maximum relative error.

For physical HI, HeI, and HeII, Grackle target values below the model floor are first treated as

\[
10^{-10}
\]

before the relative error is calculated.

### `save_model_trajectory_simple.py`

Exports a selected model trajectory for lightweight checkpoint/model comparisons.

---

## 13. Legacy and diagnostic analysis scripts

Older or specialized analysis utilities include:

```text
HI_fraction_plot.py
calculate_value_and_pde_residual.py
calculate_value_and_pde_residual_dense.py
calculate_value_residual_geomspace.py
calculate_value_residual_precomputed_times.py
calculate_value_residual_precomputed_times_v7.py
visualise_validation_dense.py
visualise_validation_dense_v7.py
```

Physics/debugging utilities include:

```text
check_training_derivatives.py
check_training_pde_terms_heii.py
check_training_pde_terms_rhs.py
check_training_physical_residual.py
```

---

## 14. Typical workflow

```text
1. Configure the experiment in config.py

2. Generate one or more datasets
       python precompute_grackle_data.py

3. Combine batches when required
       python combine_precomputed_hdf5_data.py ...

4. Keep a separate fixed validation HDF5 dataset

5. Train
       python train_pinn_v8.py

6. Resume / fine-tune if required
       python train_pinn_v8_resume.py ...

7. Analyse validation behaviour
       python analyse_validation.py ...

8. Quantify relative errors
       python calculate_relative_error.py ...
```

---

## 15. Current limitations

The present solver is not yet a fully autonomous physical chemistry solver.

Important limitations are:

- \(k_1,\ldots,k_6\) are frozen from Grackle reference trajectories in the PDE loss;
- the energy equation is not yet included as a PINN differential residual;
- the physical-space loss currently targets species fractions rather than internal energy;
- accuracy outside the sampled parameter domain is not guaranteed.

A natural future extension is to evaluate the reaction coefficients self-consistently from the NN-predicted thermal state and eventually include the thermal evolution equation in the physics loss.

---

## 16. Documentation map

```text
README_ChemistryPINN.md
    Big picture: physics, model I/O, normalization, dataset format,
    training concept, current workflow, and current analysis tools.

PINN_v2_v3_v4_comparison.md
    Detailed comparison of the early PDE-residual formulations.

PINN_v5_v6_v7_v8_comparison.md
    Detailed implementation history from JVP/piecewise sampling through
    soft IC, residual architecture, and device-resident physical-loss training.
```
