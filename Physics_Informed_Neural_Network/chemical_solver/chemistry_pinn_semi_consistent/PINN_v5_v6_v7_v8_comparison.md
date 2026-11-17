# ChemistryPINN Implementation Evolution: v5, v6, v7, and v8

## Overview

This document records the main implementation changes from `train_pinn_v5.py` through `train_pinn_v8.py`.

Earlier PDE-formulation experiments are documented separately in:

```text
PINN_v2_v3_v4_comparison.md
```

The main progression is:

```text
v5
    JVP time derivatives
    + piecewise-uniform sampling
    + established physical-fraction PDE residual

        ↓

v6
    remove hard architectural IC
    + add soft IC loss

        ↓

v7
    replace plain MLP with residual network
    + keep the v6 training formulation

        ↓

v8
    device-resident large-dataset training
    + physical-space species loss
    + staged loss schedules
    + expanded validation/checkpointing
```

For the overall physical model and current workflow, see `README_ChemistryPINN.md`.

---

## 1. Shared formulation

All four versions use the same basic model interface.

### Inputs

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

### Outputs

```text
HI
HeI
HeII
u
```

with

\[
{\rm HII}=1-{\rm HI},
\]

\[
{\rm HeIII}=1-{\rm HeI}-{\rm HeII}.
\]

Species fractions use

\[
f=A\log_{10}X+C,
\]

with

\[
A=0.4,\qquad C=2,
\]

and a fraction floor of \(10^{-10}\).

The species residual is evaluated in physical fraction space. From

\[
f=A\log_{10}X+C,
\]

\[
\frac{dX}{dt}=\frac{\ln10}{A}X\frac{df}{dt}.
\]

The residual is

\[
R_X=\frac{dX}{dt}-RHS_X,
\]

and

\[
L_{\rm PDE}=MSE(R_{\rm HI})+MSE(R_{\rm HeI})+MSE(R_{\rm HeII}).
\]

No energy differential residual is included in these versions.

---

# v5

## 2. Main purpose

v5 consolidated the physical-fraction PDE formulation and introduced two practical improvements:

1. time derivatives via `torch.func.jvp`;
2. denser early-time sampling through piecewise-uniform interpolation.

The model still used the earlier `ChemistryPINN` hard-initial-condition architecture.

---

## 3. JVP time derivative

The model has 12 inputs but the chemistry PDE only needs the derivative with respect to time.

v5 uses a Jacobian-vector product with tangent

```text
(1, 0, 0, ..., 0)
```

so the derivatives of all model outputs with respect to time are obtained in one operation.

The normalized fraction derivative is then converted to the physical derivative with

\[
\frac{dX}{dt}=\frac{\ln10}{A}X\frac{df}{dt}.
\]

This avoids separate derivative calls for HI, HeI, and HeII.

---

## 4. Piecewise-uniform interpolation

The early chemical evolution can be substantially faster than the late-time evolution. A globally uniform value grid can therefore undersample the initial transient.

v5 introduced piecewise-uniform sampling. A representative early configuration was:

```python
INTERPOLATION_KWARGS = {
    "n_times": 128,
    "spacing": "piecewise-uniform",
    "method": "pchip",
    "split_time": 0.05,
    "n_early": 64,
}
```

with

```text
[start_time, split_time) : n_early points
[split_time, final_time] : n_times - n_early points
```

Later experiments changed the exact point counts while keeping the same mechanism.

The immediate motivation was to test whether the rapid early HeI/HeII evolution was under-resolved by the original uniform grid.

---

## 5. v5 PDE implementation

The frozen-coefficient residual uses:

```text
NN:
    HI
    HeI
    HeII
    HII = 1 - HI
    HeIII = 1 - HeI - HeII
    reconstructed electron density

Grackle:
    k1 ... k6

Model inputs:
    Gamma_HI
    Gamma_HeI
    Gamma_HeII
```

The residual is evaluated directly in physical fraction space.

Unlike the early v2 implementation, the later physical-fraction residual does not divide by fixed species-dependent `PDE_*_RATE_REF` values.

Gradient clipping remains enabled:

```python
MAX_GRAD_NORM = 1.0
```

---

## 6. v5 training data flow

v5 still uses conventional PyTorch `TensorDataset` / `DataLoader` training.

```text
HDF5
  |
  v
NumPy arrays
  |
  v
normalize
  |
  v
TensorDataset
  |
  v
DataLoader
  |
  v
batch.to(device)
  |
  v
model
```

The value and PDE datasets use separate loaders. The PDE iterator is cycled as required when the PDE loss is active.

---

# v6

## 7. Main purpose

The defining v6 change is:

> Replace the hard architectural initial condition with a soft IC loss.

The chemistry/PDE formulation is otherwise inherited from v5.

---

## 8. Soft IC motivation

A hard initial-condition architecture guarantees the exact \(t=0\) value through the network form itself, but it also constrains the representation away from \(t=0\).

v6 separates network representation from initial-condition enforcement by using an unconstrained model and an explicitly weighted IC loss.

---

## 9. Soft IC implementation

The \(t=0\) samples remain part of the ordinary supervised dataset, so they already contribute through \(L_{\rm value}\).

v6 identifies the initial-time rows and adds an extra term:

```python
initial_mask = input_batch[:, 0] == 0.0

ic_loss = MSE(
    prediction[initial_mask],
    target[initial_mask],
)

loss = value_loss + lambda_PDE * pde_loss + lambda_IC * ic_loss
```

Therefore the effective normalized-space weight of a \(t=0\) value sample is approximately

\[
1+\lambda_{\rm IC}.
\]

For example, `IC_LOSS_WEIGHT = 5.0` gives an effective value-space weight of about six. The exact weight is an experiment setting rather than part of the definition of v6.

---

## 10. v6 bookkeeping

v6 records the IC term separately from the ordinary value and PDE terms, allowing the raw IC error and the IC weighting to be inspected independently.

Typical history fields include:

```text
train_value
train_pde
train_ic
pde_weight
ic_weight
train_total
validation_value
```

---

# v7

## 11. Main purpose

v7 changes the neural architecture while intentionally keeping the v6 training logic largely unchanged.

The defining change is:

> plain feed-forward network -> residual network

This makes v7 primarily an architecture experiment rather than a simultaneous change in the physics loss.

---

## 12. Residual block

The current residual block is:

```python
class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.activation = nn.Tanh()

    def forward(self, x):
        return self.activation(x + self.net(x))
```

Mathematically,

\[
h_{n+1}=\tanh[h_n+F_n(h_n)].
\]

A typical model is

```python
ChemistryPINN_residual(
    input_dim=12,
    output_dim=4,
    hidden_dim=64,
    n_blocks=...
)
```

with the number of residual blocks controlled by configuration.

---

## 13. What remains unchanged in v7

v7 retains:

- normalized supervised value loss;
- soft IC loss;
- frozen \(k_1,\ldots,k_6\) PDE loss;
- JVP time derivative;
- physical-fraction PDE residual;
- gradient clipping;
- precomputed HDF5 data;
- DataLoader-based value and PDE training.

This allows v6-v7 differences to be interpreted mainly as architecture effects.

---

## 14. v7 checkpointing and resume

Later v7 checkpoints contain more than a bare `state_dict`, including:

```text
epoch
model_state_dict
optimizer_state_dict
scheduler_state_dict
best_validation_loss
loss_history
```

Historical continuation scripts include:

```text
train_pinn_v7_resume.py
train_pinn_v7_resume_phy.py
```

The main development path later moved to v8.

---

# v8

## 15. Main purpose

v8 is aimed at large-dataset training and physical-space refinement.

Its main changes are:

1. keep normalized training tensors directly on the compute device;
2. remove the ordinary `DataLoader` path for the main value dataset;
3. use device-side random indexing for minibatches;
4. keep PDE data on device;
5. add a physical-space species loss;
6. support staged activation/warm-up of PDE and physical losses;
7. expand validation and checkpoint bookkeeping.

The underlying chemistry equations are not fundamentally replaced.

---

## 16. Large-dataset motivation

A representative current training set contains

\[
80,000
\]

trajectories with

\[
160
\]

value points each:

\[
80,000\times160=12.8\ {\rm million}
\]

supervised rows.

At this scale, repeatedly transferring minibatches from CPU to the accelerator becomes avoidable overhead if the normalized dataset fits on the compute device.

---

## 17. Device-resident value training

v8 loads and normalizes the precomputed value data once and keeps the tensors on device.

At the beginning of each epoch, one random permutation is generated:

```python
value_permutation = device_randperm(n_train, device)
```

Batches are taken with device-side indexing:

```python
indices = value_permutation[start:stop]
input_batch = X_train.index_select(0, indices)
target_batch = Y_train.index_select(0, indices)
```

This gives:

- one shuffle per epoch;
- no replacement within the epoch;
- every value row used exactly once;
- no per-batch `.to(device)` for the main value dataset.

---

## 18. PDE batching in v8

The PDE dataset is also loaded once and kept on device.

It is sampled independently through a device-side batch cycler. When the PDE term is active, one PDE minibatch is paired with each value update.

The PDE batch size is independent of the value batch size, which is useful because JVP-based PINN evaluation is significantly more expensive per sample than ordinary supervised inference.

---

## 19. Physical-space species loss

v8 adds a direct loss on denormalized species fractions:

\[
L_{\rm phys}=MSE({\rm HI}_{NN},{\rm HI}_{target})+MSE({\rm HeI}_{NN},{\rm HeI}_{target})+MSE({\rm HeII}_{NN},{\rm HeII}_{target}).
\]

Only HI, HeI, and HeII are used in this term. Internal energy is not included.

The inverse transform remains inside the PyTorch computational graph so that the physical-space loss can backpropagate to the normalized model outputs.

The v8 objective is therefore

\[
L_{\rm total}=L_{\rm value}+\lambda_{\rm IC}L_{\rm IC}+\lambda_{\rm PDE}L_{\rm PDE}+\lambda_{\rm phys}L_{\rm phys}.
\]

---

## 20. Independent loss schedules

v8 exposes separate controls for the major auxiliary terms, conceptually:

```python
IC_LOSS_ENABLED
IC_LOSS_WEIGHT

PDE_ENABLED
PDE_LOSS_WEIGHT
PDE_START_EPOCH
PDE_WEIGHT_WARMUP_EPOCHS

PHYSICAL_LOSS_ENABLED
PHYSICAL_LOSS_WEIGHT
PHYSICAL_LOSS_START_EPOCH
PHYSICAL_LOSS_WARMUP_EPOCHS
```

This supports staged training such as:

```text
early:
    normalized value + IC

then:
    gradually introduce PDE

later:
    gradually introduce physical-space loss
```

Exact start epochs and weights are experiment settings rather than fixed properties of v8.

---

## 21. Why warm up the extra losses?

The normalized supervised problem is generally easier to optimize at the start of training.

The PDE and physical-space losses can have different numerical scales and gradient structures. Introducing them gradually allows the model to learn the broad trajectory map before stronger physical constraints dominate the optimization.

This also supports controlled experiments:

```text
baseline fitting
    -> PDE-constrained fitting
    -> physical-space refinement
```

---

## 22. v8 validation

v8 keeps a fixed precomputed validation set and evaluates all validation rows.

Validation distinguishes normalized-space performance from physical-space species performance.

The individual physical HI, HeI, and HeII metrics should remain unweighted for interpretation even when the training objective uses a large global physical-loss weight.

---

## 23. v8 checkpoints

v8 checkpoints retain the state required for proper continuation, including the model and optimizer state.

Training history records the separate loss components and effective weights, allowing later inspection of:

```text
train_value
train_physical
train_pde
train_ic
physical_weight
pde_weight
ic_weight
train_total
validation metrics
```

The implementation can also retain separate best checkpoints for normalized and physical-oriented validation objectives.

---

## 24. v8 resume / fine-tuning

`train_pinn_v8_resume.py` is the current continuation path.

There are two conceptually different modes:

```text
continue the old optimization schedule
```

or

```text
start a new fine-tuning LR schedule
```

For ordinary continuation, the old scheduler state can be restored.

For a deliberate fine-tuning stage, a useful pattern is:

1. restore the model;
2. restore Adam optimizer moments;
3. discard the old scheduler state;
4. overwrite the optimizer LR;
5. construct a new cosine scheduler over the remaining epochs.

If a checkpoint is at epoch \(E_0\) and the final epoch is \(E_f\),

\[
T_{max}=E_f-E_0.
\]

One recent controlled fine-tuning example is:

```text
checkpoint epoch: 10000
final epoch:      15000
new LR:           1e-6
final LR:         1e-7
```

so the new cosine schedule spans 5000 epochs.

These values describe an experiment, not the definition of v8.

---

## 25. Version comparison

| Feature | v5 | v6 | v7 | v8 |
|---|---|---|---|---|
| Frozen Grackle `k1...k6` PDE | Yes | Yes | Yes | Yes |
| Physical-fraction PDE residual | Yes | Yes | Yes | Yes |
| Time derivative via `torch.func.jvp` | Yes | Yes | Yes | Yes |
| Piecewise-uniform sampling | Introduced | Yes | Yes | Yes |
| Hard architectural IC | Yes | No | No | No |
| Soft IC loss | No | Yes | Yes | Yes |
| Residual NN architecture | No | No | Yes | Yes |
| Main value training through DataLoader | Yes | Yes | Yes | No |
| Device-resident main dataset | No | No | No | Yes |
| Device-side epoch permutation | No | No | No | Yes |
| Physical-space supervised species loss | No | No | No | Yes |
| Independent PDE warm-up | Yes | Yes | Yes | Yes |
| Independent physical-loss warm-up | No | No | No | Yes |
| Full optimizer/scheduler checkpointing | Limited | Limited | Yes | Yes |
| Large-dataset optimized path | No | No | No | Yes |

---

## 26. Interpretation of the progression

### v5: numerical differentiation and sampling

Focus: obtain time derivatives efficiently and resolve rapid early evolution better.

### v6: initial-condition treatment

Focus: move from an architectural constraint to an explicitly weighted soft IC objective.

### v7: model representation

Focus: hold the physics/training logic approximately fixed while changing the MLP to residual blocks.

### v8: training scale and physical accuracy

Focus: efficiently train on millions of supervised rows and directly optimize physical-space species accuracy in addition to normalized-space accuracy and the PDE residual.

---

## 27. Related utilities

Current recommended data utilities:

```text
precompute_grackle_data.py
combine_precomputed_hdf5_data.py
```

Current recommended validation utilities:

```text
analyse_validation.py
calculate_relative_error.py
save_model_trajectory_simple.py
```

Historical/specialized validation scripts include:

```text
calculate_value_and_pde_residual.py
calculate_value_and_pde_residual_dense.py
calculate_value_residual_geomspace.py
calculate_value_residual_precomputed_times.py
calculate_value_residual_precomputed_times_v7.py
visualise_validation_dense.py
visualise_validation_dense_v7.py
HI_fraction_plot.py
```

Physics/debugging scripts include:

```text
check_training_derivatives.py
check_training_pde_terms_heii.py
check_training_pde_terms_rhs.py
check_training_physical_residual.py
```

---

## 28. Current recommended path

```text
precompute_grackle_data.py
        |
        v
combine_precomputed_hdf5_data.py     # when several data files were generated
        |
        v
train_pinn_v8.py
        |
        +--> train_pinn_v8_resume.py
        |
        v
analyse_validation.py
        |
        v
calculate_relative_error.py
```

Older trainer versions should be retained because they document controlled implementation changes and remain useful for regression tests.
