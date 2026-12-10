"""Single source of truth for the chemistry-PINN proof-of-concept."""
from pathlib import Path
from gracklepy.utilities.physical_constants import mass_hydrogen_cgs

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
# PROJECT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = Path("./")
GRACKLE_DATA_FILE = PROJECT_DIR / "CloudyData_UVB=HM2012.h5"
# PRECOMPUTED_DATA_FILE = PROJECT_DIR / "grackle_relaxed_piecewise_uniform_training_data_merged_10000.h5"
# PRECOMPUTED_DATA_FILE = PROJECT_DIR / "grackle_relaxed_piecewise_lhs_training_data_80000_e+f+g+h.h5"
# PRECOMPUTED_DATA_FILE = PROJECT_DIR / "grackle_piecewise_lhs_training_data_25000_d.h5"
PRECOMPUTED_DATA_FILE = PROJECT_DIR / "grackle_piecewise_lhs_validate_data_5000.h5"
VALIDATION_DATA_FILE = PROJECT_DIR / "grackle_relaxed_piecewise_lhs_validate_5000.h5"  # Set to None to generate validation trajectories on the fly.
# VALIDATION_DATA_FILE = PROJECT_DIR / "grackle_relaxed_piecewise_uniform_validate_data.h5"  # Set to None to generate validation trajectories on the fly.
# VALIDATION_DATA_FILE = PROJECT_DIR / "grackle_relaxed_piecewise_uniform_training_data_merged_10000.h5"  # Set to None to generate validation trajectories on the fly.
OUTPUT_DIR = PROJECT_DIR / "trained_results_v8_b_lhs_resume"

# -----------------------------------------------------------------------------
# Primary model architecture
# -----------------------------------------------------------------------------
# These must match the architecture used by the primary checkpoint.
PRIMARY_HIDDEN_DIM = 128
PRIMARY_N_HIDDEN_LAYERS = 4    # Number of block in v8, number of layer before v7 


# -----------------------------------------------------------------------------
# Grackle code units / fixed physics
# -----------------------------------------------------------------------------
GAMMA = 5.0 / 3.0
N_BARYON_Z0 = 2.5e-7  # cm^-3
DENSITY_UNIT = N_BARYON_Z0 * mass_hydrogen_cgs  # g cm^-3 represented by code density=1
HYDROGEN_FRACTION_BY_MASS = 0.76  # Must match Grackle chemistry_data.HydrogenFractionByMass

# -----------------------------------------------------------------------------
# Sampling ranges (latest POC ranges)
# gamma_* are physical photoionisation rates [s^-1 / absorbing atom].
# pi_* are species-specific photoheating rates [eV s^-1 / absorbing atom].
# density is Grackle code density.
# -----------------------------------------------------------------------------
SAMPLER_RANGES = {
    "density_range": (1.0e-2, 1.0e2),
    "temperature_range": (1.0e2, 5.0e4),
    "Gamma_HI_range": (1.0e-15, 1.0e-11),
    "Gamma_HeI_range": (1.0e-15, 1.0e-11),
    "Gamma_HeII_range": (1.0e-17, 1.0e-12),
    "pi_HI_range": (1.0e-14, 1.0e-10),
    "pi_HeI_range": (1.0e-14, 1.0e-10),
    "pi_HeII_range": (1.0e-14, 1.0e-12),
}

# Opt-in initial-condition mode. Existing callers remain neutral by default.
# The precompute driver reads this; older scripts can ignore these new settings.
INITIAL_CONDITION_MODE = "ionised"  # "neutral" or "ionised"

# Initial ionized fractions are independently sampled in log10 space.
# HI = 1 - HII; HeI = 1 - HeII - HeIII.
INITIAL_IONISATION_RANGES = {
    "HII_range": (1.0e-10, 1.0e-1),
    "HeII_range": (1.0e-10, 1.0e-1),
    "HeIII_range": (1.0e-10, 1.0e-9),
}

TRAJECTORY_KWARGS = {
    "final_time": 1.0,
    "max_change_HII": 1.0e-3,
    "cooling_fraction": 1.0e-3,
    "max_timestep": 1.0e-2,
    "initial_max_change_HII": 1.0e-3,
    "relaxation": True,
    "relax_fraction": 0.01,
    "tolerance": 0.01,
    "max_iterations": 10000,
    "flag_debug": False,
}

INTERPOLATION_KWARGS = {
    "n_times": 160,
    "spacing": "piecewise-uniform",
    "method": "pchip",
    "split_time": 0.05,
    "n_early": 32,
}

# -----------------------------------------------------------------------------
# Normalisation reference values
# -----------------------------------------------------------------------------
DENSITY_REF = 1.0
U_REF = 3.10289869e12  # erg/g-equivalent specific energy after velocity_unit^2 conversion
GAMMA_HI_REF = 25.8376836       # 1/Myr (dataset stores Grackle code-time rate)
GAMMA_HEI_REF = 14.9876104
GAMMA_HEII_REF = 0.11397924
PI_HI_REF = 3.2556039206009867e-12   # eV/s/absorbing atom
PI_HEI_REF = 3.387724795493442e-12
PI_HEII_REF = 7.789881261416638e-14

# Fractions are first floored, then log10-transformed and affinely mapped.
# FRACTION_FLOOR maps to FRACTION_NORM_MIN; fraction=1 maps to FRACTION_NORM_MAX.
FRACTION_FLOOR = 1.0e-10
FRACTION_NORM_MIN = -2.0
FRACTION_NORM_MAX = 2.0

# -----------------------------------------------------------------------------
# Dataset / training settings
# -----------------------------------------------------------------------------
PRECOMPUTE_N_TRAJECTORIES = 5000
PRECOMPUTE_SEED = 5438143743
# PRECOMPUTE_SEED = 4135438143
# PRECOMPUTE_SEED = 374646843
# PRECOMPUTE_SEED = 23143813
# PRECOMPUTE_SEED = 18743438
# PRECOMPUTE_SEED = 684314358
# PRECOMPUTE_SEED = 558644
# PRECOMPUTE_SEED = 48148
# PRECOMPUTE_SEED = 25683
# PRECOMPUTE_SEED = 35475
# PRECOMPUTE_SEED = 65438
# PRECOMPUTE_SEED = 13874358
# PRECOMPUTE_SEED = 1314520
# PRECOMPUTE_SEED = 1234
# PRECOMPUTE_SEED = 8925

DATA_MODE = "precomputed"  # "precomputed" or "random_epoch"
N_RANDOM_TRAJECTORIES_PER_EPOCH = 8
# RANDOM_SEED = 42
RANDOM_SEED = 4264
N_EPOCHS = 15000
LEARNING_RATE = 1.0e-3
COSINE_ETA_MIN = 1.0e-7
BATCH_SIZE = 16384   # This is for value. pde term has its own batch size, see PDE_BATCH_SIZE below.
VALIDATION_INTERVAL = 20
NUM_WORKERS = 8
USE_PIN_MEMORY = True
ALLOW_DEVICE = True

# -----------------------------------------------------------------------------
# Frozen-coefficient PINN settings
# -----------------------------------------------------------------------------
PDE_ENABLED = True
PDE_LOSS_WEIGHT = 1.0e-2
PDE_WEIGHT_WARMUP_EPOCHS = 4000
PDE_START_EPOCH = 1000
# Use a fraction of the value batch size for PDE loss. This is for time efficiency, 
# since the PDE loss is expensive to compute. 
PDE_BATCH_RATIO = 16  
PDE_BATCH_SIZE = BATCH_SIZE // PDE_BATCH_RATIO
# Scale physical fraction-rate residuals to roughly O(1). Dataset Gamma values
# are stored in 1/Myr code-time units.
# Deprecated since v4.0: PDE_*_RATE_REF are replaced by GAMMA_*_REF.
# And this normalisation is not included. Since the characteristic time scales vary widely.
PDE_HI_RATE_REF = GAMMA_HI_REF
PDE_HEI_RATE_REF = GAMMA_HEI_REF
PDE_HEII_RATE_REF = GAMMA_HEII_REF

# Soft initial-condition loss.
# t=0 is already present once in the ordinary normalized value loss.
# This controls the additional IC term.
IC_LOSS_ENABLED = True
IC_LOSS_WEIGHT = 5.0


# Physical-coordinate supervised loss.
# IMPORTANT: train_pinn_v8.py applies this only to HI, HeI and HeII.
# Internal energy u is NOT included.
PHYSICAL_LOSS_ENABLED = True
PHYSICAL_LOSS_WEIGHT = 10.0
PHYSICAL_LOSS_START_EPOCH = 8000
PHYSICAL_LOSS_WARMUP_EPOCHS = 2000

# Validation plotting only; validation loss still uses the full validation set.
VALIDATION_PLOT_N_SAMPLES = 10
VALIDATION_PLOT_LOGY = False

# Reference validation radiation field (physical Gamma in s^-1; pi in eV/s).
VALIDATION_BASE = {
    "density": 1.0,
    "temperature": 1.0e3,
    "Gamma_HI": 8.187467866905527e-13,
    "Gamma_HeI": 4.749287143327514e-13,
    "Gamma_HeII": 3.611784136088691e-15,
    "pi_HI": PI_HI_REF,
    "pi_HeI": PI_HEI_REF,
    "pi_HeII": PI_HEII_REF,
}
