"""Generate the fixed precomputed Grackle dataset."""

from config import (
    PRECOMPUTED_DATA_FILE,
    PRECOMPUTE_N_TRAJECTORIES,
    PRECOMPUTE_SEED,
    DENSITY_UNIT,
    INTERPOLATION_KWARGS,
    INITIAL_CONDITION_MODE,
)
from grackle_data import generate_precomputed_dataset
import time

# "random": original independent log-uniform sampling
# "lhs":    Latin Hypercube sampling in the same log10 parameter space
SAMPLING_METHOD = "lhs"

# Keep this consistent with the current PINN training dataset.
INCLUDE_PDE = True


def main():
    start = time.time()
    result = generate_precomputed_dataset(
        PRECOMPUTED_DATA_FILE,
        PRECOMPUTE_N_TRAJECTORIES,
        code_density=DENSITY_UNIT,
        seed=PRECOMPUTE_SEED,
        interpolation_kwargs=INTERPOLATION_KWARGS,
        sampling_method=SAMPLING_METHOD,
        include_pde=INCLUDE_PDE,
        sampler_kwargs={"initial_condition_mode": INITIAL_CONDITION_MODE},
    )
    end = time.time()
    if INCLUDE_PDE:
        X, Y, X_pde, PDE_aux = result
        print("X_pde shape:", X_pde.shape)
        print("PDE_aux shape:", PDE_aux.shape)
    else:
        X, Y = result

    print("Initial-condition mode:", INITIAL_CONDITION_MODE)
    print("Sampling method:", SAMPLING_METHOD)
    print("Saved:", PRECOMPUTED_DATA_FILE)
    print("X shape:", X.shape)
    print("Y shape:", Y.shape)
    print("time_cost : {} second".format(end - start))

if __name__ == "__main__":
    main()
