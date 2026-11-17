import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Global plotting style
# ==========================================
plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 20,
    "axes.labelsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
    "figure.titlesize": 20,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 1.0,
    "legend.facecolor": "white",
})


# ============================================================
# Manually set file paths here
# ============================================================
VALIDATION_FILE = "grackle_relaxed_piecewise_uniform_validate_data.h5"

MODEL_FILE_1 = "trajectory_00023_v6_no_pde_no_ic.npy"
MODEL_FILE_2 = "trajectory_00023_v7_a.npy"
MODEL_FILE_3 = "trajectory_00023_v7_b_lhs_resume_phy.npy"

TRAJECTORY_INDEX = 23


# ============================================================
# Load validation trajectory
# ============================================================
from grackle_data import load_precomputed_dataset
import h5py


with h5py.File(VALIDATION_FILE, "r") as h5:
    n_trajectories, n_times = h5["value"]["time"].shape


X_val, Y_val = load_precomputed_dataset(
    VALIDATION_FILE
)

start = TRAJECTORY_INDEX * n_times
stop = start + n_times

X_traj = X_val[start:stop]
Y_traj = Y_val[start:stop]

time_validation = X_traj[:, 0]
HI_validation = Y_traj[:, 0]


# ============================================================
# Load model trajectories
#
# npy format:
# row 0 = time
# row 1 = HI
# row 2 = HeI
# row 3 = HeII
# ============================================================
data_1 = np.load(MODEL_FILE_1)
data_2 = np.load(MODEL_FILE_2)
data_3 = np.load(MODEL_FILE_3)

time_1 = data_1[0]
HI_1 = data_1[1]

time_2 = data_2[0]
HI_2 = data_2[1]

time_3 = data_3[0]
HI_3 = data_3[1]


# ============================================================
# Plot
# ============================================================
plt.figure(figsize=(9, 6))
t_threshold = time_validation[1]

plt.plot(
    time_validation[1:],
    HI_validation[1:],
    "-r",
    linewidth=2.0,
    label="Grackle validation",
)
t_mask_1 = time_1 > t_threshold
plt.plot(
    time_1[t_mask_1],
    HI_1[t_mask_1],
    "-.g",
    linewidth=2.0,
    label="Data-Driven NN",
)

t_mask_2 = time_2 > t_threshold
plt.plot(
    time_2[t_mask_2],
    HI_2[t_mask_2],
    "--b",
    linewidth=2.0,
    label="PINN",
)

t_mask_3 = time_3 > t_threshold
plt.plot(
    time_3[t_mask_3],
    HI_3[t_mask_3],
    "--k",
    linewidth=2.0,
    label="PINN Fine Tune",
)


plt.xlabel("Time (Myr)")
plt.ylabel("HI fraction")

plt.title("HI trajectory")

# plt.title("HI trajectory {}".format(TRAJECTORY_INDEX))

plt.grid(True, alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig("data_driven_pinn_fine_tune_HI_plot.pdf", format="pdf", bbox_inches="tight")
# plt.show()



