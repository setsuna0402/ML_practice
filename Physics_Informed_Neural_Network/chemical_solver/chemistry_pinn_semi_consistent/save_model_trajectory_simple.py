#!/usr/bin/env python3

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from config import (
    VALIDATION_DATA_FILE,
    PRIMARY_HIDDEN_DIM,
    PRIMARY_N_HIDDEN_LAYERS,
)
from grackle_data import load_precomputed_dataset
from normalisation import normalise_inputs, denormalise_outputs
from pinn_model import ChemistryPINN_residual, ChemistryPINN_no_constraint


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-I", "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--trajectory-index",
        type=int,
        default=23,
        # required=True,
    )

    parser.add_argument(
        "-D", "--validation-data",
        type=Path,
        default=VALIDATION_DATA_FILE,
    )

    parser.add_argument(
        "-N", "--n-points",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "-O", "--output",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_model(checkpoint, device):
    # '''
    model = ChemistryPINN_residual(
        input_dim=12,
        output_dim=4,
        hidden_dim=PRIMARY_HIDDEN_DIM,
        n_blocks=PRIMARY_N_HIDDEN_LAYERS,
    ).to(
        device=device,
        dtype=torch.float32,
    )
    '''
    model = ChemistryPINN_no_constraint(
        hidden_dim=64,
        n_hidden_layers=4,
    ).to(
        device=device,
        dtype=torch.float32,
    )
    # '''
    state = torch.load(
        checkpoint,
        map_location=device,
    )

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state)
    model.eval()

    return model


def main():
    args = parse_args()

    with h5py.File(args.validation_data, "r") as h5:
        n_trajectories, n_validation_times = h5["value"]["time"].shape

    index = args.trajectory_index

    if index < 0 or index >= n_trajectories:
        raise IndexError(
            "trajectory-index must be between 0 and {}".format(
                n_trajectories - 1
            )
        )

    X, _ = load_precomputed_dataset(
        args.validation_data
    )

    start = index * n_validation_times
    stop = start + n_validation_times

    X_source = X[start:stop]

    time = np.linspace(
        X_source[0, 0],
        X_source[-1, 0],
        args.n_points,
        dtype=np.float64,
    )

    # Same validation IC / conditioning parameters,
    # evaluated on a new uniform time grid.
    X_model = np.repeat(
        X_source[0:1],
        args.n_points,
        axis=0,
    )
    X_model[:, 0] = time

    X_norm = normalise_inputs(
        X_model
    )

    device = select_device()
    model = load_model(
        args.checkpoint,
        device,
    )

    with torch.no_grad():
        x = torch.as_tensor(
            X_norm,
            dtype=torch.float32,
            device=device,
        )

        y_norm = model(x)

        y_phys = denormalise_outputs(
            y_norm
        ).cpu().numpy()

    # Shape = [4, N]
    # rows = time, HI, HeI, HeII
    output = np.vstack([
        time,
        y_phys[:, 0],
        y_phys[:, 1],
        y_phys[:, 2],
    ])

    if args.output is None:
        output_path = Path(
            "trajectory_{:05d}_v7_b_lhs_resume_phy.npy".format(index)
        )
    else:
        output_path = args.output

    np.save(
        output_path,
        output,
    )

    print("Saved:", output_path)
    print("Shape:", output.shape)
    print("Rows: time, HI, HeI, HeII")


if __name__ == "__main__":
    main()
