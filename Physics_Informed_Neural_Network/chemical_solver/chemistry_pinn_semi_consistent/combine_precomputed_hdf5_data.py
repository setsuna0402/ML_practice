#!/usr/bin/env python3
"""Combine precomputed ChemistryPINN HDF5 datasets robustly.

Supports:
- old + old
- new + new
- old + new
- raw + merged
- merged + merged
- repeated recursive merges

Compatibility rule:
- Data-group structure and non-trajectory dimensions must match.
- Core metadata values must match when the same key is present in more than one file.
- Missing metadata is treated as unknown, not as a conflict.
- Provenance metadata is regenerated in the output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


DATA_GROUPS = ("initial_condition", "value", "pde")

# Metadata describing provenance / aggregation. These are allowed to differ
# and are rebuilt in the merged output.
PROVENANCE_KEYS = {
    "seed",
    "source_seeds",
    "n_trajectories",
    "source_n_trajectories",
    "n_source_files",
    "source_files",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine compatible precomputed ChemistryPINN HDF5 datasets."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input HDF5 files to combine.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output merged HDF5 file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    return parser.parse_args()


def normalise_attr(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")

    if isinstance(value, np.ndarray):
        if value.dtype.kind == "S":
            return tuple(item.decode("utf-8") for item in value.tolist())
        return tuple(value.tolist())

    if isinstance(value, np.generic):
        return value.item()

    return value


def attrs_equal(a, b):
    a = normalise_attr(a)
    b = normalise_attr(b)

    if isinstance(a, float) or isinstance(b, float):
        try:
            return bool(np.isclose(a, b, rtol=0.0, atol=0.0))
        except TypeError:
            return False

    return a == b


def validate_structure(files):
    reference = files[0]

    for group_name in DATA_GROUPS:
        present = [group_name in h5 for h5 in files]

        if any(present) and not all(present):
            raise ValueError(
                "Group /{} is not present consistently in all input files.".format(
                    group_name
                )
            )

        if not any(present):
            continue

        reference_names = set(reference[group_name].keys())

        for h5 in files[1:]:
            names = set(h5[group_name].keys())

            if names != reference_names:
                raise ValueError(
                    "Dataset names differ in /{} between {} and {}.\n"
                    "reference-only={}\n"
                    "current-only={}".format(
                        group_name,
                        reference.filename,
                        h5.filename,
                        sorted(reference_names - names),
                        sorted(names - reference_names),
                    )
                )

        for dataset_name in sorted(reference_names):
            reference_dataset = reference[group_name][dataset_name]
            reference_tail = reference_dataset.shape[1:]
            reference_ndim = reference_dataset.ndim

            for h5 in files[1:]:
                dataset = h5[group_name][dataset_name]

                if dataset.ndim != reference_ndim:
                    raise ValueError(
                        "Dimension mismatch for /{}/{}: {} vs {} in {}".format(
                            group_name,
                            dataset_name,
                            reference_dataset.shape,
                            dataset.shape,
                            h5.filename,
                        )
                    )

                if dataset.shape[1:] != reference_tail:
                    raise ValueError(
                        "Shape mismatch for /{}/{}: {} vs {} in {}".format(
                            group_name,
                            dataset_name,
                            reference_dataset.shape,
                            dataset.shape,
                            h5.filename,
                        )
                    )


def validate_metadata(files):
    """Check only metadata keys that appear in at least two files.

    Missing keys are treated as unknown, not as incompatibility.
    Provenance keys are ignored because they are rebuilt.
    """
    key_values = {}

    for h5 in files:
        if "meta" not in h5:
            continue

        for key, value in h5["meta"].attrs.items():
            if key in PROVENANCE_KEYS:
                continue

            key_values.setdefault(key, []).append(
                (h5.filename, value)
            )

    for key, values in sorted(key_values.items()):
        if len(values) < 2:
            continue

        reference_file, reference_value = values[0]

        for filename, value in values[1:]:
            if not attrs_equal(reference_value, value):
                raise ValueError(
                    "Metadata mismatch for {!r}:\n"
                    "  {}: {!r}\n"
                    "  {}: {!r}".format(
                        key,
                        reference_file,
                        normalise_attr(reference_value),
                        filename,
                        normalise_attr(value),
                    )
                )


def get_n_trajectories(h5):
    if "meta" in h5 and "n_trajectories" in h5["meta"].attrs:
        return int(h5["meta"].attrs["n_trajectories"])

    for group_name in ("initial_condition", "value", "pde"):
        if group_name in h5 and len(h5[group_name].keys()) > 0:
            first_name = next(iter(h5[group_name].keys()))
            return int(h5[group_name][first_name].shape[0])

    raise ValueError(
        "Cannot determine trajectory count for {}".format(h5.filename)
    )


def get_source_seeds(h5):
    if "meta" not in h5:
        return []

    attrs = h5["meta"].attrs

    if "source_seeds" in attrs:
        seeds = np.asarray(attrs["source_seeds"]).reshape(-1)
        return [int(seed) for seed in seeds]

    if "seed" in attrs:
        return [int(attrs["seed"])]

    return []


def get_source_counts(h5):
    if "meta" not in h5:
        return [get_n_trajectories(h5)]

    attrs = h5["meta"].attrs

    if "source_n_trajectories" in attrs:
        values = np.asarray(
            attrs["source_n_trajectories"]
        ).reshape(-1)
        return [int(value) for value in values]

    return [get_n_trajectories(h5)]


def get_source_files(h5):
    if "meta" not in h5:
        return [Path(h5.filename).name]

    attrs = h5["meta"].attrs

    if "source_files" in attrs:
        values = np.asarray(attrs["source_files"]).reshape(-1)
        output = []

        for value in values:
            if isinstance(value, bytes):
                output.append(value.decode("utf-8"))
            else:
                output.append(str(value))

        return output

    return [Path(h5.filename).name]


def collect_merged_metadata(files):
    """Collect non-provenance metadata.

    If a key exists in multiple files, validation has already guaranteed that
    the values agree. If it exists in only one file, preserve it.
    """
    merged = {}

    for h5 in files:
        if "meta" not in h5:
            continue

        for key, value in h5["meta"].attrs.items():
            if key in PROVENANCE_KEYS:
                continue

            if key not in merged:
                merged[key] = value

    return merged


def copy_group_concatenated(files, output, group_name):
    if group_name not in files[0]:
        return

    output_group = output.create_group(group_name)

    for dataset_name in sorted(files[0][group_name].keys()):
        arrays = [
            np.asarray(h5[group_name][dataset_name])
            for h5 in files
        ]

        merged = np.concatenate(arrays, axis=0)

        output_group.create_dataset(
            dataset_name,
            data=merged,
            compression="gzip",
            shuffle=True,
        )


def write_metadata(files, output, total_trajectories):
    meta = output.create_group("meta")

    for key, value in collect_merged_metadata(files).items():
        meta.attrs[key] = value

    source_seeds = []
    source_counts = []
    source_files = []

    for h5 in files:
        source_seeds.extend(get_source_seeds(h5))
        source_counts.extend(get_source_counts(h5))
        source_files.extend(get_source_files(h5))

    meta.attrs["n_trajectories"] = int(total_trajectories)

    if source_counts:
        meta.attrs["source_n_trajectories"] = np.asarray(
            source_counts,
            dtype=np.int64,
        )

    if source_seeds:
        meta.attrs["source_seeds"] = np.asarray(
            source_seeds,
            dtype=np.int64,
        )

    meta.attrs["n_source_files"] = len(source_files)
    meta.attrs["source_files"] = np.asarray(
        source_files,
        dtype="S",
    )


def main():
    args = parse_args()

    if len(args.inputs) < 2:
        raise ValueError("Provide at least two input datasets.")

    for path in args.inputs:
        if not path.exists():
            raise FileNotFoundError(path)

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            "Output already exists: {}. Use --overwrite to replace it.".format(
                args.output
            )
        )

    files = [h5py.File(path, "r") for path in args.inputs]

    try:
        validate_structure(files)
        validate_metadata(files)

        counts = [get_n_trajectories(h5) for h5 in files]
        total_trajectories = sum(counts)

        args.output.parent.mkdir(parents=True, exist_ok=True)

        mode = "w"

        with h5py.File(args.output, mode) as output:
            for group_name in DATA_GROUPS:
                copy_group_concatenated(
                    files,
                    output,
                    group_name,
                )

            write_metadata(
                files,
                output,
                total_trajectories,
            )

        print("Merged datasets:")

        for path, count in zip(args.inputs, counts):
            print(
                "  {}: {} trajectories".format(
                    path,
                    count,
                )
            )

        print()
        print(
            "Total trajectories: {}".format(
                total_trajectories
            )
        )
        print(
            "Saved: {}".format(
                args.output
            )
        )

    finally:
        for h5 in files:
            h5.close()


if __name__ == "__main__":
    main()
