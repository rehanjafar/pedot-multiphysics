"""Replay one or all rows and audit face contact independently of the gap metric."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from pedot_sim.volume import VolumeConfig, record


def audit(row: dict[str, str], output: Path) -> None:
    params = {k: int(row[k]) for k in ("wire_length", "n_particles", "steps", "seed")}
    params.update({k: float(row[k]) for k in ("amplitude_V", "period_steps")})
    c = VolumeConfig(**params)
    result = record(c, output)
    contact = float(row["contact_time"]) if row["contact_time"] else None
    if (
        result["contact_time"] != contact
        or result["deposited_voxels"] != int(row["deposited_voxels"])
        or result["minimum_gap_cells"] != int(row["gap_cells"])
        or result["deposit_boundary_faces"] != int(row["boundary_faces"])
    ):
        raise ValueError(f"Outcome mismatch: {output}")
    with np.load(output / "states.npz", allow_pickle=False) as data:
        owner = data["owner"]
        if not np.array_equal(
            np.bincount(owner[-1][owner[0] == 0], minlength=3)[1:],
            [int(row["left"]), int(row["right"])],
        ):
            raise ValueError(f"Side counts mismatch: {output}")
        for i, frame in enumerate(owner):
            # The default 3-D structuring element connects only face neighbours.
            _, count = label(frame != 0)
            if count != (1 if data["time"][i] == contact else 2):
                raise ValueError(f"Connectivity mismatch: {output}, frame {i}")
            inventory = (
                np.count_nonzero(frame) - np.count_nonzero(owner[0]) + data["mobile"][i].sum()
            )
            if inventory != c.n_particles:
                raise ValueError(f"Inventory mismatch: {output}, frame {i}")
    print(
        output.name,
        "byte-identical"
        if result["sha256"] == row["sha256"]
        else "summary verified; archive bytes differ",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--row", type=int, choices=range(1, 41))
    args = parser.parse_args()
    with Path(__file__).with_name("exploratory.csv").open(encoding="utf-8") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=1):
            if args.row is None or args.row == number:
                audit(row, args.destination / f"run-{number:02d}")
