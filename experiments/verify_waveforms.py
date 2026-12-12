"""Verify compact archived waveform evidence independently of the solver."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    manifest = read(root / "evidence.json")
    path = root / ("control.json" if (root / "control.json").exists() else "study.json")
    require(sha(path) == manifest["plan_sha256"], "Plan digest mismatch")
    plan = read(path)
    for name, digest in manifest["tables"].items():
        require(sha(root / name) == digest, "Table digest mismatch")
    frame = pd.read_csv(root / "runs.csv").set_index("run_id", verify_integrity=True)
    require(
        set(frame.index) == set(plan["runs"]) == set(manifest["run_sha256"]), "Incomplete campaign"
    )
    for key, job in plan["runs"].items():
        cfg = job.get("config", job)
        row = frame.loc[key]
        folder = root / key
        require(sha(folder / "result.json") == manifest["run_sha256"][key], f"{key} result digest")
        result = read(folder / "result.json")
        require(result["plan_sha256"] == manifest["plan_sha256"] and result["run_id"] == key, key)
        for name in ("states.npz", "trace.csv"):
            require(sha(folder / name) == result["outputs"][name], f"{key} output digest")
        trace = pd.read_csv(folder / "trace.csv")
        require((trace.deposited_cells + trace.mobile_aggregates == cfg["n_particles"]).all(), key)
        require(trace.step.is_monotonic_increasing and trace.step.is_unique, key)
        require(
            not trace.bridged.iloc[:-1].any() and trace.deposited_cells.is_monotonic_increasing, key
        )
        with np.load(folder / "states.npz", allow_pickle=False) as data:
            initial = data["initial_owner"]
            owner = data["owner"]
            mobile = data["mobile_positions"]
            snapshots = data["snapshots"]
            times = data["snapshot_times"]
            require(
                np.array_equal(snapshots[0], initial) and np.array_equal(snapshots[-1], owner), key
            )
            require(
                times[0] == 0 and np.all(np.diff(times) > 0) and times[-1] == trace.step.iloc[-1],
                key,
            )
            require(np.isin(snapshots, [0, 1, 2]).all(), key)
            require(np.all((snapshots[:-1] == 0) | (snapshots[:-1] == snapshots[1:])), key)
            require(len(mobile) == len(np.unique(mobile, axis=0)) == row.mobile_aggregates, key)
            require(
                np.all(mobile >= 0)
                and np.all(mobile < owner.shape)
                and not owner[tuple(mobile.T)].any(),
                key,
            )
            require(np.count_nonzero(owner) - np.count_nonzero(initial) == row.deposited_cells, key)
            for electrode in (1, 2):
                require(label(owner == electrode)[1] == 1, key)
            # Independent four-connected component labelling instead of adjacency products.
            contact = label(owner != 0)[1] == 1
            require(contact == row.bridged == trace.bridged.iloc[-1], key)
            require((contact or times[-1] == cfg["steps"]) and times[-1] <= cfg["steps"], key)
            require(times[-1] == row.elapsed_model_steps and row.seed == cfg["seed"], key)
    print(f"{root.name}: {len(frame)} records verified; {frame.bridged.sum()} contacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dirs", type=Path, nargs="+")
    for directory in parser.parse_args().campaign_dirs:
        verify(directory)
