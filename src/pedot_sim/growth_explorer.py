"""Small, dependency-free browser export of recorded lattice frames."""

from base64 import b64encode
from importlib.resources import files
import json
from pathlib import Path

import numpy as np

MAX_FRAME_BYTES = 6_000_000


def explorer_payload(snapshots, times, initial_owner, byte_budget=MAX_FRAME_BYTES):
    frames, times, initial = map(np.asarray, (snapshots, times, initial_owner))
    if frames.ndim != 3 or not frames.size or initial.shape != frames.shape[1:]:
        raise ValueError("Explorer requires nonempty lattice snapshots matching the initial geometry")
    if times.shape != (len(frames),) or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Explorer requires one nonnegative finite timestamp per snapshot")
    if not np.all(np.diff(times) > 0):
        raise ValueError("Explorer snapshot timestamps must strictly increase")
    if not np.isin(initial, [0, 1, 2]).all():
        raise ValueError("Explorer received unknown conducting-network labels")
    height, width = initial.shape
    count = min(len(frames), max(min(2, len(frames)), byte_budget // (height * width)))
    indices = np.linspace(0, len(frames) - 1, count, dtype=np.int64)
    encoded = []
    for index in indices:
        frame = frames[index]
        if not np.isin(frame, [0, 1, 2]).all() or not np.array_equal(frame[initial > 0], initial[initial > 0]):
            raise ValueError("Explorer snapshot has invalid labels or changes an initial wire")
        deposited = frame[initial == 0]
        encoded.append({
            "sourceIndex": int(index),
            "time": float(times[index]),
            "driven": int(np.count_nonzero(deposited == 1)),
            "grounded": int(np.count_nonzero(deposited == 2)),
            "cells": b64encode(np.asarray(frame, dtype=np.uint8).tobytes()).decode("ascii"),
        })
    return {
        "width": width,
        "height": height,
        "recorded": len(frames),
        "origin": "lower",
        "spaceUnit": "lattice_cell",
        "timeUnit": "model_step",
        "initial": b64encode(np.asarray(initial, dtype=np.uint8).tobytes()).decode("ascii"),
        "frames": encoded,
    }


def write_growth_explorer(directory, snapshots, times, initial_owner):
    """Write a self-contained viewer; no browser, network or extra package required."""
    data = explorer_payload(snapshots, times, initial_owner)
    template = files("pedot_sim").joinpath("templates/growth_explorer.html.j2").read_text(encoding="utf-8")
    # Payload contains only fixed identifiers, numbers and base64 lattice bytes.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    out = Path(directory) / "growth_explorer.html"
    out.write_text(template.replace("__GROWTH_DATA__", payload, 1), encoding="utf-8")
    return out.name
