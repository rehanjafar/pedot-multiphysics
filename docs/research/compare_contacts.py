"""Score locked, matched-condition forecasts against independent laboratory attempts.

This tool is not for the Fig. 3 endpoint rows alone. Predictions must be probabilities
of the specified *laboratory* event at the registered horizon, not raw step counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def read_unique(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"Expected fields in {path.name}: {fields}")
        rows = list(reader)
    if not rows or any(None in r or not all(v and v.strip() for v in r.values()) for r in rows):
        raise ValueError(f"Empty or malformed table: {path.name}")
    return [{k: v.strip() for k, v in r.items()} for r in rows]


def score(attempts, forecasts):
    ids = set()
    split_by_condition, split_by_batch = {}, {}
    groups = defaultdict(list)
    train = []
    for a in attempts:
        if a["attempt_id"] in ids:
            raise ValueError("Duplicate physical attempt")
        ids.add(a["attempt_id"])
        split, condition, batch = a["split"], a["condition_id"], a["batch_id"]
        if split not in ("train", "test"):
            raise ValueError("Expected train or test")
        if (
            split_by_condition.setdefault(condition, split) != split
            or split_by_batch.setdefault(batch, split) != split
        ):
            raise ValueError("Condition or batch leakage")
        t, h = float(a["elapsed_s"]), float(a["horizon_s"])
        if not (0 < t <= h and math.isfinite(h)):
            raise ValueError("Invalid elapsed time or horizon")
        if a["contact"] not in ("0", "1"):
            raise ValueError("Expected binary contact")
        event = int(a["contact"])
        if not event and t != h:
            raise ValueError("Unresolved early censoring; use a survival analysis")
        if split == "train":
            train.append(event)
        else:
            groups[condition].append(event)
    if len({(float(a["horizon_s"]), a["protocol_id"]) for a in attempts}) != 1:
        raise ValueError("Mixed protocols or horizons")
    if not groups or not train:
        raise ValueError("Both training and held-out attempts are required")
    ps = {}
    for f in forecasts:
        c, p = f["condition_id"], float(f["probability"])
        if c in ps or not 0 <= p <= 1:
            raise ValueError("Duplicate or invalid forecast")
        if f["protocol_id"] != attempts[0]["protocol_id"] or float(f["horizon_s"]) != float(
            attempts[0]["horizon_s"]
        ):
            raise ValueError("Forecast protocol or horizon mismatch")
        ps[c] = p
    if set(ps) != set(groups):
        raise ValueError("Require exactly one forecast for every held-out condition")
    baseline = sum(train) / len(train)
    by_condition = {}
    for c, ys in sorted(groups.items()):
        by_condition[c] = dict(
            n=len(ys),
            contacts=sum(ys),
            forecast=ps[c],
            brier=sum((ps[c] - y) ** 2 for y in ys) / len(ys),
            baseline_brier=sum((baseline - y) ** 2 for y in ys) / len(ys),
        )
    return {
        "by_condition": by_condition,
        "training_prevalence": baseline,
        "training_n": len(train),
        "condition_balanced_brier": sum(v["brier"] for v in by_condition.values()) / len(groups),
        "condition_balanced_baseline": sum(v["baseline_brier"] for v in by_condition.values())
        / len(groups),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("forecasts", type=Path)
    args = parser.parse_args()
    attempts = read_unique(
        args.attempts,
        [
            "attempt_id",
            "condition_id",
            "batch_id",
            "protocol_id",
            "split",
            "horizon_s",
            "elapsed_s",
            "contact",
        ],
    )
    forecasts = read_unique(
        args.forecasts, ["condition_id", "protocol_id", "horizon_s", "probability"]
    )
    result = score(attempts, forecasts)
    result["inputs_sha256"] = {
        k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in vars(args).items()
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
