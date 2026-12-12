"""Replay the predeclared waveform-study reference panel and checkpoint each seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import binomtest

from pedot_sim.dendrites import load_dendrite_config, simulate_dendrites


def write_atomic(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/example_dendrites.json"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = load_dendrite_config(args.config)
    rows = []
    for scheme in ("exponential", "upwind"):
        for seed in range(42, 72):
            fixed = replace(config, seed=seed, transport_scheme=scheme)
            path = args.output / f"{scheme}-{seed}.json"
            signature = {"git_commit": commit, "configuration": asdict(fixed)}
            if path.exists():
                row = json.loads(path.read_text())
                if any(row.get(key) != value for key, value in signature.items()):
                    raise ValueError(f"Checkpoint provenance mismatch: {path}")
            else:
                start = perf_counter()
                try:
                    result = simulate_dendrites(fixed)
                    row = {
                        **signature,
                        "status": "complete",
                        "metrics": result["metrics"],
                        "occupancy_sha256": hashlib.sha256(result["owner"].tobytes()).hexdigest(),
                        "max_laplace_residual": result["max_laplace_residual"],
                    }
                except Exception as exc:
                    row = {**signature, "status": "failed", "error": repr(exc)}
                row["elapsed_wall_seconds"] = perf_counter() - start
                write_atomic(path, row)
            rows.append(row)
            print(f"{scheme} {seed}: {row['status']}", flush=True)

    summary = {}
    for scheme in ("exponential", "upwind"):
        panel = [r for r in rows if r["configuration"]["transport_scheme"] == scheme]
        completed = [r for r in panel if r["status"] == "complete"]
        failures = len(panel) - len(completed)
        metrics = [r["metrics"] for r in completed]
        n = len(metrics)
        events = sum(int(m["bridged"]) for m in metrics)
        interval = binomtest(events, n).proportion_ci() if n and not failures else None
        summary[scheme] = {
            "completed": n,
            "failed": failures,
            "first_contacts": events,
            "administrative_censorings": n - events,
            "bridge_probability": events / n if n and not failures else None,
            "exact_ci95": list(interval) if interval is not None else None,
            "restricted_mean_model_steps": float(
                np.mean([m["elapsed_model_steps"] for m in metrics])
            )
            if n and not failures
            else None,
        }
    write_atomic(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(any(r["status"] != "complete" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
