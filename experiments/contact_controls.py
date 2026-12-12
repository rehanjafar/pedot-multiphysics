"""Exploratory paired geometry controls, separate from the waveform screen."""

from __future__ import annotations

import argparse
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from scipy.stats import binomtest

from pedot_sim.dendrites import DendriteConfig
from pedot_sim.utils_io import load_json, runtime_provenance, safe_output_path, save_json
from pedot_sim.waveform_study import _digest, _simulate, summarize


def design():
    reference = DendriteConfig()
    free = reference.nx * reference.ny - 2 * reference.wire_length * reference.wire_width
    jobs = {}
    for seed in range(600000, 600010):
        for gap in (11, 5):
            length = (reference.nx - gap) // 2
            available = reference.nx * reference.ny - 2 * length * reference.wire_width
            cfg = replace(
                reference,
                seed=seed,
                wire_length=length,
                n_particles=round(reference.n_particles * available / free),
            )
            cfg.validate()
            jobs[f"gap{gap}_{seed}"] = asdict(cfg)
    return {
        "schema": 1,
        "stage": "geometry_positive_control",
        "runs": jobs,
        "analysis_sha256": _digest(Path(__file__)),
        "provenance": runtime_provenance(),
        "machine": platform.machine(),
        "system": platform.system(),
        "os_release": platform.release(),
        "cpu_count": os.cpu_count(),
        "primary": "Paired contact risk at 400 model steps: gap 5 minus gap 11",
        "test": "two-sided exact McNemar conditional on discordant pairs; alpha=0.05",
        "secondary": "paired restricted mean time difference, descriptive",
        "assumptions": "Model only; different conductor surface and rounded initial inventory.",
        "potential_tolerance": "1e-8 * max(1, abs(applied voltage))",
    }


def paired(frame):
    """One two-sided paired binary test, never count paired rows as independent."""
    wide = frame.pivot(index="seed", columns="condition", values=["bridged", "elapsed_model_steps"])
    if wide.isna().any().any() or set(wide.bridged.columns) != {"gap5", "gap11"}:
        raise ValueError("Need complete paired controls")
    event = wide.bridged.astype(int)
    delta = event.gap5 - event.gap11
    times = wide.elapsed_model_steps.astype(float)
    wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
    return {
        "n_pairs": len(delta),
        "only_5": wins,
        "only_11": losses,
        "both": int((event.sum(axis=1) == 2).sum()),
        "neither": int((event.sum(axis=1) == 0).sum()),
        "risk_difference_5_minus_11": float(delta.mean()),
        "mcnemar_exact_p": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
        "restricted_mean_difference_steps_5_minus_11": float((times.gap5 - times.gap11).mean()),
    }


def run(output, campaign, plan_only=False):
    root = safe_output_path(output, "dendrites", campaign)
    root.mkdir(exist_ok=True, parents=True)
    target = root / "control.json"
    plan = design()
    plan["campaign"] = campaign
    lock = root / "control.lock"
    with lock.open("x"):
        pass
    try:
        if not target.exists():
            if any(path != lock for path in root.iterdir()):
                raise ValueError("Campaign already occupied")
            save_json(plan, target)
        elif load_json(target) != plan:
            raise ValueError("Incompatible study plan")
        if plan_only:
            return root
        rows = []
        fingerprint = _digest(target)
        hashes = {}
        for key, params in plan["runs"].items():
            folder = root / key
            if folder.is_symlink():
                raise ValueError("Refusing symlink")
            if not folder.exists():
                with TemporaryDirectory(dir=root) as workspace:
                    tmp = Path(workspace)
                    metrics = _simulate(tmp, DendriteConfig(**params))
                    record = {
                        "metrics": metrics,
                        "run_id": key,
                        "plan_sha256": fingerprint,
                        "outputs": {f: _digest(tmp / f) for f in ("trace.csv", "states.npz")},
                    }
                    save_json(record, tmp / "result.json")
                    (tmp / "checksum").write_text(_digest(tmp / "result.json"))
                    tmp.rename(folder)
            record = load_json(folder / "result.json")
            hashes[key] = _digest(folder / "result.json")
            if (
                record["plan_sha256"] != fingerprint
                or record["run_id"] != key
                or (folder / "checksum").read_text() != hashes[key]
                or record["outputs"]
                != {f: _digest(folder / f) for f in ("trace.csv", "states.npz")}
            ):
                raise ValueError("Invalid control evidence")
            rows.append(
                {"condition": key.split("_")[0], "run_id": key, **params, **record["metrics"]}
            )
        frame = pd.DataFrame(rows)
        groups = [summarize(group) for _, group in frame.groupby("condition")]
        frame.to_csv(root / "runs.csv", index=False)
        pd.concat(groups).to_csv(root / "summary.csv", index=False)
        save_json(paired(frame), root / "paired.json")
        save_json(
            {
                "plan_sha256": fingerprint,
                "run_sha256": hashes,
                "tables": {
                    f: _digest(root / f) for f in ("runs.csv", "summary.csv", "paired.json")
                },
            },
            root / "evidence.json",
        )
        return root
    finally:
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--plan-only", action="store_true")
    print(run(**vars(parser.parse_args())))
