"""Small-domain availability experiment: 2x3 factorial, fixed reference attachment."""

from __future__ import annotations

import argparse
import os
import platform
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from scipy.stats import fisher_exact

from pedot_sim.dendrites import DendriteConfig
from pedot_sim.utils_io import load_json, runtime_provenance, safe_output_path, save_json
from pedot_sim.waveform_study import _digest, _simulate, summarize


def design(refine=False):
    runs = {}
    strata = (1.0, 0.5, 0.25) if refine else (19, 47, 74)
    for i, (level, amplitude) in enumerate(product(strata, (3.0, 7.0))):
        inventory = 47 if refine else level
        condition = (f"dt{level:g}" if refine else f"n{inventory}") + f"_a{int(amplitude)}"
        for rep in range(30):
            cfg = DendriteConfig(
                nx=13,
                ny=9,
                wire_length=4,
                n_particles=inventory,
                seed=(800000 if refine else 700000) + i * 1000 + rep,
                integration_dt=level if refine else 1.0,
                amplitude_V=amplitude,
                snapshot_stride=1,
            )
            cfg.validate()
            runs[f"{condition}_{rep:02}"] = {"config": asdict(cfg), "condition": condition}
    return {
        "schema": 1,
        "stage": "inventory_refinement" if refine else "inventory",
        "runs": runs,
        "analysis_sha256": _digest(Path(__file__)),
        "provenance": runtime_provenance(),
        "machine": platform.machine(),
        "system": platform.system(),
        "os_release": platform.release(),
        "cpu_count": os.cpu_count(),
        "primary": (
            "7 minus 3 model V risk by 400 steps at each integration cap"
            if refine
            else "7 minus 3 model V contact risk by 400 steps in each inventory stratum"
        ),
        "analysis": "three two-sided Fisher exact tests; Bonferroni family adjusted p-values",
        "secondary": "restricted mean time and morphology are descriptive at stopping",
        "assumptions": "13x9 model lattice only; no experimental or full-size inference",
        "potential_tolerance": "1e-8 * max(1, abs(applied voltage))",
    }


def compare(frame, refine=False):
    rows = []
    stratum = "integration_dt" if refine else "n_particles"
    for n, group in frame.groupby(stratum):
        groups = group.groupby("amplitude_V").bridged.agg(["sum", "size"])
        if set(groups.index) != {3.0, 7.0} or not groups["size"].eq(30).all():
            raise ValueError("Incomplete stratum")
        counts = groups["sum"]
        p = fisher_exact([[x, 30 - x] for x in counts], alternative="two-sided").pvalue
        rows.append(
            {
                stratum: float(n) if refine else int(n),
                "risk_difference_7_minus_3": float((counts.loc[7.0] - counts.loc[3.0]) / 30),
                "fisher_p": float(p),
                "adjusted_p": min(1.0, 3 * float(p)),
            }
        )
    if len(rows) != 3:
        raise ValueError("Missing stratum")
    return {"comparisons": rows}


def run(output, campaign, plan_only=False, refine=False):
    root = safe_output_path(output, "dendrites", campaign)
    root.mkdir(exist_ok=True, parents=True)
    target = root / "study.json"
    plan = design(refine)
    plan["campaign"] = campaign
    lock = root / "study.lock"
    with lock.open("x"):
        pass
    try:
        if not target.exists():
            if any(path != lock for path in root.iterdir()):
                raise ValueError("Campaign occupied")
            save_json(plan, target)
        elif load_json(target) != plan:
            raise ValueError("Incompatible study plan")
        if plan_only:
            return root
        rows = []
        fingerprint = _digest(target)
        hashes = {}
        for key, job in plan["runs"].items():
            folder = root / key
            if folder.is_symlink():
                raise ValueError("Refusing symlink")
            if not folder.exists():
                with TemporaryDirectory(dir=root) as workspace:
                    tmp = Path(workspace)
                    metrics = _simulate(tmp, DendriteConfig(**job["config"]))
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
                raise ValueError("Invalid evidence")
            rows.append(
                {"condition": job["condition"], "run_id": key, **job["config"], **record["metrics"]}
            )
        frame = pd.DataFrame(rows)
        summary = summarize(frame)
        frame.to_csv(root / "runs.csv", index=False)
        summary.to_csv(root / "summary.csv", index=False)
        save_json(compare(frame, refine), root / "comparisons.json")
        save_json(
            {
                "plan_sha256": fingerprint,
                "run_sha256": hashes,
                "tables": {
                    f: _digest(root / f) for f in ("runs.csv", "summary.csv", "comparisons.json")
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
    parser.add_argument(
        "--refine", action="store_true", help="Independent dt study at 47 aggregates"
    )
    print(run(**vars(parser.parse_args())))
