"""Plan-first direct-wire waveform experiments; no graphics or experimental calibration."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .dendrites import DendriteConfig, simulate_dendrites
from .utils_io import load_json, runtime_provenance, safe_output_path, save_json, save_npz

FACTORS = ("amplitude_V", "period_steps", "offset_V", "duty_cycle")
STAGES = ("legacy", "reference", "screen", "short-gap", "confirmation", "refinement")


def study_plan(stage: str, replicates: int) -> dict:
    """Freeze all runs before observing outcomes. Seeds are stable under extension."""
    if stage not in STAGES or type(replicates) is not int or not 1 <= replicates <= 1000:
        raise ValueError("Choose a known stage and 1–1000 independent replicates")
    reference = DendriteConfig()
    conditions = {}
    if stage == "legacy":
        if replicates != 10:
            raise ValueError("Historical upwind replay requires ten replicates per period")
        for period in (20, 40, 80):
            conditions[f"upwind_{period}"] = replace(
                reference, period_steps=float(period), transport_scheme="upwind"
            )
    elif stage == "reference":
        conditions["reference"] = reference
    elif stage in ("screen", "short-gap"):
        base = reference
        if stage == "short-gap":
            # Preserve initial fluid occupancy fraction to the nearest aggregate.
            base = replace(reference, wire_length=25, n_particles=round(500 * 2351 / 2441))
        conditions["reference"] = base
        conditions["zero"] = replace(base, amplitude_V=0.0)
        for a, b, c in product((-1, 1), repeat=3):
            d = a * b * c
            name = "drive_" + "".join("H" if x > 0 else "L" for x in (a, b, c, d))
            conditions[name] = replace(
                base,
                amplitude_V=5.0 + 2 * a,
                period_steps=60.0 + 20 * b,
                offset_V=1.5 * c,
                duty_cycle=0.5 + 0.15 * d,
            )
    else:
        # Independent balanced amplitude contrast, not selected using the screen.
        for amplitude in (3, 5, 7):
            for dt in (1.0, 0.5, 0.25) if stage == "refinement" else (1.0,):
                conditions[f"amp{amplitude}_dt{dt:g}"] = replace(
                    reference, amplitude_V=float(amplitude), integration_dt=dt
                )
    runs = {}
    for index, (condition, cfg) in enumerate(conditions.items()):
        for rep in range(replicates):
            seed = (
                42 + 10 * index + rep
                if stage == "legacy"
                else 100_000 * STAGES.index(stage) + 1000 * index + rep
            )
            cfg_run = replace(cfg, seed=seed)
            cfg_run.validate()
            runs[f"{condition}_{rep:04d}"] = {"condition": condition, "config": asdict(cfg_run)}
    return {
        "schema": 1,
        "stage": stage,
        "replicates": replicates,
        "runs": runs,
        "primary_endpoint": "first four-neighbour contact by planned horizon",
        "censoring": "administrative only; no fitted physical time or length",
        "assumptions": "ideal networks; phenomenological attachment; no post-contact solution",
        "potential_tolerance": "1e-8 * max(1, abs(applied voltage))",
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc() -> str:
    return datetime.now(UTC).isoformat()


def morphology(owner: np.ndarray, initial: np.ndarray) -> dict:
    """Deposit-only pixel geometry; graph degrees use same-owner four-neighbours."""
    mask = (owner != 0) & (initial == 0)
    degree = np.zeros_like(owner, dtype=int)
    for axis in (0, 1):
        a, b = np.moveaxis(owner, axis, 0), np.moveaxis(degree, axis, 0)
        edges = (a[1:] == a[:-1]) & (a[1:] != 0)
        b[1:] += edges
        b[:-1] += edges
    xy = np.argwhere(mask)
    radius = anisotropy = None
    if len(xy):
        centered = xy - xy.mean(axis=0)
        eig = np.linalg.eigvalsh(centered.T @ centered / len(xy))
        radius = float(np.sqrt(eig.sum()))
        if radius:
            anisotropy = float((eig[1] - eig[0]) / eig.sum())
    return {
        "left_extension_cells": int(
            np.where(owner == 1)[1].max() - np.where(initial == 1)[1].max()
        ),
        "right_extension_cells": int(
            np.where(initial == 2)[1].min() - np.where(owner == 2)[1].min()
        ),
        "terminal_pixels": int((mask & (degree == 1)).sum()),
        "high_degree_pixels": int((mask & (degree >= 3)).sum()),
        "radius_gyration_cells": radius,
        "anisotropy": anisotropy,
    }


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Exact two-sided binomial intervals and RMST with administrative censoring."""
    if frame.empty or frame.seed.duplicated().any() or frame.condition.isna().any():
        raise ValueError("Missing condition or non-independent seeds")
    summaries = []
    for name, group in frame.groupby("condition"):
        horizon = float(group.steps.iloc[0])
        if not np.isfinite(horizon) or horizon <= 0 or not group.steps.eq(horizon).all():
            raise ValueError("Each condition needs one positive finite horizon")
        event = group.bridged.to_numpy()
        elapsed = group.elapsed_model_steps.to_numpy(float)
        if (
            event.dtype.kind != "b"
            or not np.isfinite(elapsed).all()
            or ((elapsed <= 0) | (elapsed > horizon) | (~event & (elapsed != horizon))).any()
        ):
            raise ValueError("Invalid event or incomplete observation")
        n, k = len(group), int(event.sum())
        ci = binomtest(k, n).proportion_ci(method="exact", confidence_level=0.95)
        row = {
            "condition": name,
            "steps": horizon,
            "replicates": n,
            "bridges": k,
            "censored": n - k,
            "risk": k / n,
            "exact95_low": ci.low,
            "exact95_high": ci.high,
            "restricted_mean_steps": elapsed.mean(),
            "restricted_mean_se": elapsed.std(ddof=1) / np.sqrt(n) if n > 1 else None,
        }
        for metric in (
            "deposited_cells",
            "minimum_gap_cells",
            "area_asymmetry",
            "radius_gyration_cells",
            "terminal_pixels",
            "anisotropy",
            "deposited_cells_per_model_step",
        ):
            if metric in group:
                values = group[metric].dropna().astype(float)
                row[metric + "_n"] = len(values)
                row[metric + "_mean"] = values.mean() if len(values) else None
                row[metric + "_sd"] = values.std() if len(values) > 1 else None
        summaries.append(row)
    return pd.DataFrame(summaries)


def _simulate(folder: Path, cfg: DendriteConfig) -> dict:
    start, clock = _utc(), time.perf_counter()
    result = simulate_dendrites(cfg)
    duration = time.perf_counter() - clock
    records = pd.DataFrame(result["records"])
    if records.inventory_error_cells.ne(0).any() or records.bridged.iloc[:-1].any():
        raise ValueError("Inventory or first-contact invariant violated")
    records.to_csv(folder / "trace.csv", index=False)
    save_npz(
        {
            k: result[k]
            for k in (
                "owner",
                "initial_owner",
                "snapshots",
                "snapshot_times",
                "potential_owner",
                "potential_V",
                "potential_time",
                "mobile_positions",
            )
        },
        folder / "states.npz",
    )
    deposition = records.loc[
        records.deposited_cells.diff().fillna(records.deposited_cells) > 0, "step"
    ]
    metrics = result["metrics"]
    return {
        **metrics,
        **morphology(result["owner"], result["initial_owner"]),
        "start_utc": start,
        "end_utc": _utc(),
        "solver_seconds": duration,
        "termination": "contact" if metrics["bridged"] else "horizon",
        "max_laplace_residual": result["max_laplace_residual"],
        "first_attachment_step": float(deposition.iloc[0]) if len(deposition) else None,
        "terminal_stall_steps": metrics["elapsed_model_steps"]
        - (float(deposition.iloc[-1]) if len(deposition) else 0.0),
    }


def run_study(
    output: Path, campaign: str, stage: str, replicates: int, *, plan_only: bool = False
) -> Path:
    """Run serially. Only atomically completed runs enter a complete-study summary."""
    plan = study_plan(stage, replicates)
    plan.update(
        campaign=campaign,
        provenance=runtime_provenance(),
        system=platform.system(),
        machine=platform.machine(),
        os_release=platform.release(),
        cpu_count=os.cpu_count(),
        processor=platform.processor(),
    )
    root = safe_output_path(output, "dendrites", campaign)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "study.lock"
    with lock.open("x"):
        pass
    try:
        target = root / "study.json"
        if target.exists():
            if load_json(target) != plan:
                raise ValueError("Plan, environment or source changed; choose a new campaign")
        elif any(p != lock for p in root.iterdir()):
            raise ValueError("Refusing to adopt an existing directory")
        else:
            save_json(plan, target)
        if plan_only:
            return root
        fingerprint = _digest(target)
        runs = []
        hashes = {}
        for key, job in plan["runs"].items():
            folder = root / key
            files = ("trace.csv", "states.npz")
            if folder.is_symlink():
                raise ValueError(f"Unexpected symlink: {key}")
            if not folder.exists():
                with TemporaryDirectory(dir=root) as workspace:
                    tmp = Path(workspace)
                    metrics = _simulate(tmp, DendriteConfig(**job["config"]))
                    record = {
                        "run_id": key,
                        "plan_sha256": fingerprint,
                        "metrics": metrics,
                        "outputs": {f: _digest(tmp / f) for f in files},
                    }
                    save_json(record, tmp / "result.json")
                    (tmp / "checksum").write_text(_digest(tmp / "result.json"))
                    tmp.rename(folder)
            record = load_json(folder / "result.json")
            digest = _digest(folder / "result.json")
            if (
                record["plan_sha256"] != fingerprint
                or record["run_id"] != key
                or (folder / "checksum").read_text() != digest
                or record["outputs"] != {f: _digest(folder / f) for f in files}
            ):
                raise ValueError(f"Run integrity failure: {key}")
            runs.append(
                {"run_id": key, "condition": job["condition"], **job["config"], **record["metrics"]}
            )
            hashes[key] = digest
        frame = pd.DataFrame(runs)
        summary = summarize(frame)
        frame.to_csv(root / "runs.csv", index=False)
        summary.to_csv(root / "summary.csv", index=False)
        save_json(
            {
                "plan_sha256": fingerprint,
                "run_sha256": hashes,
                "tables": {f: _digest(root / f) for f in ("runs.csv", "summary.csv")},
            },
            root / "evidence.json",
        )
        return root
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--plan-only", action="store_true")
    print(run_study(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
