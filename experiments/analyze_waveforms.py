"""Independent analysis of completed waveform study campaigns."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

from pedot_sim.utils_io import save_json
from pedot_sim.waveform_study import FACTORS, summarize


def survival(frame):
    """First-contact survival at observed event times and the administrative cutoff."""
    summarize(frame)  # Enforce no early censoring or duplicated random streams.
    rows = []
    for name, group in frame.groupby("condition"):
        horizon = group.steps.iloc[0]
        elapsed = group.elapsed_model_steps
        events = elapsed[group.bridged]
        for step in sorted({0.0, *events, horizon}):
            rows.append(
                {
                    "condition": name,
                    "step": step,
                    "at_risk": int((elapsed >= step).sum()),
                    "events": int((events == step).sum()),
                    "censored": int((~group.bridged).sum()) if step == horizon else 0,
                    "survival": 1 - (events <= step).sum() / len(group),
                }
            )
    return pd.DataFrame(rows)


def contrasts(frame):
    """Balanced high-minus-low difference of arm means, not pooled binomial trials."""
    arms = frame[frame.condition.str.startswith("drive_")]
    sizes = arms.groupby("condition").size()
    if len(sizes) != 8 or sizes.nunique() != 1:
        raise ValueError("Require eight balanced fractional-factorial arms")
    coded = arms.groupby("condition")[list(FACTORS)].first()
    if (
        not (coded.nunique() == 2).all()
        or (arms.groupby("condition")[list(FACTORS)].nunique() != 1).any().any()
    ):
        raise ValueError("Invalid factor levels")
    signs = np.sign(coded - coded.mean())
    if not np.array_equal(signs.T @ signs, 8 * np.eye(4)) or not signs.prod(axis=1).eq(1).all():
        raise ValueError("Design is not the registered fraction")
    rows = []
    n = int(sizes.iloc[0])
    for metric in (
        "bridged",
        "elapsed_model_steps",
        "deposited_cells",
        "minimum_gap_cells",
        "terminal_pixels",
        "area_asymmetry",
        "anisotropy",
    ):
        stats = arms.groupby("condition")[metric].agg(["mean", "var", "count"])
        if not stats["count"].eq(n).all():
            continue  # Undefined metrics never silently unbalance a contrast.
        for factor in FACTORS:
            weights = signs[factor] / 4
            effect = float(weights @ stats["mean"])
            low = high = None
            if metric == "bridged":
                # Joint coverage >=95% over eight arms, by the union bound.
                bounds = [
                    binomtest(int(k), n).proportion_ci(1 - 0.05 / 8, method="exact")
                    for k in arms.groupby("condition").bridged.sum()
                ]
                lower, upper = np.asarray(bounds).T
                low = weights @ np.where(weights > 0, lower, upper)
                high = weights @ np.where(weights > 0, upper, lower)
            elif n > 1:
                variances = weights**2 * stats["var"] / n
                if variances.sum() > 0:
                    dof = variances.sum() ** 2 / (variances**2 / (n - 1)).sum()
                    margin = t.ppf(0.975, dof) * np.sqrt(variances.sum())
                    low, high = effect - margin, effect + margin
            rows.append(
                {
                    "metric": metric,
                    "factor": factor,
                    "replicates_per_arm": n,
                    "high_minus_low": effect,
                    "lower95": low,
                    "upper95": high,
                }
            )
    return pd.DataFrame(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(root: Path) -> None:
    manifest = json.loads((root / "evidence.json").read_text())
    plan = json.loads((root / "study.json").read_text())
    if manifest["plan_sha256"] != digest(root / "study.json") or manifest["tables"][
        "runs.csv"
    ] != digest(root / "runs.csv"):
        raise ValueError("Evidence mismatch")
    frame = pd.read_csv(root / "runs.csv")
    if set(frame.run_id) != set(plan["runs"]) or frame.run_id.duplicated().any():
        raise ValueError("Missing or duplicated runs")
    tables = {"survival.csv": survival(frame)}
    if plan["stage"] in ("screen", "short-gap"):
        tables["contrasts.csv"] = contrasts(frame)
    for name, data in tables.items():
        data.to_csv(root / name, index=False)
    save_json(
        {
            "input_manifest": digest(root / "evidence.json"),
            "analysis_sha256": digest(Path(__file__)),
            "outputs": {name: digest(root / name) for name in tables},
        },
        root / "analysis.json",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    analyze(parser.parse_args().campaign_dir)
