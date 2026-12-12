"""Post-hoc pre-contact comparison at one quarter of the drive period."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from verify_waveforms import verify


def extract(root):
    verify(root)
    frame = pd.read_csv(root / "runs.csv")
    cohort = frame[frame.n_particles == 47]
    rows = []
    for run in cohort.itertuples():
        trace = pd.read_csv(root / run.run_id / "trace.csv")
        early = trace[trace.step == 10.0]
        if run.elapsed_model_steps <= 10 or len(early) != 1 or run.period_steps != 40:
            raise ValueError("Step ten must be observed before any contact in every run")
        observation = early.iloc[0]
        rows.append(
            {
                "run_id": run.run_id,
                "seed": run.seed,
                "condition": run.condition,
                "amplitude_V": run.amplitude_V,
                "integration_dt": run.integration_dt,
                "step": 10,
                "deposited_cells": observation.deposited_cells,
                "minimum_gap_cells": observation.minimum_gap_cells,
            }
        )
    pd.DataFrame(rows).to_csv(root / "early.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dirs", type=Path, nargs="+")
    for directory in parser.parse_args().campaign_dirs:
        extract(directory)
