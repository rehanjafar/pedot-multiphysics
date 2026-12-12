"""Independent checks of screening geometry, censored inference and recorded evidence."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pedot_sim import waveform_study as study
from pedot_sim.dendrites import DendriteConfig, initial_electrodes


def test_registered_resolution_four_design_and_disjoint_seeds():
    seen = set()
    for stage in study.STAGES:
        runs = study.study_plan(stage, 10)["runs"]
        seeds = [job["config"]["seed"] for job in runs.values()]
        assert not seen.intersection(seeds)
        assert len(seeds) == len(set(seeds))
        seen.update(seeds)
        if stage == "legacy":
            assert seeds == list(range(42, 72))
            assert all(job["config"]["transport_scheme"] == "upwind" for job in runs.values())
    plan = study.study_plan("screen", 1)["runs"]
    drive = np.array(
        [
            [job["config"][f] for f in study.FACTORS]
            for job in plan.values()
            if job["condition"].startswith("drive_")
        ]
    )
    codes = np.sign(drive - drive.mean(axis=0))
    np.testing.assert_array_equal(codes.T @ codes, 8 * np.eye(4))
    np.testing.assert_array_equal(codes.prod(axis=1), np.ones(8))
    larger = study.study_plan("screen", 30)["runs"]
    assert all(v == larger[k] for k, v in plan.items())
    assert plan["reference_0000"]["config"]["wire_length"] == 10
    short = study.study_plan("short-gap", 1)["runs"]["reference_0000"]["config"]
    assert short["wire_length"] == 25 and short["n_particles"] == 482


def test_exact_risk_with_administrative_censoring_and_contact_on_horizon():
    frame = pd.DataFrame(
        {
            "condition": ["a"] * 10,
            "steps": [400] * 10,
            "seed": range(10),
            "bridged": [False] * 10,
            "elapsed_model_steps": [400.0] * 10,
        }
    )
    row = study.summarize(frame).iloc[0]
    assert row.exact95_high == pytest.approx(1 - 0.025**0.1)
    assert row.exact95_low == 0 and row.restricted_mean_steps == 400
    assert row.censored == 10 and row.bridges == 0
    frame.loc[0, "elapsed_model_steps"] = 100.0
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(frame)
    frame.loc[:1, "bridged"] = True
    row = study.summarize(frame).iloc[0]
    assert row.bridges == 2 and row.restricted_mean_steps == 370
    assert row.restricted_mean_se == pytest.approx(30)
    with pytest.raises(ValueError, match="non-independent"):
        study.summarize(pd.concat([frame, frame]))
    frame.loc[1, "steps"] = 500
    with pytest.raises(ValueError, match="horizon"):
        study.summarize(frame)


def test_morphology_empty_line_and_fork():
    initial = initial_electrodes(DendriteConfig())
    assert study.morphology(initial, initial)["anisotropy"] is None
    owner = initial.copy()
    owner[20, 10:15] = 1
    line = study.morphology(owner, initial)
    assert line["radius_gyration_cells"] == pytest.approx(np.sqrt(2))
    assert line["anisotropy"] == 1 and line["terminal_pixels"] == 1
    assert line["left_extension_cells"] == 5 and line["right_extension_cells"] == 0
    owner[19, 12] = 1
    fork = study.morphology(owner, initial)
    assert fork["terminal_pixels"] == 2 and fork["high_degree_pixels"] == 1


def test_freeze_run_resume_and_reject_modified_evidence(tmp_path, monkeypatch):
    cfg = replace(DendriteConfig(), nx=13, ny=9, wire_length=3, n_particles=5, steps=4)
    monkeypatch.setattr(study, "DendriteConfig", lambda **kw: replace(cfg, **kw))
    root = study.run_study(tmp_path, "example", "reference", 2, plan_only=True)
    assert not (root / "runs.csv").exists()
    study.run_study(tmp_path, "example", "reference", 2)
    frame = pd.read_csv(root / "runs.csv")
    assert len(frame) == 2 and (frame.inventory_error_cells == 0).all()
    assert (root / "evidence.json").exists()
    monkeypatch.setattr(study, "simulate_dendrites", lambda *_: pytest.fail("unexpected rerun"))
    study.run_study(tmp_path, "example", "reference", 2)
    with pytest.raises(ValueError, match="changed"):
        study.run_study(tmp_path, "example", "reference", 3)
    (root / "reference_0001" / "trace.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="integrity"):
        study.run_study(tmp_path, "example", "reference", 2)
    assert not (root / "study.lock").exists()


def test_analysis_survival_and_balance(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    from analyze_waveforms import contrasts, survival

    data = []
    for job in study.study_plan("screen", 2)["runs"].values():
        cfg = job["config"]
        high = cfg["amplitude_V"] == 7
        data.append(
            {
                "condition": job["condition"],
                **cfg,
                "bridged": high,
                "elapsed_model_steps": 150 if high else 400,
                "deposited_cells": cfg["amplitude_V"] * 5 + cfg["seed"] % 2,
                "minimum_gap_cells": 0 if high else 20,
                "terminal_pixels": 1,
                "area_asymmetry": 0.1,
                "anisotropy": 0.5,
            }
        )
    frame = pd.DataFrame(data)
    estimates = contrasts(frame.sample(frac=1, random_state=42)).set_index(["metric", "factor"])
    assert estimates.loc[("bridged", "amplitude_V"), "high_minus_low"] == 1.0
    effect = estimates.loc[("deposited_cells", "amplitude_V")]
    assert effect.high_minus_low == 20 and effect.lower95 < 20 < effect.upper95
    assert estimates.loc[("deposited_cells", "offset_V"), "high_minus_low"] == 0.0
    with pytest.raises(ValueError, match="balanced"):
        contrasts(frame[:-1])
    curve = survival(frame)
    high = curve.loc[curve.condition == "drive_HHHH"]
    assert high.step.tolist() == [0, 150, 400] and high.survival.tolist() == [1, 0, 0]
    assert curve.loc[curve.condition == "reference", "censored"].tolist() == [0, 2]


def test_paired_exact_and_missing_pair(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    from contact_controls import design, paired

    data = []
    for key, cfg in design()["runs"].items():
        bridge = cfg["wire_length"] == 28
        data.append(
            {
                "condition": key.split("_")[0],
                "seed": cfg["seed"],
                "bridged": bridge,
                "elapsed_model_steps": 100 if bridge else 400,
            }
        )
    frame = pd.DataFrame(data)
    result = paired(frame)
    assert result["mcnemar_exact_p"] == pytest.approx(2 / 1024)
    assert result["restricted_mean_difference_steps_5_minus_11"] == -300
    with pytest.raises(ValueError, match="complete"):
        paired(frame.iloc[:-1])
