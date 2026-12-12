"""Synthetic scoring checks and invariants on the bundled original endpoints."""

import math
from pathlib import Path
from runpy import run_path

import pytest

from pedot_sim.literature import load_reference_tables

RESEARCH = Path(__file__).resolve().parents[1] / "docs" / "research"
contact = run_path(str(RESEARCH / "compare_contacts.py"))
offsets = run_path(str(RESEARCH / "offset_evidence.py"))
read_unique, score = contact["read_unique"], contact["score"]
extract, signed_area = offsets["extract"], offsets["signed_area"]


def test_scale_invariance_and_sign_convention():
    tables, _ = load_reference_tables()
    rows = tables["offset_morphology"]
    assert len(rows) == 10
    for r in rows.itertuples():
        a, b = r.driven_area_m2, r.grounded_area_m2
        assert signed_area(a, b) * r.offset_V > 0
        assert signed_area(a, b) == pytest.approx(signed_area(3.8416 * a, 3.8416 * b))
        assert signed_area(a, b) == -signed_area(b, a)
    for bad in (-1, math.inf, math.nan):
        assert signed_area(2, bad) is None
    assert signed_area(0, 0) is None
    assert signed_area(1, 1) == 0


def test_amplitude_endpoint_not_last_frame():
    tables, _ = load_reference_tables()
    traces = tables["growth_traces"]
    exact = 0
    for r in tables["amplitude_morphology"].itertuples():
        seq = traces.loc[traces.amplitude_V == r.amplitude_V]
        assert seq.time_s.max() > r.completion_time_s
        at = seq.loc[seq.time_s == r.completion_time_s]
        if len(at):
            assert at.projected_area_m2.iloc[0] == r.projected_area_m2
            exact += 1
    assert exact == 5


def test_untrusted_data_refused(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_bytes(b"not the original")
    with pytest.raises(ValueError, match="version 1"):
        extract(source)
    source.write_text("a,b\n1,\n")
    with pytest.raises(ValueError, match="malformed"):
        read_unique(source, ["a", "b"])


@pytest.fixture
def sample():
    attempts = [
        dict(
            attempt_id=str(i),
            condition_id=c,
            batch_id=c + "batch",
            protocol_id="optical",
            split="train" if c == "A" else "test",
            horizon_s="100",
            elapsed_s="23" if event else "100",
            contact=str(event),
        )
        for i, (c, event) in enumerate([("A", 1), ("A", 0), ("B", 0), ("C", 1), ("C", 0)])
    ]
    forecasts = [
        dict(condition_id=c, protocol_id="optical", horizon_s="100", probability=p)
        for c, p in [("B", "0"), ("C", "0.5")]
    ]
    return attempts, forecasts


def test_balance_conditions_not_frames_or_counts(sample):
    result = score(*sample)
    assert result["condition_balanced_brier"] == 0.125
    assert result["condition_balanced_baseline"] == 0.25


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("condition_id", "A"),
        ("batch_id", "Abatch"),
        ("attempt_id", "0"),
        ("elapsed_s", "99"),
        ("contact", "maybe"),
        ("horizon_s", "101"),
        ("protocol_id", "current"),
    ],
)
def test_invalid_attempts_do_not_score(sample, field, value):
    attempts, forecasts = sample
    attempts[2][field] = value
    with pytest.raises(ValueError):
        score(attempts, forecasts)


def test_no_post_hoc_forecast_selection(sample):
    a, f = sample
    for bad in [
        f[:1],
        f + f,
        [dict(f[0], probability="nan"), f[1]],
        [dict(f[0], protocol_id="other"), f[1]],
        [dict(f[0], horizon_s="99"), f[1]],
    ]:
        with pytest.raises(ValueError):
            score(a, bad)
