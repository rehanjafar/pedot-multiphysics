"""Tests of the inventory probe's planned groups and binary inference."""

from pathlib import Path

import pandas as pd
import pytest


def test_inventory_disjoint_and_balanced(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    from inventory_probe import compare, design

    frame = pd.DataFrame([j["config"] for j in design()["runs"].values()])
    assert not frame.seed.duplicated().any()
    assert len(frame) == 180
    assert frame.attachment_probability.eq(0.25).all()
    assert set(frame.n_particles) == {19, 47, 74}
    frame["bridged"] = (frame.amplitude_V == 7.0) & (frame.n_particles == 47)
    rows = compare(frame)["comparisons"]
    assert [r["risk_difference_7_minus_3"] for r in rows] == [0, 1, 0]
    assert rows[1]["adjusted_p"] == pytest.approx(3 * rows[1]["fisher_p"], abs=1.0e-25)
    assert rows[0]["adjusted_p"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        compare(frame.iloc[:-1])
