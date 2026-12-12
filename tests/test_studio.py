"""First-launch checks: CLI defaults, packaged example and independent replay."""

from dataclasses import asdict
from importlib.resources import files
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from pedot_sim import cli
from pedot_sim.dendrites import DendriteConfig, simulate_dendrites
from pedot_sim.live import validate_live_config


def test_studio_uses_ephemeral_port_and_keeps_legacy_cli(monkeypatch, tmp_path):
    from pedot_sim import live_server

    launches = []
    monkeypatch.setattr(live_server, "serve_live", lambda *args: launches.append(args))
    for args in (["studio"], ["studio", "--output-base", str(tmp_path), "--no-browser"],
                 ["serve-live"]):
        with pytest.raises(SystemExit) as exit_info:
            cli.main(args)
        assert exit_info.value.code == 0
    directory = Path("data/live_workspace")
    assert launches == [(directory, 0, True), (tmp_path, 0, False), (directory, 8765, False)]


def test_doctor_reports_optional_tools_without_requiring_them(monkeypatch, capsys):
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["doctor"])
    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    assert "ffmpeg (optional): not found" in text
    assert "blender (optional): not found" in text
    assert f"Python {sys.version.split()[0]}" in text


def test_bundled_example_matches_fresh_solver_recording():
    source = files("pedot_sim").joinpath("web", "example.json")
    example = json.loads(source.read_bytes())
    config = validate_live_config(example["config"])
    assert config == DendriteConfig(nx=21, ny=15, wire_length=4, n_particles=90,
                                    steps=80, snapshot_stride=8, seed=42)
    states = []
    result = simulate_dendrites(config, observer=states.append)
    assert len(states) == len(example["history"]) == 81
    for snapshot, row in zip(states, example["history"], strict=True):
        assert snapshot["time"] == row["time"]
        assert snapshot["applied_voltage_V"] == row["applied_voltage_V"]
        for key, value in snapshot["metrics"].items():
            assert value == row[key]
    expected = states[::example["frame_stride"]]
    assert len(expected) == len(example["samples"]) == 11
    for i, (snapshot, frame) in enumerate(zip(expected, example["samples"], strict=True)):
        assert frame["frame_index"] == i
        for key in ("time", "interval_index", "potential_time", "applied_voltage_V", "metrics"):
            assert frame[key] == snapshot[key]
        for key in ("owner", "initial_owner", "mobile_positions", "potential_owner"):
            np.testing.assert_array_equal(frame[key], snapshot[key])
        np.testing.assert_allclose(frame["potential_V"], snapshot["potential_V"],
                                   rtol=1e-10, atol=1e-11)
    assert example["termination_reason"] == "horizon"
    assert not result["metrics"]["bridged"]
    assert result["metrics"]["deposited_cells"] == 63
    assert result["metrics"]["minimum_gap_cells"] == 2


def test_control_preset_has_zero_deposition():
    config = validate_live_config({**asdict(DendriteConfig()), "amplitude_V": 0, "offset_V": 0})
    result = simulate_dendrites(config)
    assert all(r["deposited_cells"] == 0 for r in result["records"])
    assert all(r["applied_voltage_V"] == 0 for r in result["records"])
