"""Keep CLI summaries accurate at the scales these models operate in."""

from types import SimpleNamespace

import pandas as pd

from pedot_sim import cli, runner_batch, runner_single


def test_single_summary_preserves_submicron_standard_deviation(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_config", lambda path: None)
    monkeypatch.setattr(runner_single, "run_single", lambda **kwargs: {"UI": 1.74976e-7})
    args = SimpleNamespace(
        config=tmp_path / "config.json", output_base=tmp_path, campaign_id="smoke", run_id="one"
    )
    assert cli._cmd_run_single(args) == 0
    assert "Thickness std. : 1.7498e-07 m" in capsys.readouterr().out


def test_batch_summary_preserves_submicron_standard_deviation(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_config", lambda path: None)
    monkeypatch.setattr(
        runner_batch, "run_batch", lambda **kwargs: pd.DataFrame({"UI": [1e-7, 2e-7]})
    )
    args = SimpleNamespace(
        config=tmp_path / "config.json", output_base=tmp_path, campaign_id="smoke", max_workers=1
    )
    assert cli._cmd_run_batch(args) == 0
    assert "Mean thickness std. : 1.5000e-07 m" in capsys.readouterr().out
