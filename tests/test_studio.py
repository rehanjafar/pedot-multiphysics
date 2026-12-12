"""First-launch checks: CLI defaults, packaged example and independent replay."""

from pathlib import Path
import sys

import pytest

from pedot_sim import cli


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
