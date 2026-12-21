"""Contracts for planar films and scientific plates."""

import csv
import json
import shutil
import subprocess
from dataclasses import asdict

import numpy as np
import pytest
from PIL import Image

from pedot_sim.dendrites import DendriteConfig, simulate_dendrites
from pedot_sim.growth_film import Recording, Scene, frame_map, render
from pedot_sim.utils_io import save_json


@pytest.fixture()
def run(tmp_path):
    root = tmp_path / "seed42"
    root.mkdir()
    cfg = DendriteConfig(nx=17, ny=11, wire_length=3, n_particles=63, steps=13, snapshot_stride=3)
    sim = simulate_dendrites(cfg)
    save_json(asdict(cfg), root / "params.json")
    save_json(
        {
            "status": "completed",
            "seed": cfg.seed,
            "transport_scheme": cfg.transport_scheme,
            "provenance": {},
        },
        root / "metadata.json",
    )
    save_json(sim["metrics"], root / "metrics.json")
    np.savez_compressed(
        root / "morphology.npz",
        **{k: sim[k] for k in ("initial_owner", "owner", "snapshots", "snapshot_times")},
    )
    with (root / "timeseries.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=sim["records"][0])
        writer.writeheader()
        writer.writerows(sim["records"])
    return root


def test_nonuniform_zero_order_hold_including_terminal():
    assert frame_map(np.array([0, 0.49, 0.52, 2]), 9).tolist() == [0, 0, 1, 2, 2, 2, 2, 2, 3]


def test_pixels_preserve_occupied_cells_and_lower_origin(run):
    rec = Recording.read(run)
    scene = Scene(rec, 960)
    for i in [0, -1]:
        for chronology in [False, True]:
            image = np.asarray(scene.image(i, chronology=chronology))
            initial = np.asarray(scene.image(0, chronology=chronology))
            for (y, x), label in np.ndenumerate(rec.states[i]):
                px = scene.left + x * scene.size + scene.size // 2
                py = scene.bottom - (y + 1) * scene.size + scene.size // 2
                if rec.states[0, y, x]:
                    assert image[py, px, 0] > image[py, px, 2]
                elif 0 <= py < image.shape[0]:
                    assert bool((image[py, px] != initial[py, px]).any()) == bool(label)
                else:
                    assert label == 0


def test_mismatch_prevents_export(run):
    data = run / "morphology.npz"
    with np.load(data) as archive:
        saved = dict(archive)
    saved["snapshots"][1, 5, 0] = 0
    np.savez_compressed(data, **saved)
    with pytest.raises(ValueError, match="relabelled"):
        Recording.read(run)


def test_wrong_termination_prevents_export(run):
    m = run / "metrics.json"
    wrong = json.loads(m.read_text())
    wrong["bridged"] = not wrong["bridged"]
    save_json(wrong, m)
    with pytest.raises(ValueError, match="termination"):
        Recording.read(run)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Optional FFmpeg tools"
)
def test_encode_and_read_video_and_plate(run, tmp_path):
    out = tmp_path / "film"
    render(run, out, 960, 24, 1)
    info = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=width,height,nb_frames",
            "-of",
            "json",
            str(out / "growth.mp4"),
        ],
        text=True,
    )
    assert json.loads(info)["streams"][0] == {"width": 960, "height": 540, "nb_frames": "24"}
    assert Image.open(out / "growth-chronology.png").size == (3195, 2790)
    assert b"<svg" in (out / "growth-chronology.svg").read_bytes()
    assert (out / "growth-chronology.pdf").read_bytes().startswith(b"%PDF")
    assert json.loads((out / "manifest.json").read_text())["video"]["source_indices"][-1] == 5
    with pytest.raises(FileExistsError):
        render(run, out, 960, 24, 1)
