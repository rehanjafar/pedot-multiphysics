from base64 import b64decode
import json
import re

import numpy as np
import pytest

from pedot_sim.growth_explorer import explorer_payload, write_growth_explorer


def lattice():
    initial = np.array([[1, 0, 0], [0, 0, 2]], dtype=np.uint8)
    later = initial.copy()
    later[0, 1], later[1, 1] = 1, 2
    return initial, later


def test_export_contains_exact_frames_counts_coordinates_and_times(tmp_path):
    initial, later = lattice()
    stream = [initial, initial, later]
    path = tmp_path / write_growth_explorer(tmp_path, stream, [0.0, 0.4, 4.7], initial)
    html = path.read_text(encoding="utf-8")
    doc = json.loads(re.search(r'id="growth-data">(.*?)</script>', html).group(1))
    assert (doc["width"], doc["height"], doc["origin"]) == (3, 2, "lower")
    assert (doc["spaceUnit"], doc["timeUnit"]) == ("lattice_cell", "model_step")
    rows = doc["frames"]
    assert [frame["time"] for frame in rows] == [0.0, 0.4, 4.7]
    assert [(frame["driven"], frame["grounded"]) for frame in rows] == [(0, 0), (0, 0), (1, 1)]
    assert [b64decode(frame["cells"]) for frame in rows] == [frame.tobytes() for frame in stream]
    assert "http://" not in html and "https://" not in html


def test_large_archives_keep_actual_endpoints_and_indices():
    initial, later = lattice()
    stream = [initial, initial, initial, later, later, later]
    data = explorer_payload(stream, [0, 1, 5, 6, 7, 12], initial, byte_budget=18)
    assert data["recorded"] == 6
    assert [f["sourceIndex"] for f in data["frames"]] == [0, 2, 5]
    assert [f["time"] for f in data["frames"]] == [0, 5, 12]


@pytest.mark.parametrize("times", ([0, 0], [0, float("nan")], [2, 1], [-1, 1], [0]))
def test_bad_time_axes_do_not_look_like_recorded_results(times):
    initial, later = lattice()
    with pytest.raises(ValueError, match="timestamp"):
        explorer_payload([initial, later], times, initial)


def test_bad_electrode_label_is_rejected():
    initial, later = lattice()
    later[0, 0] = 2
    with pytest.raises(ValueError, match="initial wire"):
        explorer_payload([initial, later], [0, 1], initial)
