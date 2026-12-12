"""A projection must never become evidence of a connected path."""

import numpy as np
import pytest

from pedot_sim.growth_film import digest
from pedot_sim.utils_io import save_json
from pedot_sim.volume_film import camera, contact_section, facets, read_volume


def test_pair_plane_contains_both_labels_for_each_contact_orientation():
    for axis in (0, 1, 2):
        a = np.zeros((4, 4, 4), dtype=int)
        a[1, 1, 1] = 1
        b = np.array([1, 1, 1])
        b[axis] += 1
        a[tuple(b)] = 2
        chosen, index, lo, hi = contact_section(a)
        section = np.take(a, index, axis=chosen)
        assert section[tuple(lo)] == 1 and section[tuple(hi)] == 2
        assert abs(lo - hi).sum() == 1


def test_diagonal_is_not_contact():
    a = np.zeros((3, 4, 3), dtype=int)
    a[0, 0, 1] = 1
    a[0, 1, 2] = 2
    with pytest.raises(ValueError, match="No verified"):
        contact_section(a)


def test_exterior_faces_and_right_handed_camera_coordinates():
    a = np.array([[[1, 1, 0, 2]]])
    f, n, k, _ = facets(a, a)
    assert f.shape == (16, 4, 3)
    assert np.all(k == 0)
    assert np.max(abs(f[:, :, 0])) == 2
    assert np.all(np.sum(n * n, axis=1) == 1)
    for t in (0, 0.5, 1):
        basis = camera(t)
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-14)
        assert basis[0, 0] > 0 and basis[1, 2] < 0


def test_invalid_gap_and_wrong_archive_digest(tmp_path):
    owner = np.array([[[[1, 0, 2]]], [[[1, 1, 2]]]], dtype=np.int8)
    p = tmp_path / "states.npz"
    np.savez(
        p,
        owner=owner,
        mobile=np.array([[[[0, 1, 0]]], [[[0, 0, 0]]]], dtype=bool),
        time=[0, 1],
        gap=[1, 1],
    )
    m = {
        "schema": "direct-wire-volume-v1",
        "axes": "time,z,y,x",
        "sha256": "bad",
        "elapsed": 1,
        "config": {"nx": 3, "ny": 1, "nz": 1, "n_particles": 1},
    }
    save_json(m, tmp_path / "manifest.json")
    with pytest.raises(ValueError, match="hash"):
        read_volume(tmp_path)
    m["sha256"] = digest(p)
    save_json(m, tmp_path / "manifest.json")
    with pytest.raises(ValueError, match="Invalid gap"):
        read_volume(tmp_path)
