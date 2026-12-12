"""Numerical display contracts for field and comparison sequences."""

from types import SimpleNamespace

import numpy as np
import pytest

from pedot_sim.drive_films import Data, field_xy, potential_rgb, validate_pair
from pedot_sim.growth_film import digest
from pedot_sim.utils_io import save_json


def test_affine_field_and_charge_independent_sign():
    y, x = np.indices((8, 9))
    v = 3 * x - 2 * y
    for sign in (-1, 0, 1):
        ex, ey = field_xy(sign * v)
        assert np.all(ex == -3 * sign)
        assert np.all(ey == 2 * sign)


def test_colorbar_zero_reference_both_polarities():
    a, b, c = potential_rgb([-5.0, 0.0, 5.0], 5.0)
    assert a[2] > a[0]
    assert c[0] > c[2]
    np.testing.assert_array_equal(b, potential_rgb(0.0, 0.0))


def run(seed=42, steps=10, amp=5):
    return SimpleNamespace(c={"amplitude_V": amp, "seed": seed}, t=np.arange(steps))


def test_confound_or_time_grid_fails_comparison():
    validate_pair(run(), run(amp=2.5), "amplitude")
    with pytest.raises(ValueError, match="factor"):
        validate_pair(run(), run(seed=21, amp=2.5), "amplitude")
    with pytest.raises(ValueError, match="time grids"):
        validate_pair(run(), run(seed=21, steps=8), "diversity")


@pytest.mark.parametrize("wrong", ["time", "geometry", "none"])
def test_potential_never_uses_post_attachment_geometry(tmp_path, wrong):
    a = np.zeros((2, 1, 2, 4), dtype=np.int8)
    a[..., 0] = 1
    a[..., -1] = 2
    a[1, 0, 0, 1] = 1
    m = np.zeros_like(a, dtype=bool)
    m[0, 0, 0, 1] = True
    v = np.broadcast_to(np.linspace(3, 0, 4), a[:1].shape).copy()
    if wrong == "geometry":
        v[..., 0] = 2
    p = tmp_path / "states.npz"
    np.savez(
        p,
        owner=a,
        mobile=m,
        time=[0, 1],
        gap=[2, 1],
        potential_V=v,
        field_time=[0.4 if wrong == "time" else 0.5],
        drive_V=[3],
    )
    save_json(
        {
            "schema": "direct-wire-volume-v1",
            "axes": "time,z,y,x",
            "sha256": digest(p),
            "elapsed": 1,
            "config": {
                "nx": 4,
                "ny": 2,
                "nz": 1,
                "steps": 1,
                "n_particles": 1,
                "amplitude_V": 3,
                "offset_V": 0,
            },
            "contact_time": None,
            "termination": "horizon",
            "deposited_voxels": 1,
            "minimum_gap_cells": 1,
        },
        tmp_path / "manifest.json",
    )
    if wrong == "none":
        observed = Data(tmp_path)
        assert observed.v[0, 0, 0, 1] == 2
        assert observed.a[0, 0, 0, 1] == 0 and observed.a[1, 0, 0, 1] == 1
    else:
        with pytest.raises(ValueError, match="pre-attachment|conductor"):
            Data(tmp_path)
