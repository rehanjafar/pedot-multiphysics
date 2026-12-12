"""Volumetric reference: numerical checks, first-passage rules, archive semantics."""

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
from scipy.ndimage import label

from pedot_sim import volume
from pedot_sim.dendrites import DendriteConfig, simulate_dendrites, solve_network_potential
from pedot_sim.volume import VolumeConfig, electrodes, gap, hop_rates, record, simulate, solve_unit


def test_insulated_parallel_plates_linear_in_all_sections():
    c = VolumeConfig(nx=9, ny=5, nz=4, wire_width=5, wire_length=1, wire_depth=4, n_particles=3)
    owner = electrodes(c)
    unit, residual = solve_unit(owner)
    expected = np.broadcast_to(np.linspace(1, 0, c.nx), owner.shape)
    np.testing.assert_allclose(unit, expected, atol=1e-12)
    assert residual < 1e-12


def test_manufactured_3d_laplace_refines_without_changing_box():
    errors = []
    for n in (4, 8, 12):
        # Unit box: Dirichlet on x=0,1; insulated y,z faces between cell centres.
        z, y, x = np.indices((n, n, n + 1))
        k = np.sqrt(2) * np.pi
        exact = (
            np.cos(np.pi * (y + 0.5) / n)
            * np.cos(np.pi * (z + 0.5) / n)
            * np.sinh(k * (1 - x / n))
            / np.sinh(k)
        )
        calc, residual = volume._harmonic(volume._laplacian(x.shape), (x == 0) | (x == n), exact)
        assert residual < 1e-12
        errors.append(np.max(abs(calc - exact)))
    assert errors[0] > 3 * errors[1] and errors[1] > 2 * errors[2]
    assert errors[2] < 0.0031


def test_single_layer_matches_planar_field_and_growth():
    c = VolumeConfig(nz=1, wire_depth=1, n_particles=45, steps=23)
    planar = asdict(c)
    del planar["nz"], planar["wire_depth"]
    owner = electrodes(c)
    unit, _ = solve_unit(owner)
    expected, _ = solve_network_potential(owner[0], 1.0)
    np.testing.assert_allclose(unit[0], expected, atol=1e-12)
    reference = simulate_dendrites(DendriteConfig(**planar))
    trace = simulate(c)
    np.testing.assert_array_equal(trace["owner"][-1, 0], reference["owner"])
    np.testing.assert_array_equal(
        trace["gap"], [gap(owner)] + [row["minimum_gap_cells"] for row in reference["records"]]
    )


def test_isotropic_diffusion_no_wrap_and_charge_direction():
    c = VolumeConfig()
    field = np.zeros((3, 3, 3))
    rates = hop_rates(field, c)
    np.testing.assert_allclose(rates[1, 1, 1], c.diffusion_cells2_per_step)
    assert np.count_nonzero(rates[0, 0, 0]) == 3
    for axis in (0, 1, 2):
        k = (2 - axis) * 2
        assert not np.moveaxis(rates[..., k], axis, 0)[-1].any()
        assert not np.moveaxis(rates[..., k + 1], axis, 0)[0].any()
        ramp = np.indices(field.shape)[axis].astype(float)
        for sign in (-1, 1):
            q = hop_rates(ramp, replace(c, species_charge_sign=sign))[1, 1, 1]
            assert q[k] - q[k + 1] == pytest.approx(-sign * c.mobility_cells2_per_V_step)


def test_face_contact_only_including_axial_direction():
    owner = np.zeros((3, 3, 3), dtype=np.int8)
    owner[0, 0, 0] = 1
    owner[1, 1, 1] = 2
    assert gap(owner) == 2
    owner[1, 1, 0] = 2
    assert gap(owner) == 1
    owner[1, 0, 0] = 2
    assert gap(owner) == 0
    with pytest.raises(ValueError, match="short"):
        solve_unit(owner)


def test_exact_first_contact_no_cascade_or_post_short_field():
    # A filled three-voxel gap with no transport permits one layer each interval.
    c = VolumeConfig(
        nx=5,
        ny=3,
        nz=3,
        wire_length=1,
        wire_width=3,
        wire_depth=3,
        n_particles=27,
        steps=8,
        attachment_probability=1.0,
        mobility_cells2_per_V_step=0.0,
        diffusion_cells2_per_step=0.0,
    )
    for offset, side in ((5.0, 1), (-5.0, 2)):
        a = simulate(replace(c, amplitude_V=0.0, offset_V=offset))
        np.testing.assert_array_equal(a["gap"], [3, 2, 1, 0])
        assert len(a["potential_V"]) == 3
        assert (a["owner"][-1, :, :, 1:4] == side).all()
        np.testing.assert_array_equal(a["field_time"], [0.5, 1.5, 2.5])
    off = simulate(replace(c, amplitude_V=0.0))
    assert (off["gap"] == 3).all()
    assert len(off["time"]) == 9


def test_geometry_replay_inventory_and_field_alignment():
    c = VolumeConfig(steps=12, duty_cycle=0.1375)
    trace = simulate(c)
    second = simulate(c)
    for key, array in trace.items():
        np.testing.assert_array_equal(array, second[key])
    assert 5.5 in trace["time"]
    owner = trace["owner"]
    mobile = trace["mobile"]
    assert not np.any((owner > 0) & mobile)
    assert np.all((owner[:-1] == 0) | (owner[:-1] == owner[1:]))
    deposits = (owner != 0) & (owner[0] == 0)
    totals = (deposits | mobile).sum(axis=(1, 2, 3))
    np.testing.assert_array_equal(totals, c.n_particles)
    assert deposits[-1, :2].any() or deposits[-1, -2:].any()
    for i, field in enumerate(trace["potential_V"]):
        for side in (1, 2):
            assert label(owner[i] == side)[1] == 1
        assert np.all(field[owner[i] == 1] == trace["drive_V"][i])
        assert np.all(field[owner[i] == 2] == 0.0)
        assert (
            np.max(abs((volume._laplacian(field.shape) @ field.ravel())[owner[i].ravel() == 0]))
            < 1e-11
        )
    assert not np.array_equal(simulate(replace(c, seed=43))["mobile"][0], mobile[0])


def test_recording_cli_roundtrip(tmp_path, monkeypatch):
    root = tmp_path / "new"
    config = tmp_path / "c.json"
    config.write_text('{"steps": 3}', encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["volume", str(root), "--config", str(config)])
    volume.main()
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["contact_time"] is None
    assert manifest["sha256"] == hashlib.sha256((root / "states.npz").read_bytes()).hexdigest()
    with np.load(root / "states.npz", allow_pickle=False) as archive:
        for name, data in simulate(VolumeConfig(steps=3)).items():
            np.testing.assert_array_equal(data, archive[name])
    with pytest.raises(FileExistsError):
        record(VolumeConfig(), root)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nx": 0},
        {"nz": 2},
        {"nx": 8},
        {"seed": -1},
        {"nx": 1000},
        {"n_particles": 1400},
        {"amplitude_V": float("inf")},
        {"species_charge_sign": 2},
        {"amplitude_V": -1},
        {"duty_cycle": 1.0},
        {"duty_cycle": 1e-19},
        {"attachment_probability": 1.1},
        {"integration_dt": 0.0},
        {"steps": 4000},
        {"mobility_cells2_per_V_step": 1e6},
    ],
)
def test_invalid_or_excessive_requests(kwargs):
    with pytest.raises(ValueError):
        simulate(VolumeConfig(**kwargs))


def test_exact_faces_preserve_voids_and_have_outward_normals():
    mask = np.zeros((5, 6, 9), dtype=bool)
    mask[1:3, 2:5, 0:3] = True
    mask[1:3, 2:5, 4:7] = True
    faces = volume.surface_quads(mask)
    assert faces.shape == (2 * 2 * (2 * 3 + 2 * 3 + 3 * 3), 4, 3)
    # Two disjoint blocks remain separated by one complete blank x section.
    assert not mask[:, :, 3].any()
    assert not ((faces[:, :, 0] > 2.5) & (faces[:, :, 0] < 3.5)).any()
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 3] - faces[:, 0])
    np.testing.assert_array_equal(np.linalg.norm(normals, axis=1), 1.0)
    centers = faces.mean(axis=1)
    inside = (centers - normals / 2).astype(int)[:, ::-1]
    outside = (centers + normals / 2).astype(int)[:, ::-1]
    assert mask[tuple(inside.T)].all()
    assert not np.pad(mask, 1)[tuple((outside + 1).T)].any()
    assert volume.surface_quads(np.zeros_like(mask)).shape == (0, 4, 3)
    with pytest.raises(ValueError):
        volume.surface_quads(mask[0])
