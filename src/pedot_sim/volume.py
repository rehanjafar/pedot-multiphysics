"""Small 3-D direct-wire reference; coordinates are always (z, y, x).

Uncalibrated exclusion walkers; time is in model steps, not seconds. See
docs/VOLUMETRIC_REFERENCE.md for the discrete model and recording contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.ndimage import distance_transform_cdt
from scipy.sparse.linalg import spsolve

from .dendrites import dendrite_time_grid, fitted_hop_rates
from .utils_io import save_json, save_npz
from .waveforms import pulsed

# First four directions match the planar implementation, including RNG order.
DIRECTIONS = np.array([(0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)])
MAX_CELLS = 4096
MAX_RECORDED_CELLS = 4_000_000


@dataclass(frozen=True)
class VolumeConfig:
    nx: int = 17
    ny: int = 11
    nz: int = 7
    wire_length: int = 4
    wire_width: int = 3
    wire_depth: int = 3
    steps: int = 60
    n_particles: int = 180
    seed: int = 42
    period_steps: float = 40.0
    duty_cycle: float = 0.5
    amplitude_V: float = 5.0  # noqa: N815
    offset_V: float = 0.0  # noqa: N815
    integration_dt: float = 1.0
    diffusion_cells2_per_step: float = 0.15
    mobility_cells2_per_V_step: float = 0.5  # noqa: N815
    species_charge_sign: int = -1
    attachment_probability: float = 0.25
    activation_voltage_V: float = 0.02  # noqa: N815

    def validate(self) -> None:
        for key in (
            "nx",
            "ny",
            "nz",
            "wire_length",
            "wire_width",
            "wire_depth",
            "n_particles",
            "steps",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        size = self.nx * self.ny * self.nz
        if size > MAX_CELLS or self.steps > 10000:
            raise ValueError("Requested domain or horizon exceeds reference limits")
        if (
            2 * self.wire_length >= self.nx
            or self.wire_width > self.ny
            or self.wire_depth > self.nz
        ):
            raise ValueError("Wires must fit and leave at least one fluid layer")
        if self.n_particles > size - 2 * self.wire_length * self.wire_width * self.wire_depth:
            raise ValueError("More walkers than available fluid voxels")
        scalars = (
            self.period_steps,
            self.duty_cycle,
            self.amplitude_V,
            self.offset_V,
            self.integration_dt,
            self.diffusion_cells2_per_step,
            self.mobility_cells2_per_V_step,
            self.attachment_probability,
            self.activation_voltage_V,
        )
        if not all(type(v) in (float, int) and np.isfinite(v) for v in scalars):
            raise ValueError("Expected finite scalar parameters")
        if type(self.species_charge_sign) is not int or self.species_charge_sign not in (-1, 0, 1):
            raise ValueError("Invalid species charge sign")
        if (
            min(
                self.diffusion_cells2_per_step,
                self.mobility_cells2_per_V_step,
                self.amplitude_V,
                self.activation_voltage_V,
            )
            < 0
        ):
            raise ValueError("Transport, amplitude and activation must be nonnegative")
        if not 0 <= self.attachment_probability <= 1 or not 0 < self.duty_cycle < 1:
            raise ValueError("Invalid attachment probability or duty cycle")
        dt = min(self.integration_dt, self.period_steps / 40)
        if dt <= 0 or self.steps / dt > 10000:
            raise ValueError("Invalid or excessive integration grid")
        if min(self.duty_cycle, 1 - self.duty_cycle) * self.period_steps <= (
            64 * np.finfo(float).eps * self.steps
        ):
            raise ValueError("Unresolved waveform phase")


def electrodes(c: VolumeConfig) -> np.ndarray:
    """Rectangular prisms extending from opposing x faces."""
    c.validate()
    owner = np.zeros((c.nz, c.ny, c.nx), dtype=np.int8)
    y = c.ny // 2 - c.wire_width // 2
    z = c.nz // 2 - c.wire_depth // 2
    wire = owner[z : z + c.wire_depth, y : y + c.wire_width]
    wire[:, :, : c.wire_length] = 1
    wire[:, :, -c.wire_length :] = 2
    return owner


def gap(owner: np.ndarray) -> int:
    """Shortest count of intervening fluid voxels; no corner or edge contact."""
    return int(distance_transform_cdt(owner != 2, metric="taxicab")[owner == 1].min()) - 1


def surface_quads(mask: np.ndarray) -> np.ndarray:
    """Exposed unit squares of occupied voxels, outward winding in Cartesian xyz.

    Integer coordinates are cell centres. Each quad is independent; no welding,
    interpolation or smoothing. Use the graph, never this mesh, to detect contact.
    """
    if mask.ndim != 3 or mask.dtype != np.bool_:
        raise ValueError("Expected a 3-D boolean occupancy mask")
    padded = np.pad(mask, 1)
    faces = []
    for direction in DIRECTIONS:
        adjacent = tuple(
            slice(1 + int(d), 1 + int(d) + n) for d, n in zip(direction, mask.shape, strict=True)
        )
        centers = np.argwhere(mask & ~padded[adjacent])[:, ::-1]
        normal = direction[::-1]
        u = np.roll(normal, 1)
        v = np.cross(normal, u)
        offsets = 0.5 * (normal + np.stack([-u - v, u - v, u + v, -u + v]))
        faces.append(centers[:, None, :] + offsets)
    return np.concatenate(faces)


def _laplacian(shape: tuple[int, ...]) -> sparse.csr_matrix:
    """Negative discrete Laplacian: only in-domain faces contribute."""
    ids = np.arange(np.prod(shape)).reshape(shape)
    edges = [np.moveaxis(ids, axis, 0) for axis in range(3)]
    src = np.concatenate([e[:-1].ravel() for e in edges])
    dst = np.concatenate([e[1:].ravel() for e in edges])
    adjacency = sparse.coo_matrix(
        (np.ones(src.size), (src, dst)), shape=(ids.size, ids.size)
    ).tocsr()
    return sparse.csgraph.laplacian(adjacency + adjacency.T).tocsr()


def _harmonic(
    operator: sparse.csr_matrix, fixed: np.ndarray, boundary: np.ndarray
) -> tuple[np.ndarray, float]:
    free = ~fixed.ravel()
    values = np.where(fixed, boundary, 0.0).ravel()
    values[free] = spsolve(operator[free][:, free], -(operator @ values)[free])
    residual = float(np.max(np.abs((operator @ values)[free])))
    if not np.isfinite(residual) or residual > 1e-9 * max(1.0, np.max(abs(values))):
        raise ArithmeticError("Volumetric Laplace solve failed its residual check")
    return values.reshape(fixed.shape), residual


def solve_unit(
    owner: np.ndarray, *, operator: sparse.csr_matrix | None = None
) -> tuple[np.ndarray, float]:
    if owner.ndim != 3 or owner.size > MAX_CELLS or not np.array_equal(np.unique(owner), [0, 1, 2]):
        raise ValueError("Expected fluid and two labelled networks within volume limits")
    if gap(owner) == 0:
        raise ValueError("Refusing to solve an ideal short")
    if operator is None:
        operator = _laplacian(owner.shape)
    return _harmonic(operator, owner != 0, (owner == 1).astype(float))


def hop_rates(potential: np.ndarray, c: VolumeConfig) -> np.ndarray:
    """Reflecting exterior; conductor and occupied destinations rejected on proposal."""
    rates = np.empty((*potential.shape, 6))
    for k, direction in enumerate(DIRECTIONS):
        axis = 2 - k // 2
        delta = direction[axis]
        bias = (
            -c.species_charge_sign
            * c.mobility_cells2_per_V_step
            * (np.roll(potential, -delta, axis=axis) - potential)
        )
        rates[..., k] = fitted_hop_rates(bias, c.diffusion_cells2_per_step)
        np.moveaxis(rates[..., k], axis, 0)[-1 if delta > 0 else 0] = 0.0
    return rates


def _transport(
    potential: np.ndarray,
    c: VolumeConfig,
    dt: float,
    rng: np.random.Generator,
    positions: np.ndarray,
    mobile: np.ndarray,
    owner: np.ndarray,
) -> None:
    rates = hop_rates(potential, c)
    budget = rates.sum(axis=-1).max() * dt / 0.8
    if not np.isfinite(budget) or budget > 10000:
        raise ValueError("Excessive transport subcycling")
    substeps = max(1, int(np.ceil(budget)))
    cdf = np.cumsum(rates, axis=-1) * dt / substeps
    for _ in range(substeps):
        for i in rng.permutation(len(positions)):
            pos = tuple(positions[i])
            k = int(np.searchsorted(cdf[pos], rng.random(), side="right"))
            if k == 6:
                continue
            dest = tuple(positions[i] + DIRECTIONS[k])
            if owner[dest] == 0 and not mobile[dest]:
                mobile[pos] = False
                mobile[dest] = True
                positions[i] = dest


def _attach(
    potential: np.ndarray,
    c: VolumeConfig,
    dt: float,
    rng: np.random.Generator,
    positions: np.ndarray,
    mobile: np.ndarray,
    owner: np.ndarray,
) -> np.ndarray:
    # All candidates see the same geometry. One voxel per walker, no within-step cascade.
    p = c.attachment_probability
    probability = 1.0 if p == 1 else -np.expm1(dt * np.log1p(-p))
    additions = np.zeros(len(positions), dtype=np.int8)
    for i in rng.permutation(len(positions)):
        pos = tuple(positions[i])
        candidates = []
        for neighbor in positions[i] + DIRECTIONS:
            z, y, x = neighbor
            if 0 <= z < c.nz and 0 <= y < c.ny and 0 <= x < c.nx:
                label = owner[z, y, x]
                drop = potential[z, y, x] - potential[pos]
                if label and drop > c.activation_voltage_V:
                    candidates.append((drop, label))
        if candidates and rng.random() < probability:
            additions[i] = max(candidates)[1]
    selected = additions != 0
    indices = tuple(positions[selected].T)
    owner[indices] = additions[selected]
    mobile[indices] = False
    return positions[~selected]


def simulate(c: VolumeConfig) -> dict[str, np.ndarray]:
    """Record every interval. Field i belongs to owner i, before owner i+1."""
    owner = electrodes(c)
    times = dendrite_time_grid(c)
    if owner.size * len(times) > MAX_RECORDED_CELLS:
        raise ValueError("Recording exceeds the small-domain reference budget")
    rng = np.random.default_rng(c.seed)
    chosen = rng.choice(np.flatnonzero(owner == 0), c.n_particles, replace=False)
    positions = np.column_stack(np.unravel_index(chosen, owner.shape))
    mobile = np.zeros(owner.shape, dtype=bool)
    mobile[tuple(positions.T)] = True
    initial_count = np.count_nonzero(owner)
    operator = _laplacian(owner.shape)
    owners, mobiles, gaps = [owner.copy()], [mobile.copy()], [gap(owner)]
    fields, drive, errors = [], [], []
    dirty = True
    for start, end in zip(times[:-1], times[1:], strict=True):
        dt = float(end - start)
        voltage = float(
            pulsed((start + end) / 2, c.offset_V, c.amplitude_V, 1 / c.period_steps, c.duty_cycle)
        )
        if dirty:
            unit, residual = solve_unit(owner, operator=operator)
        potential = unit * voltage
        fields.append(potential)
        drive.append(voltage)
        errors.append(abs(voltage) * residual)
        _transport(potential, c, dt, rng, positions, mobile, owner)
        previous = len(positions)
        positions = _attach(potential, c, dt, rng, positions, mobile, owner)
        dirty = previous != len(positions)
        if (
            np.any(mobile & (owner != 0))
            or np.count_nonzero(mobile) != len(positions)
            or np.count_nonzero(owner) - initial_count + len(positions) != c.n_particles
        ):
            raise ArithmeticError("Aggregate inventory or occupancy invariant violated")
        owners.append(owner.copy())
        mobiles.append(mobile.copy())
        gaps.append(gap(owner))
        if gaps[-1] == 0:
            break
    t = times[: len(owners)]
    return {
        "owner": np.stack(owners),
        "mobile": np.stack(mobiles),
        "time": t,
        "gap": np.array(gaps),
        "potential_V": np.stack(fields),
        "field_time": (t[1:] + t[:-1]) / 2,
        "drive_V": np.array(drive),
        "residual_V": np.array(errors),
    }


def record(c: VolumeConfig, output: Path) -> dict:
    """Write a fresh recording. A successful run has a JSON manifest written last."""
    if output.exists():
        raise FileExistsError(output)
    arrays = simulate(c)
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "states.npz"
    save_npz(arrays, archive)
    bridged = arrays["gap"][-1] == 0
    final = float(arrays["time"][-1])
    deposit = (arrays["owner"][-1] != 0) & (arrays["owner"][0] == 0)
    count = int(deposit.sum())
    area = len(surface_quads(deposit))
    summary = {
        "schema": "direct-wire-volume-v1",
        "config": asdict(c),
        "model": "uncalibrated volumetric exclusion lattice, ideal conductors",
        "axes": "time,z,y,x",
        "units": {"time": "model step", "space": "lattice cell"},
        "field_geometry": "potential_V[i] uses owner[i], before update to owner[i+1]",
        "termination": "first face contact" if bridged else "horizon",
        "contact_time": final if bridged else None,
        "elapsed": final,
        "minimum_gap_cells": int(arrays["gap"][-1]),
        "deposited_voxels": count,
        "deposit_boundary_faces": area,
        "deposit_surface_to_volume_per_cell": area / count if count else None,
        "largest_residual_V": float(arrays["residual_V"].max()),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    save_json(summary, output / "manifest.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New recording directory")
    parser.add_argument("--config", type=Path, help="JSON object of VolumeConfig overrides")
    args = parser.parse_args()
    overrides = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    print(json.dumps(record(VolumeConfig(**overrides), args.output), indent=2))


if __name__ == "__main__":
    main()
