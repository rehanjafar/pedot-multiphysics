"""Independent face balances and manufactured tests for the two-dimensional field.

Use the *pre-attachment* potential_owner associated with a potential. Face
conductances are unity: these are graph diagnostics, not currents in amperes.
"""

from __future__ import annotations

import json

import numpy as np

from .dendrites import _solve_insulated_box


def network_balance(owner, potential, applied_voltage):
    """Accumulate face differences without constructing the solver's Laplacian.

    Positive terminal flux points from the conductor into the bath. The squared
    differences count each interior edge once; the outer wall contributes zero.
    """
    owner = np.asarray(owner)
    potential = np.asarray(potential, dtype=float)
    if (owner.ndim != 2 or owner.shape != potential.shape
            or not np.array_equal(np.unique(owner), [0, 1, 2])):
        raise ValueError("Expected two conductor networks and fluid on a matching 2D grid")
    if not np.isfinite(potential).all() or not np.isfinite(applied_voltage):
        raise ValueError("Expected finite potential and drive")
    if np.any(potential[owner == 1] != applied_voltage) or np.any(potential[owner == 2] != 0):
        raise ValueError("Field does not match the driven and grounded conductor potentials")
    flux = np.zeros_like(potential)
    squared = 0.
    for axis in (0, 1):
        labels = np.moveaxis(owner, axis, 0)
        if np.any(labels[1:] * labels[:-1] == 2):
            raise ValueError("No ideal field exists at a short; use the pre-attachment geometry")
        drop = -np.diff(np.moveaxis(potential, axis, 0), axis=0)
        outgoing = np.moveaxis(flux, axis, 0)
        outgoing[:-1] += drop
        outgoing[1:] -= drop
        squared += float(np.sum(drop ** 2))
    left, right = (float(flux[owner == label].sum()) for label in (1, 2))
    return {
        "driven_flux_V": left,
        "ground_flux_V": right,
        "terminal_imbalance_V": abs(left + right),
        "max_fluid_imbalance_V": float(np.abs(flux[owner == 0]).max()),
        "sum_squared_drops_V2": squared,
        "work_identity_error_V2": abs(squared - applied_voltage * left),
    }


def field_refinement(levels=(8, 16, 32, 64)):
    """Convergence on a fixed unit square with two manufactured boundary traces.

    Side columns are boundary nodes; transverse rows sit half a cell from
    insulating faces. The left trace is deliberately nonuniform, unlike a wire.
    """
    previous = None
    rows = []
    for n in levels:
        if type(n) is not int or n < 2 or (previous and n <= previous["intervals"]):
            raise ValueError("Use increasing integer resolutions of at least two intervals")
        x = np.arange(n + 1) / n
        y = (np.arange(n) + 0.5)[:, None] / n
        exact = np.cos(np.pi * y) * np.sinh(np.pi * (1 - x)) / np.sinh(np.pi)
        fixed = np.zeros_like(exact, dtype=bool)
        fixed[:, [0, -1]] = True
        computed, residual = _solve_insulated_box(fixed, np.where(fixed, exact, 0.))
        error = float(np.abs(computed - exact).max())
        order = None
        if previous:
            order = float(np.log(previous["max_error_V"] / error) /
                          np.log(n / previous["intervals"]))
        previous = {"intervals": n, "max_error_V": error, "max_residual_V": residual,
                    "observed_order": order}
        rows.append(previous)
    return rows


if __name__ == "__main__":
    print(json.dumps(field_refinement(), indent=2, allow_nan=False))
