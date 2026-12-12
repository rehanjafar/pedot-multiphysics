"""Independent numerical checks, distinct from experimental validation."""

from dataclasses import replace

import numpy as np
import pytest

from pedot_sim.dendrites import (
    DendriteConfig,
    dendrite_time_grid,
    initial_electrodes,
    network_hop_rates,
    simulate_dendrites,
    solve_network_potential,
)
from pedot_sim.network_checks import field_refinement, network_balance


def test_insulated_manufactured_field_is_second_order():
    rows = field_refinement()
    assert all(1.9 < row["observed_order"] < 2.1 for row in rows[1:])
    assert max(row["max_residual_V"] for row in rows) < 1e-12
    assert rows[-1]["max_error_V"] < 7.0e-5


def test_planar_electrodes_have_known_solution_and_signed_flux():
    owner = np.zeros((9, 14), dtype=np.int8)
    owner[:, 0], owner[:, -1] = 1, 2
    for drive in (5., 0., -5.):
        field, _ = solve_network_potential(owner, drive)
        expected = np.broadcast_to(np.linspace(drive, 0., 14), owner.shape)
        np.testing.assert_allclose(field, expected, atol=2e-13, rtol=0)
        check = network_balance(owner, field, drive)
        assert check["driven_flux_V"] == pytest.approx(9 * drive / 13)
        assert check["ground_flux_V"] == pytest.approx(-9 * drive / 13)
        assert check["sum_squared_drops_V2"] == pytest.approx(9 * drive**2 / 13)


def test_new_equipotential_branch_changes_flux_and_preserves_symmetry():
    owner = initial_electrodes(DendriteConfig())
    initial, _ = solve_network_potential(owner, 5.)
    np.testing.assert_allclose(initial + initial[:, ::-1], 5., atol=1e-12, rtol=0)
    before = network_balance(owner, initial, 5.)
    owner[20, 10:24] = 1
    field, _ = solve_network_potential(owner, 5.)
    np.testing.assert_allclose(field, field[::-1], atol=1e-12, rtol=0)
    assert network_balance(owner, field, 5.)["driven_flux_V"] > before["driven_flux_V"]
    # A field from the old geometry must not silently pass the new boundary check.
    with pytest.raises(ValueError, match="conductor potentials"):
        network_balance(owner, initial, 5.)
    field[3, 3] += .5
    assert network_balance(owner, field, 5.)["max_fluid_imbalance_V"] == pytest.approx(2.)


def test_all_precontact_fields_balance_through_reversals_and_growth():
    config = DendriteConfig(nx=17, ny=11, wire_length=4, n_particles=163,
                            attachment_probability=.25, activation_voltage_V=0.,
                            period_steps=6., steps=60)
    states = []
    result = simulate_dendrites(config, observer=states.append)
    assert result["metrics"]["bridged"]
    assert {state["applied_voltage_V"] for state in states} == {-5., 5.}
    for state in states:
        balance = network_balance(state["potential_owner"], state["potential_V"],
                                  state["applied_voltage_V"])
        assert balance["max_fluid_imbalance_V"] < 1e-12
        assert balance["terminal_imbalance_V"] < 1e-11
        assert balance["work_identity_error_V2"] < 1e-10
    assert not np.array_equal(states[-1]["potential_owner"], states[-1]["owner"])


def test_reject_unresolvable_pulses_and_excessive_intervals_before_allocating():
    for duty in (1e-14, 1. - 1e-14):
        with pytest.raises(ValueError, match="too short"):
            dendrite_time_grid(DendriteConfig(duty_cycle=duty))
    with pytest.raises(ValueError, match="two million"):
        dendrite_time_grid(DendriteConfig(period_steps=1e-323))


def test_partial_cycle_integral_is_independent_of_time_step():
    config = DendriteConfig(nx=13, ny=9, wire_length=3, n_particles=10, steps=9,
                            amplitude_V=3., offset_V=-.2, duty_cycle=.37,
                            period_steps=4.2, attachment_probability=0.)
    high = 2 * .37 * 4.2 + .6  # two cycles, plus a partial high phase
    for dt in (1., .037, .017):
        records = simulate_dendrites(replace(config, integration_dt=dt))["records"]
        delta = np.diff([0., *(row["step"] for row in records)])
        assert np.min(delta) > 0
        integral = delta @ [row["applied_voltage_V"] for row in records]
        assert integral == pytest.approx(2.8 * high - 3.2 * (9 - high), abs=1e-12)


def test_single_walker_weak_time_order_in_fixed_bias():
    # A two-state reflecting chain has an exact transient. Evaluate the
    # expectation of the move kernel, not a stochastic sample or coupled growth.
    rates = network_hop_rates(np.array([[0., .8]]), DendriteConfig())
    forward, reverse = rates[0, 0, 0], rates[0, 1, 1]
    total = forward + reverse
    exact = forward / total * (-np.expm1(-total))
    errors = []
    for n in (16, 32, 64, 128):
        p = 0.
        for _ in range(n):
            p += ((1. - p) * forward - p * reverse) / n
        errors.append(abs(exact - p))
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    assert np.all((orders > .99) & (orders < 1.05))
