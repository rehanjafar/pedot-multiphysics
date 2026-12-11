"""Analytical and compatibility checks for the direct-wire hop rates."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from pedot_sim.dendrites import (
    DendriteConfig,
    analyze_dendrite_campaign,
    fitted_hop_rates,
    load_dendrite_config,
    network_hop_rates,
)


@pytest.mark.parametrize("velocity", [-3., -.9, -.001, .001, .9, 3.])
def test_manufactured_steady_drift_diffusion_flux(velocity):
    # Steady solution of flux = velocity * c - D * dc/dx on one unit edge:
    # c(x) = flux/velocity + A exp(velocity*x/D).
    diffusion, amplitude = .7, .6
    flux = np.copysign(.2, velocity)
    c_left = flux / velocity + amplitude
    c_right = flux / velocity + amplitude * np.exp(velocity / diffusion)
    actual = fitted_hop_rates(velocity, diffusion) * c_left
    actual -= fitted_hop_rates(-velocity, diffusion) * c_right
    assert actual == pytest.approx(flux, rel=1e-12, abs=1e-13)


def test_rates_balance_exactly_in_a_nonuniform_manufactured_potential():
    potential = np.array([[0., .6, -.3], [1.2, -.8, .1]])
    diffusion, mobility, charge = .2, .45, -1
    log_density = -charge * mobility * potential / diffusion
    density = np.exp(log_density - log_density.max())
    config = DendriteConfig(diffusion_cells2_per_step=diffusion,
                            mobility_cells2_per_V_step=mobility, species_charge_sign=charge)
    rates = network_hop_rates(potential, config)
    for axis, forward, reverse in ((1, 0, 1), (0, 2, 3)):
        delta = np.diff(potential, axis=axis)
        velocity = -charge * mobility * delta
        left = np.arange(potential.shape[axis] - 1)
        right = left + 1
        to_right = np.take(rates[:, :, forward], left, axis=axis)
        to_left = np.take(rates[:, :, reverse], right, axis=axis)
        np.testing.assert_allclose(
            np.take(density, left, axis=axis) * to_right,
            np.take(density, right, axis=axis) * to_left,
            rtol=1e-14, atol=1e-15,
        )
        np.testing.assert_allclose(to_right / to_left, np.exp(velocity / diffusion), rtol=1e-14)
        np.testing.assert_array_equal(np.take(rates[:, :, forward], -1, axis=axis), 0.)
        np.testing.assert_array_equal(np.take(rates[:, :, reverse], 0, axis=axis), 0.)


def test_rates_are_stable_and_nonnegative_at_diffusion_and_drift_limits():
    np.testing.assert_array_equal(fitted_hop_rates([-1., 0., 1.], 0.), [0., 0., 1.])
    assert fitted_hop_rates(0., .5) == .5
    np.testing.assert_allclose(fitted_hop_rates([-1e-10, 1e-10], 1.), [1.-5e-11, 1.+5e-11],
                               rtol=1e-15)
    np.testing.assert_array_equal(fitted_hop_rates([-1., 0., 1.], 1e-310), [0., 1e-310, 1.])


def test_programmatic_and_legacy_json_defaults_are_explicit(tmp_path):
    config_file = tmp_path / "params.json"
    config = DendriteConfig()
    assert config.transport_scheme == "exponential"
    params = asdict(config)
    del params["transport_scheme"]
    config_file.write_text(json.dumps(params))
    assert load_dendrite_config(config_file).transport_scheme == "upwind"
    params["transport_scheme"] = "exponential"
    config_file.write_text(json.dumps(params))
    assert load_dendrite_config(config_file).transport_scheme == "exponential"
    params["transport_scheme"] = "other"
    config_file.write_text(json.dumps(params))
    with pytest.raises(ValueError, match="transport_scheme"):
        load_dendrite_config(config_file)


def test_campaign_keeps_historical_and_new_transport_separate(tmp_path, monkeypatch):
    from pedot_sim import research_figures

    # Avoid generating figures for synthetic runs; only compare grouping.
    monkeypatch.setattr(research_figures, "ensemble_figures", lambda *args: None)
    root = tmp_path / "dendrites" / "campaign"
    config = DendriteConfig(steps=10)
    for name in ("legacy", "fitted"):
        run = root / name
        run.mkdir(parents=True)
        params = asdict(config)
        if name == "legacy":
            del params["transport_scheme"]
        (run / "params.json").write_text(json.dumps(params))
        (run / "metadata.json").write_text('{"status":"completed"}')
        (run / "metrics.json").write_text(json.dumps({
            "deposited_cells": 5, "projected_coverage_fraction": .1, "area_asymmetry": .2,
            "elapsed_model_steps": 10, "bridged": False,
        }))
    analyze_dendrite_campaign("campaign", tmp_path)
    summary = pd.read_csv(root / "bridging_summary.csv")
    assert set(summary.transport_scheme) == {"upwind", "exponential"}
    assert len(summary) == 2
