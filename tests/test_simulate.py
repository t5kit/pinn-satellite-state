import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from pinn_satellite_state.observe import az_el, is_night, line_of_sight, residuals_arcsec
from pinn_satellite_state.simulate import (
    GEO_PERIOD,
    GEO_RADIUS,
    HOUR,
    load_config,
    simulate,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "paper_like.toml"
CONFIG = load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def scenario():
    return simulate(CONFIG, seed=0)


def with_observations(**changes):
    return replace(CONFIG, observations=replace(CONFIG.observations, **changes))


def test_total_delta_v(scenario):
    # Independent of the trapezoidal rule used for scaling: midpoint sum.
    n, duration = 20_000, 48 * HOUR
    ts = (torch.arange(n, dtype=torch.float64) + 0.5) * duration / n
    total = sum(scenario.thrust(t).norm() for t in ts) * duration / n
    assert total.item() == pytest.approx(0.010, rel=1e-5)


def test_thrust_is_periodic(scenario):
    t = torch.tensor(12345.0, dtype=torch.float64)
    a = scenario.thrust(t)
    assert torch.allclose(scenario.thrust(t + GEO_PERIOD), a, rtol=1e-9, atol=0)
    assert not torch.allclose(scenario.thrust(t + GEO_PERIOD / 2), a, rtol=1e-2, atol=0)
    assert 1e-9 < a.norm() < 1e-6  # km/s^2


def test_same_seed_same_scenario(scenario):
    again, other = simulate(CONFIG, seed=0), simulate(CONFIG, seed=1)
    for name in ("x0", "t_obs", "angles_true", "angles_obs"):
        assert torch.equal(getattr(scenario, name), getattr(again, name))
    assert torch.equal(scenario.thrust.cos, again.thrust.cos)
    assert not torch.equal(scenario.thrust.cos, other.thrust.cos)
    assert not torch.equal(scenario.t_obs, other.t_obs)


def test_random_streams_are_independent(scenario):
    changed = simulate(with_observations(count=12), seed=0)
    assert torch.equal(changed.thrust.cos, scenario.thrust.cos)
    changed = simulate(replace(CONFIG, thrust=replace(CONFIG.thrust, n_harmonics=5)), seed=0)
    assert torch.equal(changed.t_obs, scenario.t_obs)


def test_observations(scenario):
    t = scenario.t_obs
    assert t.shape == (30,) and scenario.angles_obs.shape == (30, 2)
    assert t[0] >= 0 and t[-1] <= 48 * HOUR and (t.diff() > 0).all()
    res = residuals_arcsec(scenario.angles_obs, scenario.angles_true)
    assert 0.35 < res.square().mean().sqrt() < 0.65  # 0.5 arcsec, 60 samples
    night = is_night(CONFIG.site, CONFIG.epoch, t)
    assert night.any() and not night.all()  # day and night, as in the paper


def test_satellite_stays_near_its_longitude(scenario):
    t = scenario.t_obs
    los = line_of_sight(scenario.true_states(t)[:, :3], CONFIG.site, CONFIG.epoch, t)
    azel = torch.rad2deg(az_el(los, CONFIG.site, CONFIG.epoch, t))
    assert ((azel[:, 0] - 180).abs() < 1).all()
    assert ((azel[:, 1] - 49).abs() < 1).all()


def test_truth_can_be_propagated_beyond_the_observations(scenario):
    x = scenario.true_states(torch.tensor([20 * 24 * HOUR], dtype=torch.float64))
    assert x.shape == (1, 6)
    assert x[0, :3].norm().item() == pytest.approx(GEO_RADIUS, rel=0.01)


def test_night_only_option():
    s = simulate(with_observations(night_only=True), seed=0)
    assert len(s.t_obs) == 30 and is_night(CONFIG.site, CONFIG.epoch, s.t_obs).all()


def test_satellite_below_horizon_is_an_error():
    hidden = replace(CONFIG, orbit=replace(CONFIG.orbit, lon_deg=180.0))
    with pytest.raises(ValueError, match="horizon"):
        simulate(hidden, seed=0)


def test_misspelled_key_is_an_error(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text(CONFIG_PATH.read_text().replace("noise_arcsec", "noise_arcsecs"))
    with pytest.raises(TypeError):
        load_config(path)


def test_config_values():
    assert CONFIG.epoch.utcoffset().total_seconds() == 0
    assert math.isclose(CONFIG.observations.duration_h, 48)
