from dataclasses import replace
from pathlib import Path

import pytest
import torch

from pinn_satellite_state.baselines import (
    fit_fourier,
    fit_physics_only,
    geostationary_guess,
    observations,
)
from pinn_satellite_state.evaluate import propagation_errors
from pinn_satellite_state.fit import (
    batch_least_squares,
    fit_state_and_thrust,
    residuals,
    residuals_and_jacobian,
)
from pinn_satellite_state.simulate import GEO_PERIOD, GEO_RADIUS, load_config, simulate

CONFIG = load_config(Path(__file__).parents[1] / "configs" / "paper_like.toml")


def scenario_with(thrust=True, noise=True, seed=0):
    return simulate(
        replace(
            CONFIG,
            thrust=replace(CONFIG.thrust, delta_v_m_s=10.0 if thrust else 0.0),
            observations=replace(CONFIG.observations, noise_arcsec=0.5 if noise else 0.0),
        ),
        seed,
    )


def offset(km, km_s):
    signs = torch.tensor([1, -1, 1, -1, 1, 1], dtype=torch.float64)
    return signs * torch.tensor([km] * 3 + [km_s] * 3, dtype=torch.float64)


def test_recovers_the_true_state_without_thrust_and_noise():
    scenario = scenario_with(thrust=False, noise=False)
    guess = geostationary_guess(CONFIG)
    assert (guess - scenario.x0)[:3].norm() > 1  # km: the guess is not the answer
    fit = fit_physics_only(scenario)
    assert fit.converged and fit.rms < 0.01
    # FIT allows position errors of 0.2 m over the arc.
    assert (fit.x0 - scenario.x0)[:3].norm() < 1e-2
    assert (fit.x0 - scenario.x0)[3:].norm() < 1e-6


def test_residuals_are_at_the_noise_level_without_thrust():
    fit = fit_physics_only(scenario_with(thrust=False))
    assert fit.converged and 0.35 < fit.rms < 0.65


def test_thrust_leaves_residuals_far_above_the_noise():
    fit = fit_physics_only(scenario_with())
    assert fit.converged and fit.rms > 20
    assert fit.rms == pytest.approx(fit.residuals.square().mean().sqrt().item())
    steps = zip(fit.rms_history, fit.rms_history[1:], strict=False)
    assert all(after <= before * (1 + 1e-9) for before, after in steps)


def test_extra_acceleration_is_used_in_the_fit():
    # With the true thrust as the extra acceleration, only the noise is left.
    scenario = scenario_with()
    fit = batch_least_squares(
        geostationary_guess(CONFIG), observations(scenario), scenario.thrust
    )
    assert fit.converged and 0.35 < fit.rms < 0.65
    errors = propagation_errors(fit.x0, scenario, scenario.thrust)
    assert errors.position_km[0] < 5


def test_result_does_not_depend_on_the_guess():
    scenario = scenario_with()
    near = fit_physics_only(scenario)
    for shift in (offset(-300, 0.03), offset(1000, 0.05)):
        far = batch_least_squares(scenario.x0 + shift, observations(scenario))
        assert far.converged
        assert (far.x0 - near.x0)[:3].norm() < 1e-3


def test_convergence_is_recognised_when_the_residuals_stop_changing():
    # Seed 4 once ended just short of a too strict limit on the step length.
    assert fit_physics_only(scenario_with(seed=4)).converged


def test_hopeless_guess_is_reported_not_raised():
    scenario = scenario_with()
    guess = scenario.x0 * torch.tensor([-1, -1, 1, -1, -1, 1], dtype=torch.float64)
    fit = batch_least_squares(guess, observations(scenario), max_iterations=3)
    assert not fit.converged
    assert torch.isfinite(fit.x0).all() and fit.rms <= fit.rms_history[0]


def test_jacobian_matches_row_by_row_gradients():
    scenario = scenario_with()
    obs = observations(scenario)
    r, jacobian = residuals_and_jacobian(scenario.x0, obs, scenario.thrust)
    x = scenario.x0.clone().requires_grad_()
    single = residuals(x, obs, scenario.thrust).reshape(-1)
    assert torch.allclose(r, single, rtol=0, atol=1e-6)
    for k in (0, 1, 31, 58, 59):
        (row,) = torch.autograd.grad(single[k], x, retain_graph=True)
        # Relative to the largest component: nearly zero ones are only rounding-exact.
        for part in (slice(0, 3), slice(3, 6)):
            error = (jacobian[k, part] - row[part]).abs().max()
            assert error < 1e-10 * row[part].abs().max()


def test_propagation_errors():
    scenario = scenario_with()
    exact = propagation_errors(scenario.x0, scenario, scenario.thrust)
    assert exact.days == (1.0, 5.0, 20.0)
    assert max(exact.position_km) < 0.1 and max(exact.velocity_m_s) < 0.01
    without_thrust = propagation_errors(scenario.x0, scenario)
    assert 1 < without_thrust.position_km[0] < GEO_RADIUS


def test_thrust_and_state_are_recovered_without_noise():
    scenario = scenario_with(noise=False)
    fit = fit_state_and_thrust(
        geostationary_guess(CONFIG),
        observations(scenario),
        period=GEO_PERIOD,
        n_harmonics=3,
        noise_arcsec=0.01,
        thrust_sigma=1e-6,  # so wide that it hardly matters
    )
    assert fit.converged and fit.rms < 0.01
    errors = propagation_errors(fit.x0, scenario, fit.thrust)
    assert errors.position_km[0] < 0.5 and errors.position_km[1] < 5


def test_fourier_fit_with_noise():
    scenario = scenario_with()
    fit = fit_fourier(scenario)
    # 24 of the 60 degrees of freedom are fitted: 0.5 * sqrt(1 - 24 / 60) = 0.39 arcsec.
    assert fit.converged and 0.25 < fit.rms < 0.55
    errors = propagation_errors(fit.x0, scenario, fit.thrust)
    physics = propagation_errors(fit_physics_only(scenario).x0, scenario)
    assert errors.position_km[0] < 0.1 * physics.position_km[0]


def test_narrow_prior_gives_the_physics_only_fit():
    scenario = scenario_with()
    fit = fit_fourier(scenario, n_harmonics=1, thrust_sigma=1e-14)
    assert (fit.x0 - fit_physics_only(scenario).x0)[:3].norm() < 0.1  # km
    assert fit.thrust.cos.abs().max() < 1e-12
