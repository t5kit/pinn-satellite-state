"""Classical estimators to compare the hybrid model with."""

from dataclasses import replace

import torch

from .fit import (
    FitResult,
    Observations,
    ThrustFitResult,
    batch_least_squares,
    fit_state_and_thrust,
)
from .simulate import GEO_PERIOD, Scenario, ScenarioConfig, initial_state


def observations(scenario: Scenario) -> Observations:
    """The part of a scenario that an estimator may see."""
    config = scenario.config
    return Observations(scenario.t_obs, scenario.angles_obs, config.site, config.epoch)


def geostationary_guess(config: ScenarioConfig) -> torch.Tensor:
    """First guess: an ideal geostationary satellite at the nominal longitude."""
    orbit = replace(config.orbit, inclination_deg=0.0, eccentricity=0.0)
    return initial_state(replace(config, orbit=orbit))


def fit_physics_only(scenario: Scenario) -> FitResult:
    """Best fit of pure two-body motion: eq. (5) without ``g``."""
    return batch_least_squares(geostationary_guess(scenario.config), observations(scenario))


def fit_fourier(
    scenario: Scenario, n_harmonics: int = 3, thrust_sigma: float = 3e-8
) -> ThrustFitResult:
    """Best fit of two-body motion plus a Fourier series of the orbital period.

    It is told more than the network: that the thrust repeats every orbit, and its rough size
    (``thrust_sigma``, km/s^2, per coefficient). It starts from the physics-only fit.
    """
    return fit_state_and_thrust(
        fit_physics_only(scenario).x0,
        observations(scenario),
        period=GEO_PERIOD,
        n_harmonics=n_harmonics,
        noise_arcsec=scenario.config.observations.noise_arcsec,
        thrust_sigma=thrust_sigma,
    )
