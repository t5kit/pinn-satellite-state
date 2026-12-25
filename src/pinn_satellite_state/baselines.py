"""Classical estimators to compare the hybrid model with."""

from dataclasses import replace

import torch

from .fit import FitResult, Observations, batch_least_squares
from .simulate import Scenario, ScenarioConfig, initial_state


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
