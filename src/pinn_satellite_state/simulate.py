"""Simulated scenarios: a config file and a seed give the truth and the observations."""

import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .dynamics import (
    MU_EARTH,
    TRUTH,
    OnOffThrust,
    PeriodicThrust,
    Thrust,
    elements_to_state,
    propagate,
)
from .observe import (
    EARTH_RATE,
    Site,
    add_noise,
    az_el,
    is_night,
    line_of_sight,
    observe,
    sidereal_angle,
)

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

HOUR = 3600.0
GEO_PERIOD = 2 * math.pi / EARTH_RATE  # s
GEO_RADIUS = (MU_EARTH / EARTH_RATE**2) ** (1 / 3)  # km

# Each random quantity has its own stream, so changing how one is drawn leaves the others alone.
# Do not renumber: that would change every scenario.
_STREAMS = {"thrust": 0, "times": 1, "noise": 2}


@dataclass(frozen=True)
class OrbitConfig:
    """Geosynchronous orbit; ``lon_deg`` is the mean longitude at the epoch."""

    lon_deg: float
    inclination_deg: float
    eccentricity: float
    raan_deg: float = 0.0
    argp_deg: float = 0.0


@dataclass(frozen=True)
class ThrustConfig:
    """``n_harmonics`` is used only by the shape "harmonics", not by "on_off"."""

    n_harmonics: int
    delta_v_m_s: float
    shape: str = "harmonics"
    period_orbits: float = 1.0  # period of the thrust, in orbital periods


@dataclass(frozen=True)
class ObservationConfig:
    count: int
    duration_h: float
    noise_arcsec: float
    night_only: bool = False


@dataclass(frozen=True)
class ScenarioConfig:
    epoch: datetime
    site: Site
    orbit: OrbitConfig
    thrust: ThrustConfig
    observations: ObservationConfig


def load_config(path: str | Path) -> ScenarioConfig:
    """Read a TOML scenario file. Unknown or missing keys raise ``TypeError``."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    sections = {
        "site": Site,
        "orbit": OrbitConfig,
        "thrust": ThrustConfig,
        "observations": ObservationConfig,
    }
    return ScenarioConfig(
        **{key: sections[key](**value) if key in sections else value for key, value in raw.items()}
    )


@dataclass(frozen=True)
class Scenario:
    """Truth and observations. Times are seconds since the epoch, angles are radians."""

    config: ScenarioConfig
    seed: int
    x0: torch.Tensor  # [6], true state at the epoch
    thrust: Thrust
    t_obs: torch.Tensor  # [N]
    angles_true: torch.Tensor  # [N, 2]
    angles_obs: torch.Tensor  # [N, 2]

    def true_states(self, times: torch.Tensor) -> torch.Tensor:
        """True states ``[len(times), 6]``; the thrust goes on after the observations end."""
        return propagate(self.x0, times, self.thrust, integrator=TRUTH)


def _generator(seed: int, stream: str) -> torch.Generator:
    state = np.random.SeedSequence([seed, _STREAMS[stream]]).generate_state(1, np.uint64)[0]
    return torch.Generator().manual_seed(int(state >> np.uint64(1)))


def initial_state(config: ScenarioConfig) -> torch.Tensor:
    """State at the epoch, eq. (3)."""
    orbit = config.orbit
    theta = sidereal_angle(config.epoch, torch.zeros(1, dtype=torch.float64))[0].item()
    raan, argp = math.radians(orbit.raan_deg), math.radians(orbit.argp_deg)
    mean_anomaly = theta + math.radians(orbit.lon_deg) - raan - argp
    elements = (
        GEO_RADIUS,
        orbit.eccentricity,
        math.radians(orbit.inclination_deg),
        raan,
        argp,
        mean_anomaly,
    )
    return elements_to_state(*torch.tensor(elements, dtype=torch.float64))


def observation_times(config: ScenarioConfig, generator: torch.Generator) -> torch.Tensor:
    """Sorted times, uniform over the span (over its night-time part if ``night_only``)."""
    obs = config.observations
    duration = obs.duration_h * HOUR
    if not obs.night_only:
        t = torch.rand(obs.count, generator=generator, dtype=torch.float64) * duration
        return t.sort().values
    kept = torch.empty(0, dtype=torch.float64)
    for _ in range(100):
        t = torch.rand(10 * obs.count, generator=generator, dtype=torch.float64) * duration
        kept = torch.cat([kept, t[is_night(config.site, config.epoch, t)]])
        if len(kept) >= obs.count:
            return kept[: obs.count].sort().values
    raise ValueError("almost no night-time at this site during the observation span")


def random_thrust(config: ScenarioConfig, generator: torch.Generator) -> Thrust:
    """Random thrust profile of the configured shape, period and total delta-v."""
    thrust = config.thrust
    settings = {
        "period": thrust.period_orbits * GEO_PERIOD,
        "delta_v": thrust.delta_v_m_s / 1000,
        "duration": config.observations.duration_h * HOUR,
    }
    if thrust.shape == "harmonics":
        return PeriodicThrust.random(generator, thrust.n_harmonics, **settings)
    if thrust.shape == "on_off":
        return OnOffThrust.random(generator, **settings)
    raise ValueError(f"unknown thrust shape {thrust.shape!r}")


def simulate(config: ScenarioConfig, seed: int) -> Scenario:
    """Simulate the scenario of ``config`` that belongs to ``seed``."""
    x0 = initial_state(config)
    thrust = random_thrust(config, _generator(seed, "thrust"))
    t_obs = observation_times(config, _generator(seed, "times"))
    x = propagate(x0, t_obs, thrust, integrator=TRUTH)

    los = line_of_sight(x[..., :3], config.site, config.epoch, t_obs)
    if (az_el(los, config.site, config.epoch, t_obs)[..., 1] <= 0).any():
        raise ValueError("the satellite is below the horizon at some observation times")

    angles_true = observe(x, config.site, config.epoch, t_obs)
    angles_obs = add_noise(angles_true, _generator(seed, "noise"), config.observations.noise_arcsec)
    return Scenario(config, seed, x0, thrust, t_obs, angles_true, angles_obs)
