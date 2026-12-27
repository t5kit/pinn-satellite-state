"""Orbital dynamics in an Earth-centred inertial frame.

Units are km, s and radians. States are tensors ``[..., 6]`` holding ``X = [r; v]`` (eq. 1),
so any leading dimensions are a batch. Everything runs in float64: at GEO, single precision
resolves positions only to a few metres.

Equation numbers refer to Varey et al. (2024), arXiv:2403.19736.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import torch
from torchdiffeq import odeint

MU_EARTH = 398600.4418  # km^3/s^2, WGS84

# GEO radius (km) and speed (km/s), rounded: units in which the state is of order one.
STATE_SCALE = (42164.0,) * 3 + (3.0747,) * 3


class Integrator(NamedTuple):
    """An adaptive torchdiffeq method and its tolerances."""

    method: str
    rtol: float
    atol: float


# Position error at GEO over 48 h: about 0.2 mm, 0.2 m (0.001 arcsec) and 2 m (0.01 arcsec).
# TRAIN needs less than half of the evaluations of FIT.
TRUTH = Integrator("dopri5", 1e-13, 1e-15)
FIT = Integrator("dopri5", 1e-10, 1e-12)
TRAIN = Integrator("dopri8", 1e-10, 1e-12)

# Acceleration added to the two-body term: (t, X) -> [..., 3] in km/s^2.
Acceleration = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def require_float64(**tensors: torch.Tensor) -> None:
    """Raise ``TypeError`` if any of the named tensors is not float64."""
    for name, x in tensors.items():
        if x.dtype != torch.float64:
            raise TypeError(f"{name} must be float64, got {x.dtype}")


def two_body_acceleration(r: torch.Tensor, mu: float = MU_EARTH) -> torch.Tensor:
    """First term of eq. (4): ``-(GM / |r|^3) r``."""
    return -mu * r / torch.linalg.vector_norm(r, dim=-1, keepdim=True) ** 3


def make_rhs(extra: Acceleration | None = None, mu: float = MU_EARTH) -> Acceleration:
    """Return ``(t, X) -> dX/dt = [v; a]`` (eq. 2).

    ``extra`` holds every acceleration beyond two-body gravity: ``a_P + a_T`` of eq. (4) when
    simulating the truth, or the network ``g(t, X)`` of eq. (5) when fitting.
    """

    def rhs(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        a = two_body_acceleration(x[..., :3], mu)
        if extra is not None:
            a = a + extra(t, x)
        return torch.cat([x[..., 3:], a], dim=-1)

    return rhs


def propagate(
    x0: torch.Tensor,
    times: torch.Tensor,
    extra: Acceleration | None = None,
    *,
    t0: float = 0.0,
    integrator: Integrator = TRUTH,
    mu: float = MU_EARTH,
) -> torch.Tensor:
    """Integrate from the initial state ``x0`` (eq. 3) at ``t0``; differentiable.

    ``times`` must be strictly increasing and not before ``t0``. Returns the states at
    ``times``, shape ``[len(times), *x0.shape]``. A batch shares one adaptive step size.
    """
    require_float64(x0=x0, times=times)
    if times.ndim != 1 or len(times) == 0:
        raise ValueError("times must be a non-empty 1-D tensor")
    if times[0] < t0 or not bool((times[1:] > times[:-1]).all()):
        raise ValueError("times must be strictly increasing and not before t0")

    starts_at_t0 = bool(times[0] == t0)
    if starts_at_t0 and len(times) == 1:
        return x0.unsqueeze(0)
    grid = times if starts_at_t0 else torch.cat([times.new_tensor([t0]), times])
    method, rtol, atol = integrator
    xs = odeint(make_rhs(extra, mu), x0, grid, rtol=rtol, atol=atol, method=method)
    return xs if starts_at_t0 else xs[1:]


def specific_energy(x: torch.Tensor, mu: float = MU_EARTH) -> torch.Tensor:
    """Two-body orbital energy per unit mass, km^2/s^2."""
    r, v = x[..., :3], x[..., 3:]
    return 0.5 * (v**2).sum(-1) - mu / torch.linalg.vector_norm(r, dim=-1)


def solve_kepler(mean_anomaly: torch.Tensor, e: torch.Tensor, iterations: int = 20) -> torch.Tensor:
    """Eccentric anomaly from Kepler's equation, by Newton's method (for moderate ``e``)."""
    ecc_anomaly = mean_anomaly + e * torch.sin(mean_anomaly)
    for _ in range(iterations):
        f = ecc_anomaly - e * torch.sin(ecc_anomaly) - mean_anomaly
        ecc_anomaly = ecc_anomaly - f / (1 - e * torch.cos(ecc_anomaly))
    return ecc_anomaly


def elements_to_state(
    a: torch.Tensor,
    e: torch.Tensor,
    i: torch.Tensor,
    raan: torch.Tensor,
    argp: torch.Tensor,
    mean_anomaly: torch.Tensor,
    mu: float = MU_EARTH,
) -> torch.Tensor:
    """State ``[..., 6]`` from Keplerian elements (km, radians) of an elliptic orbit."""
    require_float64(a=a, e=e, i=i, raan=raan, argp=argp, mean_anomaly=mean_anomaly)
    a, e, i, raan, argp, mean_anomaly = torch.broadcast_tensors(a, e, i, raan, argp, mean_anomaly)
    ecc_anomaly = solve_kepler(mean_anomaly, e)
    cos_e, sin_e = torch.cos(ecc_anomaly), torch.sin(ecc_anomaly)
    root = torch.sqrt(1 - e**2)
    speed = torch.sqrt(mu / a) / (1 - e * cos_e)

    co, so = torch.cos(raan), torch.sin(raan)
    cw, sw = torch.cos(argp), torch.sin(argp)
    ci, si = torch.cos(i), torch.sin(i)
    # Unit vectors towards perigee (p) and 90 degrees ahead of it in the orbital plane (q).
    p = torch.stack([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si], dim=-1)
    q = torch.stack([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si], dim=-1)

    r = (a * (cos_e - e))[..., None] * p + (a * root * sin_e)[..., None] * q
    v = (-speed * sin_e)[..., None] * p + (speed * root * cos_e)[..., None] * q
    return torch.cat([r, v], dim=-1)


class Thrust:
    """A thrust acceleration ``a_T(t)`` of eq. (4) in the inertial frame, km/s^2.

    Subclasses are dataclasses; their tensors may have leading batch dimensions.
    """

    def __call__(self, t: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
        """Acceleration ``[..., 3]`` at the scalar time ``t``; the state is not used."""
        raise NotImplementedError

    def delta_v(self, duration: float, n: int = 4001) -> torch.Tensor:
        """Integral of ``|a|`` from 0 to ``duration`` (km/s), by the trapezoidal rule."""
        ts = torch.linspace(0, duration, n, dtype=torch.float64)
        magnitude = torch.stack([torch.linalg.vector_norm(self(t), dim=-1) for t in ts])
        return torch.trapezoid(magnitude, ts, dim=0)

    @classmethod
    def stack(cls, thrusts: Sequence["Thrust"]) -> "Thrust":
        """Batch of thrusts of one kind; settings that are not tensors must be equal."""
        merged = {}
        for field in fields(thrusts[0]):
            values = [getattr(thrust, field.name) for thrust in thrusts]
            if isinstance(values[0], torch.Tensor):
                merged[field.name] = torch.stack(values)
            elif any(value != values[0] for value in values):
                raise ValueError(f"the thrusts differ in {field.name}")
        return replace(thrusts[0], **merged)


@dataclass(frozen=True)
class PeriodicThrust(Thrust):
    """Thrust acceleration ``a_T`` of eq. (4), periodic and fixed in the inertial frame.

    Each axis is ``sum_k cos_k cos(2 pi k t / period) + sin_k sin(2 pi k t / period)`` for
    ``k = 1..K``. The coefficients have shape ``[..., 3, K]``, in km/s^2.
    """

    cos: torch.Tensor
    sin: torch.Tensor
    period: float

    def __call__(self, t: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
        """Acceleration ``[..., 3]`` at the scalar time ``t``; the state is not used."""
        k = torch.arange(1, self.cos.shape[-1] + 1, dtype=self.cos.dtype, device=self.cos.device)
        phase = 2 * math.pi * k * t / self.period
        return (self.cos * torch.cos(phase) + self.sin * torch.sin(phase)).sum(-1)

    @classmethod
    def random(
        cls,
        generator: torch.Generator,
        n_harmonics: int,
        period: float,
        delta_v: float,
        duration: float,
    ) -> "PeriodicThrust":
        """Draw Gaussian coefficients and scale them to ``delta_v`` (km/s) over ``duration``.

        The paper only says that the profile is random and periodic; this form is our choice.
        """
        cos, sin = torch.randn(2, 3, n_harmonics, generator=generator, dtype=torch.float64)
        scale = delta_v / cls(cos, sin, period).delta_v(duration)
        return cls(cos * scale, sin * scale, period)


@dataclass(frozen=True)
class OnOffThrust(Thrust):
    """Each axis switches between ``+amplitude`` and ``-amplitude`` every half period.

    The switches are smoothed, ``tanh(8 sin(...))``, to keep the integration accurate.
    ``amplitude`` (km/s^2) and ``phase`` (radians) have shape ``[..., 3]``.
    """

    amplitude: torch.Tensor
    phase: torch.Tensor
    period: float

    def __call__(self, t: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
        """Acceleration ``[..., 3]`` at the scalar time ``t``; the state is not used."""
        angle = 2 * math.pi * t / self.period + self.phase
        return self.amplitude * torch.tanh(8 * torch.sin(angle))

    @classmethod
    def random(
        cls, generator: torch.Generator, period: float, delta_v: float, duration: float
    ) -> "OnOffThrust":
        """Draw amplitudes within a factor of two of each other, and phases; scale as above."""
        u, v = torch.rand(2, 3, generator=generator, dtype=torch.float64)
        amplitude, phase = 0.5 + 0.5 * u, 2 * math.pi * v
        scale = delta_v / cls(amplitude, phase, period).delta_v(duration)
        return cls(amplitude * scale, phase, period)
