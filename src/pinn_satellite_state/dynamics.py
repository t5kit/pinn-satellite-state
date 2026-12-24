"""Orbital dynamics in an Earth-centred inertial frame.

Units are km, s and radians. States are tensors ``[..., 6]`` holding ``X = [r; v]`` (eq. 1),
so any leading dimensions are a batch. Everything runs in float64: at GEO, single precision
resolves positions only to a few metres.

Equation numbers refer to Varey et al. (2024), arXiv:2403.19736.
"""

from collections.abc import Callable

import torch
from torchdiffeq import odeint

MU_EARTH = 398600.4418  # km^3/s^2, WGS84

# (rtol, atol). Over 48 h at GEO, the position error against the exact Kepler solution is
# about 0.2 mm with TRUTH_TOL and 0.2 m (0.001 arcsec) with FIT_TOL.
TRUTH_TOL = (1e-13, 1e-15)
FIT_TOL = (1e-10, 1e-12)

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
    tol: tuple[float, float] = TRUTH_TOL,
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

    rtol, atol = tol
    starts_at_t0 = bool(times[0] == t0)
    if starts_at_t0 and len(times) == 1:
        return x0.unsqueeze(0)
    grid = times if starts_at_t0 else torch.cat([times.new_tensor([t0]), times])
    xs = odeint(make_rhs(extra, mu), x0, grid, rtol=rtol, atol=atol, method="dopri5")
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
