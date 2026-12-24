"""Angles-only observations from a ground site.

Units are km, s and radians unless a name says otherwise. Times ``t`` are 1-D tensors of
seconds since a UTC epoch; the first dimension of a trajectory runs over ``t``.

The paper does not describe its observation geometry. Ours is topocentric right ascension
and declination in the inertial frame of the dynamics. Left out, for truth and fit alike:
precession, nutation, polar motion, UT1 - UTC, light travel time, aberration and refraction.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import torch

from .dynamics import require_float64

ARCSEC = math.pi / (180 * 3600)  # rad
EARTH_RADIUS = 6378.137  # km, WGS84 equatorial
EARTH_FLATTENING = 1 / 298.257223563  # WGS84
SECONDS_PER_DAY = 86400.0
SIDEREAL_DEG_PER_DAY = 360.98564736629
EARTH_RATE = math.radians(SIDEREAL_DEG_PER_DAY) / SECONDS_PER_DAY  # rad/s

_J2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Site:
    """Ground site: geodetic latitude, east longitude, height above the WGS84 ellipsoid."""

    lat_deg: float
    lon_deg: float
    alt_km: float = 0.0


def _days_since_j2000(epoch: datetime) -> float:
    if epoch.tzinfo is None:
        raise ValueError("epoch must be timezone-aware (UTC)")
    return (epoch - _J2000) / timedelta(days=1)


def sidereal_angle(epoch: datetime, t: torch.Tensor) -> torch.Tensor:
    """Greenwich mean sidereal angle (linear part of the IAU 1982 formula), not wrapped."""
    require_float64(t=t)
    at_epoch = (280.46061837 + SIDEREAL_DEG_PER_DAY * _days_since_j2000(epoch)) % 360.0
    return math.radians(at_epoch) + EARTH_RATE * t


def site_position_ecef(site: Site) -> tuple[float, float, float]:
    """Earth-fixed position of the site, km."""
    lat, lon = math.radians(site.lat_deg), math.radians(site.lon_deg)
    e2 = EARTH_FLATTENING * (2 - EARTH_FLATTENING)
    n = EARTH_RADIUS / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    rho = (n + site.alt_km) * math.cos(lat)
    z = (n * (1 - e2) + site.alt_km) * math.sin(lat)
    return rho * math.cos(lon), rho * math.sin(lon), z


def site_position(site: Site, epoch: datetime, t: torch.Tensor) -> torch.Tensor:
    """Inertial position of the site, ``[len(t), 3]`` in km."""
    x, y, z = site_position_ecef(site)
    theta = sidereal_angle(epoch, t) + math.atan2(y, x)
    rho = math.hypot(x, y)
    return torch.stack(
        [rho * torch.cos(theta), rho * torch.sin(theta), torch.full_like(theta, z)], dim=-1
    )


def _over_batch(per_time: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape ``[T, 3]`` to ``[T, 1, ..., 1, 3]`` so that it broadcasts against ``like``."""
    return per_time.reshape(per_time.shape[0], *([1] * (like.ndim - 2)), 3)


def line_of_sight(r: torch.Tensor, site: Site, epoch: datetime, t: torch.Tensor) -> torch.Tensor:
    """Vector from the site to the satellite. ``r`` has shape ``[len(t), ..., 3]``."""
    require_float64(r=r)
    if r.ndim < 2 or r.shape[0] != len(t):
        raise ValueError("the first dimension of r must run over t")
    return r - _over_batch(site_position(site, epoch, t), r)


def ra_dec(los: torch.Tensor) -> torch.Tensor:
    """Right ascension in [0, 2 pi) and declination of a direction, ``[..., 2]``."""
    x, y, z = los.unbind(-1)
    ra = torch.remainder(torch.atan2(y, x), 2 * math.pi)
    return torch.stack([ra, torch.atan2(z, torch.hypot(x, y))], dim=-1)


def az_el(los: torch.Tensor, site: Site, epoch: datetime, t: torch.Tensor) -> torch.Tensor:
    """Azimuth (from north through east) in [0, 2 pi) and elevation, ``[..., 2]``."""
    lat = math.radians(site.lat_deg)
    lst = sidereal_angle(epoch, t) + math.radians(site.lon_deg)
    c, s, zero = torch.cos(lst), torch.sin(lst), torch.zeros_like(lst)
    east = torch.stack([-s, c, zero], dim=-1)
    north = torch.stack(
        [-math.sin(lat) * c, -math.sin(lat) * s, torch.full_like(lst, math.cos(lat))], dim=-1
    )
    up = torch.stack(
        [math.cos(lat) * c, math.cos(lat) * s, torch.full_like(lst, math.sin(lat))], dim=-1
    )
    e, n, u = ((los * _over_batch(axis, los)).sum(-1) for axis in (east, north, up))
    az = torch.remainder(torch.atan2(e, n), 2 * math.pi)
    return torch.stack([az, torch.atan2(u, torch.hypot(e, n))], dim=-1)


def observe(x: torch.Tensor, site: Site, epoch: datetime, t: torch.Tensor) -> torch.Tensor:
    """Noise-free RA/Dec ``[len(t), ..., 2]`` of a trajectory of states ``[len(t), ..., 6]``."""
    return ra_dec(line_of_sight(x[..., :3], site, epoch, t))


def add_noise(
    angles: torch.Tensor, generator: torch.Generator, sigma_arcsec: float = 0.5
) -> torch.Tensor:
    """Add Gaussian noise of ``sigma_arcsec`` on the sky along both RA and Dec.

    The RA coordinate therefore gets ``sigma / cos(dec)``.
    """
    noise = sigma_arcsec * ARCSEC * torch.randn(
        angles.shape, dtype=angles.dtype, device=angles.device, generator=generator
    )
    ra = angles[..., 0] + noise[..., 0] / torch.cos(angles[..., 1])
    return torch.stack([torch.remainder(ra, 2 * math.pi), angles[..., 1] + noise[..., 1]], dim=-1)


def residuals_arcsec(observed: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
    """Observed minus predicted angles on the sky, ``[..., 2]`` in arcsec.

    The RA difference is wrapped to [-pi, pi) and multiplied by ``cos(observed dec)``.
    """
    d_ra = torch.remainder(observed[..., 0] - predicted[..., 0] + math.pi, 2 * math.pi) - math.pi
    d_dec = observed[..., 1] - predicted[..., 1]
    return torch.stack([d_ra * torch.cos(observed[..., 1]), d_dec], dim=-1) / ARCSEC


def sun_direction(epoch: datetime, t: torch.Tensor) -> torch.Tensor:
    """Unit vector to the Sun, ``[len(t), 3]``; Astronomical Almanac low-precision formula."""
    require_float64(t=t)
    d = _days_since_j2000(epoch) + t / SECONDS_PER_DAY
    g = torch.deg2rad(357.528 + 0.9856003 * d)
    lon = torch.deg2rad(
        280.460 + 0.9856474 * d + 1.915 * torch.sin(g) + 0.020 * torch.sin(2 * g)
    )
    obliquity = torch.deg2rad(23.439 - 4e-7 * d)
    return torch.stack(
        [
            torch.cos(lon),
            torch.cos(obliquity) * torch.sin(lon),
            torch.sin(obliquity) * torch.sin(lon),
        ],
        dim=-1,
    )


def is_night(
    site: Site, epoch: datetime, t: torch.Tensor, max_sun_elevation_deg: float = -12.0
) -> torch.Tensor:
    """True where the Sun is below ``max_sun_elevation_deg`` (default: nautical twilight).

    Optional: the paper's simulated data leave out daytime outages, and so do we by default.
    """
    elevation = az_el(sun_direction(epoch, t), site, epoch, t)[..., 1]
    return elevation < math.radians(max_sun_elevation_deg)
