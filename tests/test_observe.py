import math
from datetime import datetime, timezone

import pytest
import torch

from pinn_satellite_state.dynamics import FIT_TOL, MU_EARTH, TRUTH_TOL, propagate
from pinn_satellite_state.observe import (
    ARCSEC,
    EARTH_RATE,
    Site,
    add_noise,
    az_el,
    is_night,
    line_of_sight,
    observe,
    ra_dec,
    residuals_arcsec,
    sidereal_angle,
    site_position,
    site_position_ecef,
    sun_direction,
)

DAY = 86400.0
EPOCH = datetime(2024, 3, 20, tzinfo=timezone.utc)
SITE = Site(35.0, 135.0)
A_GEO = (MU_EARTH / EARTH_RATE**2) ** (1 / 3)


def f64(*values):
    return torch.tensor(values, dtype=torch.float64)


def geostationary_state(lon_deg):
    """State at EPOCH of an ideal geostationary satellite above the given longitude."""
    theta = sidereal_angle(EPOCH, f64(0.0))[0] + math.radians(lon_deg)
    v = A_GEO * EARTH_RATE
    c, s, zero = torch.cos(theta), torch.sin(theta), torch.zeros((), dtype=torch.float64)
    return torch.stack([A_GEO * c, A_GEO * s, zero, -v * s, v * c, zero])


def test_sidereal_angle_textbook_value():
    # Meeus, Astronomical Algorithms, example 12.b: 1987 April 10, 19:21:00 UT.
    epoch = datetime(1987, 4, 10, 19, 21, tzinfo=timezone.utc)
    angle = math.degrees(sidereal_angle(epoch, f64(0.0))[0].item()) % 360
    assert angle == pytest.approx(128.7378734, abs=1e-5)


def test_site_on_ellipsoid_axes():
    assert site_position_ecef(Site(0, 0)) == pytest.approx((6378.137, 0, 0))
    assert site_position_ecef(Site(90, 0)) == pytest.approx((0, 0, 6356.752314), abs=1e-6)


def test_ra_dec_of_known_directions():
    los = f64(1, 0, 0, 0, 2, 0, 0, -3, 0, 1, 0, 1, 0, 0, 5).reshape(5, 3)
    expected = f64(0, 0, 90, 0, 270, 0, 0, 45, 0, 90).reshape(5, 2)
    assert torch.allclose(torch.rad2deg(ra_dec(los)), expected)


def test_satellite_at_zenith():
    # From the equator, RA of the zenith is the local sidereal angle.
    site, t = Site(0, 30), f64(0.0, 5000.0)
    r = site_position(site, EPOCH, t) * 6.6
    los = line_of_sight(r, site, EPOCH, t)
    lst = torch.remainder(sidereal_angle(EPOCH, t) + math.radians(30), 2 * math.pi)
    assert torch.allclose(ra_dec(los)[:, 0], lst)
    assert torch.allclose(ra_dec(los)[:, 1], f64(0.0, 0.0), atol=1e-12)
    assert torch.allclose(az_el(los, site, EPOCH, t)[:, 1], f64(1, 1) * math.pi / 2, atol=1e-7)


def test_geostationary_satellite_stays_fixed_in_the_sky():
    t = torch.linspace(0, 2 * DAY, 30, dtype=torch.float64)
    x = propagate(geostationary_state(135.0), t)
    azel = az_el(line_of_sight(x[..., :3], SITE, EPOCH, t), SITE, EPOCH, t)
    # Same meridian: due south, elevation from plane geometry.
    px, py, pz = site_position_ecef(SITE)
    rho, lat = math.hypot(px, py), math.radians(35)
    d, h = A_GEO - rho, -pz
    elevation = math.atan2(
        d * math.cos(lat) + h * math.sin(lat), d * math.sin(lat) - h * math.cos(lat)
    )
    assert ((azel - f64(math.pi, elevation)).abs() < 1e-3 * ARCSEC).all()


def test_azimuth_is_measured_through_east():
    t = f64(0.0)
    r = geostationary_state(160.0)[None, :3]  # east of the site
    az = az_el(line_of_sight(r, SITE, EPOCH, t), SITE, EPOCH, t)[0, 0]
    assert math.pi / 2 < az < math.pi


def test_batched_trajectories():
    t = f64(100.0, 200.0, 300.0)
    x0 = torch.stack([geostationary_state(130.0), geostationary_state(140.0)])
    batch = observe(propagate(x0, t), SITE, EPOCH, t)
    assert batch.shape == (3, 2, 2)
    single = observe(propagate(x0[1], t), SITE, EPOCH, t)
    assert torch.allclose(batch[:, 1], single, rtol=0, atol=1e-12)


def test_noise_is_reproducible_and_has_the_right_size():
    angles = f64(1.0, 1.0).expand(200_000, 2)  # dec = 1 rad, so cos(dec) matters
    noisy = add_noise(angles, torch.Generator().manual_seed(1))
    assert torch.equal(noisy, add_noise(angles, torch.Generator().manual_seed(1)))
    assert not torch.equal(noisy, add_noise(angles, torch.Generator().manual_seed(2)))
    res = residuals_arcsec(noisy, angles)
    assert torch.allclose(res.std(0), f64(0.5, 0.5), rtol=0.01)
    assert (res.mean(0).abs() < 0.01).all()


def test_residual_wraps_at_zero_ra():
    observed, predicted = f64(ARCSEC, 0.0), f64(2 * math.pi - ARCSEC, 0.0)
    assert torch.allclose(residuals_arcsec(observed, predicted), f64(2.0, 0.0), atol=1e-8)
    assert torch.allclose(residuals_arcsec(predicted, observed), f64(-2.0, 0.0), atol=1e-8)


def test_gradient_reaches_the_initial_state():
    t = f64(0.3 * DAY, DAY, 2 * DAY)
    x0 = geostationary_state(140.0)
    observed = observe(propagate(x0, t), SITE, EPOCH, t)
    start = x0 + f64(1, -2, 0.5, 1e-4, 1e-4, -1e-4)

    def loss(x, tol):
        predicted = observe(propagate(x, t, tol=tol), SITE, EPOCH, t)
        return residuals_arcsec(observed, predicted).square().mean()

    x = start.clone().requires_grad_()
    (grad,) = torch.autograd.grad(loss(x, FIT_TOL), x)
    # The differences need TRUTH_TOL: with FIT_TOL, changes in the adaptive steps add noise
    # that swamps the small out-of-plane components.
    for k, step in enumerate([1e-1] * 3 + [1e-5] * 3):
        dx = torch.zeros(6, dtype=torch.float64)
        dx[k] = step
        numeric = (loss(start + dx, TRUTH_TOL) - loss(start - dx, TRUTH_TOL)) / (2 * step)
        assert grad[k].item() == pytest.approx(numeric.item(), rel=1e-4)


def test_sun_direction_at_equinox_and_solstice():
    equinox = datetime(2024, 3, 20, 3, 6, tzinfo=timezone.utc)
    solstice = datetime(2024, 6, 20, 20, 51, tzinfo=timezone.utc)
    assert torch.allclose(sun_direction(equinox, f64(0.0))[0], f64(1, 0, 0), atol=1e-3)
    dec = math.degrees(ra_dec(sun_direction(solstice, f64(0.0)))[0, 1].item())
    assert dec == pytest.approx(23.44, abs=0.01)


def test_night_at_the_site():
    # 135 E: local noon is near 03:00 UTC and midnight near 15:00 UTC.
    assert is_night(SITE, EPOCH, f64(3 * 3600, 15 * 3600)).tolist() == [False, True]


def test_naive_epoch_is_rejected():
    with pytest.raises(ValueError):
        sidereal_angle(datetime(2024, 1, 1), f64(0.0))
