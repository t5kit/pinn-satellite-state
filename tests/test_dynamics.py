import math

import pytest
import torch

from pinn_satellite_state.dynamics import (
    FIT,
    MU_EARTH,
    TRAIN,
    TRUTH,
    elements_to_state,
    propagate,
    specific_energy,
)

DAY = 86400.0
A = 42164.0


def f64(*values):
    return torch.tensor(values, dtype=torch.float64)


def geo_state(mean_anomaly=0.3, e=0.001):
    elements = (A, e, math.radians(0.5), 0.7, 1.1, mean_anomaly)
    return elements_to_state(*(torch.tensor(x, dtype=torch.float64) for x in elements))


def kepler_states(times, m0=0.3, e=0.001):
    n = math.sqrt(MU_EARTH / A**3)
    return torch.stack([geo_state(m0 + n * t.item(), e) for t in times])


def test_energy_is_conserved_to_1e_12():
    energy = specific_energy(propagate(geo_state(), torch.linspace(0, 2 * DAY, 100).double()))
    assert ((energy - energy[0]) / energy[0]).abs().max() < 1e-12


@pytest.mark.parametrize(
    ("integrator", "max_error_km"), [(TRUTH, 1e-6), (FIT, 1e-3), (TRAIN, 5e-3)]
)
def test_matches_exact_kepler_solution(integrator, max_error_km):
    times = torch.linspace(1000, 2 * DAY, 20, dtype=torch.float64)
    xs = propagate(geo_state(), times, integrator=integrator)
    assert (xs - kepler_states(times))[:, :3].norm(dim=-1).max() < max_error_km


def test_elements_give_perigee_state():
    e = 0.2
    x = elements_to_state(*f64(A, e, math.pi / 2, 0.0, 0.0, 0.0))
    v = math.sqrt(MU_EARTH / A * (1 + e) / (1 - e))
    # Polar orbit with its node and perigee on +x: at perigee it moves along +z.
    assert torch.allclose(x, f64(A * (1 - e), 0, 0, 0, 0, v), rtol=1e-14, atol=1e-11)


def test_extra_acceleration_is_applied():
    # Without gravity, a constant acceleration gives r = r0 + v0 t + a t^2 / 2.
    x0, a = f64(1, 2, 3, 0.1, 0.2, 0.3), f64(1e-3, 0, -2e-3)
    x = propagate(x0, f64(100), lambda t, x: a, mu=0.0)[0]
    assert torch.allclose(x[:3], x0[:3] + 100 * x0[3:] + 0.5 * a * 100**2, rtol=1e-12)
    assert torch.allclose(x[3:], x0[3:] + 100 * a, rtol=1e-12)


def test_batch_matches_single_runs():
    x0 = torch.stack([geo_state(0.0), geo_state(2.0)])
    times = f64(0.5 * DAY, DAY)
    batch = propagate(x0, times)
    single = torch.stack([propagate(x, times) for x in x0], dim=1)
    assert batch.shape == (2, 2, 6)
    assert torch.allclose(batch, single, rtol=0, atol=1e-6)


def test_initial_time_handling():
    x0 = geo_state()
    assert torch.equal(propagate(x0, f64(0.0))[0], x0)
    assert torch.equal(propagate(x0, f64(0.0, 10.0))[0], x0)
    assert propagate(x0, f64(10.0)).shape == (1, 6)
    with pytest.raises(ValueError):
        propagate(x0, f64(20.0, 10.0))
    with pytest.raises(ValueError):
        propagate(x0, f64(-1.0, 10.0))


def test_float32_is_rejected():
    with pytest.raises(TypeError):
        propagate(geo_state().float(), f64(1.0))
