import pinn_satellite_state


def test_version():
    assert pinn_satellite_state.__version__ == "0.1.0"


def test_two_body_energy_float64():
    # The dynamics must run in float64; check torchdiffeq conserves two-body energy.
    import torch
    from torchdiffeq import odeint

    mu = 398600.4418  # km^3/s^2
    r0 = 42164.0
    v0 = (mu / r0) ** 0.5
    y0 = torch.tensor([r0, 0.0, 0.0, 0.0, v0, 0.0], dtype=torch.float64)

    def f(t, y):
        r = y[:3]
        return torch.cat([y[3:], -mu * r / torch.linalg.norm(r) ** 3])

    t = torch.linspace(0.0, 86164.0, 5, dtype=torch.float64)
    ys = odeint(f, y0, t, rtol=1e-10, atol=1e-12)
    energy = 0.5 * (ys[:, 3:] ** 2).sum(1) - mu / torch.linalg.norm(ys[:, :3], dim=1)
    assert ys.dtype == torch.float64
    assert torch.allclose(energy, energy[0], rtol=1e-9)
