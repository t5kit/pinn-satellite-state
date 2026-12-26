"""Many scenarios at once: independent networks and initial states, integrated together.

Shapes: ``S`` scenarios with ``N`` observations each; ``T`` distinct observation times overall.
The scenarios share the integration steps, which makes them about eight times cheaper than
separate runs, but nothing else.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import torch
from torch import nn

from .dynamics import FIT, STATE_SCALE, TRAIN, TRUTH, Integrator, PeriodicThrust, propagate
from .model import ACCELERATION_SCALE, ThrustNetwork
from .observe import SECONDS_PER_DAY, Site, observe, residuals_arcsec
from .simulate import HOUR, Scenario


class StackedNetworks(nn.Module):
    """``S`` separate :class:`ThrustNetwork` evaluated together on states ``[..., S, 6]``."""

    def __init__(self, networks: Sequence[ThrustNetwork]) -> None:
        super().__init__()
        self.duration, self.inputs = networks[0].duration, networks[0].inputs
        layers = [[net.layers[i] for net in networks] for i in (0, 2, 4)]
        self.weights = nn.ParameterList(
            torch.stack([layer.weight.detach().T for layer in same]) for same in layers
        )
        self.biases = nn.ParameterList(
            torch.stack([layer.bias.detach() for layer in same])[:, None] for same in layers
        )
        self.register_buffer("scale", networks[0].scale.clone())

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = x / self.scale
        if self.inputs == "time_state":
            h = torch.cat([(t / self.duration).expand(*x.shape[:-1], 1), h], dim=-1)
        h = h.reshape(-1, *h.shape[-2:]).transpose(0, 1)  # [S, copies, features]
        last = len(self.weights) - 1
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            h = torch.baddbmm(bias, h, weight)
            if i < last:
                h = torch.tanh(h)
        return ACCELERATION_SCALE * h.transpose(0, 1).reshape(*x.shape[:-1], 3)


def _rms(r: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """RMS ``[S]`` of residuals ``[S, N, 2]`` over the observations in ``mask`` ``[S, N]``."""
    return ((r.square().mean(-1) * mask).sum(-1) / mask.sum(-1)).sqrt()


@dataclass(frozen=True)
class ScenarioBatch:
    """Observations of ``S`` scenarios; a :class:`~pinn_satellite_state.train.Problem`."""

    t: torch.Tensor  # [T], sorted distinct times of all scenarios
    index: torch.Tensor  # [S, N], position of each observation in t
    angles: torch.Tensor  # [S, N, 2]
    fitted: torch.Tensor  # [S, N], False for held-out observations
    site: Site
    epoch: datetime

    @classmethod
    def from_scenarios(cls, scenarios: Sequence[Scenario], held_out: int = 0) -> "ScenarioBatch":
        """Batch of scenarios with equal configs. The last ``held_out`` observations of each
        are left out of the loss and of the least squares."""
        config = scenarios[0].config
        if any(s.config != config for s in scenarios):
            raise ValueError("all scenarios of a batch must have the same config")
        times = torch.stack([s.t_obs for s in scenarios])
        t, index = torch.unique(times, return_inverse=True)
        fitted = torch.ones_like(index, dtype=torch.bool)
        fitted[:, times.shape[1] - held_out :] = False
        angles = torch.stack([s.angles_obs for s in scenarios])
        return cls(t, index, angles, fitted, config.site, config.epoch)

    def residuals(
        self, x0: torch.Tensor, extra: nn.Module | None, integrator: Integrator = FIT
    ) -> torch.Tensor:
        """Residuals ``[S, N, 2]`` in arcsec for the initial states ``[S, 6]``."""
        x = propagate(x0, self.t, extra, integrator=integrator)
        predicted = observe(x, self.site, self.epoch, self.t)
        scenario = torch.arange(len(x0))[:, None]
        return residuals_arcsec(self.angles, predicted[self.index, scenario])

    def residuals_and_jacobian(
        self, x0: torch.Tensor, extra: nn.Module | None, integrator: Integrator = FIT
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Residuals ``[S, 2N]`` and derivatives ``[S, 2N, 6]``; see :mod:`.fit` for the method."""
        s, n = self.index.shape
        copies = x0.detach().expand(2 * n, s, 6).clone().requires_grad_()
        x = propagate(copies, self.t, extra, integrator=integrator)
        predicted = observe(x, self.site, self.epoch, self.t)  # [T, 2N, S, 2]
        copy = torch.arange(2 * n).reshape(n, 2)
        scenario = torch.arange(s)[:, None, None]
        own = predicted[self.index[:, :, None], copy, scenario, torch.arange(2)]
        r = residuals_arcsec(self.angles, own).reshape(s, 2 * n)
        (jacobian,) = torch.autograd.grad(r.sum(), copies)
        return r.detach(), jacobian.transpose(0, 1)

    def loss(self, x0: torch.Tensor, network: nn.Module) -> torch.Tensor:
        """Sum over scenarios of the mean squared residual.

        Adam scales every parameter separately, so the sum trains each network as if alone.
        """
        r = self.residuals(x0, network, TRAIN)
        return _rms(r, self.fitted).square().sum()

    def refit(
        self, x0: torch.Tensor, network: nn.Module | None, max_iterations: int = 30
    ) -> tuple[torch.Tensor, dict]:
        """Gauss-Newton with step halving per scenario; same rules as ``batch_least_squares``."""
        scale = torch.tensor(STATE_SCALE, dtype=torch.float64)
        weights = self.fitted.repeat_interleave(2, dim=1).double()

        def rms_at(x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return _rms(self.residuals(x, network), self.fitted)

        x, rms = x0.detach().clone(), rms_at(x0)
        converged = torch.zeros(len(x), dtype=torch.bool)
        stuck = converged.clone()
        for _ in range(max_iterations):
            active = ~(converged | stuck)
            if not active.any():
                break
            r, jacobian = self.residuals_and_jacobian(x, network)
            a = jacobian * scale * weights[..., None]
            step = -torch.linalg.lstsq(a, (r * weights)[..., None]).solution[..., 0]
            change = ((a @ step[..., None])[..., 0].square().sum(-1) / weights.sum(-1)).sqrt()
            small = active & (change < torch.clamp(1e-5 * rms, min=1e-4))
            converged |= small
            x = torch.where(small[:, None], x + step * scale, x)
            waiting = active & ~small
            for halvings in range(12):
                if not waiting.any():
                    break
                candidate = x + step * scale * 0.5**halvings
                inside = torch.linalg.vector_norm(candidate[:, :3], dim=-1) < 0.5 * scale[0]
                attempt = waiting & ~inside
                candidate = torch.where(attempt[:, None], candidate, x)
                new = rms_at(candidate)
                better = attempt & (new < rms)
                x = torch.where(better[:, None], candidate, x)
                rms = torch.where(better, new, rms)
                waiting = waiting & ~better
            stuck |= waiting
        return x, {"rms": rms_at(x).tolist(), "converged": converged.tolist()}


class BatchTruth:
    """True states of the scenarios after the observations, to measure the errors."""

    def __init__(
        self, scenarios: Sequence[Scenario], days: tuple[float, ...] = (1.0, 5.0, 20.0)
    ) -> None:
        end = scenarios[0].config.observations.duration_h * HOUR
        self.days = days
        self.thrust = PeriodicThrust(
            torch.stack([s.thrust.cos for s in scenarios]),
            torch.stack([s.thrust.sin for s in scenarios]),
            scenarios[0].thrust.period,
        )
        self.t = torch.linspace(0, end, 200, dtype=torch.float64)
        self.later = torch.tensor([end + d * SECONDS_PER_DAY for d in days], dtype=torch.float64)
        x0 = torch.stack([s.x0 for s in scenarios])
        self.states = propagate(x0, self.later, self.thrust, integrator=TRUTH)

    def errors(self, x0: torch.Tensor, network: nn.Module | None) -> dict[str, torch.Tensor]:
        """Errors ``[S]``: position (km), velocity (m/s), and thrust per axis over the
        observation span (RMS, relative to the RMS of the true thrust)."""
        with torch.no_grad():
            x = propagate(x0, torch.cat([self.t, self.later]), network, integrator=FIT)
            truth = torch.stack([self.thrust(t) for t in self.t])
            estimate = torch.zeros_like(truth)
            if network is not None:
                estimate = torch.stack(
                    [network(t, xi) for t, xi in zip(self.t, x[: len(self.t)], strict=True)]
                )
            difference = x[len(self.t) :] - self.states
        result = {}
        for d, e in zip(self.days, difference, strict=True):
            result[f"pos_{d:g}d_km"] = torch.linalg.vector_norm(e[:, :3], dim=-1)
            result[f"vel_{d:g}d_m_s"] = 1000 * torch.linalg.vector_norm(e[:, 3:], dim=-1)
        relative = ((estimate - truth).square().mean(0) / truth.square().mean(0)).sqrt()
        return result | {f"thrust_{axis}": relative[:, i] for i, axis in enumerate("xyz")}


def split_rms(
    batch: ScenarioBatch, x0: torch.Tensor, network: nn.Module | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual RMS ``[S]`` of the fitted and of the held-out observations (NaN if none)."""
    with torch.no_grad():
        r = batch.residuals(x0, network)
    return _rms(r, batch.fitted), _rms(r, ~batch.fitted)
