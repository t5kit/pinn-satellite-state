"""Batch least squares for the initial state."""

import math
from dataclasses import dataclass
from datetime import datetime

import torch

from .dynamics import FIT, STATE_SCALE, Acceleration, Integrator, propagate, require_float64
from .observe import Site, observe, residuals_arcsec


@dataclass(frozen=True)
class Observations:
    """What the estimator may see: times (s since the epoch), RA/Dec (rad) and the geometry."""

    t: torch.Tensor  # [N], strictly increasing
    angles: torch.Tensor  # [N, 2]
    site: Site
    epoch: datetime


@dataclass(frozen=True)
class FitResult:
    x0: torch.Tensor  # [6]
    residuals: torch.Tensor  # [N, 2], arcsec
    rms_history: list[float]  # arcsec, from the first guess to the result
    converged: bool

    @property
    def rms(self) -> float:
        """Root mean square over both angles, arcsec."""
        return self.rms_history[-1]


def residuals(
    x0: torch.Tensor,
    obs: Observations,
    extra: Acceleration | None = None,
    integrator: Integrator = FIT,
) -> torch.Tensor:
    """Residuals ``[N, 2]`` in arcsec of the trajectory that starts at ``x0`` (``[6]``)."""
    x = propagate(x0, obs.t, extra, integrator=integrator)
    predicted = observe(x, obs.site, obs.epoch, obs.t)
    return residuals_arcsec(obs.angles, predicted)


def residuals_and_jacobian(
    x0: torch.Tensor,
    obs: Observations,
    extra: Acceleration | None = None,
    integrator: Integrator = FIT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flattened residuals ``[2N]`` and their derivatives ``[2N, 6]`` with respect to ``x0``.

    torchdiffeq has no forward-mode derivatives. Instead, one copy of ``x0`` is propagated per
    residual, and residual ``k`` is read from copy ``k``: the copies do not interact, so a
    single backward pass gives every row. ``extra`` must accept a batch of states.
    """
    m = 2 * len(obs.t)
    copies = x0.detach().expand(m, 6).clone().requires_grad_()
    x = propagate(copies, obs.t, extra, integrator=integrator)
    predicted = observe(x, obs.site, obs.epoch, obs.t)
    r = residuals_arcsec(obs.angles[:, None], predicted)  # [N, m, 2]
    own = r.transpose(1, 2).reshape(m, m).diagonal()
    (jacobian,) = torch.autograd.grad(own.sum(), copies)
    return own.detach(), jacobian


def batch_least_squares(
    guess: torch.Tensor,
    obs: Observations,
    extra: Acceleration | None = None,
    *,
    integrator: Integrator = FIT,
    max_iterations: int = 30,
) -> FitResult:
    """Fit the initial state (eq. 3) by Gauss-Newton with step halving; dynamics stay fixed.

    Converged means that the next step would change the predicted angles by less than 1e-4
    arcsec or 1e-5 of the residuals (RMS); that step is still taken. Smaller changes cannot be
    judged by the residual RMS, which they alter only at the level of the integration error.
    Check ``converged``: no exception is raised otherwise.
    """
    require_float64(guess=guess, angles=obs.angles)
    scale = guess.new_tensor(STATE_SCALE)

    def rms_at(x: torch.Tensor) -> float:
        with torch.no_grad():
            return residuals(x, obs, extra, integrator).square().mean().sqrt().item()

    x = guess.detach()
    history = [rms_at(x)]
    converged = False
    for _ in range(max_iterations):
        r, jacobian = residuals_and_jacobian(x, obs, extra, integrator)
        step = -torch.linalg.lstsq(jacobian * scale, r[:, None]).solution[:, 0]
        change = (jacobian * scale @ step).square().mean().sqrt().item()
        if change < max(1e-4, 1e-5 * history[-1]):
            x = x + step * scale
            history.append(rms_at(x))
            converged = True
            break
        for halvings in range(12):
            candidate = x + step * scale * 0.5**halvings
            # A wild step can put the satellite inside the Earth, where integration fails.
            if torch.linalg.vector_norm(candidate[:3]) < 0.5 * STATE_SCALE[0]:
                continue
            rms = rms_at(candidate)
            if math.isfinite(rms) and rms < history[-1]:
                x = candidate
                history.append(rms)
                break
        else:
            break  # no shorter step helps either
    with torch.no_grad():
        return FitResult(x, residuals(x, obs, extra, integrator), history, converged)
