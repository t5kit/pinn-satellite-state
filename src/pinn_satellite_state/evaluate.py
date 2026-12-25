"""Errors of an estimated trajectory after the end of the observations."""

from dataclasses import dataclass

import torch

from .dynamics import FIT_TOL, Acceleration, propagate
from .observe import SECONDS_PER_DAY
from .simulate import HOUR, Scenario


@dataclass(frozen=True)
class PropagationErrors:
    days: tuple[float, ...]  # after the end of the observation span
    position_km: list[float]
    velocity_m_s: list[float]


def propagation_errors(
    x0: torch.Tensor,
    scenario: Scenario,
    extra: Acceleration | None = None,
    days: tuple[float, ...] = (1.0, 5.0, 20.0),
) -> PropagationErrors:
    """Compare the trajectory from ``x0`` with the truth, whose thrust goes on."""
    end = scenario.config.observations.duration_h * HOUR
    times = torch.tensor([end + d * SECONDS_PER_DAY for d in days], dtype=torch.float64)
    with torch.no_grad():
        error = propagate(x0, times, extra, tol=FIT_TOL) - scenario.true_states(times)
    position = torch.linalg.vector_norm(error[:, :3], dim=-1)
    velocity = 1000 * torch.linalg.vector_norm(error[:, 3:], dim=-1)
    return PropagationErrors(days, position.tolist(), velocity.tolist())
