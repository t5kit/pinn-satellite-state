"""Training of the hybrid model: the network by Adam, the initial state by least squares."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import torch
from torch import nn

from .dynamics import FIT, TRAIN
from .fit import Observations, batch_least_squares, residuals


@dataclass(frozen=True)
class TrainConfig:
    """Defaults are those of Table I of the paper."""

    epochs: int = 20_000
    learning_rate: float = 3e-3
    decay: float = 0.98
    decay_every: int = 100
    refit_every: int = 100  # epochs between least-squares updates of the initial state


class Problem(Protocol):
    """What is trained: one scenario, or a batch of independent ones."""

    def loss(self, x0: torch.Tensor, network: nn.Module) -> torch.Tensor:
        """Scalar loss for fixed initial state(s)."""

    def refit(self, x0: torch.Tensor, network: nn.Module) -> tuple[torch.Tensor, dict]:
        """Updated initial state(s) for a fixed network, and ``rms`` and ``converged``."""


@dataclass(frozen=True)
class SingleScenario:
    obs: Observations

    def loss(self, x0: torch.Tensor, network: nn.Module) -> torch.Tensor:
        return residuals(x0, self.obs, network, TRAIN).square().mean()

    def refit(self, x0: torch.Tensor, network: nn.Module) -> tuple[torch.Tensor, dict]:
        # Not TRAIN: its error changes the residuals by 1e-4 arcsec from one step to the next,
        # which hides the convergence.
        fit = batch_least_squares(x0, self.obs, network, integrator=FIT)
        return fit.x0, {"rms": fit.rms, "converged": fit.converged}


@dataclass
class TrainState:
    """All that is needed to continue a run. ``epoch`` counts the finished epochs."""

    x0: torch.Tensor
    epoch: int = 0
    network: dict | None = None
    optimizer: dict | None = None
    scheduler: dict | None = None
    # One entry per least-squares update: epoch, rms (arcsec, after it) and converged.
    history: list[dict] = field(default_factory=list)


def train(
    network: nn.Module,
    problem: Problem,
    state: TrainState,
    config: TrainConfig,
    on_refit: Callable[[TrainState], None] | None = None,
) -> TrainState:
    """Train ``network`` in place from ``state`` up to ``config.epochs``.

    The loss is the mean squared RA/Dec residual, differentiated through the ODE solver. As in
    the paper, the initial state is not trained: least squares updates it before every
    ``refit_every``-th epoch, and once more at the end.

    ``on_refit`` gets the state right after each of these updates; training resumed from that
    state (with the same ``config``) gives the same result.
    """
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config.decay_every, config.decay)
    if state.network is not None:
        network.load_state_dict(state.network)
        optimizer.load_state_dict(state.optimizer)
        scheduler.load_state_dict(state.scheduler)

    def update_initial_state() -> None:
        if state.history and state.history[-1]["epoch"] == state.epoch:
            return  # resumed right after this update
        state.x0, report = problem.refit(state.x0, network)
        state.history.append({"epoch": state.epoch} | report)
        state.network = network.state_dict()
        state.optimizer = optimizer.state_dict()
        state.scheduler = scheduler.state_dict()
        if on_refit is not None:
            on_refit(state)

    while state.epoch < config.epochs:
        if state.epoch % config.refit_every == 0:
            update_initial_state()
        optimizer.zero_grad()
        problem.loss(state.x0, network).backward()
        optimizer.step()
        scheduler.step()
        state.epoch += 1

    update_initial_state()
    return state
