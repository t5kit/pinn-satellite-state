"""Training of the hybrid model: the network by Adam, the initial state by least squares."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from .dynamics import FIT, TRAIN
from .fit import Observations, batch_least_squares, residuals
from .model import ThrustNetwork


@dataclass(frozen=True)
class TrainConfig:
    """Defaults are those of Table I of the paper."""

    epochs: int = 20_000
    learning_rate: float = 3e-3
    decay: float = 0.98
    decay_every: int = 100
    refit_every: int = 100  # epochs between least-squares updates of the initial state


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


def _refit(state: TrainState, network: ThrustNetwork, obs: Observations) -> None:
    # Not TRAIN: its error changes the residuals by 1e-4 arcsec from one step to the next, which
    # hides the convergence.
    fit = batch_least_squares(state.x0, obs, network, integrator=FIT)
    state.x0 = fit.x0
    state.history.append({"epoch": state.epoch, "rms": fit.rms, "converged": fit.converged})


def train(
    network: ThrustNetwork,
    obs: Observations,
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
        _refit(state, network, obs)
        state.network = network.state_dict()
        state.optimizer = optimizer.state_dict()
        state.scheduler = scheduler.state_dict()
        if on_refit is not None:
            on_refit(state)

    while state.epoch < config.epochs:
        if state.epoch % config.refit_every == 0:
            update_initial_state()
        optimizer.zero_grad()
        residuals(state.x0, obs, network, TRAIN).square().mean().backward()
        optimizer.step()
        scheduler.step()
        state.epoch += 1

    update_initial_state()
    return state
