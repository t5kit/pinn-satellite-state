"""Neural network for the unmodelled acceleration ``g(t, X)`` of eq. (5)."""

from typing import Literal

import torch
from torch import nn

from .dynamics import STATE_SCALE

ACCELERATION_SCALE = 1e-8  # km/s^2
Inputs = Literal["time_state", "state"]


class ThrustNetwork(nn.Module):
    """MLP with two tanh layers, usable as the ``extra`` acceleration of the dynamics.

    ``inputs="time_state"`` is the ``g(t, X)`` of the paper. ``"state"`` leaves the time out:
    after the observations the time runs outside its training range, while the state of a
    near-circular orbit stays inside. The paper does not give the scaling; ours divides the time
    by the observation span and the state by the GEO radius and speed.
    """

    def __init__(self, duration: float, inputs: Inputs = "time_state", hidden: int = 100) -> None:
        super().__init__()
        if inputs not in ("time_state", "state"):
            raise ValueError(f"unknown inputs: {inputs!r}")
        self.duration = duration
        self.inputs = inputs
        self.layers = nn.Sequential(
            nn.Linear(7 if inputs == "time_state" else 6, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 3),
        ).double()
        # Start next to the physics-only model.
        with torch.no_grad():
            self.layers[-1].weight.mul_(0.01)
            self.layers[-1].bias.zero_()
        self.register_buffer("scale", torch.tensor(STATE_SCALE, dtype=torch.float64))

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Acceleration ``[..., 3]`` in km/s^2 at the scalar time ``t`` and states ``[..., 6]``."""
        features = x / self.scale
        if self.inputs == "time_state":
            time = (t / self.duration).expand(*x.shape[:-1], 1)
            features = torch.cat([time, features], dim=-1)
        return ACCELERATION_SCALE * self.layers(features)
