from dataclasses import replace
from pathlib import Path

import pytest
import torch

from pinn_satellite_state.baselines import fit_physics_only, geostationary_guess, observations
from pinn_satellite_state.model import ACCELERATION_SCALE, ThrustNetwork
from pinn_satellite_state.simulate import HOUR, load_config, simulate
from pinn_satellite_state.train import SingleScenario, TrainConfig, TrainState, train

CONFIG = load_config(Path(__file__).parents[1] / "configs" / "paper_like.toml")
SCENARIO = simulate(CONFIG, seed=25)
DURATION = 48 * HOUR


def network(inputs="time_state"):
    torch.manual_seed(0)
    return ThrustNetwork(DURATION, inputs)


def run(config, state=None, on_refit=None):
    net = network()
    state = state or TrainState(geostationary_guess(CONFIG))
    return train(net, SingleScenario(observations(SCENARIO)), state, config, on_refit), net


@pytest.mark.parametrize(("inputs", "size"), [("time_state", 11_203), ("state", 11_103)])
def test_network(inputs, size):
    net = network(inputs)
    assert sum(p.numel() for p in net.parameters()) == size  # the paper: about 10k
    t = torch.tensor(1000.0, dtype=torch.float64)
    a = net(t, SCENARIO.x0.expand(4, 6))
    assert a.shape == (4, 3) and a.dtype == torch.float64
    assert a.abs().max() < 0.1 * ACCELERATION_SCALE
    assert torch.allclose(a[0], net(t, SCENARIO.x0), rtol=1e-12)
    assert torch.equal(a, net(2 * t, SCENARIO.x0.expand(4, 6))) == (inputs == "state")


def test_unknown_inputs():
    with pytest.raises(ValueError):
        ThrustNetwork(DURATION, "time")


def test_short_training_reduces_the_residuals():
    physics_only = fit_physics_only(SCENARIO).rms
    state, _ = run(TrainConfig(epochs=30, refit_every=10))
    assert [h["epoch"] for h in state.history] == [0, 10, 20, 30]
    assert state.history[0]["rms"] == pytest.approx(physics_only, rel=0.02)
    assert state.history[-1]["rms"] < 0.8 * physics_only
    assert all(h["converged"] for h in state.history)


def test_resumed_run_equals_uninterrupted_run(tmp_path):
    config = TrainConfig(epochs=6, refit_every=2, decay_every=3)
    path = tmp_path / "state.pt"

    def save_at_4(state):
        if state.epoch == 4:
            torch.save(vars(state), path)

    full, full_net = run(config, on_refit=save_at_4)
    resumed, resumed_net = run(config, state=TrainState(**torch.load(path)))
    assert torch.equal(full.x0, resumed.x0) and full.history == resumed.history
    for a, b in zip(full_net.parameters(), resumed_net.parameters(), strict=True):
        assert torch.equal(a, b)
    again, _ = run(replace(config))
    assert torch.equal(full.x0, again.x0)
