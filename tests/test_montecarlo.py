from pathlib import Path

import pytest
import torch

from pinn_satellite_state.baselines import geostationary_guess, observations
from pinn_satellite_state.dynamics import FIT, Thrust
from pinn_satellite_state.evaluate import propagation_errors
from pinn_satellite_state.fit import batch_least_squares, residuals, residuals_and_jacobian
from pinn_satellite_state.model import ThrustNetwork
from pinn_satellite_state.montecarlo import (
    BatchTruth,
    ScenarioBatch,
    StackedNetworks,
    split_rms,
)
from pinn_satellite_state.simulate import HOUR, load_config, random_thrust, simulate
from pinn_satellite_state.train import SingleScenario, TrainConfig, TrainState, train

CONFIG = load_config(Path(__file__).parents[1] / "configs" / "paper_like.toml")
SEEDS = (3, 25)
SCENARIOS = [simulate(CONFIG, seed) for seed in SEEDS]
BATCH = ScenarioBatch.from_scenarios(SCENARIOS)
GUESS = geostationary_guess(CONFIG)


def networks(inputs="time_state", output_gain=1.0):
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = ThrustNetwork(48 * HOUR, inputs)
        with torch.no_grad():
            net.layers[-1].weight.mul_(output_gain)
        nets.append(net)
    return nets


@pytest.mark.parametrize("inputs", ["time_state", "state"])
def test_stacked_networks_equal_separate_ones(inputs):
    nets = networks(inputs, output_gain=100)
    stacked, t = StackedNetworks(nets), torch.tensor(5e4, dtype=torch.float64)
    x = GUESS * (1 + 0.1 * torch.rand(7, 2, 6, dtype=torch.float64))
    separate = torch.stack([net(t, x[:, i]) for i, net in enumerate(nets)], dim=1)
    assert torch.allclose(stacked(t, x), separate, rtol=1e-10, atol=1e-20)
    assert torch.allclose(stacked(t, x[0]), separate[0], rtol=1e-10, atol=1e-20)


def test_residuals_and_jacobian_equal_separate_ones():
    nets = networks(output_gain=100)
    x0 = torch.stack([s.x0 for s in SCENARIOS])
    r = BATCH.residuals(x0, StackedNetworks(nets))
    flat, jacobian = BATCH.residuals_and_jacobian(x0, StackedNetworks(nets))
    for i, (scenario, net) in enumerate(zip(SCENARIOS, nets, strict=True)):
        obs = observations(scenario)
        # The scenarios share their steps: equal up to the integration error of FIT.
        assert (r[i] - residuals(scenario.x0, obs, net, FIT)).abs().max() < 5e-3
        single, single_jacobian = residuals_and_jacobian(scenario.x0, obs, net, FIT)
        assert (flat[i] - single).abs().max() < 5e-3
        assert torch.allclose(jacobian[i], single_jacobian, rtol=1e-4, atol=1e-2)


def test_refit_equals_separate_fits():
    nets = networks(output_gain=100)
    x0, report = BATCH.refit(GUESS.expand(2, 6), StackedNetworks(nets))
    assert report["converged"] == [True, True]
    for i, (scenario, net) in enumerate(zip(SCENARIOS, nets, strict=True)):
        single = batch_least_squares(GUESS, observations(scenario), net)
        assert report["rms"][i] == pytest.approx(single.rms, abs=5e-3)
        assert (x0[i] - single.x0)[:3].norm() < 5e-3  # km


def test_training_equals_separate_training():
    config = TrainConfig(epochs=10, refit_every=5)
    together = train(
        StackedNetworks(networks()), BATCH, TrainState(GUESS.expand(2, 6).clone()), config
    )
    for i, (scenario, net) in enumerate(zip(SCENARIOS, networks(), strict=True)):
        problem = SingleScenario(observations(scenario))
        alone = train(net, problem, TrainState(GUESS.clone()), config)
        assert alone.history[-1]["rms"] < 0.99 * alone.history[0]["rms"]
        for a, b in zip(together.history, alone.history, strict=True):
            assert a["rms"][i] == pytest.approx(b["rms"], rel=1e-3)


def test_held_out_observations_are_not_used():
    batch = ScenarioBatch.from_scenarios(SCENARIOS, held_out=6)
    assert batch.fitted.sum(1).tolist() == [24, 24] and not batch.fitted[:, -6:].any()
    spoiled_angles = batch.angles.clone()
    spoiled_angles[:, -6:] += 0.1
    spoiled = ScenarioBatch(
        batch.t, batch.index, spoiled_angles, batch.fitted, batch.site, batch.epoch
    )
    net, x0 = StackedNetworks(networks()), GUESS.expand(2, 6)
    assert torch.equal(batch.loss(x0, net), spoiled.loss(x0, net))
    fit, _ = batch.refit(x0, net)
    assert torch.equal(fit, spoiled.refit(x0, net)[0])
    fitted, held = split_rms(batch, fit, net)
    assert (held > fitted).all()  # physics-only so far: the forecast is worse than the fit
    assert split_rms(BATCH, fit, net)[1].isnan().all()


def test_errors_equal_separate_ones():
    days = (1.0, 2.0)
    truth = BatchTruth(SCENARIOS, days)
    errors = truth.errors(torch.stack([s.x0 for s in SCENARIOS]), None)
    for i, scenario in enumerate(SCENARIOS):
        single = propagation_errors(scenario.x0, scenario, days=days)
        for d, p, v in zip(days, single.position_km, single.velocity_m_s, strict=True):
            assert errors[f"pos_{d:g}d_km"][i].item() == pytest.approx(p, abs=0.02)
            assert errors[f"vel_{d:g}d_m_s"][i].item() == pytest.approx(v, abs=0.002)
    assert torch.allclose(errors["thrust_x"], torch.ones(2, dtype=torch.float64))


@pytest.mark.parametrize("name", ["paper_like", "on_off", "other_period"])
def test_stacked_thrusts_equal_separate_ones(name):
    config = load_config(Path(__file__).parents[1] / "configs" / f"{name}.toml")
    thrusts = [random_thrust(config, torch.Generator().manual_seed(seed)) for seed in SEEDS]
    t = torch.tensor(5e4, dtype=torch.float64)
    assert torch.equal(Thrust.stack(thrusts)(t), torch.stack([thrust(t) for thrust in thrusts]))
