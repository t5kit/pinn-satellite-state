"""Train the hybrid model on one simulated scenario.

Writes to results/train_seed<seed>_<inputs>/: checkpoint.pt, log.csv, summary.json, result.png.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from pinn_satellite_state.baselines import fit_physics_only, geostationary_guess, observations
from pinn_satellite_state.dynamics import FIT, propagate
from pinn_satellite_state.evaluate import propagation_errors
from pinn_satellite_state.fit import residuals
from pinn_satellite_state.model import ThrustNetwork
from pinn_satellite_state.observe import residuals_arcsec
from pinn_satellite_state.simulate import HOUR, load_config, simulate
from pinn_satellite_state.train import SingleScenario, TrainConfig, TrainState, train

ROOT = Path(__file__).parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def thrust_curves(scenario, network, x0, n=400):
    """Times (h), true and estimated thrust along the estimated orbit, in 1e-8 km/s^2."""
    duration = scenario.config.observations.duration_h * HOUR
    t = torch.linspace(0, duration, n, dtype=torch.float64)
    with torch.no_grad():
        x = propagate(x0, t, network, integrator=FIT)
        estimate = torch.stack([network(ti, xi) for ti, xi in zip(t, x, strict=True)])
        truth = torch.stack([scenario.thrust(ti) for ti in t])
    return t / HOUR, truth / 1e-8, estimate / 1e-8


def plot(scenario, network, x0, path):
    hours, truth, estimate = thrust_curves(scenario, network, x0)
    with torch.no_grad():
        r = residuals(x0, observations(scenario), network)
    plt.rcParams.update(
        {"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11}
    )
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True, layout="constrained")
    for ax in axes:
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
    for i, name in enumerate("xyz"):
        axes[i].plot(hours, truth[:, i], color=MUTED, linewidth=2, label="truth")
        axes[i].plot(hours, estimate[:, i], color=BLUE, linewidth=2, label="network")
        axes[i].set_title(f"Thrust acceleration, {name}", loc="left")
        axes[i].set_ylabel("10⁻⁸ km/s²")
    for i, (name, color, marker) in enumerate((("RA · cos(Dec)", BLUE, "o"), ("Dec", ORANGE, "s"))):
        axes[3].plot(
            scenario.t_obs / HOUR, r[:, i], marker, color=color, markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label=name,
        )
    rms = r.square().mean().sqrt()
    axes[3].set_title(f"Observation residuals (RMS {rms:.2f} arcsec)", loc="left")
    axes[3].set_ylabel("arcsec")
    axes[3].set_xlabel("Hours since the epoch")
    axes[3].set_xlim(0, hours[-1])
    for ax in (axes[0], axes[3]):
        ax.legend(ncols=2, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    fig.savefig(path, dpi=150, facecolor="white")


def error_row(errors):
    row = {}
    for d, p, v in zip(errors.days, errors.position_km, errors.velocity_m_s, strict=True):
        row |= {f"pos_{d:g}d_km": p, f"vel_{d:g}d_m_s": v}
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_like.toml")
    parser.add_argument("--seed", type=int, default=25, help="scenario")
    parser.add_argument("--network-seed", type=int, default=0, help="initial weights")
    parser.add_argument("--inputs", choices=("time_state", "state"), default="time_state")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--log-every", type=int, default=1000, help="a multiple of 100")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true", help="continue from the checkpoint")
    args = parser.parse_args()

    torch.set_num_threads(1)  # the tensors are tiny
    out = args.out or ROOT / "results" / f"train_seed{args.seed}_{args.inputs}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.pt"
    if checkpoint.exists() and not args.resume:
        parser.error(f"{checkpoint} exists: pass --resume, or choose another --out")

    scenario = simulate(load_config(args.config), args.seed)
    torch.manual_seed(args.network_seed)
    duration = scenario.config.observations.duration_h * HOUR
    network = ThrustNetwork(duration, args.inputs)
    settings = {"seed": args.seed, "network_seed": args.network_seed, "inputs": args.inputs}
    state = TrainState(geostationary_guess(scenario.config))
    if args.resume:
        saved = torch.load(checkpoint)
        if saved.pop("settings") != settings:
            parser.error(f"{checkpoint} was made with other settings")
        state = TrainState(**saved)
        print(f"resuming at epoch {state.epoch}", flush=True)
    start = time.time()

    def log(state: TrainState) -> None:
        # The errors use the truth; they are only reported and never reach the training.
        row = {"epoch": state.epoch, "rms_arcsec": state.history[-1]["rms"],
               "refits_not_converged": sum(not h["converged"] for h in state.history)}
        row |= error_row(propagation_errors(state.x0, scenario, network, days=(1.0, 5.0)))
        path = out / "log.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, row.keys())
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"{time.time() - start:6.0f} s  " +
              "  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)

    def on_refit(state: TrainState) -> None:
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(vars(state) | {"settings": settings}, temporary)
        os.replace(temporary, checkpoint)
        if state.epoch % args.log_every == 0 or state.epoch == args.epochs:
            log(state)

    problem = SingleScenario(observations(scenario))
    state = train(network, problem, state, TrainConfig(epochs=args.epochs), on_refit)

    physics = fit_physics_only(scenario)
    with torch.no_grad():
        clean = residuals_arcsec(scenario.angles_true, scenario.angles_obs) + residuals(
            state.x0, observations(scenario), network
        )
    _, truth, estimate = thrust_curves(scenario, network, state.x0)
    summary = settings | {
        "epochs": state.epoch,
        "rms_arcsec": state.history[-1]["rms"],
        "rms_to_noise_free_angles_arcsec": clean.square().mean().sqrt().item(),
        "refits_not_converged": sum(not h["converged"] for h in state.history),
        "errors": error_row(propagation_errors(state.x0, scenario, network)),
        "thrust_rms_error_1e-8_km_s2": (estimate - truth).square().mean(0).sqrt().tolist(),
        "thrust_rms_1e-8_km_s2": truth.square().mean(0).sqrt().tolist(),
        "physics_only": {"rms_arcsec": physics.rms}
        | error_row(propagation_errors(physics.x0, scenario)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(scenario, network, state.x0, out / "result.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
