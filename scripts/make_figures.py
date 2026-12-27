"""Figures of the README, written to docs/: banner, social preview, method and example.

    uv run python scripts/make_figures.py                      # all
    uv run python scripts/make_figures.py banner social method # those that need no training

The example uses the networks trained by run_montecarlo.py. The figure with the errors of all
scenarios comes from summarize.py. The social preview is uploaded by hand in the settings of
the repository.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from pinn_satellite_state.baselines import fit_fourier, fit_physics_only
from pinn_satellite_state.dynamics import FIT, Thrust, propagate
from pinn_satellite_state.model import ThrustNetwork
from pinn_satellite_state.montecarlo import StackedNetworks
from pinn_satellite_state.observe import SECONDS_PER_DAY
from pinn_satellite_state.simulate import HOUR, load_config, simulate

ROOT = Path(__file__).parents[1]
CONFIG = load_config(ROOT / "configs" / "paper_like.toml")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"Physics only": "#257de0", "Fourier thrust": "#8e4ec6", "g(t, X)": "#f47230",
          "g(X)": "#00b894"}
DARK, LIGHT, SOFT = "#0f1724", "#efefef", "#9c9c9c"
TITLE = "pinn-satellite-state"
SUBTITLE = ("Unofficial PyTorch implementation of\n"
            "PINNs for Satellite State Estimation (arXiv:2403.19736)")
EXAMPLE_SEED = 25


def drifts(n_seeds: int = 40, days: float = 5.0) -> np.ndarray:
    """Positions relative to the satellite without thrust, ``[time, seed, 2]`` in km:
    along-track and radial."""
    scenarios = [simulate(CONFIG, seed) for seed in range(n_seeds)]
    thrust = Thrust.stack([s.thrust for s in scenarios])
    x0 = torch.stack([s.x0 for s in scenarios])
    t = torch.linspace(0, days * SECONDS_PER_DAY, 1500, dtype=torch.float64)
    reference = propagate(x0[0], t, integrator=FIT)[:, None]
    offset = propagate(x0, t, thrust, integrator=FIT)[..., :3] - reference[..., :3]
    radial = torch.nn.functional.normalize(reference[..., :3], dim=-1)
    normal = torch.linalg.cross(reference[..., :3], reference[..., 3:])
    along = torch.nn.functional.normalize(torch.linalg.cross(normal, radial), dim=-1)
    return torch.stack([(offset * along).sum(-1), (offset * radial).sum(-1)], -1).numpy()


def draw_drifts(
    ax: plt.Axes, paths: np.ndarray, xlim: tuple, ylim: tuple, fade: bool = False
) -> None:
    colors = plt.get_cmap("Blues")(np.linspace(0.35, 0.75, paths.shape[1]))
    for k in range(paths.shape[1]):
        if k != EXAMPLE_SEED:
            ax.plot(*paths[:, k].T, color=colors[k], linewidth=1, alpha=0.75)
    ax.plot(*paths[:, EXAMPLE_SEED].T, color="#e76624", linewidth=2.2)
    ax.plot(0, 0, "o", color=LIGHT, markersize=7, zorder=5)
    if fade:  # towards the text on the left
        cover = np.zeros((1, 256, 4))
        cover[..., :3] = matplotlib.colors.to_rgb(DARK)
        cover[..., 3] = np.clip(1 - np.linspace(0, 4, 256), 0, 1)
        ax.imshow(cover, extent=(*xlim, *ylim), aspect="auto", zorder=4)
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")


def banner(out: Path) -> None:
    fig = plt.figure(figsize=(12.8, 3.2), dpi=150, facecolor=DARK)
    draw_drifts(fig.add_axes((0.46, 0, 0.54, 1)), drifts(), (-2100, 2100), (-420, 420),
                fade=True)
    fig.text(0.045, 0.60, TITLE, color=LIGHT, fontsize=30, fontweight="bold", va="center")
    fig.text(0.045, 0.38, SUBTITLE, color=SOFT, fontsize=12.5, va="center", linespacing=1.4)
    fig.savefig(out / "banner.png", facecolor=DARK)
    plt.close(fig)


def social(out: Path) -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=DARK)
    draw_drifts(fig.add_axes((0, 0, 1, 0.62)), drifts(), (-2100, 2100), (-420, 420))
    fig.text(0.06, 0.86, TITLE, color=LIGHT, fontsize=46, fontweight="bold", va="center")
    fig.text(0.06, 0.72, SUBTITLE, color=SOFT, fontsize=17, va="center", linespacing=1.5)
    fig.savefig(out / "social_preview.png", facecolor=DARK)
    plt.close(fig)


def method(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.1), dpi=150)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 110), ylim=(0, 41))
    ax.axis("off")

    def box(x, y, w, h, title, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor="white", edgecolor=color, linewidth=1.8))
        ax.text(x + w / 2, y + h - 2.9, title, ha="center", va="center", fontsize=11,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + (h - 4.4) / 2, text, ha="center", va="center", fontsize=9.5,
                color=MUTED, linespacing=1.45)

    def arrow(points, color=MUTED):
        *start, last = points
        ax.plot(*zip(*start, strict=True), color=color, linewidth=1.6, solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(start[-1], last, arrowstyle="-|>", mutation_scale=14,
                                     color=color, linewidth=1.6, shrinkA=0, shrinkB=0))

    state, net, grey = COLORS["Physics only"], COLORS["g(t, X)"], "#9a9a9a"
    box(2, 15, 20, 12, "Initial state", "position and velocity\nat the epoch", state)
    box(29, 15, 24, 12, "Trajectory", "integrate gravity\n+ g(t, X) over 48 h", grey)
    box(60, 15, 21, 12, "Predicted angles", "RA / Dec seen from\nthe telescope", grey)
    box(88, 15, 20, 12, "Residuals", "against 30 noisy\nobservations", grey)
    box(29, 31, 24, 9.5, "Network g", "unknown acceleration", net)
    arrow([(22, 21), (29, 21)])
    arrow([(53, 21), (60, 21)])
    arrow([(81, 21), (88, 21)])
    arrow([(41, 31), (41, 27)])
    arrow([(98, 27), (98, 35.7), (53, 35.7)], net)
    ax.text(75.5, 37.6, "every epoch: gradient through the integration (Adam)", ha="center",
            fontsize=9.5, color=INK)
    arrow([(98, 15), (98, 6), (12, 6), (12, 15)], state)
    ax.text(55, 7.9, "every 100 epochs: least squares for the initial state, network fixed",
            ha="center", fontsize=9.5, color=INK)
    fig.savefig(out / "method.png", facecolor="white")
    plt.close(fig)


def trained(inputs: str, seed: int, runs: Path):
    """Initial states and stacked networks of the batch that holds ``seed``, and its index."""
    for path in runs.glob(f"{inputs}_held0_seeds*/checkpoint.pt"):
        saved = torch.load(path)
        seeds = saved["settings"]["seeds"]
        if seed in seeds:
            duration = CONFIG.observations.duration_h * HOUR
            network = StackedNetworks([ThrustNetwork(duration, inputs) for _ in seeds])
            network.load_state_dict(saved["network"])
            return saved["x0"], network, seeds.index(seed)
    raise SystemExit(f"no {inputs} network for seed {seed} in {runs}: run run_montecarlo.py")


def example(out: Path, runs: Path) -> None:
    scenario = simulate(CONFIG, EXAMPLE_SEED)
    end = CONFIG.observations.duration_h * HOUR
    during = torch.linspace(0, end, 300, dtype=torch.float64)
    days = torch.linspace(0, 10, 241, dtype=torch.float64)
    t = torch.cat([during, end + days[1:] * SECONDS_PER_DAY])
    truth = scenario.true_states(t)
    fourier = fit_fourier(scenario)
    models = {"Physics only": (fit_physics_only(scenario).x0[None], None, 0),
              "Fourier thrust": (fourier.x0[None], Thrust.stack([fourier.thrust]), 0),
              "g(t, X)": trained("time_state", EXAMPLE_SEED, runs),
              "g(X)": trained("state", EXAMPLE_SEED, runs)}
    errors, thrusts = {}, {}
    with torch.no_grad():
        for name, (x0, extra, i) in models.items():
            x = propagate(x0, t, extra, integrator=FIT)
            errors[name] = torch.linalg.vector_norm(x[:, i, :3] - truth[:, :3], dim=-1)[299:]
            if extra is not None:
                pairs = zip(during, x[:300], strict=True)
                thrusts[name] = 1e8 * torch.stack([extra(s, xs)[i] for s, xs in pairs])
    actual = 1e8 * torch.stack([scenario.thrust(s) for s in during])

    plt.rcParams.update(
        {"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11}
    )
    fig = plt.figure(figsize=(11, 5), layout="constrained")
    grid = fig.add_gridspec(3, 2)
    left = [fig.add_subplot(grid[i, 0]) for i in range(3)]
    right = fig.add_subplot(grid[:, 1])
    for ax in (*left, right):
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(which="both", length=0)
    limit = 1.6 * actual.abs().max().item()
    for i, ax in enumerate(left):
        for name, a in thrusts.items():
            ax.plot(during / HOUR, a[:, i], color=COLORS[name], linewidth=2)
        ax.plot(during / HOUR, actual[:, i], color=INK, linewidth=2, linestyle=(0, (4, 2)),
                label="true thrust" if i == 0 else None)
        ax.set(xlim=(0, end / HOUR), ylim=(-limit, limit), ylabel="xyz"[i])
        ax.set_xticks(range(0, 49, 12), [] if i < 2 else None)
    left[0].set_title("Thrust during the observations ($10^{-8}$ km/s²)", loc="left")
    left[2].set_xlabel("Hours since the epoch")
    for name, error in errors.items():
        right.plot(days, error, color=COLORS[name], linewidth=2, label=name)
    right.set_yscale("log")
    right.set(xlim=(0, 10), xlabel="Days after the 48 h of observations")
    right.set_title("Position error (km)", loc="left")
    handles = [*right.get_lines(), left[0].get_lines()[-1]]
    fig.legend(handles, [h.get_label() for h in handles], ncols=5, frameon=False,
               loc="outside lower center")
    fig.savefig(out / "example.png", dpi=150, facecolor="white")
    plt.close(fig)
    for name, error in errors.items():
        print(f"{name}: {error[24]:.2f} km at +1 day, {error[120]:.1f} km at +5 days")
    print(f"largest thrust {math.sqrt(actual.square().sum(-1).max()):.1f}e-8 km/s^2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figures", nargs="*", default=["banner", "social", "method", "example"])
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "montecarlo")
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    for name in args.figures:
        if name == "example":
            example(args.out, args.runs)
        else:
            {"banner": banner, "social": social, "method": method}[name](args.out)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
