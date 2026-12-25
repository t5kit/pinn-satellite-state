"""Plot the thrust profile and the observations of a simulated scenario."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from pinn_satellite_state.observe import observe
from pinn_satellite_state.simulate import HOUR, load_config, simulate

ROOT = Path(__file__).parents[1]
COLORS = {"x": "#257de0", "y": "#f47230", "z": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_like.toml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="default: results/scenario_seed<seed>.png")
    args = parser.parse_args()
    out = args.out or ROOT / "results" / f"scenario_seed{args.seed}.png"

    config = load_config(args.config)
    scenario = simulate(config, args.seed)
    duration = config.observations.duration_h * HOUR
    t = torch.linspace(0, duration, 1000, dtype=torch.float64)
    thrust = torch.stack([scenario.thrust(ti) for ti in t]) / 1e-8
    truth = torch.rad2deg(observe(scenario.true_states(t), config.site, config.epoch, t))
    truth[1:][truth[:, 0].diff().abs() > 180, 0] = torch.nan  # break the line at 360 -> 0
    observed = torch.rad2deg(scenario.angles_obs)

    plt.rcParams.update(
        {"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11}
    )
    fig, axes = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True, layout="constrained")
    for ax in axes:
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)

    hours = t / HOUR
    for i, (axis, color) in enumerate(COLORS.items()):
        axes[0].plot(hours, thrust[:, i], color=color, linewidth=2, label=axis)
    axes[0].legend(ncols=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    delta_v = config.thrust.delta_v_m_s
    axes[0].set_title(f"Thrust acceleration, inertial frame (total Δv {delta_v:g} m/s)", loc="left")
    axes[0].set_ylabel("10⁻⁸ km/s²")

    for ax, i, name in ((axes[1], 0, "Right ascension"), (axes[2], 1, "Declination")):
        ax.plot(hours, truth[:, i], color=MUTED, linewidth=1.5, label="truth")
        ax.plot(
            scenario.t_obs / HOUR, observed[:, i], "o", color=COLORS["x"], markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label="observations",
        )
        ax.set_title(name, loc="left")
        ax.set_ylabel("degrees")
    axes[1].set_yticks(range(0, 361, 90))
    axes[1].legend(ncols=2, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    axes[2].set_xlabel("Hours since the epoch")
    axes[2].set_xlim(0, duration / HOUR)
    axes[2].set_xticks(range(0, int(duration / HOUR) + 1, 6))

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
