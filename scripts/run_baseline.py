"""Physics-only fits over many seeds: a table of errors and the residuals of one seed."""

import argparse
import csv
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pinn_satellite_state.baselines import fit_physics_only
from pinn_satellite_state.evaluate import propagation_errors
from pinn_satellite_state.simulate import HOUR, load_config, simulate

ROOT = Path(__file__).parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Varey et al. (2024), one scenario.
PAPER = {"rms_arcsec": 123, "pos_1d_km": 397, "vel_1d_m_s": 29.5, "pos_5d_km": 3860,
         "vel_5d_m_s": 285}


def run(seed: int, config_path: Path) -> dict:
    torch.set_num_threads(1)
    scenario = simulate(load_config(config_path), seed)
    fit = fit_physics_only(scenario)
    row = {"seed": seed, "converged": fit.converged, "rms_arcsec": fit.rms}
    errors = propagation_errors(fit.x0, scenario)
    for d, p, v in zip(errors.days, errors.position_km, errors.velocity_m_s, strict=True):
        row |= {f"pos_{d:g}d_km": p, f"vel_{d:g}d_m_s": v}
    return row


def plot_residuals(config_path: Path, seed: int, out: Path) -> None:
    scenario = simulate(load_config(config_path), seed)
    fit = fit_physics_only(scenario)
    plt.rcParams.update(
        {"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11}
    )
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    series = (("RA · cos(Dec)", "#257de0", "o"), ("Dec", "#f47230", "s"))
    for i, (name, color, marker) in enumerate(series):
        ax.plot(
            scenario.t_obs / HOUR, fit.residuals[:, i], marker, color=color, markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label=name,
        )
    ax.set_title(f"Physics-only fit, seed {seed}: residual RMS {fit.rms:.0f} arcsec", loc="left")
    ax.set_ylabel("Residual (arcsec)")
    ax.set_xlabel("Hours since the epoch")
    ax.set_xlim(0, scenario.config.observations.duration_h)
    ax.legend(ncols=2, frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    fig.savefig(out, dpi=150, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_like.toml")
    parser.add_argument("--seeds", type=int, default=40, help="run seeds 0 to SEEDS - 1")
    parser.add_argument("--plot-seed", type=int, default=25)
    parser.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        rows = list(pool.map(partial(run, config_path=args.config), range(args.seeds)))
    with open(args.out / "baseline.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    good = [row for row in rows if row["converged"]]
    print(f"{len(good)} of {len(rows)} fits converged; statistics are over those")
    if good:
        print(f"{'':12}{'paper':>9}{'10 %':>9}{'median':>9}{'90 %':>9}")
        for key in list(rows[0])[2:]:
            low, median, high = np.percentile([row[key] for row in good], [10, 50, 90])
            print(f"{key:12}{PAPER.get(key, '-'):>9}{low:9.1f}{median:9.1f}{high:9.1f}")

    plot_residuals(args.config, args.plot_seed, args.out / f"baseline_seed{args.plot_seed}.png")
    print(f"wrote baseline.csv and baseline_seed{args.plot_seed}.png to {args.out}")


if __name__ == "__main__":
    main()
