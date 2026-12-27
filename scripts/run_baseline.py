"""Classical fits over many seeds: a table of errors and the physics-only residuals of one seed.

Writes baseline.csv (physics only) and fourier.csv (with a Fourier series for the thrust).
"""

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

from pinn_satellite_state.baselines import fit_fourier, fit_physics_only
from pinn_satellite_state.montecarlo import BatchTruth
from pinn_satellite_state.simulate import HOUR, load_config, simulate

ROOT = Path(__file__).parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Varey et al. (2024), one scenario.
PAPER = {"rms_arcsec": 123, "pos_1d_km": 397, "vel_1d_m_s": 29.5, "pos_5d_km": 3860,
         "vel_5d_m_s": 285}


def run(job: tuple[str, int], config_path: Path) -> dict:
    model, seed = job
    torch.set_num_threads(1)
    scenario = simulate(load_config(config_path), seed)
    if model == "fourier":
        fit = fit_fourier(scenario)
        thrust = type(fit.thrust).stack([fit.thrust])
    else:
        fit, thrust = fit_physics_only(scenario), None
    errors = BatchTruth([scenario]).errors(fit.x0[None], thrust)
    row = {"seed": seed, "converged": fit.converged, "rms_arcsec": fit.rms}
    return row | {key: value.item() for key, value in errors.items()}


def report(name: str, rows: list[dict]) -> None:
    good = [row for row in rows if row["converged"]]
    print(f"{name}: {len(good)} of {len(rows)} fits converged; statistics are over those")
    if good:
        print(f"{'':12}{'paper':>9}{'10 %':>9}{'median':>9}{'90 %':>9}")
        for key in list(rows[0])[2:]:
            low, median, high = np.percentile([row[key] for row in good], [10, 50, 90])
            paper = PAPER.get(key, "-") if name == "baseline" else "-"
            print(f"{key:12}{paper:>9}{low:9.2f}{median:9.2f}{high:9.2f}")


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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_like.toml")
    parser.add_argument("--seeds", type=int, default=40, help="run seeds 0 to SEEDS - 1")
    parser.add_argument("--plot-seed", type=int, default=25)
    parser.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        for name in ("baseline", "fourier"):
            jobs = [(name, seed) for seed in range(args.seeds)]
            rows = list(pool.map(partial(run, config_path=args.config), jobs))
            with open(args.out / f"{name}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            report(name, rows)

    plot_residuals(args.config, args.plot_seed, args.out / f"baseline_seed{args.plot_seed}.png")
    print(f"wrote baseline.csv, fourier.csv and baseline_seed{args.plot_seed}.png to {args.out}")


if __name__ == "__main__":
    main()
