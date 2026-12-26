"""Tables and figure of the Monte Carlo runs: errors next to the paper's, and early stopping.

Reads results/montecarlo/*/log.csv and results/baseline.csv (from run_baseline.py).
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"physics": "Physics only", "time_state": "g(t, X)", "state": "g(X)"}
COLORS = {"physics": "#257de0", "time_state": "#f47230", "state": "#00b894"}
COLUMNS = {
    "rms_arcsec": "Residual RMS (arcsec)",
    "pos_1d_km": "+1 day (km)",
    "vel_1d_m_s": "+1 day (m/s)",
    "pos_5d_km": "+5 days (km)",
    "vel_5d_m_s": "+5 days (m/s)",
    "pos_20d_km": "+20 days (km)",
}
# Varey et al. (2024), Table II and text: one scenario.
PAPER = {
    "physics": dict(zip(COLUMNS, (123, 397, 29.5, 3860, 285), strict=False)),
    "network": dict(zip(COLUMNS, (1.00, 3.35, 0.384, 164, 12.3), strict=False)),
}


def read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{k: v if k == "inputs" or v in ("True", "False") else float(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def number(x: float) -> str:
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def spread(values) -> str:
    low, median, high = np.percentile(values, [10, 50, 90])
    return f"{number(median)} ({number(low)} to {number(high)})"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def early_stopping(runs: dict, full: dict, last: int) -> list[list[str]]:
    """Compare the epoch with the smallest held-out residual with the last epoch."""
    lines = []
    for inputs, by_seed in runs.items():
        for name, source in (("6 held out", by_seed), ("all observations", full.get(inputs, {}))):
            seeds = [s for s in by_seed if last in by_seed[s] and last in source.get(s, {})]
            if not seeds:
                continue
            chosen = {s: min((e for e in by_seed[s] if e in source[s]),
                             key=lambda e, s=s: by_seed[s][e]["rms_held_arcsec"]) for s in seeds}
            for key in ("pos_1d_km", "pos_5d_km"):
                stop = np.array([source[s][chosen[s]][key] for s in seeds])
                end = np.array([source[s][last][key] for s in seeds])
                lines.append([NAMES[inputs], name, COLUMNS[key], spread(end), spread(stop),
                              f"{(stop < end).sum()} better, {(stop > end).sum()} worse"])
    return lines


def plot(groups: dict, path: Path) -> None:
    plt.rcParams.update(
        {"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
         "xtick.color": MUTED, "ytick.color": INK, "axes.titlesize": 11}
    )
    keys = ("rms_arcsec", "pos_1d_km", "pos_5d_km")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
    jitter = np.random.default_rng(0)
    for ax, key in zip(axes, keys, strict=True):
        ax.set_xscale("log")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(which="both", length=0)
        for y, (name, rows) in enumerate(groups.items()):
            values = np.array([row[key] for row in rows])
            offsets = jitter.uniform(-0.2, 0.2, len(values))
            ax.plot(values, y + offsets, "o", color=COLORS[name], markersize=8,
                    markeredgecolor="white", markeredgewidth=1)
            ax.plot([np.median(values)] * 2, [y - 0.32, y + 0.32], color=INK, linewidth=2,
                    label="median" if y == 0 else None)
            paper = PAPER["physics" if name == "physics" else "network"][key]
            ax.plot(paper, y, "D", color="white", markeredgecolor=INK, markeredgewidth=1.5,
                    markersize=8, label="paper (one scenario)" if y == 0 else None)
        ax.set_title(COLUMNS[key], loc="left")
    axes[0].set_yticks(range(len(groups)), [NAMES[name] for name in groups])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, frameon=False, loc="outside lower center")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "montecarlo")
    parser.add_argument("--baseline", type=Path, default=ROOT / "results" / "baseline.csv")
    parser.add_argument("--epoch", type=int, default=20_000)
    args = parser.parse_args()

    # runs[held_out][inputs][seed][epoch] = row
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for path in sorted(args.runs.glob("*/log.csv")):
        for row in read(path):
            runs[int(row["held_out"])][row["inputs"]][int(row["seed"])][int(row["epoch"])] = row
    full = runs[0]
    done = {inputs: {s for s in full[inputs] if args.epoch in full[inputs][s]}
            for inputs in ("time_state", "state") if inputs in full}
    seeds = sorted(set.intersection(*done.values())) if done else []
    text = []
    if seeds:
        groups = {"physics": [r for r in read(args.baseline) if int(r["seed"]) in seeds]}
        if len(groups["physics"]) != len(seeds):
            parser.error(f"{args.baseline} does not cover all seeds: run run_baseline.py")
        groups |= {inputs: [full[inputs][s][args.epoch] for s in seeds] for inputs in done}
        rows = [["Paper, physics only"] + [number(PAPER["physics"][k]) if k in PAPER["physics"]
                                           else "-" for k in COLUMNS]]
        rows += [["Paper, network"] + [number(PAPER["network"][k]) if k in PAPER["network"]
                                       else "-" for k in COLUMNS]]
        rows += [[NAMES[name]] + [spread([r[k] for r in group]) for k in COLUMNS]
                 for name, group in groups.items()]
        text += [f"## Errors after {args.epoch} epochs, {len(seeds)} scenarios",
                 "Median (10th to 90th percentile).", table(["", *COLUMNS.values()], rows)]
        rows = [[NAMES[i]] + [spread([full[i][s][args.epoch][f"thrust_{a}"] for s in seeds])
                              for a in "xyz"] for i in done]
        text += ["## Thrust error relative to the true thrust (RMS)",
                 table(["", "x", "y", "z"], rows)]
        if len(done) == 2:
            pairs = [(full["time_state"][s][args.epoch], full["state"][s][args.epoch])
                     for s in seeds]
            wins = [f"{COLUMNS[k]}: {sum(b[k] < a[k] for a, b in pairs)} of {len(pairs)}"
                    for k in COLUMNS]
            text += ["## Scenarios in which g(X) is better than g(t, X)", "; ".join(wins)]
        plot(groups, args.runs / "errors.png")
    for held_out in sorted(k for k in runs if k):
        lines = early_stopping(runs[held_out], full, args.epoch)
        if lines:
            text += [f"## Stopping at the smallest residual of the last {held_out} observations",
                     table(["Network", "Trained on", "Error", f"At epoch {args.epoch}",
                            "At the chosen epoch", "Scenarios"], lines)]
    if not text:
        parser.error(f"no runs in {args.runs} have reached epoch {args.epoch}")
    result = "\n\n".join(text) + "\n"
    (args.runs / "summary.md").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
