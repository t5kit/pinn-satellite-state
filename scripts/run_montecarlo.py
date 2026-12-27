"""Train on many scenarios: both kinds of network inputs, with and without held-out data.

Each job is a batch of scenarios and writes log.csv and checkpoint.pt to its own directory in
results/montecarlo/. Running the same command again continues unfinished jobs.
"""

import argparse
import csv
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import torch

from pinn_satellite_state.baselines import geostationary_guess
from pinn_satellite_state.model import ThrustNetwork
from pinn_satellite_state.montecarlo import (
    BatchTruth,
    ScenarioBatch,
    StackedNetworks,
    split_rms,
)
from pinn_satellite_state.simulate import HOUR, load_config, simulate
from pinn_satellite_state.train import TrainConfig, TrainState, train

ROOT = Path(__file__).parents[1]


@dataclass(frozen=True)
class Job:
    config: Path
    out: Path
    inputs: str
    held_out: int
    seeds: tuple[int, ...]
    epochs: int

    @property
    def directory(self) -> Path:
        name = f"{self.inputs}_held{self.held_out}_seeds{self.seeds[0]}-{self.seeds[-1]}"
        return self.out / name


def is_logged(epoch: int) -> bool:
    return epoch in (0, 200, 500) or epoch % 1000 == 0


def replace_file(path: Path, write) -> None:
    """Write to a temporary file first, so that an interruption leaves the old file intact."""
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(job: Job) -> str:
    torch.set_num_threads(1)
    out = job.directory
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.pt"
    config = load_config(job.config)
    settings = {"config": repr(config), "inputs": job.inputs, "held_out": job.held_out,
                "seeds": list(job.seeds)}

    scenarios = [simulate(config, seed) for seed in job.seeds]
    batch = ScenarioBatch.from_scenarios(scenarios, job.held_out)
    truth = BatchTruth(scenarios)
    networks = []
    for seed in job.seeds:  # the scenario's seed also selects the initial weights
        torch.manual_seed(seed)
        networks.append(ThrustNetwork(config.observations.duration_h * HOUR, job.inputs))
    network = StackedNetworks(networks)

    state = TrainState(geostationary_guess(config).expand(len(job.seeds), 6).clone())
    rows: list[dict] = []
    if checkpoint.exists():
        saved = torch.load(checkpoint)
        if saved.pop("settings") != settings:
            raise RuntimeError(f"{checkpoint} was made with other settings")
        rows = saved.pop("rows")
        state = TrainState(**saved)
    start, first = time.time(), state.epoch

    def on_refit(state: TrainState) -> None:
        logged = is_logged(state.epoch) or state.epoch == job.epochs
        if logged:
            fitted, held = split_rms(batch, state.x0, network)
            errors = truth.errors(state.x0, network)
            converged = state.history[-1]["converged"]
            for i, seed in enumerate(job.seeds):
                rows.append(
                    {"inputs": job.inputs, "held_out": job.held_out, "seed": seed,
                     "epoch": state.epoch, "refit_converged": converged[i],
                     "rms_arcsec": fitted[i].item(), "rms_held_arcsec": held[i].item()}
                    | {key: value[i].item() for key, value in errors.items()}
                )
        content = vars(state) | {"settings": settings, "rows": rows}
        replace_file(checkpoint, lambda path: torch.save(content, path))
        if logged:
            replace_file(out / "log.csv", lambda path: write_csv(path, rows))
            rms = fitted.median().item()
            pos = errors["pos_1d_km"].median().item()
            print(f"{out.name}: epoch {state.epoch}, {time.time() - start:.0f} s since epoch "
                  f"{first}, median RMS {rms:.2f} arcsec, +1 day {pos:.1f} km", flush=True)

    train(network, batch, state, TrainConfig(epochs=job.epochs), on_refit)
    failed = sum(not c for h in state.history for c in h["converged"])
    total = len(state.history) * len(job.seeds)
    return f"{out.name}: finished; {failed} of {total} least-squares fits did not converge"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_like.toml")
    parser.add_argument("--seeds", type=int, default=40, help="scenarios 0 to SEEDS - 1")
    parser.add_argument("--batch", type=int, default=20, help="scenarios per job")
    parser.add_argument("--held-out", type=int, nargs="+", default=[0, 6],
                        help="number of last observations to hold out; one set of jobs for each")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "montecarlo")
    args = parser.parse_args()

    chunks = [tuple(range(a, min(a + args.batch, args.seeds)))
              for a in range(0, args.seeds, args.batch)]
    jobs = [Job(args.config, args.out, inputs, held_out, seeds, args.epochs)
            for held_out in args.held_out
            for seeds in chunks
            for inputs in ("time_state", "state")]
    context = multiprocessing.get_context("spawn")
    failures = 0
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = {pool.submit(run, job): job for job in jobs}
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as error:  # let the other jobs finish
                failures += 1
                print(f"{futures[future].directory.name}: FAILED: {error!r}", flush=True)
    if failures:
        raise SystemExit(f"{failures} jobs failed")


if __name__ == "__main__":
    main()
