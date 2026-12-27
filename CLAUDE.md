# pinn-satellite-state

**Unofficial** implementation of "Physics-Informed Neural Networks for Satellite State Estimation" (Jacob Varey, Jessica D. Ruprecht, Michael Tierney, Ryan M. Sullenberger / IEEE Aerospace Conference 2024, arXiv:2403.19736).
Not affiliated with the authors.

This file is part of the public GitHub repository. Do not add anything here (or in any
committed file) that should not be public:
- personal information: names, email addresses, local paths, machine details beyond what
  the README already states
- secrets: API keys, tokens, passwords
- private plans or correspondence (e.g. emails with the paper's authors)
- raw evaluation outputs and downloaded datasets (`results/`, `data/` are git-ignored)
- third-party content that cannot be redistributed

Put private notes in `notes/`, which is git-ignored. At the start of a session, read the
files in `notes/` if the directory exists.

## 1. Paper summary
- Problem: a near-equatorial GEO satellite with an unknown small continuous acceleration
  (order 1e-8 km/s², about 10 m/s of total Δv over the arc). Estimate the state and the
  acceleration from optical angles-only observations
- Simulated data: two-body motion plus a random periodic thrust profile (period = one
  orbit, inertial frame). One ground telescope, 30 RA/Dec measurements at random times
  over 48 h, day and night (the paper leaves out daytime outages), Gaussian noise
  0.5 arcsec
- Model: acceleration = two-body term + g(t, X), an MLP with 2 hidden layers of 100 units
  and tanh (about 10k parameters). The trajectory is integrated with torchdiffeq and
  differentiated end to end (neural ODE style); there is no collocation residual loss
- Loss: mean squared RA/Dec residual. The initial state is re-estimated by batch least
  squares every 100 steps (not a trained parameter)
- Training: Adam, lr 3e-3, multiplied by 0.98 every 100 epochs, 20,000 epochs
- Reported results (one scenario): fit residual RMS 1.00 arcsec vs 123 arcsec for the
  best-fit physics-only model; propagation error +1 day 3.35 km / 0.384 m/s vs 397 km /
  29.5 m/s; +5 days 164 km / 12.3 m/s vs 3860 km / 285 m/s. Thrust recovery is good in z,
  weaker in x/y

## 2. Decisions
- PyTorch + torchdiffeq. **float64 everywhere** for the dynamics (arcsecond angles and
  1e-8 km/s² accelerations). MPS has no float64, so run on CPU; CUDA (free services) for
  batched ensembles if needed
- Gaps in the paper (our choices, to revisit if the authors answer):
  - Network input: time (scaled to [0, 1]) and position/velocity scaled by GEO radius
    and circular speed, as in g(t, X); output acceleration scaled by 1e-8 km/s². Variant
    without the time, g(X), for comparison: the time leaves its training range after the
    observations. Over 40 seeds g(X) propagates much better; report both
  - Thrust generator: sum of 3 harmonics of the orbital period per axis, Gaussian
    coefficients, scaled so that the integral of |a| over 48 h is 10 m/s. Of the forms
    tried, it is the simplest whose physics-only fit has errors like the paper's
  - Sensor site, epoch and initial orbit: fictitious site at 35 N and a GEO satellite on the
    same meridian with small inclination, in `configs/paper_like.toml`
  - Example seed for the first training runs: 25. Among seeds 0-39 its physics-only errors
    are the closest to the paper's; it was chosen before any training
  - Daylight: observe day and night by default, as in the paper; night-only is an option
  - Integrator: dopri5. rtol/atol 1e-13 / 1e-15 for the truth (energy conserved to 1e-12
    over 48 h) and 1e-10 / 1e-12 for least squares (0.2 m, about 0.001 arcsec, over 48 h).
    Network training uses dopri8 with 1e-10 / 1e-12 (2 m, 0.01 arcsec), which is 2-3 times
    faster but too rough for the least squares to converge
  - Initial-state update: Gauss–Newton batch least squares on the current dynamics,
    every 100 epochs
- Monte Carlo: seeds 0-39, both inputs, trained on all observations and without the last 6.
  Initial weights use the scenario's seed. Stacked networks share the integration steps, so
  results differ slightly from single runs
- Stopping epoch: 20,000 as in the paper. Choosing it by the residual of the last 6
  observations did not help the networks trained on all observations
- Baselines: (a) best-fit two-body model, (b) best-fit model with a Fourier thrust (3
  harmonics of the orbital period, prior 3e-8 km/s² per coefficient), (c) EKF/UKF with
  process noise (not done)
- Other thrusts, to test the baselines fairly: `configs/on_off.toml` (switches, repeats every
  orbit) and `configs/other_period.toml` (period of 0.73 orbits), seeds 0-19 for networks
- Finding: the Fourier fit beats both networks when the thrust repeats every orbit;
  otherwise physics only predicts best. Say so wherever results are shown
- Extensions (the contribution): Monte Carlo over many seeds, held-out observations to
  detect overfitting, J2 / solar radiation pressure / luni-solar perturbations, several
  sites. Batch scenarios with `torch.func.vmap` or stacked states
- License: MIT. The paper is CC BY 4.0; still, do not copy figures

## 3. Working rules
- Ask before committing
- Everything must run for free: CPU locally; CUDA only on free GPU services
- Keep the paper's equation numbers in code comments
- Every random scenario is reproducible from a seed and a config file

## 4. Design
```
src/pinn_satellite_state/
├── dynamics.py    # two-body (+ optional perturbations), thrust profiles, float64
├── observe.py     # ground site, RA/Dec, noise, optional night-only mask
├── simulate.py    # scenario from a seed and config → truth + observations
├── model.py       # MLP for the unmodelled acceleration; hybrid ODE right-hand side
├── fit.py         # batch least squares for the initial state
├── train.py       # training loop
├── baselines.py   # physics-only fits, filters
├── evaluate.py    # propagation errors after the observations
└── montecarlo.py  # batched runs, summary statistics
configs/           # scenario settings (TOML)
scripts/           # runs and figures, written to results/
docs/              # figures shown in the README
```

## 5. Plan
| Step | Work | How to check |
|---|---|---|
| 1 | Dynamics and observation simulator | Two-body energy conserved to 1e-12; RA/Dec of a known orbit |
| 2 | Scenario like the paper's (thrust ≈ 10 m/s, 30 obs / 48 h) | Plots of thrust and observations |
| 3 | Physics-only best fit (baseline) | Residual RMS of order 100 arcsec, as in the paper |
| 4 | Hybrid model and training | Residual RMS near the noise level (≈ 1 arcsec) |
| 5 | Propagation error at +1 / +5 / +20 days | Table next to the paper's numbers |
| 6 | Monte Carlo and held-out observations | Distribution of errors over seeds |
| 7 | README with figures, banner and results | ― |

## 6. Commands
```
uv sync
uv run pytest -q
uv run ruff check .
uv run python scripts/plot_scenario.py --seed 0
uv run python scripts/run_baseline.py --seeds 40
uv run python scripts/train.py --seed 25   # about 1 h; --resume continues
uv run python scripts/run_montecarlo.py --seeds 40 --batch 20 --held-out 0 6 --workers 4
                                           # about 12 h; the same command continues
uv run python scripts/make_figures.py      # banner, method and example, in docs/
uv run python scripts/summarize.py         # after run_baseline.py and run_montecarlo.py
# Other thrusts: --config configs/on_off.toml --out results/on_off (run_baseline.py) or
# results/on_off/montecarlo (run_montecarlo.py); then summarize.py --results results/on_off
```
