![pinn-satellite-state: simulated drift of geostationary satellites under 40 different thrusts](docs/banner.png)

# pinn-satellite-state

Unofficial PyTorch implementation of

> Jacob Varey, Jessica D. Ruprecht, Michael Tierney, Ryan M. Sullenberger.
> *Physics-Informed Neural Networks for Satellite State Estimation.*
> IEEE Aerospace Conference 2024. doi:10.1109/AERO58975.2024.10521414. arXiv:2403.19736.

This project is not affiliated with the authors. As far as we know, no official code has
been published; if it is, prefer it.

**Status: work in progress.** The simulator, the network, a Monte Carlo over 40 scenarios
and two least-squares baselines are done; filters are not.

**In short:** we get errors of the same order as the paper's, but only without the time as a
network input. With the simulated thrusts tried here, a network was never the best choice
in the median: when the thrust repeats every orbit, least squares with a Fourier series
predicts better, and when it does not, ignoring the thrust predicts better.

## Method

A geostationary satellite performs an unknown, small, continuous thrust. Its orbit is
estimated from 30 right ascension / declination measurements over 48 hours. The dynamics are
two-body gravity plus a small neural network that learns the unknown acceleration; the
trajectory is integrated and differentiated end to end (neural ODE).

![Initial state and network give a trajectory, then predicted angles, then residuals; the residuals update the network every epoch and the initial state every 100 epochs](docs/method.png)

| Part | Status | Code |
| --- | --- | --- |
| Two-body dynamics and thrust (eqs. 1-4) | done | `dynamics.py` |
| Perturbations such as J2 and solar radiation pressure (in eq. 4) | not done | |
| Simulated observations and scenarios | done, with our own settings | `observe.py`, `simulate.py` |
| Hybrid model (eq. 5) and training | done | `model.py`, `train.py` |
| Physics-only fit | done | `fit.py`, `baselines.py` |
| **Beyond the paper** | | |
| Monte Carlo over thrusts, observation times and noise | done | `montecarlo.py` |
| Network without the time as an input | done | `model.py` |
| Fourier series for the thrust, by least squares | done | `fit.py`, `baselines.py` |
| Filters (EKF / UKF) with process noise | not done | |

## Scenarios

`configs/paper_like.toml` describes a scenario like the paper's; a seed selects the thrust
profile, the observation times and the noise. The paper does not give its orbit, site or
thrust generator, so its numbers are not expected to be matched exactly.

Results are reported over many seeds. Where a single example is shown, it is seed 25: among
seeds 0-39, the one whose physics-only fit has errors closest to those in the paper. It was
chosen before any network was trained.

## Results

40 scenarios (seeds 0-39) with different thrust profiles, observation times and noise, and
the same orbit and site. Networks trained for 20,000 epochs, as in the paper. Median, with
the 10th to 90th percentile in brackets; the paper's numbers are for its one scenario.

|  | Residual RMS (arcsec) | Error at +1 day (km) | Error at +5 days (km) |
| --- | --- | --- | --- |
| Paper, physics only | 123 | 397 | 3860 |
| Physics only | 130 (54 to 240) | 376 (107 to 732) | 3755 (1291 to 7465) |
| Paper, network | 1.00 | 3.35 | 164 |
| Network g(t, X) | 1.88 (1.34 to 3.53) | 37.6 (13.2 to 113) | 980 (202 to 2549) |
| Network g(X), without the time | 2.02 (1.14 to 3.93) | 5.1 (2.7 to 17.5) | 110 (14 to 453) |
| Fourier thrust, least squares | 0.39 (0.35 to 0.45) | 0.84 (0.43 to 2.09) | 19 (6 to 62) |

![Errors in each of the 40 scenarios, next to the paper's values](docs/montecarlo_errors.png)

- **Without the time as an input, the errors are of the same order as the paper's; with it,
  they are clearly larger.** g(X) has the smaller error in 37 of 40 scenarios, both at +1
  and at +5 days, although the two fit the observations about equally well. A likely reason
  is that the time leaves its training range after the last observation, while the state
  almost repeats every orbit. The simulated thrust repeats every orbit too, which favours
  g(X); this may not hold for other thrusts.
- **One scenario says little.** The error of g(X) at +1 day ranges from 1.8 to 144 km.
- **The thrust itself is recovered only in part.** RMS error relative to the true thrust
  (1 is as bad as assuming no thrust), median: g(X) 1.35 / 1.59 / 0.21 in x / y / z, g(t, X)
  1.02 / 1.00 / 0.46. Only the out-of-plane component z is useful.
- **Long predictions stay poor.** At +20 days the median error is 10,000 km for g(X), 21,000
  km for g(t, X) and 40,000 km for physics only.
- **The last observations matter a lot.** Trained without the last 6 of the 30, the median
  error of g(X) at +1 day (from the end of the 48 h) is 193 km instead of 5.
- **Early stopping did not help.** Choosing the epoch by the residual of those last 6
  observations reduces the +1 day error of the networks trained without them (g(X): 193 to
  141 km). But using the same epoch for the networks trained on all observations makes it
  worse (5.1 to 9.2 km).

### One example

![Seed 25: true and estimated thrust during the observations, and position error of each model over the next ten days](docs/example.png)

Seed 25, chosen as described above. All models recover the thrust well only out of the
orbital plane (z). In the plane (x, y) the networks are mostly wrong. The observations hardly
show it, but the prediction error grows afterwards.

### Is the network needed?

The last row of the table fits the initial state and a Fourier series for the thrust (3
harmonics per axis) together by least squares. Its error at +1 day is smaller than that of g(X)
in 39 of 40 scenarios, and at +5 days in 36. The comparison favours it: it is told that the
thrust repeats every orbit and roughly how large it is, and the simulated thrust has exactly
this form. So we also tried two other thrusts with the same total delta-v, on 20 scenarios
(seeds 0-19). Medians:

| Thrust | Model | Residual RMS (arcsec) | Error at +1 day (km) | Error at +5 days (km) |
| --- | --- | --- | --- | --- |
| On/off, repeats every orbit | Physics only | 263 | 872 | 8840 |
| | Fourier thrust | 0.41 | **1.2** | **36** |
| | Network g(t, X) | 2.30 | 79 | 2769 |
| | Network g(X) | 2.97 | 15 | 576 |
| Repeats every 0.73 orbits | Physics only | 95 | **129** | **252** |
| | Fourier thrust | 11.6 | 319 | 2427 |
| | Network g(t, X) | 2.31 | 253 | 1492 |
| | Network g(X) | 10.9 | 327 | 2935 |

- **On/off thrust:** the Fourier series cannot represent it exactly, yet its error at +1 day
  is smaller than that of both networks in all 20 scenarios.
- **Thrust that does not repeat every orbit:** g(t, X) fits the observations best, and at +1
  day it beats the Fourier series in 14 of 20 scenarios. But physics only is better than
  g(t, X) in 13 of 20 at +1 day and in 19 of 20 at +5 days. **A small residual does not mean
  a good prediction.**
- Not tried: a Fourier series whose period is also estimated, other network settings, filters.

### Reproduce

Each `run_montecarlo.py` takes hours on a CPU: about 12 for the first with 4 processes, and
about 7 for the other two when run at the same time. If one is stopped, the same command
continues.

```
uv run python scripts/run_baseline.py --seeds 40
uv run python scripts/run_montecarlo.py --seeds 40 --batch 20 --held-out 0 6 --workers 4
uv run python scripts/summarize.py

# The other thrusts: on_off and other_period
uv run python scripts/run_baseline.py --config configs/on_off.toml --out results/on_off
uv run python scripts/run_montecarlo.py --config configs/on_off.toml \
    --out results/on_off/montecarlo --seeds 20 --held-out 0 --workers 2
uv run python scripts/summarize.py --results results/on_off

# The other figures, in docs/
uv run python scripts/make_figures.py
```

## Limitations

- Everything is simulated, with one orbit, one telescope site and one epoch. Only the thrust,
  the observation times and the noise change with the seed.
- The paper does not describe its orbit, site, thrust generator or input scaling. These are
  our choices, so a difference from the paper's numbers may come from them.
- The truth has no perturbations (J2, Sun and Moon, solar radiation pressure).
- Observations are taken day and night, as in the paper. A real optical telescope mostly
  cannot observe during the day.

## Install

```
uv sync
uv run pytest -q
```

All data is simulated; nothing needs to be downloaded.

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{varey2024pinn,
  title     = {Physics-Informed Neural Networks for Satellite State Estimation},
  author    = {Varey, Jacob and Ruprecht, Jessica D. and Tierney, Michael and
               Sullenberger, Ryan M.},
  booktitle = {2024 IEEE Aerospace Conference},
  year      = {2024},
  doi       = {10.1109/AERO58975.2024.10521414},
  eprint    = {2403.19736},
  archivePrefix = {arXiv}
}
```

## License

Code: MIT. The paper is CC BY 4.0 on arXiv; this repository restates the method in its
own words and does not copy its figures.
