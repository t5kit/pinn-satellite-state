# pinn-satellite-state

Unofficial PyTorch implementation of

> Jacob Varey, Jessica D. Ruprecht, Michael Tierney, Ryan M. Sullenberger.
> *Physics-Informed Neural Networks for Satellite State Estimation.*
> IEEE Aerospace Conference 2024. doi:10.1109/AERO58975.2024.10521414. arXiv:2403.19736.

This project is not affiliated with the authors. As far as we know, no official code has
been published; if it is, prefer it.

**Status: work in progress.** The simulator, the physics-only baseline, the network and a
first Monte Carlo over 40 scenarios are done. Classical baselines that also model the
thrust are not, so the results below do not show that a network is needed.

## Goal

- Estimate the orbit of a geostationary satellite that performs an unknown, small,
  continuous thrust, from angles-only (right ascension / declination) observations.
- The dynamics are two-body gravity plus a small neural network that learns the
  unmodelled acceleration. The whole trajectory is integrated and differentiated end to
  end (neural ODE), and the network is fitted to the observation residuals.
- Beyond the single scenario of the paper: **Monte Carlo over many thrust profiles and
  observing geometries**, run as batched ensembles, and comparison with classical
  baselines (best-fit physics model, filters with process noise).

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

To reproduce (the second command takes about 12 h on a CPU with 4 processes; if it is
stopped, the same command continues):

```
uv run python scripts/run_baseline.py --seeds 40
uv run python scripts/run_montecarlo.py --seeds 40 --batch 20 --held-out 0 6 --workers 4
uv run python scripts/summarize.py
```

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
