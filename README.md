# pinn-satellite-state

Unofficial PyTorch implementation of

> Jacob Varey, Jessica D. Ruprecht, Michael Tierney, Ryan M. Sullenberger.
> *Physics-Informed Neural Networks for Satellite State Estimation.*
> IEEE Aerospace Conference 2024. doi:10.1109/AERO58975.2024.10521414. arXiv:2403.19736.

This project is not affiliated with the authors. As far as we know, no official code has
been published; if it is, prefer it.

**Status: work in progress.** Nothing here is validated yet.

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
