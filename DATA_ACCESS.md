# Data access

## 1. Observational inputs

This work uses no proprietary or unpublished observations. Every observational number enters the code
from a refereed publication or an arXiv preprint. Each is transcribed with its source and, where
applicable, the table, equation or section it was taken from:

- `code/B1152+199/b1152_data.py` and `code/B1152+199/deshmukh_data.py` cover CLASS B1152+199. Each
  entry is tagged MEASURED, MODEL or ASSUMED. `python b1152_data.py` prints the provenance table.
- `code/B1608+656/sources.py` and `code/B1608+656/quad_systems.py` cover CLASS B1608+656 and the quad
  candidates. `python sources.py` checks every value three ways: against the primary source, against a
  secondary source, and against an internal relation.

### CLASS B1152+199

| Quantity | Source |
|---|---|
| per-image rotation measures and position angles | Mao, Carilli, Gaensler et al. 2017, Nature Astronomy 1, 621 |
| image positions, radio spectral index | Rusin et al. 2002, MNRAS 330, 205 |
| published birefringence analysis (reproduced) | Basu, Goswami, Schwarz & Urakawa 2021, PRL 126, 191102 (arXiv:2007.01440), and Erratum, PRL 136, 119901 (2026) |
| multi-epoch differential angles (2022 epochs) | Deshmukh, Basu, Schwarz, Urakawa & Mao 2026, arXiv:2602.12863 |

### CLASS B1608+656

| Quantity | Source |
|---|---|
| image positions, flux ratios, time delays | Fassnacht, Xanthopoulos, Koopmans & Rusin 2002, ApJ 581, 823 (astro-ph/0208420); Fassnacht et al. 1999, ApJ 527, 498 |
| redshifts | Myers et al. 1995; Fassnacht et al. 1996, ApJ 460, L103 |
| lens model | Koopmans et al. 2003; Suyu et al. 2010, ApJ 711, 201 |
| per-image rotation measures and polarized fractions | Mitra 2012, PhD thesis, University of Illinois at Urbana-Champaign (Table 4.12, rotation measures; Table B.18, polarized fractions) |
| Galactic Faraday foreground | Taylor, Stil & Sunstrum 2009, ApJ 702, 1230 |

### Theory inputs

| Quantity | Source |
|---|---|
| rotation by an axion string, A = (N_DW/2) E/N | Agrawal, Hook & Huang 2019 (arXiv:1912.02823); Agrawal, Fan, Reece & Wang 2018 (arXiv:1709.06085) |

The other quad systems in `quad_systems.py` carry their own references entry by entry.

## 2. What this repository contains

| Folder | Content | Licence |
|---|---|---|
| `code/` | all analysis, simulation and plotting code | MIT |
| `hpc_run/` | environment, local pipeline and Slurm scripts | MIT |
| `caches/` | cached intermediate results that every figure is drawn from (JSON, NPZ, pickles of figure inputs); 28 MB | CC BY 4.0 |
| `reports/` | final numerical results (`results_*.json`) and the logs of the final runs | CC BY 4.0 |
| `plots/` | final figures, PDF and 600 dpi PNG | CC BY 4.0 |

With the shipped caches, every figure is reproduced with no new computation. The README gives the
commands, about two minutes on one core.

## 3. Population banks on Zenodo

The Monte Carlo survey banks of the population analysis are archived on Zenodo at [10.5281/zenodo.24803299](https://doi.org/10.5281/zenodo.24803299)
(CC BY 4.0). The file is `gravlensax_population_banks_v1.0.tar.gz`, 34 MB, and it extracts to
`caches/common/population/`. Its content:

- 27,868 chunk files over the four survey designs: calibration, 75,000 surveys per population;
  validation, 100,000 surveys per population; power, `--scale 16`;
- `frozen_thresholds.json`;
- a README;
- `MANIFEST.sha256`, the SHA-256 checksum of every file.

The calibration chunks reproduce the SHA-256 hashes and the thresholds recorded when the thresholds were
frozen. `python code/common/run_population.py --designs N100_t16 N400_t4 N1600_t1 N1500_t16 --summary`
rebuilds `reports/common/results_population.json` from them, equal to the shipped file to 2e-16. To
regenerate the banks from scratch instead, run `bash hpc_run/run_hpc.slurm submit` on a cluster, about
290 core-hours.

The outlier-integral tables of the population code are not archived. They are built automatically
when new chunks are computed.

## 4. What is not included, and how to regenerate it

These files are large intermediate products. All of them are reproducible from the code: the Monte
Carlo seeds are fixed, and they are hashes of the chunk names.

| Product | Size | Command |
|---|---|---|
| Stokes magnification maps of B1608+656, `caches/B1608+656/cache_2def/maps/` | ~35 MB | `python code/B1608+656/run_stokes.py --stage maps --cache cache_2def` |
| Stokes magnification maps of B1152+199, `caches/B1152+199/stokes_maps/` | ~21 MB | `python code/B1152+199/run_stokes_double.py --stage maps` |
| per-trial files of the Faraday and RM-variability Monte Carlo (`*_trials/`) | — | `python code/B1608+656/run_faraday_forecast.py --stage v21`, `python code/B1608+656/run_rmvar.py` |

The summaries of all these runs are shipped in `caches/` and `reports/`. The final population and
Faraday runs were made on the Pete cluster of the Oklahoma State University High Performance Computing
Center; the job logs are in `reports/*/logs/slurm_final_run/`.

## 5. Data availability statement (for the paper)

Suggested text. Replace the placeholders once the repository and the Zenodo record exist.

> **Data availability.** This work uses only published observations of CLASS B1152+199 and CLASS
> B1608+656, taken from the cited references. The analysis code, the cached intermediate results, the
> final numerical results, run logs and all figures are openly available at https://github.com/SaiCharan-Chandrasekar/grav-lens-axion [ref]. The
> Monte Carlo survey banks of the population analysis are archived on Zenodo at https://doi.org/10.5281/zenodo.24803299 [ref].
> The code is released under the MIT licence and the derived data under CC BY 4.0. Other intermediate
> Monte Carlo products, such as the magnification maps, are regenerated exactly by the included scripts.

Code availability (if a separate statement is needed):

> **Code availability.** All code used in this work is available at https://github.com/SaiCharan-Chandrasekar/grav-lens-axion under the MIT
> licence.

## 6. Contact

Sai Charan Chandrasekar, Oklahoma State University at email: sai.sekar@okstate.edu.
