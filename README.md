# gravlensax

Code, cached results, logs and figures for the search for axion-string (topological) birefringence
in gravitationally lensed radio quasars:

- **CLASS B1152+199**, a doubly imaged quasar: reproduction of the published limits, validation of the
  estimator, Faraday-screen treatment, nuisance budget, Stokes-map microlensing and conditional bounds
  on the anomaly ratio E/N.
- **CLASS B1608+656**, a quadruply imaged quasar: joint four-image Q,U fit, nuisance ladder and budget,
  Faraday and rotation-measure variability, microlensing with a two-deflector lens model, and the
  single-system forecast.
- **Common to both analyses**: shared constants and nuisance formulae, the Stokes-map microlensing
  engine and its validation, source size bounds, the quantization test, the survey and population
  calculations, and the coherent axion background.

Author: Sai Charan Chandrasekar. Licence: MIT for the code ([LICENSE](LICENSE)); CC BY 4.0 for the
cached results, reports and figures ([LICENSE-DATA](LICENSE-DATA)). Data provenance and the data
availability statement are in [DATA_ACCESS.md](DATA_ACCESS.md). How to cite: [CITATION.cff](CITATION.cff).

## Layout

```
grav-lens-axion/          (the gravlensax package)
├── README.md  LICENSE  LICENSE-DATA  DATA_ACCESS.md  CITATION.cff
├── requirements.txt  environment.yml
├── code/
│   ├── common/        shared modules, quantization test, survey and population, unified figures
│   ├── B1152+199/     double-lens analysis
│   └── B1608+656/     quad-lens analysis
├── caches/            cached intermediate results read by the figure scripts
│   ├── common/        quantization, degeneracy, survey, size bounds, microlensing validation,
│   │                  population thresholds; inputs/ (data exchanged between the analyses)
│   ├── B1152+199/     budget, Faraday coverage, Stokes-map microlensing tables, plot cache
│   └── B1608+656/     forecasts, reach, ladder, Faraday, axion background, microlensing;
│                      cache_2def/ (adopted two-deflector lens model), plotargs/ (recorded figure inputs)
├── reports/           final numerical results (results_*.json) and the logs of the final runs
│   ├── common/        results_{degeneracy,quantization,survey,population}.json; logs/, logs/slurm_final_run/
│   ├── B1152+199/     results_b1152.json; logs/
│   └── B1608+656/     logs/, logs/slurm_final_run/
├── plots/
│   ├── main_figures/              figures of the Letter
│   └── supplemental_figures/      figures of the Supplemental Material
│       ├── common/  B1152+199/  B1608+656/
└── hpc_run/           environment setup, local pipeline, Slurm submission and sync scripts
```

Every folder name is defined once, in [code/common/paths.py](code/common/paths.py). Every script reads
and writes through it, so scripts run from any working directory. The scripts in `code/B1152+199` and
`code/B1608+656` reach the shared modules through their local `_unified_path.py`.

Every script starts with a docstring giving its purpose, usage, options, inputs and outputs,
requirements, runtime and hardware.

## Installation

Get the code:

```bash
git clone https://github.com/SaiCharan-Chandrasekar/grav-lens-axion.git
cd grav-lens-axion
```

Tested with Python 3.13 on Linux (Ubuntu under WSL2, and CentOS 7 on the OSU HPCC). Python 3.11 or
later is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

or with conda:

```bash
conda env create -f environment.yml
conda activate axlens
```

Dependencies (pinned in `requirements.txt`): numpy 2.4.6, scipy 1.18.0, astropy 7.2.1,
matplotlib 3.11.0, pandas 3.0.3, numba 0.65.1, emcee 3.1.6. No compiled extensions and no external
data downloads are needed.

## Quick start: redraw every figure from the caches

All figures are drawn from the shipped caches only, in about two minutes on one laptop core.
Each figure is written as a PDF (TrueType fonts) and a 600 dpi PNG into `plots/`.

```bash
python code/common/make_figures_unified.py
python code/common/make_figures_quantization.py
python code/common/run_degeneracy.py --plot-only
python code/B1608+656/make_figures.py
python code/B1608+656/make_fig_nuisance_unified.py
python code/B1152+199/make_figures.py
```

or, equivalently:

```bash
STAGES=figures bash hpc_run/run_all_local.sh
```

## Figures and the scripts that draw them

| Figure file | Drawn by | Caches read (written by) |
|---|---|---|
| `main_figures/fig2_single_quad` | `common/make_figures_unified.py` | `reports/common/results_survey.json`, block S (`run_survey.py --blocks S`) |
| `main_figures/fig3_survey_power` | `common/make_figures_unified.py` | `reports/common/results_population.json` (`run_population.py`) |
| `common/figS_axion_background` | `common/make_figures_unified.py` | `caches/B1608+656/axion_background.json`, `axion_endpoint_check.json` (`run_axion_background.py`, `axion_endpoint_check.py`) |
| `common/figS_faraday` | `common/make_figures_unified.py` | `caches/B1608+656/rmvar63_case*.json` (`run_rmvar.py`), `faraday_v21.json`, `faraday_forecast_cost.json` (`run_faraday_forecast.py`) |
| `common/figS_quad_floor` | `common/make_figures_unified.py` | `caches/B1608+656/reach_conditional.json`, `caches/common/size_bounds.json` (`run_reach.py`, `run_size_bounds.py`) |
| `common/figS_population_validation` | `common/make_figures_unified.py` | `reports/common/results_population.json` (`run_population.py`) |
| `common/QT_fig13_degeneracy_real` | `common/make_figures_quantization.py` or `common/run_degeneracy.py --plot-only` | `caches/common/degeneracy_cache.pkl`, `inputs/b1152_six_epoch_inputs.npz` (`run_degeneracy.py`, `run_b1152.py`) |
| `common/QT_fig14` to `QT_fig17` | `common/make_figures_quantization.py` | `caches/common/quantization_cache_v2.json` (`run_quantization.py`); figure 14 is pure geometry |
| `B1152+199/B1152_fig05_estimator_validation` | `B1152+199/make_figures.py` | `caches/B1152+199/run_b1152_plot_cache.pkl` (`run_b1152.py`) |
| `B1152+199/B1152_fig07_faraday_joint` | `B1152+199/make_figures.py` | `run_b1152_plot_cache.pkl` (`run_b1152.py`) |
| `B1152+199/B1152_fig09_stokes_microlensing` | `B1152+199/make_figures.py` | `caches/B1152+199/stokes_*_double.json` (`run_stokes_double.py`), `caches/B1608+656/micro_scenarios_v62.json` |
| `B1152+199/B1152_fig11_nuisance_ladder` | `B1152+199/make_figures.py` | `run_b1152_plot_cache.pkl`, `budget_unified.json` (`run_b1152.py`, `run_budget.py`) |
| `B1608+656/B1608_fig02a_image_configuration`, `B1608_fig02b_winding_patterns` | `B1608+656/make_figures.py` | `caches/B1608+656/plotargs/fig02_geometry_partitions.pkl` (`run_quad.py`) |
| `B1608+656/B1608_fig07_nuisance_budget` | `B1608+656/make_fig_nuisance_unified.py` | `caches/B1608+656/ladder/*.json` (`run_ladder.py`), `q1_templates.json`, `q3r_realistic.json` (`run_forecast.py`), `reach_basefloor.json`, `faraday_forecast_cost.json`; writes `budget_quad_unified.json` |
| `B1608+656/B1608_fig21` to `B1608_fig24` | `B1608+656/make_figures.py` | `rmvar63_case*.json` (`run_rmvar.py`), `reach_conditional.json`, `reach_survey.json` (`run_reach.py`), `micro_scenarios_v62.json` (`run_stokes.py`) |
| `B1608+656/B1608_fig25_stokes_maps` | `B1608+656/make_figures.py` | `caches/B1608+656/stokes_figcache.npz` (`run_stokes.py --cache cache_2def`) |

Some supplemental figures are shipped as PNG only.

## Full pipeline

The computations behind the caches, in dependency order, are collected in
[hpc_run/run_all_local.sh](hpc_run/run_all_local.sh). Every stage is resumable: rerunning skips
finished work, and the Monte Carlo seeds are hashes of the chunk names, so runs on different machines
extend one another.

```bash
bash hpc_run/run_all_local.sh                           # all stages, 14 workers
WORKERS=16 STAGES="micro inputs" bash hpc_run/run_all_local.sh
```

| Stage | What it runs | Laptop time (8 cores) |
|---|---|---|
| `micro` | two-deflector lens model; Stokes-map microlensing maps, statistics and table of B1608+656 | ~25 min |
| `microval` | validation of the Stokes-map microlensing treatment (`run_micro_validation.py`) | ~1 h |
| `inputs` | size bounds, survey target inputs, conditional reach, single-target survey block | ~10 min |
| `population` | calibration bank, frozen thresholds, validation bank, power, summary | ~15 h (use the cluster) |
| `faraday` | paired Faraday treatments, covariance cost, summary | ~1.5 h |
| `axion` | coherent axion background | ~1.5 h |
| `double` | B1152+199 stage 1 and the Faraday coverage test | ~10 min |
| `figures` | all figures from the caches | ~3 min |

The final population and Faraday runs were made on the Oklahoma State University High Performance
Computing Center (Pete). The submission script, environment setup and sync script are in
[hpc_run/](hpc_run/README.md).

### Main drivers per analysis

**Common** (`code/common`)

- `run_size_bounds.py`: source size bounds.
- `export_target_inputs.py`: per-target error model of B1608+656, used by the survey.
- `run_micro_validation.py`: validation of the Stokes-map microlensing treatment.
- `run_quantization.py`: the quantization test.
- `run_degeneracy.py`: the degeneracy on the real B1152+199 data.
- `run_survey.py`: survey reach.
- `run_population.py`: population likelihood of quad surveys.
  - `run_flagship.py` is kept as the library of primitives that `run_population.py` imports.

**B1152+199** (`code/B1152+199`)

- `run_b1152.py`: stage 1. It runs the reproductions, the estimator validation, the Faraday joint
  covariance, the nuisance ladder and the limits, and it writes `reports/B1152+199/results_b1152.json`
  and `caches/common/inputs/b1152_six_epoch_inputs.npz`.
  - This file has no `__main__` guard: importing it reruns stage 1.
- `run_budget.py`: the unified Q,U-fit budget.
- `run_stokes_double.py`: Stokes-map microlensing.
- `run_faraday_coverage.py`: the Faraday coverage test.

**B1608+656** (`code/B1608+656`)

- `run_quad.py`: end-to-end joint fit.
- `run_forecast.py`: Fisher and Monte Carlo forecasts.
- `run_ladder.py`: the nuisance ladder.
- `run_stats.py`: Wilks calibration.
- `run_rmvar.py`: RM variability.
- `run_faraday_forecast.py`: the Faraday treatment on the realistic schedule.
- `run_stokes.py`: Stokes-map microlensing; use `--cache cache_2def` for the adopted lens model.
- `lens_two_deflector.py`: the two-deflector lens model.
- `run_reach.py`: conditional reach.
- `run_followup.py`: the follow-up table.
- `run_axion_background.py` and `axion_endpoint_check.py`: the coherent axion background.
- `sources.py`: checks every published input.

## Reports and logs

- `reports/*/results_*.json` holds the final numbers quoted in the paper.
- `reports/*/logs/` holds the logs of the final runs.
- `reports/*/logs/slurm_final_run/` holds the Slurm job output of the final cluster run (jobs 8345833 to 8346280).
  - These jobs ran before the files were arranged into this package, so the commands in those logs use
    the earlier flat folder names.
  - The numbers are those in the caches and reports shipped here.

## Population banks (Zenodo)

The Monte Carlo survey banks of the population analysis (27,868 chunks, 34 MB compressed) are archived
on Zenodo: [10.5281/zenodo.24803299](https://doi.org/10.5281/zenodo.24803299). To use them, download `gravlensax_population_banks_v1.0.tar.gz` and run
these commands from the repository root:

```bash
tar -xzf gravlensax_population_banks_v1.0.tar.gz -C caches/common/
(cd caches/common/population && sha256sum -c MANIFEST.sha256 --quiet)
python code/common/run_population.py --designs N100_t16 N400_t4 N1600_t1 N1500_t16 --summary
```

The last command rebuilds `reports/common/results_population.json` in about 20 s. The result equals the
shipped file to floating-point precision. The banks are not needed to redraw any figure.

## What is not shipped

The other large intermediate files are not archived anywhere; all of them are regenerated by the
scripts above:

- the raw Stokes magnification maps (`caches/B1608+656/cache_2def/maps/`, `caches/B1152+199/stokes_maps/`);
- the per-trial directories of the Faraday and RM-variability Monte Carlo (`caches/B1608+656/faraday_v21_trials/`,
  `faraday_forecast_trials/`, `rmvar63_trials/`).

[DATA_ACCESS.md](DATA_ACCESS.md) lists them with the commands that rebuild them.

## Code availability

The code, cached results, reports and figures are available at https://github.com/SaiCharan-Chandrasekar/grav-lens-axion (code under the MIT
licence, derived data under CC BY 4.0). The population banks are archived separately on Zenodo at
[10.5281/zenodo.24803299](https://doi.org/10.5281/zenodo.24803299) (CC BY 4.0).

## Citation

If you use this code or its results, please cite the paper, this repository and, for the population
banks, the Zenodo record (see [CITATION.cff](CITATION.cff)).
