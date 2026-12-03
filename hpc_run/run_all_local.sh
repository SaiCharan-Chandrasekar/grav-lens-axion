#!/usr/bin/env bash
# =====================================================================================================
# run_all_local.sh  (gravlensax)
# -----------------------------------------------------------------------------------------------------
# Every computation behind the figures and reports on one workstation (written for an 8-core / 16-thread,
# 32 GB laptop). All stages are resumable: re-running skips finished work, and caches made here, on Pete or
# on Cimarron extend one another (chunk seeds are hashes of chunk names).
#
# USAGE
#   cd gravlensax
#   bash hpc_run/run_all_local.sh                       # all stages, 14 workers
#   WORKERS=16 bash hpc_run/run_all_local.sh            # all 16 threads
#   STAGES="microval figures" bash hpc_run/run_all_local.sh
#   nohup bash hpc_run/run_all_local.sh > logs/run_all.out 2>&1 &    # detached; follow with: tail -f logs/*.log
#   Python: hpc_run/hpc_env.sh is sourced (the active python3 if it has the packages, else .venv, else conda "axlens";
#   VENV_DIR=/path/to/.venv selects another venv).
#
# STAGES (in order)                                                       laptop, 14 workers (estimate)
#   micro       two-deflector Stokes maps, statistics and table for B1608+656 (resumable)     ~25 min
#   microval    Eq. 2, convergence (12 fields per image, 4 per variant; 4 processes: memory), time cov. ~1 h
#   inputs      size bounds, survey target inputs, reach tables, single-target block S        ~10 min
#   population  calibration bank -> freeze -> validation bank -> power (--scale $SCALE)            ~15 h
#               full banks (N_CAL=75000, N_VAL=100000 per population): use the cluster instead (hpc_run/run_hpc.slurm);
#               smaller banks for a laptop check: N_CAL=10000 N_VAL=10000 (threshold known to ~25% in FAP)
#   faraday     paired Faraday treatments (40 mocks per case), cost of the Faraday terms, summary  ~1.5 h + cost
#   axion       coherent axion background, 4x the default trials                              ~1.5 h
#   double      double analysis and its coverage test (300 realizations per truth)            ~10 min
#   figures     all figures (PDF + PNG) from the caches, written to plots/                    ~3 min
#
# PROGRESS: each stage writes logs/<stage>.log (package root) (one line per finished chunk or trial with elapsed time
# and an estimate of the time left); logs/<stage>.done marks success.  Quick status: tail -n 2 logs/*.log
# REQUIREMENTS: requirements.txt (bash hpc_run/hpc_setup_env.sh venv). For SCALE >= 8 use hpc_run/run_hpc.slurm.
# =====================================================================================================
set -euo pipefail
cd "$(dirname "$0")/.."                                   # package root
WORKERS="${WORKERS:-14}"
SCALE="${SCALE:-4}"
STAGES="${STAGES:-micro microval inputs population faraday axion double figures}"
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source hpc_run/hpc_env.sh
CC=code/common; CQ=code/B1608+656; CD=code/B1152+199

stamp() { date "+%Y-%m-%d %H:%M:%S"; }
want()  { [[ " $STAGES " == *" $1 "* ]]; }
run()   { local name="$1"; shift
          echo "[$(stamp)] start $name  ->  logs/$name.log"
          ( "$@" ) >> "logs/$name.log" 2>&1
          touch "logs/$name.done"; echo "[$(stamp)] done  $name"; }

want micro && run micro bash -c "python3 $CQ/lens_two_deflector.py && \
  for st in maps fo stats faraday table figcache; do python3 $CQ/run_stokes.py --stage \$st --cache cache_2def --procs $WORKERS; done && \
  cp caches/B1608+656/cache_2def/micro_scenarios_v62.json caches/B1608+656/micro_scenarios_v62.json"
want microval && run microval python3 $CC/run_micro_validation.py --stage all --n-fields 12 --n-seeds 4 --procs 4
want inputs && run inputs bash -c "python3 $CC/run_size_bounds.py && python3 $CC/export_target_inputs.py && \
  python3 $CQ/run_reach.py --stage conditional && python3 $CC/run_survey.py --blocks S"
N_CAL="${N_CAL:-75000}"; N_VAL="${N_VAL:-100000}"
want population && run population bash -c "python3 $CC/run_population.py --stage cal --n-cal $N_CAL --workers $WORKERS && \
  python3 $CC/run_population.py --stage freeze --n-cal $N_CAL && \
  python3 $CC/run_population.py --stage val --n-val $N_VAL --workers $WORKERS && \
  python3 $CC/run_population.py --stage power --scale $SCALE --workers $WORKERS && python3 $CC/run_population.py --summary"
want faraday && run faraday bash -c "python3 $CQ/run_faraday_forecast.py --stage v21 --n 40 --procs $WORKERS && \
  python3 $CQ/run_faraday_forecast.py --stage cost && python3 $CQ/run_faraday_forecast.py --stage summary21"
want axion && run axion python3 $CQ/run_axion_background.py --n-null 80000 --n-cell 16000
want double && run double bash -c "python3 $CD/run_b1152.py && python3 $CD/run_faraday_coverage.py --n 300"
want figures && run figures bash -c "python3 $CC/make_figures_unified.py && python3 $CC/make_figures_quantization.py && \
  python3 $CC/run_degeneracy.py --plot-only && python3 $CQ/make_figures.py && python3 $CQ/make_fig_nuisance_unified.py && \
  python3 $CD/make_figures.py"
echo "[$(stamp)] finished: $STAGES"
