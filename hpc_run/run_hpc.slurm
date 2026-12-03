#!/bin/bash
# =====================================================================================================
# run_hpc.slurm  (gravlensax)  --  high-statistics runs on the OSU HPCC (Pete or Cimarron)
# -----------------------------------------------------------------------------------------------------
# WHAT IT RUNS (every stage writes caches only; figures and the Supplemental Material are re-made from the
# caches, on the cluster or on your laptop after copying the caches back)
#   tables      outlier-integral tables of the population likelihood (first calibration chunks)
#   1 cal       run_population.py --stage cal     string-free CALIBRATION bank, 75,000 surveys per calibrating
#                                                 population and design (array)
#   2 freeze    run_population.py --stage freeze  threshold frozen per design -> caches/common/population/frozen_thresholds.json
#   3 val       run_population.py --stage val     NEW string-free VALIDATION bank, 100,000 surveys per population
#                                                 (clean, moderate, [adverse], shared-calibration control) (array)
#   3 power     run_population.py --stage power   power surveys at SCALE x 40 per (A_E, k) (array; SCALE=16)
#   faraday     code/B1608+656/run_faraday_forecast.py --stage v21 --n 40   paired Faraday treatments, 40 mocks per case
#   cost        code/B1608+656/run_faraday_forecast.py --stage cost         covariance cost of the Faraday terms (1 core)
#   conv        run_micro_validation.py --stage convergence --n-fields $CONV_FIELDS --n-seeds $CONV_SEEDS
#               microlensing convergence: reference setting on CONV_FIELDS (40) star fields per image, every
#               variant (incl. the heavy image-C maps: 0.031 R_E pixels, 100 rays/pixel, 48 R_E width) on CONV_SEEDS
#               (default 8; CONV_SEEDS=40 puts every variant on all 40 fields: 800 maps instead of 224)
#   finish      summaries and the figures of code/common/make_figures_unified.py (after val, power, faraday,
#               cost and conv, whatever their exit status)
#   The val and power arrays start only after the freeze has succeeded (Slurm afterok), so the threshold is
#   fixed before any validation or power survey is drawn. faraday, cost and conv are three independent jobs:
#   a failure or time-out of one does not stop the others.
#
# PYTHON: the array tasks source hpc_run/hpc_env.sh and the other jobs run through hpc_run/hpc_run.sh, which
#   sources it; hpc_env.sh activates .venv (or the conda env "axlens"), so nothing relies on the submitting shell.
#   Create the environment once: bash hpc_run/hpc_setup_env.sh venv
#
# USAGE (login node, from the package root copied to /scratch; jobs are submitted from there)
#   cd /scratch/$USER/gravlensax
#   bash hpc_run/run_hpc.slurm check                   # Python, node memory, chunk counts, timing of one NEW chunk
#   CLUSTER=pete     bash hpc_run/run_hpc.slurm submit
#   CLUSTER=cimarron bash hpc_run/run_hpc.slurm submit
#   CLUSTER=pete     bash hpc_run/run_hpc.slurm resume     # freeze -> val -> finish only (cal and power complete)
#   DESIGNS="N100_t16 N400_t4 N1500_t16" CLUSTER=pete bash hpc_run/run_hpc.slurm submit    # fewer designs (see COST)
#   squeue -u $USER ; tail -n 2 logs/slurm_*.out                          # progress (one line per chunk)
#   ls caches/common/population/N1500_t16 | grep -c "chunk_val"           # finished validation chunks of a design
#   Overrides: PART, MEM, MAXPAR, BLOCK, SCALE, CONVP, CONV_FIELDS, CONV_SEEDS, PY_ENV/VENV_DIR/CONDA_ENV (hpc_env.sh).
# AFTER THE RUN (on your laptop; hpc_run/README.md, hpc_run/pete_sync.sh)
#   copy back caches/common/ (without caches/common/population/tables/), caches/B1608+656/ and
#   reports/common/results_population.json; then python3 code/common/make_figures_unified.py
#
# CLUSTER PROFILES (check with `bash run_hpc.slurm check`, `sinfo -s` and `scontrol show partition`)
#   pete      32-core Intel nodes, 92000 MB: 32 cores and MEM=88G per task, partition "batch"
#   cimarron  192-core AMD Genoa nodes:     96 cores and MEM=180G per task, partition "batch"
#   Convergence: a heavy image-C map takes ~1 min and 0.74 GB on Pete (measured 25 Nov 2026, n185); the job runs
#   min(cores, MEM/2 GB) processes.
# COST (one core; measured v2.1, s per survey: see run_population.py)
#   cal   2,700 chunks of 250 surveys    ~85 core-hours        val  5,200 chunks   ~125 core-hours
#   power 19,968 chunks of 20 (SCALE=16) ~80 core-hours        faraday 6 x 40 mocks, 2 fits each, ~10 core-hours
#   conv  224 maps (800 with CONV_SEEDS=40) ~4 (~14) core-hours       cost   one core, several hours (unknown; 24 h limit)
#   Total ~325 core-hours at the run_population.py costs; Pete (Xeon Gold 6130F, measured 25 Nov 2026) is ~1.7x slower:
#   ~550 core-hours, ~17 node-hours, i.e. ~2-3 h wall time with MAXPAR=20 tasks of 32 cores. The first tasks also
#   build the outlier tables (~1.5 s each, shared in caches/common/population/tables/). Worst array task ~1 h of the 4 h limit.
#   Dropping N1600_t1 (the most expensive design per survey) saves ~95 core-hours.
# SAFETY
#   Every task writes only its own uniquely named chunk files (written to *.tmp and renamed), so concurrent
#   tasks never collide; resubmitting the same command skips finished chunks. Re-freezing a frozen design
#   requires --force by hand. CPU only: no GPU partitions. Run from /scratch, not $HOME (quota).
#   Power chunks already in caches/common/population/ (same names and seeds) are reused, not recomputed.
# =====================================================================================================
#SBATCH --job-name=ae_pop
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm_%x_%A_%a.out

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"     # package root (jobs are submitted from it)
cd "$ROOT"
CLUSTER="${CLUSTER:-pete}"
SCALE="${SCALE:-16}"
DESIGNS="${DESIGNS:-N100_t16 N400_t4 N1600_t1 N1500_t16}"
DESIGNS="${DESIGNS//+/ }"                       # designs travel through --export joined by '+' (no spaces)
case "$CLUSTER" in
  pete)     CPT=32; MEM="${MEM:-88G}";  PART="${PART:-batch}"; MAXPAR="${MAXPAR:-20}" ;;   # nodes: 92000 MB
  cimarron) CPT=96; MEM="${MEM:-180G}"; PART="${PART:-batch}"; MAXPAR="${MAXPAR:-20}" ;;
  *) echo "CLUSTER must be pete or cimarron"; exit 1 ;;
esac
MEMGB="${MEM%G}"
CONVP="${CONVP:-$(( MEMGB / 2 < CPT ? MEMGB / 2 : CPT ))}"     # convergence processes (< 1 GB each, 2 GB allowed)
CONV_FIELDS="${CONV_FIELDS:-40}"; CONV_SEEDS="${CONV_SEEDS:-8}"
BLOCK="${BLOCK:-$((CPT * 8))}"                  # chunks per array task
source "$ROOT/hpc_run/hpc_env.sh"               # Python for this shell and for everything it starts
W() { printf 'bash %q %q' "$ROOT/hpc_run/hpc_run.sh" "$1"; }   # --wrap job: hpc_run.sh loads the Python, then runs "$1"
POP="python3 code/common/run_population.py --designs $DESIGNS"
FIN="$POP --summary && python3 code/B1608+656/run_faraday_forecast.py --stage summary21 && python3 code/common/make_figures_unified.py"
# Slurm 17.11 (Pete) can release afterok:<array> while a task still runs; the freeze job therefore also
# waits until no task of the calibration array is left in the queue.
WAITFOR() { printf 'while squeue -h -j %s 2>/dev/null | grep -q .; do sleep 60; done; ' "$1"; }

ntasks() {   # number of array tasks for a stage
  local n; n=$($POP --stage "$1" --list --scale "$SCALE")
  [[ "$n" =~ ^[0-9]+$ ]] || { echo "ERROR: could not count the chunks of stage $1" >&2; exit 1; }
  echo $(( (n + BLOCK - 1) / BLOCK ))
}

if [[ "${1:-}" == "check" || "${1:-}" == "submit" ]]; then   # stop before anything is timed or submitted
  (cd "$ROOT/code/common" && python3 -c "import unified_constants, run_population; print('analysis imports ok')") \
    || { echo "ERROR: the analysis does not import with $(command -v python3); see hpc_env.sh" >&2; exit 1; }
fi

if [[ "${1:-}" == "check" ]]; then
  echo "partition $PART: node memory (MB) and cores:"; sinfo -h -p "$PART" -o "  %m MB, %c cores, %D nodes, limit %l" 2>/dev/null | sort -u || true
  NODEMB=$(sinfo -h -p "$PART" -o "%m" 2>/dev/null | sort -n | head -1 || true)
  if [[ -n "${NODEMB:-}" && "$NODEMB" =~ ^[0-9]+$ && $(( MEMGB * 1024 )) -gt $NODEMB ]]; then
    echo "WARNING: MEM=$MEM exceeds the smallest node of $PART ($NODEMB MB); submit with e.g. MEM=$(( NODEMB / 1024 - 2 ))G"
  fi
  echo "per task: $CPT cores, $MEM; convergence: $CONV_FIELDS reference fields, $CONV_SEEDS per variant, $CONVP processes"
  for st in cal val power; do echo "$st: $($POP --stage $st --list --scale $SCALE) chunks, $(ntasks $st) tasks of $BLOCK"; done
  rm -rf "$ROOT"/caches/common/population_check.*        # leftovers of an interrupted check
  TMPC=$(mktemp -d "$ROOT/caches/common/population_check.XXXXXX")
  trap 'rm -rf "$TMPC"' EXIT
  echo "timing one NEW calibration chunk (250 surveys, cheapest design) in a throw-away cache $TMPC;"
  echo "the first run also tabulates the outlier integrals of that design (kept in caches/common/population/tables):"
  CMD="POP_CACHE='$TMPC' python3 code/common/run_population.py --designs N100_t16 --stage cal --chunk-index 0"
  if [[ -z "${SLURM_JOB_ID:-}" && "${CHECK_LOCAL:-0}" != 1 ]] && command -v srun >/dev/null 2>&1; then
    echo "(on one core of a compute node through srun: login nodes kill long CPU-bound processes; CHECK_LOCAL=1 skips srun)"
    time srun --partition="$PART" --ntasks=1 --cpus-per-task=1 --mem=4G --time=00:30:00 --job-name=ae_check \
         bash "$ROOT/hpc_run/hpc_run.sh" "$CMD"
  else
    time bash "$ROOT/hpc_run/hpc_run.sh" "$CMD"
  fi
  rm -rf "$TMPC"
  exit 0
fi

if [[ "${1:-}" == "resume" ]]; then
  # after a run whose calibration and power chunks are complete: freeze -> val -> finish only
  # (finished val chunks are skipped; faraday, cost and conv are not re-run, their caches are reused)
  mkdir -p logs
  COMMON="--partition=$PART --cpus-per-task=$CPT --mem=$MEM"
  EXP="ALL,CLUSTER=$CLUSTER,SCALE=$SCALE,BLOCK=$BLOCK,MEM=$MEM,DESIGNS=${DESIGNS// /+}"
  NV=$(ntasks val)
  J2=$(sbatch --parsable --partition=$PART --cpus-per-task=1 --mem=8G --job-name=ae_freeze --time=00:30:00 \
         --output=logs/slurm_freeze_%j.out --wrap "$(W "$POP --stage freeze")")
  J3=$(sbatch --parsable $COMMON --dependency=afterok:$J2 --array=0-$((NV - 1))%$MAXPAR \
         "--export=$EXP,STAGE=val" "$0" task)
  J8=$(sbatch --parsable $COMMON --job-name=ae_finish --dependency=afterany:$J3 --time=02:00:00 \
         --output=logs/slurm_finish_%j.out --wrap "$(W "$(WAITFOR $J3)$FIN")")
  echo "resubmitted: freeze $J2 -> val $J3 ($NV tasks) -> finish $J8"
  echo "- - $J2 $J3 - - - - $J8" > logs/last_submission.txt
  exit 0
fi

if [[ "${1:-}" == "submit" ]]; then
  mkdir -p logs
  COMMON="--partition=$PART --cpus-per-task=$CPT --mem=$MEM"
  EXP="ALL,CLUSTER=$CLUSTER,SCALE=$SCALE,BLOCK=$BLOCK,MEM=$MEM,DESIGNS=${DESIGNS// /+}"
  NC=$(ntasks cal); NV=$(ntasks val); NP=$(ntasks power)
  # outlier-integral tables once, before the arrays (about 2 min per depth class; avoids 32-fold repetition)
  J0=$(sbatch --parsable $COMMON --job-name=ae_tables --time=03:00:00 --output=logs/slurm_tables_%j.out \
         --wrap "$(W "$POP --stage cal --chunk-index 0 && $POP --stage cal --chunk-index 1 && $POP --stage cal --chunk-index 2 && $POP --stage cal --chunk-index 3")")
  J1=$(sbatch --parsable $COMMON --dependency=afterok:$J0 --array=0-$((NC - 1))%$MAXPAR \
         "--export=$EXP,STAGE=cal" "$0" task)
  J2=$(sbatch --parsable --partition=$PART --cpus-per-task=1 --mem=8G --job-name=ae_freeze --time=00:30:00 \
         --dependency=afterok:$J1 --output=logs/slurm_freeze_%j.out --wrap "$(W "$(WAITFOR $J1)$POP --stage freeze")")
  J3=$(sbatch --parsable $COMMON --dependency=afterok:$J2 --array=0-$((NV - 1))%$MAXPAR \
         "--export=$EXP,STAGE=val" "$0" task)
  J4=$(sbatch --parsable $COMMON --dependency=afterok:$J2 --array=0-$((NP - 1))%$MAXPAR \
         "--export=$EXP,STAGE=power" "$0" task)
  J5=$(sbatch --parsable $COMMON --job-name=ae_faraday --time=08:00:00 --output=logs/slurm_faraday_%j.out \
         --wrap "$(W "python3 code/B1608+656/run_faraday_forecast.py --stage v21 --n 40 --procs $CPT")")
  J6=$(sbatch --parsable --partition=$PART --cpus-per-task=1 --mem=16G --job-name=ae_cost --time=24:00:00 \
         --output=logs/slurm_cost_%j.out --wrap "$(W "python3 code/B1608+656/run_faraday_forecast.py --stage cost")")
  J7=$(sbatch --parsable $COMMON --job-name=ae_conv --time=12:00:00 --output=logs/slurm_conv_%j.out \
         --wrap "$(W "python3 code/common/run_micro_validation.py --stage convergence --n-fields $CONV_FIELDS --n-seeds $CONV_SEEDS --procs $CONVP")")
  J8=$(sbatch --parsable $COMMON --job-name=ae_finish --dependency=afterany:$J3:$J4:$J5:$J6:$J7 --time=02:00:00 \
         --output=logs/slurm_finish_%j.out \
         --wrap "$(W "$(WAITFOR $J3)$(WAITFOR $J4)$FIN")")
  echo "$CLUSTER, designs: $DESIGNS, $CPT cores and $MEM per task"
  echo "submitted: tables $J0 -> cal $J1 ($NC tasks) -> freeze $J2 -> val $J3 ($NV tasks) + power $J4 ($NP tasks);"
  echo "           faraday $J5 (40 per case), cost $J6, convergence $J7 ($CONV_FIELDS/$CONV_SEEDS fields, $CONVP processes); finish $J8"
  echo "$J0 $J1 $J2 $J3 $J4 $J5 $J6 $J7 $J8" > logs/last_submission.txt
  exit 0
fi

# ---------------- array task: chunks [BLOCK*id, BLOCK*(id+1)) of stage $STAGE on all allocated cores
TASK=${SLURM_ARRAY_TASK_ID:?submit with: bash hpc_run/run_hpc.slurm submit}
STAGE=${STAGE:?}
FIRST=$(( TASK * BLOCK )); LAST=$(( FIRST + BLOCK - 1 ))
echo "[$CLUSTER] $STAGE task $TASK: chunks $FIRST-$LAST on $SLURM_CPUS_PER_TASK cores, $(date)"
seq "$FIRST" "$LAST" | xargs -P "$SLURM_CPUS_PER_TASK" -I{} $POP --stage "$STAGE" --scale "$SCALE" --chunk-index {}
echo "task $TASK finished $(date)"
