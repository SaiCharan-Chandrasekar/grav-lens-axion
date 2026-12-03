#!/usr/bin/env bash
# hpc_run.sh  (gravlensax) -- runs ONE command string with the analysis Python, from the package root.
# Used by the --wrap jobs of run_hpc.slurm (sbatch --wrap scripts run under /bin/sh, so the environment is
# loaded here in bash).   Example:  bash hpc_run/hpc_run.sh "python3 code/B1608+656/run_faraday_forecast.py --stage cost"
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/hpc_run/hpc_env.sh"
cd "$ROOT"
echo "[hpc_run] $(date) on $(hostname): $1"
eval "$1"
