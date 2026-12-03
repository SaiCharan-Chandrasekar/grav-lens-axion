#!/usr/bin/env bash
# hpc_setup_env.sh  (gravlensax) -- create the Python environment ONCE (login node or laptop).
#   bash hpc_run/hpc_setup_env.sh venv     .venv in the package root from a Python >= 3.11 (PY_MODULE=<module> first)
#   bash hpc_run/hpc_setup_env.sh conda    conda env "axlens" (CONDA_MODULE=anaconda3, CONDA_ENV=axlens) from environment.yml
# Then every script finds it through hpc_env.sh. Needs internet access (pip / conda-forge).
set -euo pipefail
cd "$(dirname "$0")/.."                       # package root (requirements.txt, environment.yml, .venv)
MODE="${1:-venv}"
CONDA_MODULE="${CONDA_MODULE:-anaconda3}"; CONDA_ENV="${CONDA_ENV:-axlens}"
loadmod() { command -v module >/dev/null 2>&1 || for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do [ -f "$f" ] && . "$f" && break; done
            module load "$1"; }
case "$MODE" in
  venv)
    [ -n "${PY_MODULE:-}" ] && loadmod "$PY_MODULE"
    PY="${PYTHON:-python3}"
    "$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version' 2>/dev/null || {
      echo "need Python >= 3.11 (found $("$PY" --version 2>&1)). Load one, e.g. PY_MODULE=<name from 'module avail python'>,"
      echo "or use: bash hpc_run/hpc_setup_env.sh conda"; exit 1; }
    "$PY" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt ;;
  conda)
    command -v conda >/dev/null 2>&1 || loadmod "$CONDA_MODULE"
    eval "$(conda shell.bash hook)"
    if conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
      conda env update -n "$CONDA_ENV" -f environment.yml
    else
      conda env create -n "$CONDA_ENV" -f environment.yml
    fi ;;
  *) echo "usage: bash hpc_run/hpc_setup_env.sh venv|conda"; exit 1 ;;
esac
PY_ENV="$MODE" CONDA_ENV="$CONDA_ENV" CONDA_MODULE="$CONDA_MODULE" bash -c 'source ./hpc_run/hpc_env.sh && python3 -c "import numpy, scipy, astropy, matplotlib, pandas, numba, emcee; print(\"environment ready\")"'
