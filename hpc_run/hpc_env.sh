# hpc_env.sh  (gravlensax) -- puts a Python with the analysis packages on PATH.
# SOURCE it (do not execute it):   source hpc_run/hpc_env.sh      (from the package root)
# Used by run_hpc.slurm (login node, every batch job and array task) and run_all_local.sh.
#
# Order of preference (each candidate must pass the STRICT check below)
#   1. a virtual environment at $VENV_DIR (default: .venv in the package root), with $PY_MODULE loaded
#      first if the venv was built from a module Python;
#   2. the python3 already on PATH (e.g. an activated venv or conda env elsewhere);
#   3. the conda environment $CONDA_ENV (default axlens) from the module $CONDA_MODULE (default anaconda3).
# Strict check: Python >= 3.11, numpy >= 2, astropy with cosmology.Planck18, scipy, matplotlib. An old site
# Python (e.g. the anaconda3/2019.10 module, Python 3.7) is therefore never picked up by accident.
# PYTHONPATH and PYTHONHOME are cleared: a loaded anaconda module must not leak its site-packages.
# Settings (environment variables): PY_ENV=auto|venv|conda, VENV_DIR, PY_MODULE, CONDA_MODULE, CONDA_ENV.
# Create the environment once with:  bash hpc_run/hpc_setup_env.sh venv   (or: ... conda)

_ax_u=0; case $- in *u*) _ax_u=1; set +u ;; esac        # conda/venv activation scripts are not nounset-safe
_AX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"      # package root
PY_ENV="${PY_ENV:-auto}"
VENV_DIR="${VENV_DIR:-$_AX_ROOT/.venv}"
CONDA_MODULE="${CONDA_MODULE:-anaconda3}"
CONDA_ENV="${CONDA_ENV:-axlens}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME

_ax_ok() { python3 -c "
import sys
assert sys.version_info >= (3, 11)
import numpy, scipy, matplotlib
assert int(numpy.__version__.split('.')[0]) >= 2
from astropy.cosmology import Planck18
" >/dev/null 2>&1; }
_ax_modules() {   # make the `module` command available in non-interactive batch shells
  command -v module >/dev/null 2>&1 && return 0
  local f
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
    [ -f "$f" ] && . "$f" && command -v module >/dev/null 2>&1 && return 0
  done
  return 1
}
_ax_venv() {
  [ -f "$VENV_DIR/bin/activate" ] || return 1
  [ -n "${PY_MODULE:-}" ] && _ax_modules && module load "$PY_MODULE" >/dev/null 2>&1
  . "$VENV_DIR/bin/activate" && _ax_ok && return 0
  command -v deactivate >/dev/null 2>&1 && deactivate      # a broken venv must not stay on PATH
  return 1
}
_ax_conda() {
  if ! command -v conda >/dev/null 2>&1; then
    _ax_modules && module load "$CONDA_MODULE" >/dev/null 2>&1 || return 1
  fi
  eval "$(conda shell.bash hook 2>/dev/null)" || return 1
  conda activate "$CONDA_ENV" >/dev/null 2>&1 && _ax_ok
}

case "$PY_ENV" in
  auto)  _ax_venv || _ax_ok || _ax_conda || true ;;
  venv)  _ax_venv || true ;;
  conda) _ax_conda || true ;;
esac
if _ax_ok; then
  echo "[hpc_env] python: $(command -v python3) ($(python3 -c 'import sys, numpy, astropy; print(sys.version.split()[0], "numpy", numpy.__version__, "astropy", astropy.__version__)'))"
else
  echo "[hpc_env] ERROR: no Python >= 3.11 with numpy >= 2, scipy, matplotlib and astropy (Planck18)" >&2
  echo "[hpc_env]        (PY_ENV=$PY_ENV, VENV_DIR=$VENV_DIR, CONDA_ENV=$CONDA_ENV; python3 on PATH: $(command -v python3))." >&2
  echo "[hpc_env] create one with: bash hpc_run/hpc_setup_env.sh venv   (or conda)" >&2
  [ "$_ax_u" = 1 ] && set -u
  return 1 2>/dev/null || exit 1
fi
if [ "$_ax_u" = 1 ]; then set -u; fi; unset _ax_u
