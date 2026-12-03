#!/usr/bin/env bash
# pete_sync.sh  (gravlensax) -- copy the package to an HPC cluster and the results back (run on the
# workstation). Uses an ssh host alias from ~/.ssh/config (default "pete"; see hpc_run/README.md).
#   bash hpc_run/pete_sync.sh up        upload code, inputs and caches to /scratch/<user>/gravlensax
#   bash hpc_run/pete_sync.sh down      download the results of run_hpc.slurm (caches, reports, logs, figures)
#   HOST=pete REMOTE=/scratch/<user>/gravlensax bash hpc_run/pete_sync.sh up     (overrides)
set -euo pipefail
cd "$(dirname "$0")/.."                                   # package root
HOST="${HOST:-pete}"
RUSER="$(ssh -G "$HOST" | awk '/^user /{print $2}')"
REMOTE="${REMOTE:-/scratch/$RUSER/gravlensax}"
case "${1:-}" in
  up)
    ssh "$HOST" "mkdir -p '$REMOTE'"
    rsync -avP --exclude ".venv/" --exclude "__pycache__/" --exclude ".git/" --exclude "*.tmp" --exclude "*.tmp.npz" ./ "$HOST:$REMOTE/" ;;
  down)
    rsync -avP --exclude "population/tables/" --exclude "population_check.*" "$HOST:$REMOTE/caches/common/" caches/common/
    rsync -avP "$HOST:$REMOTE/caches/B1608+656/" caches/B1608+656/
    rsync -avP "$HOST:$REMOTE/logs/" logs/
    rsync -avP "$HOST:$REMOTE/plots/" plots/
    rsync -avP "$HOST:$REMOTE/reports/" reports/ ;;
  *) echo "usage: bash hpc_run/pete_sync.sh up|down"; exit 1 ;;
esac
