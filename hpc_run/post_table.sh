#!/usr/bin/env bash
# post_table.sh (gravlensax): every step that depends on the two-deflector microlensing table, in order.
# Usage (from anywhere): bash hpc_run/post_table.sh      (~10 min on 2 cores)
set -euo pipefail
cd "$(dirname "$0")/.."                                   # package root
source hpc_run/hpc_env.sh
C=caches/B1608+656
cp $C/cache_2def/micro_scenarios_v62.json $C/micro_scenarios_v62.json
cp $C/cache_2def/stokes_figcache.npz      $C/stokes_figcache.npz
cp $C/cache_2def/micro_lensmodel.json     $C/micro_lensmodel_2def.json
python3 code/common/run_size_bounds.py
python3 code/common/export_target_inputs.py
python3 code/B1608+656/run_reach.py --stage conditional
python3 code/B1608+656/run_ladder.py --rungs 9:11
python3 code/B1608+656/run_followup.py
python3 code/common/run_survey.py --blocks S
echo "post_table done"
