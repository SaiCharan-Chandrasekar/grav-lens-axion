# hpc_run: environment, local pipeline and cluster runs

Run every script from the package root, or from anywhere: each script changes to the package root
itself.

| Script | Purpose |
|---|---|
| `hpc_setup_env.sh` | builds the Python environment once: `bash hpc_run/hpc_setup_env.sh venv` (`.venv` from `requirements.txt`) or `... conda` (conda env `axlens` from `environment.yml`) |
| `hpc_env.sh` | sourced by every script; activates `.venv` (or `VENV_DIR`, or conda `axlens`) and refuses Python older than 3.11 |
| `hpc_run.sh` | runs one command from the package root with the environment loaded (used by the Slurm jobs) |
| `run_all_local.sh` | the whole pipeline on one workstation, stage by stage (see the main README) |
| `post_table.sh` | the steps that depend on the two-deflector microlensing table, in order (~10 min) |
| `run_hpc.slurm` | high-statistics runs on a Slurm cluster: population banks, Faraday forecast, microlensing convergence |
| `pete_sync.sh` | copies the package to the cluster and the results back with rsync |

## Cluster run (Slurm)

The final runs were made on Pete, the Oklahoma State University HPCC cluster. Any Slurm cluster works
once the partition, memory and time limits at the top of `run_hpc.slurm` match it.

1. **Upload** from the workstation. The ssh host alias comes from `~/.ssh/config`, and `HOST` and
   `REMOTE` override the defaults:

       bash hpc_run/pete_sync.sh up              # -> /scratch/<user>/gravlensax

2. **Environment** on the login node (once). Python 3.11 or later is needed; on a cluster whose
   system Python is older, first make a Python 3.13 with conda, then build the venv from it:

       cd /scratch/$USER/gravlensax
       PYTHON=/path/to/python3.13 bash hpc_run/hpc_setup_env.sh venv

3. **Check and submit:**

       bash hpc_run/run_hpc.slurm check          # Python, node memory, chunk counts, timing of one chunk
       CLUSTER=pete bash hpc_run/run_hpc.slurm submit

   This submits a chain of jobs:
   - tables, then cal (array), then freeze, then val and power (arrays);
   - faraday, cost and conv as three independent jobs;
   - finish (summaries and figures), after all of the above.

   Finished chunks are skipped on resubmission. Do not run analysis stages on a login node.

4. **Monitor:**

       squeue -u $USER
       tail -n 2 logs/slurm_*.out
       cat caches/common/population/frozen_thresholds.json        # after the freeze job

   If one array task fails, the dependent jobs wait forever (`DependencyNeverSatisfied`). Cancel the
   pending jobs and submit again:

       scancel $(squeue -u $USER -h -t PD -r -o %i | tr '\n' ' ')
       CLUSTER=pete bash hpc_run/run_hpc.slurm submit

5. **Download** to the workstation and redraw:

       bash hpc_run/pete_sync.sh down
       STAGES=figures bash hpc_run/run_all_local.sh

The logs of the final run are kept in `reports/common/logs/slurm_final_run/` and
`reports/B1608+656/logs/slurm_final_run/`.
