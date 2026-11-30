#!/usr/bin/env bash
# Download only on the login node; installation, checks and training run in the allocation.
set -euo pipefail
RL_ALLOCATION_ID="${1:?Supply the current allocated Slurm job ID}"
cd "$(dirname "$0")/.."
mkdir -p .runtime /scratch/tz2668/wheelhouse/cu126
trap 'printf "failed\n" > .runtime/shhpc_bootstrap.stage' ERR
printf 'downloading\n' > .runtime/shhpc_bootstrap.stage
/scratch/tz2668/envs/rl-ppo-shhpc/bin/python -m pip download \
  --dest /scratch/tz2668/wheelhouse/cu126 --index-url https://download.pytorch.org/whl/cu126 \
  'torch==2.7.1+cu126' 'torchvision==0.22.1+cu126' \
  > .runtime/shhpc_wheel_download.log 2>&1
printf 'installing_and_checking\n' > .runtime/shhpc_bootstrap.stage
srun --jobid="$RL_ALLOCATION_ID" --overlap -N1 -n1 bash scripts/on_shhpc.sh bash -c '
  set -euo pipefail
  python -m pip install --no-index --find-links=/scratch/tz2668/wheelhouse/cu126 \
    --find-links=/scratch/tz2668/wheelhouse "torch==2.7.1+cu126" "torchvision==0.22.1+cu126" \
    > .runtime/shhpc_offline_install.log 2>&1
  python -m pip check
  python -m unittest discover -s tests -v
  python scripts/check_shhpc.py
  printf "training\n" > .runtime/shhpc_bootstrap.stage
  exec python -u scripts/launch_shhpc_extreme.py
'
printf 'queue_exited_check_queue_status\n' > .runtime/shhpc_bootstrap.stage
