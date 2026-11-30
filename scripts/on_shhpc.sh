#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside the user-allocated Slurm GPU job}"
source /scratch/tz2668/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/tz2668/envs/rl-ppo-shhpc
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Current single-GPU 4090D allocations expose physical GPU0; never override Slurm's mask.
case "${CUDA_VISIBLE_DEVICES:-}" in
  0) export MUJOCO_EGL_DEVICE_ID=0 ;;
  *) echo 'Unexpected Slurm GPU mapping; verify before training' >&2; exit 2 ;;
esac
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export TORCH_HOME="$PWD/.runtime/torch"
exec "$@"
