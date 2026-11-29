#!/usr/bin/env bash
set -euo pipefail
source /home/tz2668/miniconda3/etc/profile.d/conda.sh
conda activate rl-report
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export RL_PHYSICAL_GPU="${RL_PHYSICAL_GPU:-7}"
case "$RL_PHYSICAL_GPU" in
  4) export CUDA_VISIBLE_DEVICES=GPU-6c644192-ce4a-5d10-b912-07a6fc24f352 ;;
  5) export CUDA_VISIBLE_DEVICES=GPU-ce799976-7805-c539-9913-3bbadcdbadbf ;;
  7) export CUDA_VISIBLE_DEVICES=GPU-6bb30f73-bd71-ebef-4d8b-8dc9e075449b ;;
  6) export CUDA_VISIBLE_DEVICES=GPU-8ffc220f-2b4f-5d14-0787-4f46ba75a023 ;;
  *) echo 'Only user-authorized physical GPUs 4, 5, 6 and 7 are allowed' >&2; exit 2 ;;
esac
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="$RL_PHYSICAL_GPU"
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
exec "$@"
