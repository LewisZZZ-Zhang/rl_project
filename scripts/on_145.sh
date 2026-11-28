#!/usr/bin/env bash
set -euo pipefail
source /home/tz2668/miniconda3/etc/profile.d/conda.sh
conda activate rl-report
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=GPU-6bb30f73-bd71-ebef-4d8b-8dc9e075449b
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=7
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
exec "$@"
