#!/usr/bin/env bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} ]] || { echo 'A Slurm allocation is required' >&2; exit 1; }
case $(hostname -s) in agpu*|gpu*) ;; *) echo 'Run on a GPU compute node, not a login node' >&2; exit 1;; esac
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo 'Exactly one scheduler-assigned GPU is required' >&2; exit 1; }
export MUJOCO_EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export RL_VFE_INFERENCE_REFERENCE="$project_dir/.runtime/inference_references/shanghai-hpc-vfe.json"
exec "$@"
