#!/usr/bin/env bash
set -euo pipefail
[[ -n ${SLURM_JOB_ID:-} ]] || { echo 'Slurm allocation required' >&2; exit 1; }
case $(hostname -s) in agpu*|gpu*) ;; *) echo 'GPU node required' >&2; exit 1;; esac
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo 'One scheduler-assigned GPU required' >&2; exit 1; }
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
unset PYTHONHOME
export PYTHONNOUSERSITE=1 RL_REQUIRE_CLEAN_CONDA=1
export PYTHONPATH="$project_dir/third_party/IC-VFE/src"
source /scratch/tz2668/miniconda3/etc/profile.d/conda.sh
conda activate rl-ppo-shhpc
export RL_VFE_PYTHON=/scratch/tz2668/envs/vfe-shhpc/bin/python
export MUJOCO_EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export RL_VFE_INFERENCE_REFERENCE="$project_dir/.runtime/inference_references/shanghai-hpc-clean-conda-vfe.json"
exec "$@"
