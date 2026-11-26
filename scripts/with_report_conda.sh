#!/usr/bin/env bash
# Activate a normally installed Conda environment without VFE or copied prefixes.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
case $(hostname -s) in
  agpu*|gpu*)
    [[ -n ${SLURM_JOB_ID:-} ]] || { echo 'Slurm allocation required' >&2; exit 1; }
    source /scratch/tz2668/miniconda3/etc/profile.d/conda.sh
    conda activate /scratch/tz2668/envs/rl-ppo-shhpc
    ;;
  hw3242-gpu1)
    export CUDA_VISIBLE_DEVICES=7
    source /home/tz2668/miniconda3/etc/profile.d/conda.sh
    conda activate /home/tz2668/miniconda3/envs/rl-report
    ;;
  *) echo 'This launcher is registered only for shhpc or NYUSH145 GPU7' >&2; exit 1;;
esac
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo 'One assigned GPU is required' >&2; exit 1; }
unset PYTHONHOME RL_VFE_PYTHON RL_VFE_INFERENCE_REFERENCE
export PYTHONNOUSERSITE=1
export PYTHONPATH="$project_dir/src:$project_dir/third_party/LIBERO"
export MUJOCO_EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$project_dir"
exec "$@"
