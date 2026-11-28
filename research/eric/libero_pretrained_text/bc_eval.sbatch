#!/bin/bash
#SBATCH --job-name=physical-rl-bc-eval
#SBATCH --account=ps147
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -eu
B=/gpfsnyu/home/yl11949/physical-rl/libero-pretrained-text-v1
export PYTHONPATH="$B/source:$B/upstream/LIBERO"
export LIBERO_CONFIG_PATH="$B/libero-config"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export XDG_CACHE_HOME="$B/cache" NUMBA_CACHE_DIR="$B/numba" MPLCONFIGDIR="$B/matplotlib"
cd "$B"
exec "$B/runtime-py39/bin/python" -u "$B/source/run_bc_eval.py"
