#!/bin/bash
#SBATCH --job-name=physical-rl-dp-progress
#SBATCH --account=ps147
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -eu
B=/gpfsnyu/home/yl11949/physical-rl/dp-progress-main-v2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$B/source:$B/upstream/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export XDG_CACHE_HOME="$B/cache" NUMBA_CACHE_DIR="$B/numba" MPLCONFIGDIR="$B/matplotlib"
export HF_HOME="$B/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd "$B"
exec /gpfsnyu/packages/singularity/3.9.3/bin/singularity exec --nv /gpfsnyu/spack/modulefiles/pytorch/2.7.0-cuda-12.6.3-python-3.12-ubuntu-22.04.sif "$B/runtime/bin/python" -u "$B/source/run_semantic.py"
