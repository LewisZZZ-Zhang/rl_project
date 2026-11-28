#!/bin/bash
#SBATCH --job-name=physical-rl-libero-assets
#SBATCH --account=ps147
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -eu
B=/gpfsnyu/home/yl11949/physical-rl/libero-language-joint-v1
export HF_HOME="$B/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
cd "$B"
S=/gpfsnyu/packages/singularity/3.9.3/bin/singularity
I=/gpfsnyu/spack/modulefiles/pytorch/2.7.0-cuda-12.6.3-python-3.12-ubuntu-22.04.sif
"$S" exec "$I" python -m venv --system-site-packages "$B/runtime"
exec "$S" exec --nv "$I" "$B/runtime/bin/python" -u "$B/source/prepare.py"
