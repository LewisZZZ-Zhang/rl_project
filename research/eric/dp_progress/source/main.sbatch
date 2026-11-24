#!/bin/bash
#SBATCH --job-name=physical-rl-dp-progress
#SBATCH --account=ps147
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -eu
B=/gpfsnyu/home/yl11949/physical-rl/dp-progress-main-v17
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$B/source:$B/upstream/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export XDG_CACHE_HOME="$B/cache" NUMBA_CACHE_DIR="$B/numba" MPLCONFIGDIR="$B/matplotlib"
export HF_HOME="$B/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
cd "$B"
# Expose EGL vendor/graphics driver libraries required by MuJoCo; CUDA-only
# Singularity bindings are insufficient for offscreen rendering on this cluster.
binds=(--nv)
declare -A bound=()
for folder in /usr/lib64 /lib64 /usr/lib/x86_64-linux-gnu /usr/lib64/nvidia; do
 for lib in "$folder"/libEGL_nvidia.so* "$folder"/libGLX_nvidia.so* "$folder"/libGLESv2_nvidia.so* "$folder"/libnvidia-*.so*; do
  if test -f "$lib" && test -z "${bound[${lib##*/}]:-}"; then binds+=(--bind "$lib:/opt/physical-rl-driver/${lib##*/}"); bound[${lib##*/}]=1; fi
 done
done
printf '%s\n' '{"file_format_version":"1.0.0","ICD":{"library_path":"/opt/physical-rl-driver/libEGL_nvidia.so.0"}}' > "$B/output/nvidia-egl.json"
export SINGULARITYENV___EGL_VENDOR_LIBRARY_FILENAMES="$B/output/nvidia-egl.json"
export SINGULARITYENV_LD_LIBRARY_PATH="/opt/physical-rl-driver:/.singularity.d/libs"
exec /gpfsnyu/packages/singularity/3.9.3/bin/singularity exec "${binds[@]}" /gpfsnyu/spack/modulefiles/pytorch/2.7.0-cuda-12.6.3-python-3.12-ubuntu-22.04.sif "$B/runtime/bin/python" -u "$B/source/run_semantic.py"
