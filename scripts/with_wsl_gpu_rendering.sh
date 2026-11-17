#!/usr/bin/env bash
# Process-local WSLg hardware rendering; do not change the shell or system config.
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo 'Usage: bash scripts/with_wsl_gpu_rendering.sh COMMAND [ARGS...]' >&2
  exit 2
fi
export MUJOCO_GL=glx
export PYOPENGL_PLATFORM=glx
export DISPLAY=${DISPLAY:-:0}
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec "$@"
