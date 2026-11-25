#!/usr/bin/env bash
set -euo pipefail
[[ $(hostname -s) == hw3242-gpu1 ]] || { echo 'This launcher is restricted to nyush145' >&2; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7
export MUJOCO_EGL_DEVICE_ID=7
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export RL_VFE_INFERENCE_REFERENCE="$project_dir/.runtime/inference_references/nyush145-vfe.json"
exec "$@"
