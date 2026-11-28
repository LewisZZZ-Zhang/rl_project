#!/bin/bash
set -eu
B=/gpfsnyu/home/yl11949/physical-rl/libero-language-joint-v1
export HF_HOME="$B/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
cd "$B"
set +e
timeout 3600 /gpfsnyu/packages/singularity/3.9.3/bin/singularity exec /gpfsnyu/spack/modulefiles/pytorch/2.7.0-cuda-12.6.3-python-3.12-ubuntu-22.04.sif "$B/runtime/bin/python" -u "$B/source/prepare.py"
rc=$?
if ! test -f "$B/output/prepare-terminal-v2.json"; then
 printf '{"status":"failed","stage":"login_assets_preparation","exit_code":%s}\n' "$rc" > "$B/output/prepare-terminal-v2.json"
fi
exit "$rc"
