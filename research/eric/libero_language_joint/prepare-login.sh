#!/bin/bash
set -eu
B=/gpfsnyu/home/yl11949/physical-rl/libero-language-joint-v1
export HF_HOME="$B/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
cd "$B"
set +e
timeout 3600 bash -c '
set -eu
B=/gpfsnyu/home/yl11949/physical-rl/libero-language-joint-v1
/gpfsnyu/packages/anaconda3/22py10/bin/python -m venv --system-site-packages "$B/runtime-py39"
exec "$B/runtime-py39/bin/python" -u "$B/source/prepare.py"
'
rc=$?
if ! test -f "$B/output/prepare-terminal-v4.json"; then
 printf '{"status":"failed","stage":"login_py39_assets_preparation","exit_code":%s}\n' "$rc" > "$B/output/prepare-terminal-v4.json"
fi
exit "$rc"
