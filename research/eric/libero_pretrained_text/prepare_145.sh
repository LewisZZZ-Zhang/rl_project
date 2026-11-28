#!/bin/bash
set -euo pipefail
B=/home/yl11949/server-data/physical-rl/libero-pretrained-text-v1
export UV_CACHE_DIR="$B/uv-cache" HF_HOME="$B/hf" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
/home/yl11949/.local/bin/uv venv --python /home/yl11949/.local/share/uv/python/cpython-3.11.13-linux-x86_64-gnu/bin/python3.11 "$B/runtime"
/home/yl11949/.local/bin/uv pip install --python "$B/runtime/bin/python" torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
/home/yl11949/.local/bin/uv pip install --python "$B/runtime/bin/python" numpy==1.26.4 transformers==4.51.3 diffusers==0.33.1 robosuite==1.4.1 mujoco==2.3.7 bddl==1.0.1 h5py einops imageio imageio-ffmpeg pillow easydict gym numba==0.60.0 matplotlib opencv-python==4.11.0.86 pynput==1.7.7 evdev==1.7.1
cp -a /home/yl11949/lys/diffusion_policy/diffusion_policy "$B/source/diffusion_policy"
mkdir -p "$B/libero-config"
"$B/runtime/bin/python" - <<'PY'
from pathlib import Path
import yaml
b=Path('/home/yl11949/server-data/physical-rl/libero-pretrained-text-v1');p=b/'upstream/LIBERO/libero/libero'
(b/'libero-config/config.yaml').write_text(yaml.safe_dump(dict(benchmark_root=str(p),bddl_files=str(p/'bddl_files'),init_states=str(p/'init_files'),datasets=str(b/'datasets'),assets=str(p/'assets'))))
PY
export CUDA_VISIBLE_DEVICES=6 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$B/libero-config" PYTHONPATH="$B/source:$B/upstream/LIBERO" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$B"
nohup "$B/runtime/bin/python" -u source/run_fit.py > output/fit-145.log 2>&1 < /dev/null &
echo $! > output/fit-pid
