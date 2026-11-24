#!/bin/bash
set -euo pipefail
B=/gpfsnyu/home/yl11949/physical-rl/semantic-vfe-v1
S=/gpfsnyu/packages/singularity/3.9.3/bin/singularity
I=/gpfsnyu/spack/modulefiles/pytorch/2.7.0-cuda-12.6.3-python-3.12-ubuntu-22.04.sif
export PYTHONDONTWRITEBYTECODE=1 HF_HOME="$B/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export XDG_CACHE_HOME="$B/cache" PIP_DISABLE_PIP_VERSION_CHECK=1
trap 'code=$?; python3 -c "import json,time;json.dump(dict(status=\"failed\",exit_code=$code,stage=\"cloud_assets_and_runtime\",finished_at=time.time()),open(\"$B/output/setup-terminal.json\",\"w\"))"; scancel "$(cat "$B/output/job-id")"; exit "$code"' ERR
"$S" exec "$I" python -m venv --system-site-packages "$B/runtime"
"$S" exec "$I" "$B/runtime/bin/python" -m pip install --no-cache-dir transformers==5.13.0 huggingface-hub==1.22.0 mujoco==3.3.2 diffusers==0.33.1 h5py numpy==1.26.4 scipy==1.15.3 sentencepiece accelerate numba termcolor pynput opencv-python-headless pyyaml
"$S" exec "$I" "$B/runtime/bin/python" -m pip install --no-cache-dir --no-deps robosuite==1.5.2
"$S" exec "$I" "$B/runtime/bin/python" "$B/source/prepare_assets.py"
for ((i=0;i<240;i++)); do
 if test -f "$B/assets/TRANSFER_READY"; then break; fi
 sleep 15
done
test -f "$B/assets/TRANSFER_READY"
scontrol release "$(cat "$B/output/job-id")"
python3 -c "import json,time;json.dump(dict(status='completed',stage='assets_ready_gpu_job_released',finished_at=time.time()),open('$B/output/setup-terminal.json','w'))"
