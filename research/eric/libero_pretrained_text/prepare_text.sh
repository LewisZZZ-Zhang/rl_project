#!/bin/bash
set -eu
B=/gpfsnyu/home/yl11949/physical-rl/libero-pretrained-text-v1
export HF_HOME="$B/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=2
OLD=/gpfsnyu/home/yl11949/physical-rl/libero-language-joint-v1/runtime-py39
/gpfsnyu/packages/anaconda3/22py10/bin/python -m venv --system-site-packages "$B/runtime-py39"
printf '%s\n' "$OLD/lib/python3.9/site-packages" > "$B/runtime-py39/lib/python3.9/site-packages/previous-runtime.pth"
if "$B/runtime-py39/bin/python" -m pip install 'transformers==4.51.3' 'urllib3==1.26.20'; then
 "$B/runtime-py39/bin/python" -u "$B/source/prepare_text.py"
else
 printf '{"status":"failed","stage":"install_transformers"}\n' > "$B/output/prepare-text-terminal.json"
fi
