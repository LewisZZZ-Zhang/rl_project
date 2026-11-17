#!/usr/bin/env bash
# Run after conda activate rl-ppo. The default baseline intentionally uses CPU.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Activate rl-ppo (Python 3.10) first"'
python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "$project_root/requirements.txt"
python -m pip install -e "$project_root/third_party/LIBERO" -e "$project_root"
python -m pip check
