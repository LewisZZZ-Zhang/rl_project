#!/usr/bin/env bash
set -euo pipefail
mode=${1:?usage: run_insertion.sh contact-or-ppo output-directory gpu-index}
output=$(realpath -m "${2:?output directory required}")
gpu=${3:?GPU index required}
project=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
dependency=$(realpath "$project/../robodojo")
runtime=${RD_RUNTIME:-/data2/shared/robodojo-runtime}
case "$mode" in
  contact) program=contact_probe.py ;;
  ppo) program=terminal_rl.py ;;
  *) echo "mode must be contact or ppo" >&2; exit 2 ;;
esac
if [[ -e "$output" ]]; then
  echo "Refusing to overwrite an existing experiment directory: $output" >&2
  exit 2
fi
mkdir -p "$output/source"
cp "$project/research/eric/"*.py "$output/source/"
git -C "$project" rev-parse HEAD > "$output/source/commit.txt"
git -C "$project" status --porcelain > "$output/source/worktree-status.txt"
# The user explicitly accepted Isaac Sim EULA for this project on 2026-11-21.
export OMNI_KIT_ACCEPT_EULA=YES
exec "$runtime/rdrun" --src "$dependency" --user-dir "$project/../runtime" \
  --mount "$output:$output" --gpu "$gpu" -- \
  python "$output/source/$program" --out "$output"
