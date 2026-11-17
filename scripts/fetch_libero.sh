#!/usr/bin/env bash
# Fetch upstream without modifying an existing checkout; record the exact revision.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="$project_root/third_party/LIBERO"
revision="${1:-master}"
if [[ -e "$destination" ]]; then
    echo "Already exists: $destination. Refusing to overwrite." >&2
    exit 1
fi
staging="$(mktemp -d "$project_root/third_party/.libero-fetch.XXXXXX")"
trap 'rm -rf "$staging"' EXIT
git clone --no-checkout https://github.com/Lifelong-Robot-Learning/LIBERO.git "$staging/LIBERO"
git -C "$staging/LIBERO" checkout --detach "$revision"
git -C "$staging/LIBERO" rev-parse HEAD > "$staging/revision"
mv "$staging/LIBERO" "$destination"
mv "$staging/revision" "$project_root/third_party/libero-revision.txt"
echo "Fetched LIBERO revision: $(cat "$project_root/third_party/libero-revision.txt")"
