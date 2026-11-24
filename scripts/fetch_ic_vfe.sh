#!/usr/bin/env bash
# Restore the pinned VFE checkout; never overwrite an existing working tree.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="$project_root/third_party/IC-VFE"
if [[ -e "$destination" ]]; then
    echo "Already exists: $destination. Refusing to overwrite." >&2
    exit 1
fi
mapfile -t metadata < <(python3 - "$project_root/third_party/ic-vfe-revision.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    config = json.load(f)
for key in ("repository", "base_branch", "development_branch", "checkout_commit"):
    print(config[key])
PY
)
[[ "${#metadata[@]}" == 4 ]] || { echo "Invalid VFE manifest." >&2; exit 1; }
repository="${metadata[0]}"
base_branch="${metadata[1]}"
development_branch="${metadata[2]}"
revision="${metadata[3]}"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo "Require a full commit SHA." >&2; exit 1; }
[[ "$base_branch" != "$development_branch" ]] || { echo "Use a separate development branch." >&2; exit 1; }
git check-ref-format --branch "$base_branch" >/dev/null
git check-ref-format --branch "$development_branch" >/dev/null
staging="$(mktemp -d "$project_root/third_party/.ic-vfe-fetch.XXXXXX")"
trap 'rm -rf "$staging"' EXIT
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout --branch "$base_branch" "$repository" "$staging/IC-VFE"
GIT_LFS_SKIP_SMUDGE=1 git -C "$staging/IC-VFE" switch --no-track --create "$development_branch" "$revision"
git -C "$staging/IC-VFE" branch --set-upstream-to="origin/$development_branch" "$development_branch"
[[ "$(git -C "$staging/IC-VFE" rev-parse HEAD)" == "$revision" ]]
mv "$staging/IC-VFE" "$destination"
echo "Fetched IC-VFE $revision on $development_branch."
