#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
exec "$@"
