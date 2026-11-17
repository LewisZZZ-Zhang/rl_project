"""PPO embodied intelligence course project."""

import os
from pathlib import Path

_runtime = Path(__file__).resolve().parents[2] / ".runtime"
os.environ.setdefault("MPLCONFIGDIR", str(_runtime / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(_runtime / "numba"))
os.environ.setdefault("MESA_SHADER_CACHE_DIR", str(_runtime / "mesa"))
