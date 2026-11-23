"""Small, dependency-free helpers for configuring MuJoCo before import.

MuJoCo reads ``MUJOCO_GL`` while its Python package is imported.  Keeping the
selection here avoids importing an unsupported Linux EGL backend on macOS.
Explicit user settings always win.
"""

from __future__ import annotations

import os
import platform


def default_mujoco_gl(system: str | None = None) -> str:
    """Return the headless-capable default backend for the current platform."""
    system = system or platform.system()
    if system == "Darwin":
        return "cgl"
    if system == "Linux":
        return "egl"
    return "glfw"


def configure_mujoco_gl(system: str | None = None) -> str:
    """Set a platform-appropriate backend unless the caller already chose one."""
    return os.environ.setdefault("MUJOCO_GL", default_mujoco_gl(system))
