"""Resolve project assets and configure LIBERO without interactive prompts."""

import os
import sys
import hashlib
from importlib.metadata import version
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
TASK = "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet"
SUITE = "libero_90"


def implementation_fingerprint():
    """Hash runtime code and report the packages that define the experiment."""
    digest = hashlib.sha256()
    for name in ("__init__.py", "paths.py", "env.py", "train.py"):
        digest.update(name.encode() + b"\0")
        digest.update((ROOT / "src/rl_project" / name).read_bytes())
    packages = ("torch", "numpy", "mujoco", "robosuite", "gym", "gymnasium", "stable-baselines3")
    return {"implementation_sha256": digest.hexdigest(),
            "runtime_versions": {name: version(name) for name in packages},
            "libero_commit": (ROOT / "third_party/libero-revision.txt").read_text().strip()}


def configure_libero() -> Path:
    """Write project-local LIBERO paths and return the chosen BDDL file."""
    benchmark = ROOT / "third_party/LIBERO/libero/libero"
    task = benchmark / "bddl_files" / SUITE / f"{TASK}.bddl"
    if not task.exists():
        raise FileNotFoundError("Run bash scripts/fetch_libero.sh first")
    # Upstream setup.py uses find_packages on a namespace root; modern editable
    # installs can produce an empty package mapping. Resolve the pinned checkout.
    source_root = str(benchmark.parents[1])
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    config_dir = ROOT / ".runtime/libero"
    config_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    paths = {
        "benchmark_root": str(benchmark),
        "bddl_files": str(benchmark / "bddl_files"),
        "init_states": str(benchmark / "init_files"),
        "assets": str(benchmark / "assets"),
        "datasets": str(ROOT / "data"),
    }
    config_file = config_dir / "config.yaml"
    content = yaml.safe_dump(paths)
    if not config_file.exists() or config_file.read_text() != content:
        temporary = config_dir / f"config.{os.getpid()}.tmp"
        temporary.write_text(content)
        temporary.replace(config_file)
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".runtime/numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
    return task
