"""Protect expensive formal runs against unsafe restarts and allocation expiry."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_report_grid as grid


@pytest.fixture
def registered_grid(tmp_path, monkeypatch):
    """Create a small frozen manifest while forbidding actual process launches."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(seed=1101, phase="formal_five_seed")))
    root = tmp_path / "outputs"
    manifest = tmp_path / "grid.json"
    manifest.write_text(json.dumps(dict(output_root=str(root), runs=[dict(
        name="F01_seed1101", config=str(config), config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())])))
    monkeypatch.setenv("SLURM_JOB_ID", "123")

    def forbidden(*args, **kwargs):
        """Fail immediately if a rejected or deferred run starts a subprocess."""
        raise AssertionError("No child process may start in this test")

    monkeypatch.setattr(grid.subprocess, "Popen", forbidden)
    monkeypatch.setattr(grid.subprocess, "run", forbidden)
    return manifest, root, config


def test_expiring_allocation_defers_without_launch(registered_grid, monkeypatch):
    """A live but short allocation must leave the next seed completely unstarted."""
    manifest, root, _ = registered_grid
    monkeypatch.setattr(grid, "seconds_remaining", lambda: 10799)
    grid.run_grid(manifest, 10800)
    state = json.loads((root / "grid_status.json").read_text())
    assert state["stage"] == "awaiting_allocation"
    assert state["next_run"] == "F01_seed1101" and not state["completed"]
    assert not (root / "F01_seed1101").exists()
    assert not (root / "F01_seed1101.log").exists()


def test_partial_run_is_never_silently_restarted(registered_grid):
    """Keep evidence from interrupted runs intact even with no result file."""
    manifest, root, _ = registered_grid
    run = root / "F01_seed1101"
    run.mkdir(parents=True)
    evidence = run / "initial_model.zip"
    evidence.write_bytes(b"existing checkpoint")
    with pytest.raises(RuntimeError, match="Incomplete prior run"):
        grid.run_grid(manifest, 10800)
    assert evidence.read_bytes() == b"existing checkpoint"


def test_completed_wrong_seed_cannot_satisfy_manifest(registered_grid):
    """A complete marker from another seed cannot be reused as a formal repeat."""
    manifest, root, _ = registered_grid
    run = root / "F01_seed1101"
    run.mkdir(parents=True)
    (run / "result.json").write_text('{"complete":true}')
    (run / "protocol.json").write_text('{"seed":1199,"phase":"formal_five_seed"}')
    with pytest.raises(RuntimeError, match="protocol mismatch"):
        grid.run_grid(manifest, 10800)


def test_changed_configuration_cannot_run_under_old_registration(registered_grid):
    """Detect edits to a frozen config before opening any training log."""
    manifest, root, config = registered_grid
    config.write_text('{"seed":1102,"phase":"formal_five_seed"}')
    with pytest.raises(RuntimeError, match="Configuration changed"):
        grid.run_grid(manifest, 10800)
    assert not (root / "F01_seed1101.log").exists()
