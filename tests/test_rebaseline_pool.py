"""Check Linux exit-status capture needed to preserve an in-flight training job."""
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_rebaseline_pool import cost, proc_stat


def test_preserved_child_exit_code_is_read_without_reaping():
    child = subprocess.Popen([sys.executable, '-c', 'raise SystemExit(7)'])
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = proc_stat(child.pid)
            if state['state'] == 'Z':
                break
            time.sleep(.01)
        assert state['state'] == 'Z'
        assert state['ppid'] == os.getpid()
        assert os.waitstatus_to_exitcode(state['wait_status']) == 7
        assert child.wait() == 7
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def test_pool_counts_seeds_instead_of_stage_processes():
    assert cost({'training_runs': 10}, 0) == 3
    assert cost({'training_runs': 3}, 0) == 3
    assert cost({'training_runs': 1}, 0) == 1
    assert cost({'training_runs': 3}, 1) == 1
