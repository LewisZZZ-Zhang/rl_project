"""Check Linux exit-status capture needed to preserve an in-flight training job."""
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_rebaseline_pool import cost, proc_stat, visual_cost, launch_headroom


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


def test_cpu_capacity_does_not_raise_the_visual_limit():
    assert visual_cost({'name': 'microwave_state_long', 'training_runs': 3}, 0) == 0
    assert visual_cost({'name': 'drawer_open_visual_sparse', 'training_runs': 3}, 0) == 3
    assert visual_cost({'name': 'drawer_open_visual_sparse', 'training_runs': 3}, 1) == 0


def test_concurrent_startups_cannot_spend_the_same_free_memory():
    active = {'new_stage': {'weight': 3, 'launched_at': 100}}
    assert launch_headroom(active, 105, 40) == 22  # Not enough for another 3-seed stage plus reserve.
    assert launch_headroom(active, 161, 30) == 30  # Use settled available memory after startup.
