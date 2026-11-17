"""Exercise concurrency and failure cleanup using real lightweight subprocesses."""

import json
from pathlib import Path
import runpy
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
run_seed_jobs = runpy.run_path(str(ROOT / "scripts/run_visual_pilots.py"))["run_seed_jobs"]


def test_three_jobs_really_overlap_and_complete_all_seeds(tmp_path):
    code = '''
from pathlib import Path
import sys,time,json
root=Path(sys.argv[1]); seed=sys.argv[2]
(root/('start'+seed)).write_text('ready')
deadline=time.monotonic()+10
while len(list(root.glob('start*')))<3:
    assert time.monotonic()<deadline,'workers were not concurrent'
    time.sleep(.02)
out=root/('seed'+seed);out.mkdir()
(out/'complete.json').write_text(json.dumps({'timesteps':1024}))
'''
    run_seed_jobs({"seeds": [1, 2, 3], "steps": 1024}, tmp_path, 3,
                  lambda seed: [sys.executable, "-c", code, str(tmp_path), str(seed)])
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["phase"] == "complete" and not status["active"] and not status["pending"]
    assert status["exit_codes"] == {"seed1": 0, "seed2": 0, "seed3": 0}


def test_failure_stops_other_worker_and_its_child_without_starting_pending_seed(tmp_path):
    code = '''
from pathlib import Path
import sys,time,subprocess,os
root=Path(sys.argv[1]); seed=int(sys.argv[2])
if seed==1:
    deadline=time.monotonic()+10
    while not (root/'child.pid').exists():
        assert time.monotonic()<deadline
        time.sleep(.02)
    sys.exit(5)
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
(root/'child.pid').write_text(str(child.pid))
(root/'parent.pid').write_text(str(os.getpid()))
time.sleep(60)
'''
    with pytest.raises(RuntimeError, match="exit 5"):
        run_seed_jobs({"seeds": [1, 2, 3], "steps": 1024}, tmp_path, 2,
                      lambda seed: [sys.executable, "-c", code, str(tmp_path), str(seed)])
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["phase"] == "error" and not status["active"]
    assert status["pending"] == ["seed3"] and status["exit_codes"]["seed1"] == 5
    assert status["exit_codes"]["seed2"] != 0
    for name in ("parent.pid", "child.pid"):
        stat = Path(f"/proc/{(tmp_path / name).read_text()}/stat")
        assert not stat.exists() or stat.read_text().split(") ", 1)[1][0] == "Z"


def test_zero_exit_does_not_hide_incomplete_budget(tmp_path):
    code = "from pathlib import Path;import sys; p=Path(sys.argv[1]);p.mkdir();(p/'complete.json').write_text('{\"timesteps\":1}')"
    with pytest.raises(RuntimeError, match="budget"):
        run_seed_jobs({"seeds": [1, 2, 3], "steps": 1024}, tmp_path, 1,
                      lambda seed: [sys.executable, "-c", code, str(tmp_path / f"seed{seed}")])
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["phase"] == "error" and status["pending"] == ["seed2", "seed3"]
