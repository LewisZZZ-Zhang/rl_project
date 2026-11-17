"""Exercise live scheduler adoption using tiny synthetic subprocess jobs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest


@pytest.mark.parametrize("target_jobs", [3, 4])
def test_live_handoff_keeps_workers_and_completes_queue(tmp_path, target_jobs):
    """Adopt running jobs, add one slot and finish each fake seed once."""
    package = tmp_path / "rl_project"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "train.py").write_text('''import sys,time,json
from pathlib import Path
p=Path(sys.argv[sys.argv.index('--output')+1]);p.mkdir()
time.sleep(0.6)
(p/'complete.json').write_text(json.dumps({'timesteps':1024}))
(p/'final_model.zip').write_bytes(b'synthetic')
(p/'final_vecnormalize.pkl').write_bytes(b'synthetic')
''')
    (package / "run_study.py").write_text('''import sys,time,json,subprocess,fcntl,os
from pathlib import Path
root=Path(sys.argv[sys.argv.index('--runs')+1]);root.mkdir()
lock=(root/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX)
names=[f'{c}_seed{s}' for s in range(101,106) for c in ['A','B']]
count=int(os.environ['FAKE_INITIAL_JOBS'])
active={name:subprocess.Popen([sys.executable,'-m','rl_project.train','--output',str(root/name)]).pid for name in names[:count]}
(root/'status.json').write_text(json.dumps({'active':active,'pending':names[count:],'finished':[],'failed':[],'study_sha256':'synthetic'}))
time.sleep(60)
''')
    study = tmp_path / "study.json"
    study.write_text(json.dumps({"protocol": "v2", "steps": 1024, "envs": 4, "horizon": 250,
                                "eval_every": 1024, "eval_episodes": 10,
                                "seeds": [101, 102, 103, 104, 105],
                                "configurations": [{"name": "A", "learning_rate": 0.0003},
                                                   {"name": "B", "learning_rate": 0.003}]}))
    runs = tmp_path / "runs"
    environment = dict(os.environ, PYTHONPATH=str(tmp_path), FAKE_INITIAL_JOBS=str(target_jobs - 1))
    old = subprocess.Popen([sys.executable, "-m", "rl_project.run_study", str(study), "--runs", str(runs)],
                           cwd=tmp_path, env=environment)
    try:
        deadline = time.monotonic() + 10
        while not (runs / "status.json").exists():
            assert old.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        script = Path(__file__).resolve().parents[1] / "scripts/expand_study_parallelism.py"
        result = subprocess.run([sys.executable, str(script), str(study), "--runs", str(runs),
                                 "--runner-pid", str(old.pid), "--jobs", str(target_jobs)], env=environment, cwd=tmp_path,
                                text=True, capture_output=True, timeout=20)
        assert result.returncode == 0, result.stdout + result.stderr
        status = json.loads((runs / "status.json").read_text())
        assert len(status["finished"]) == len(set(status["finished"])) == 10
        assert status["active"] == {} and status["pending"] == [] and status["failed"] == []
        assert status["jobs"] == target_jobs
        assert len(list(runs.glob("*/complete.json"))) == 10
        assert "ADOPTED_EXIT A_seed101 full_budget_artifacts=True" in result.stdout
    finally:
        if old.poll() is None:
            old.kill()
        old.wait()
