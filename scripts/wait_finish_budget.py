"""Wait for the exact engineering coordinator, then run the independent final gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/lewis/miniconda3/envs/rl-ppo-5090/bin/python'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--launch',type=Path,required=True)
    parser.add_argument('--status',type=Path,required=True);args=parser.parse_args()
    if args.output.exists() or args.status.exists():raise FileExistsError('Refuse duplicate finishing job')
    source=read(args.launch);pid=source['pid'];proc=Path(f'/proc/{pid}')
    dependencies=[ROOT/p for p in ('scripts/finish_budget_engineering.py','scripts/compare_budget_bc.py','scripts/build_budget_demo.py',
        'scripts/run_budget_bc_controls.py','scripts/continue_budget_bc_control.py','scripts/diagnose_bowl_policy.py',
        'scripts/replay_ladder.py','scripts/build_drawer_demo.py','configs/native-5090/auxiliary-bc-budget/smoke.json')]
    dependencies+=list((ROOT/'src/rl_project').glob('*.py'))
    dependencies.append(ROOT/'scripts/archive_budget_preflight.py')
    hashes={str(p):sha(p) for p in dependencies}
    state=dict(phase='waiting',pid=os.getpid(),watched_pid=pid,watched_start_ticks=source['proc_start_ticks'],
        started_at=time.time(),dependencies_sha256=hashes,source_sha256=sha(Path(__file__)))
    def record():
        tmp=args.status.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(args.status)
    record()
    try:
        if proc.exists():
            if proc.joinpath('stat').read_text().split()[21]!=str(source['proc_start_ticks']):raise ValueError('Coordinator PID was reused')
            command=proc.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode()
            if 'scripts/run_budget_engineering.py' not in command:raise ValueError('Unexpected watched command')
            fd=os.pidfd_open(pid)
            try:select.select([fd],[],[])
            finally:os.close(fd)
        campaign=read(args.campaign/'status.json')
        if campaign['phase']!='complete' or len(campaign['completed'])!=7 or any(x['exit_code'] for x in campaign['completed']):
            raise ValueError('Original engineering campaign did not complete successfully')
        if any(sha(Path(p))!=digest for p,digest in hashes.items()):raise ValueError('Frozen gate dependency changed while waiting')
        command=[PYTHON,'scripts/finish_budget_engineering.py','--campaign',str(args.campaign),'--output',str(args.output)]
        with args.status.with_suffix('.log').open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
            state.update(phase='running',active_pid=child.pid,command=command);record();code=child.wait()
        if code:raise RuntimeError(f'Additional engineering gates failed with {code}; evidence retained')
        if read(args.output/'status.json')['phase']!='complete' or not read(args.output/'verification.json')['passed']:
            raise ValueError('Missing completed independent gates')
        command=[PYTHON,'scripts/archive_budget_preflight.py','--campaign',str(args.campaign),'--finish',str(args.output)]
        with args.status.with_suffix('.archive.log').open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            state.update(phase='archiving',active_pid=child.pid,command=command);record();code=child.wait()
        if code:raise RuntimeError('Independent budget engineering archive failed; retain evidence')
        state.update(phase='complete',active_pid=None,ended_at=time.time());record()
    except BaseException as error:state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()
