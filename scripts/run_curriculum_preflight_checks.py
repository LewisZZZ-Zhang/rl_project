"""Independently repeat all original-state engineering model diagnoses."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True);args=p.parse_args()
    stage=args.stage;status=json.loads((stage/'status.json').read_text())
    if status['phase']!='complete' or any(r['exit_code'] for r in status['completed']):
        raise ValueError('Wait for the existing training and replay stage to complete')
    target=stage/'verification_status.json'
    if target.exists():raise FileExistsError(target)
    state=dict(coordinator_pid=os.getpid(),phase='running',started_at=time.time(),completed=[])
    def record():
        temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(target)
    commands=[]
    for mode in ('deterministic','sampled'):
        for repeat in (False,True):
            output=stage/f"diagnosis_{mode}{'_repeat' if repeat else ''}"
            commands.append([sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(stage),'--output',str(output)]+(['--sampled'] if mode=='sampled' else []))
    commands.append([sys.executable,'scripts/verify_curriculum_preflight.py','--stage',str(stage)])
    record()
    try:
        for index,command in enumerate(commands):
            with (stage/f'verification_{index}.log').open('x') as stream:
                child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
                state.update(command_index=index,command=command,active_pid=child.pid);record()
                code=child.wait()
            state['completed'].append(dict(command=command,exit_code=code));record()
            if code:raise RuntimeError(f'Check {index} failed: {code}; retain evidence')
        state.update(phase='complete',active_pid=None,ended_at=time.time());record()
    except BaseException as error:
        state.update(phase='error',error=str(error));record();raise


if __name__=='__main__':main()
