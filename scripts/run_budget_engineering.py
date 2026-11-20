"""Verify doubled-budget prefix equivalence, repeated replays and matched BC controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from rl_project.paths import ROOT
from rl_project.budget_train import validate_config
from rl_project.bc_lr_train import read,digest,require


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    config_path=ROOT/'configs/native-5090/auxiliary-bc-budget/smoke.json';cfg=read(config_path);validate_config(cfg)
    require(cfg['engineering_smoke'] and not subprocess.check_output(['git','status','--porcelain']).strip(),'Freeze engineering source')
    args.output.mkdir(parents=True,exist_ok=False)
    stage=args.output/'stage';checks=args.output/'checks';control=args.output/'continued_bc'
    commands=[
        [sys.executable,'scripts/run_kl_experiment.py','--config',str(config_path),'--output',str(stage)],
        [sys.executable,'scripts/verify_budget_prefix.py','--stage',str(stage),'--output',str(args.output/'prefix_checks')],
        [sys.executable,'scripts/verify_budget_preflight.py','--stage',str(stage),'--output',str(checks)],
        [sys.executable,'scripts/build_bc_demo.py','--stage',str(stage),
            '--bc-deterministic',str(checks/'bc_deterministic_repeat0/replay'),
            '--bc-sampled',str(checks/'bc_sampled_repeat0/replay')],
        [sys.executable,'scripts/run_budget_bc_controls.py','--stage',str(stage),'--output',str(control)],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(control),'--output',str(control/'diagnosis_deterministic')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(control),'--output',str(control/'diagnosis_sampled'),'--sampled'],
    ]
    status=dict(phase='running',coordinator_pid=os.getpid(),started_at=time.time(),completed=[],
        config_sha256=digest(config_path),runner_sha256=digest(Path(__file__)),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    path=args.output/'status.json'
    def record():
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(path)
    record()
    try:
        for index,command in enumerate(commands):
            with (args.output/f'phase_{index}.log').open('x') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
                status.update(command_index=index,active_pid=child.pid,command=command);record();code=child.wait()
            require(code==0,f'Engineering phase {index} failed; evidence retained')
            status['completed'].append(dict(command=command,exit_code=code));record()
        status.update(phase='complete',active_pid=None,ended_at=time.time());record()
    except BaseException as error:status.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()
