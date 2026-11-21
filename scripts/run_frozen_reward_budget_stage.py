"""Run the prespecified seeds of a frozen-vision sparse-reward budget experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from rl_project.paths import ROOT
from rl_project.frozen_reward_budget_train import validate_config
from rl_project.frozen_bc_inputs import sha,read,require


def main():
    """Launch every planned seed, record actual process identities and retain all exits."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--config',type=Path,required=True);args=ap.parse_args()
    config=args.config.resolve();cfg=read(config);validate_config(cfg)
    if not cfg['engineering_smoke']:
        from rl_project.frozen_reward_budget_gate import require_formal_gate
        require_formal_gate(cfg)
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Require clean committed protocol')
    args.output.mkdir(parents=True,exist_ok=False);runs=args.output/'runs';runs.mkdir()
    state=dict(phase='running',coordinator_pid=os.getpid(),started_at=time.time(),jobs=[],
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),config_sha256=sha(config),
        note='Fixed-budget extension study; engineering stages are excluded from formal scores')
    def record():
        """Atomically persist coordinator and child-process status."""
        p=args.output/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(args.output/'status.json')
    record();children=[]
    try:
        for seed in cfg['seeds']:
            log=(args.output/f'seed{seed}.log').open('x');command=[sys.executable,'-m','rl_project.frozen_reward_budget_train','--config',str(config),'--seed',str(seed),'--output',str((runs/f'seed{seed}').resolve())]
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            proc=Path('/proc')/str(child.pid);state['jobs'].append(dict(seed=seed,pid=child.pid,start_ticks=int((proc/'stat').read_text().rsplit(')',1)[1].split()[19]),command=command,exit_code=None))
            children.append((child,log));record()
        for row,(child,log) in zip(state['jobs'],children):
            row['exit_code']=child.wait();log.close();record()
        require(all(r['exit_code']==0 for r in state['jobs']),'Formal training failed; preserve all jobs and outputs')
        for seed in cfg['seeds']:require(read(runs/f'seed{seed}'/'complete.json')['timesteps']==cfg['steps'],'Missing completed formal seed')
        state.update(phase='complete',ended_at=time.time());record()
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()
