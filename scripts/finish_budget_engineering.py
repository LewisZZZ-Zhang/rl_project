"""Finish engineering gates with repeated BC-continuation replays and fixed videos."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,digest,require
from rl_project.bc_initialize import ObservationSpaceEnv,load_data,tensor_data


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    campaign=read(args.campaign/'status.json')
    require(campaign['phase']=='complete' and len(campaign['completed'])==7
        and all(r['exit_code']==0 for r in campaign['completed']), 'Require complete nonzero engineering campaign')
    stage=args.campaign/'stage';control=args.campaign/'continued_bc';checks=args.campaign/'checks'
    cfg=read(stage/'audit/summary.json')['config'];require(cfg['engineering_smoke'],'Engineering only')
    args.output.mkdir(parents=True,exist_ok=False)
    seed=cfg['seeds'][0]
    commands=[
        [sys.executable,'scripts/compare_budget_bc.py','--stage',str(stage),'--continued',str(control),'--output',str(args.output/'comparison')],
        [sys.executable,'scripts/replay_ladder.py','--run',str(control/'runs'/f'seed{seed}'),'--output',str(control/'replay'),'--video'],
        [sys.executable,'scripts/replay_ladder.py','--run',str(control/'runs'/f'seed{seed}'),'--output',str(control/'replay_sampled'),'--video','--action-seed','20261119'],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(control),'--output',str(control/'diagnosis_deterministic_repeat')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(control),'--output',str(control/'diagnosis_sampled_repeat'),'--sampled'],
        [sys.executable,'scripts/build_budget_demo.py','--stage',str(stage),'--continued',str(control),
            '--bc-deterministic',str(checks/'bc_deterministic_repeat0/replay'),'--output',str(args.output/'demo')],
    ]
    status=dict(phase='running',pid=os.getpid(),started_at=time.time(),completed=[],source_sha256=digest(Path(__file__)))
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
            require(code==0,f'Engineering completion phase {index} failed; evidence retained')
            status['completed'].append(dict(command=command,exit_code=code));record()
        pairs=[]
        for mode in ('deterministic','sampled'):
            left=control/f'diagnosis_{mode}';right=control/f'diagnosis_{mode}_repeat'
            files=list(left.glob('*_trajectory.json'))
            require(len(files)==30 and {p.name for p in files}=={p.name for p in right.glob('*_trajectory.json')}, 'Missing continuation repeat coverage')
            require((left/'summary.json').read_bytes()==(right/'summary.json').read_bytes(),'Continuation replay summary changed')
            for p in files:require(p.read_bytes()==(right/p.name).read_bytes(),'Continuation replay trajectory changed')
            pairs.append(dict(mode=mode,episodes=30,summary_sha256=digest(left/'summary.json'),
                trajectory_sha256={p.name:digest(p) for p in sorted(files)}))
        torch.set_num_threads(1)
        raw=load_data(ROOT/cfg['bc_initialization']['dataset_root'],[0]);raw={k:v[:4] for k,v in raw.items()}
        models=[]
        for seed in cfg['seeds']:
            run=control/'runs'/f'seed{seed}';model=PPO.load(run/'final_model.zip',device='cuda')
            norm=VecNormalize.load(run/'final_vecnormalize.pkl',DummyVecEnv([ObservationSpaceEnv]));norm.training=False
            try:
                obs,_=tensor_data(raw,norm,model.device)
                with torch.no_grad():
                    dist=model.policy.get_distribution(obs);actions=dist.distribution.mean;old=dist.log_prob(actions)
                    new=model.policy.get_distribution({k:v.repeat(64,*([1]*(v.ndim-1))) for k,v in obs.items()}).log_prob(actions.repeat(64,1))[:4]
                    delta=new-old;kl=float((torch.exp(delta)-1-delta).mean())
                require(np.isfinite(kl) and abs(kl)<1e-4,'Continued BC batch probability mismatch')
                models.append(dict(seed=seed,model_sha256=digest(run/'final_model.zip'),normalization_sha256=digest(run/'final_vecnormalize.pkl'),
                    frozen_logprob_approx_kl_4_to_256=kl))
            finally:norm.close()
        result=dict(passed=True,engineering_only=True,continued_bc_repeated_episodes=120,continued_bc_exact_pairs=60,
            prior_bc_ppo_repeated_episodes=240,total_repeated_policy_episodes=360,total_exact_pairs=180,
            continued_bc_models=models,continued_bc_repeats=pairs,
            original_verification_sha256=digest(checks/'verification.json'),comparison_sha256=digest(args.output/'comparison/summary.json'),
            source_sha256=digest(Path(__file__)),new_initialization_updates=0,engineering_ppo_transitions=12288)
        (args.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
        status.update(phase='complete',active_pid=None,ended_at=time.time());record()
    except BaseException as error:status.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()
