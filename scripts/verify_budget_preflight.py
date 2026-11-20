"""Repeat every doubled-budget engineering policy and its unchanged BC initializer."""
import argparse
import hashlib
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
from rl_project.bc_initialize import ObservationSpaceEnv,load_data,tensor_data
from rl_project.bc_audit import audit_bc_run
from rl_project.paths import ROOT


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    summary=json.loads((args.stage/'audit/summary.json').read_text());cfg=summary['config']
    status=json.loads((args.stage/'status.json').read_text())
    if (not cfg['engineering_smoke'] or cfg['steps']!=4096 or cfg['horizon']!=250 or cfg['seeds']!=[997,998,999]
            or status['phase']!='complete' or len(status['completed'])!=8 or any(r['exit_code'] for r in status['completed'])):
        raise ValueError('Require completed real BC+PPO engineering stage')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    state=dict(phase='running',pid=os.getpid(),started_at=time.time(),completed=[])
    def record():
        tmp=args.output/'status.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(args.output/'status.json')
    record();pairs=[]
    try:
        for kind in ('bc','ppo'):
            for mode in ('deterministic','sampled'):
                children=[]
                for repeat in (0,1):
                    name=f'{kind}_{mode}_repeat{repeat}';out=args.output/name
                    script='scripts/replay_bc_initialization.py' if kind=='bc' else 'scripts/diagnose_bowl_policy.py'
                    command=[sys.executable,script,'--stage',str(args.stage),'--output',str(out)]
                    if mode=='sampled':command.append('--sampled')
                    if kind=='bc' and repeat==0:command.append('--video')
                    log=(args.output/f'{name}.log').open('x')
                    child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
                    children.append((child,log,name,command))
                state['active']=[dict(pid=p.pid,name=name,command=command) for p,_,name,command in children];record()
                failures=[]
                for child,log,name,command in children:
                    code=child.wait();log.close();state['completed'].append(dict(name=name,exit_code=code));record()
                    if code:failures.append((name,code))
                state['active']=[];record()
                if failures:raise RuntimeError(f'Repeated diagnostics failed: {failures}; retain all evidence')
                a=args.output/f'{kind}_{mode}_repeat0';b=args.output/f'{kind}_{mode}_repeat1'
                files=list(a.glob('*_trajectory.json'))
                if len(files)!=30 or {p.name for p in files}!={p.name for p in b.glob('*_trajectory.json')}:
                    raise ValueError('Incomplete repeated coverage')
                for p in files:
                    if p.read_bytes()!=(b/p.name).read_bytes():raise ValueError('Independent policy trajectory differs')
                if (a/'summary.json').read_bytes()!=(b/'summary.json').read_bytes():raise ValueError('Repeated diagnostic summary differs')
                pairs.append(dict(kind=kind,mode=mode,episodes=30,summary_sha256=sha(a/'summary.json'),
                                  trajectory_sha256={p.name:sha(p) for p in sorted(files)}))
        raw=load_data(ROOT/cfg['bc_initialization']['dataset_root'],[0]);raw={k:v[:4] for k,v in raw.items()}
        models=[]
        for seed in cfg['seeds']:
            run=args.stage/'runs'/f'seed{seed}';audit=audit_bc_run(run,cfg,seed)
            for prefix in ('bc','final'):
                model=PPO.load(run/f'{prefix}_model.zip',device='cuda')
                norm=VecNormalize.load(run/f'{prefix}_vecnormalize.pkl',DummyVecEnv([ObservationSpaceEnv]));norm.training=False
                try:
                    obs,_=tensor_data(raw,norm,model.device)
                    with torch.no_grad():
                        distribution=model.policy.get_distribution(obs);action=distribution.distribution.mean
                        old=distribution.log_prob(action)
                        new=model.policy.get_distribution({k:v.repeat(64,*([1]*(v.ndim-1))) for k,v in obs.items()}).log_prob(action.repeat(64,1))[:4]
                        delta=new-old;kl=float((torch.exp(delta)-1-delta).mean())
                    if not np.isfinite(kl) or abs(kl)>=1e-4:raise ValueError('Batch probability mismatch')
                    models.append(dict(seed=seed,checkpoint=prefix,model_sha256=sha(run/f'{prefix}_model.zip'),
                        normalization_sha256=sha(run/f'{prefix}_vecnormalize.pkl'),frozen_logprob_approx_kl_4_to_256=kl,bc_accounting=audit))
                finally:norm.close()
        result=dict(passed=True,engineering_only=True,repeated_policy_episodes=240,exact_pairs=120,groups=pairs,models=models,
            stage_summary_sha256=sha(args.stage/'audit/summary.json'),source_sha256=sha(Path(__file__)),
            replay_bc_source_sha256=sha(ROOT/'scripts/replay_bc_initialization.py'),diagnostic_source_sha256=sha(ROOT/'scripts/diagnose_bowl_policy.py'))
        (args.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
        state.update(phase='complete',active=[],ended_at=time.time());record();print(json.dumps(dict(passed=True,exact_pairs=120,models=len(models))))
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()
