"""Run the M30 gate, both official50 BC baselines, PPO and final videos in order."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from rl_project.paths import ROOT


def write(path, data):
    """Atomically publish stage status without presenting partial scores as final."""
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(path)


def check_gate(out):
    """Verify widened heads, frozen normalization and actual critic gradient isolation."""
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from rl_project.frozen_bc_inputs import Raw224SpaceEnv
    from train_official_bc import load_data
    from rl_project.bc_initialize import tensor_data
    model=PPO.load(out/'engineering/final_model.zip',device='cuda')
    assert model.policy.net_arch==dict(pi=[256,256],vf=[256,256])
    norm=VecNormalize.load(out/'initial/bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]))
    reference=VecNormalize.load(ROOT/'outputs/official_bc_shared_rl224_seed901/bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]))
    try:
        for field in ('mean','var','count'):
            assert np.array_equal(getattr(norm.obs_rms['state'],field),getattr(reference.obs_rms['state'],field))
        data,_=load_data();data={k:v[:8] for k,v in data.items()}
        obs,actions=tensor_data(data,norm,model.device)
        model.policy.optimizer.zero_grad(set_to_none=True)
        values,_,_=model.policy.evaluate_actions(obs,actions)
        values.sum().backward()
        assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in model.policy.features_extractor.parameters())
        assert any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in model.policy.value_net.parameters())
        model.policy.optimizer.zero_grad(set_to_none=True)
        _,logp,_=model.policy.evaluate_actions(obs,actions)
        (-logp.mean()).backward()
        assert any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in model.policy.features_extractor.parameters())
        gate=dict(passed=True,net_arch=model.policy.net_arch,normalization_equal_to_M29=True,
                  critic_gradient_isolated=True,actor_gradient_reaches_projections=True)
        write(out/'engineering/gate.json',gate)
    finally:
        norm.close();reference.close()


def main():
    """Complete fixed-budget stages, aborting on the first failed subprocess."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    initial=out/'initial';old_initial=ROOT/'outputs/official_bc_shared_rl224_seed901'
    initialization=json.loads((initial/'training.json').read_text())
    assert initialization['complete'] and not initialization['engineering_only']
    assert initialization['gradient_steps']==10000 and initialization['training_samples']==5584
    runner=ROOT/'scripts/run_capacity_pilot.py'
    stages=[
        ('ppo_gate',['train','--output',str(out/'engineering'),'--initial',str(initial),'--smoke']),
        ('baseline_bc_official50',['evaluate-initial','--output',str(out/'baseline_bc'),'--initial',str(old_initial)]),
        ('capacity_bc_official50',['evaluate-initial','--output',str(out/'capacity_bc'),'--initial',str(initial)]),
        ('capacity_ppo',['train','--output',str(out/'ppo'),'--initial',str(initial)]),
        ('final_official50',['evaluate-final','--output',str(out/'ppo')]),
        ('midpoint_videos',['evaluate-midpoint','--output',str(out/'ppo')]),
    ]
    state=dict(complete=False,started_at=time.time(),completed_stages=[],current_stage=None,error=None)
    try:
        for name,args in stages:
            state['current_stage']=name;write(out/'pipeline.json',state)
            with (out/(name+'.log')).open('xb') as log:
                subprocess.run([sys.executable,str(runner),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            if name=='ppo_gate':check_gate(out)
            state['completed_stages'].append(name)
        summaries={}
        paths={'baseline_bc':out/'baseline_bc/evaluation_official50/summary.json',
               'capacity_bc':out/'capacity_bc/evaluation_official50/summary.json',
               'capacity_ppo':out/'ppo/evaluation_official50/summary.json',
               'baseline_ppo':ROOT/'outputs/reward_ablation_official50_shhpc_seed901_v1/vfe/evaluation_official50/summary.json'}
        for key,path in paths.items():
            d=json.loads(path.read_text())
            assert d['complete'] and d['completed_episodes']==50
            summaries[key]=dict(successes=d['successes'],episodes=50,success_rate=d['success_rate'],source=str(path.relative_to(ROOT)))
        result=dict(complete=True,method=30,control=29,seed=901,groups=summaries,
                    scope='same data and BC/PPO budgets; fresh BC initializations differ; official50 includes training states',
                    ppo_improvement=summaries['capacity_ppo']['success_rate']-summaries['capacity_bc']['success_rate'],
                    control_ppo_improvement=summaries['baseline_ppo']['success_rate']-summaries['baseline_bc']['success_rate'])
        write(out/'results.json',result)
        archive=ROOT/'doc/results/architecture_capacity';write(archive/'results.json',result)
        rows='\n'.join(f"| {key} | {d['successes']}/50 |" for key,d in summaries.items())
        (archive/'RESULTS.md').write_text('# M30：PPO的MLP容量对照\n\n| 模型 | 官方成功 |\n|---|---:|\n'+rows+'\n\n同一放碗任务、单训练seed；官方50初态含训练初态。BC分别按相同数据与监督预算拟合，初始化模型不同，不能把全部最终差异解释为RL收益。\n')
        state.update(complete=True,current_stage='complete',finished_at=time.time())
    except BaseException as exc:
        state['error']=repr(exc)
        raise
    finally:
        write(out/'pipeline.json',state)


if __name__=='__main__':
    main()
