"""Audit saved formal weights, all evaluation traces and video frame counts."""
import argparse
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import numpy as np
import torch
from stable_baselines3 import PPO
from ppo_report.assets import ROOT
from ppo_report.formal import validate_config,evaluation_groups
from ppo_report.run import policy_hash,write


def audit(folder):
    """Cross-check stored artifacts rather than accepting a completion flag alone."""
    torch.set_num_threads(1)
    manifest=json.loads((folder/'manifest.json').read_text());config=manifest['config'];validate_config(config,ROOT)
    complete=json.loads((folder/'complete.json').read_text())
    assert complete['steps']==config['total_timesteps'] and not complete['probe'] and complete['early_stop_reason'] is None
    assert manifest['python_prefix'] in ['/home/tz2668/miniconda3/envs/rl-report','/scratch/tz2668/envs/rl-ppo-shhpc','/gpfsnyu/scratch/tz2668/envs/rl-ppo-shhpc'],'Unregistered normal Conda prefix'
    assert manifest.get('resumed_steps',0)==0 and not config.get('resume_from')
    rollout=config['n_envs']*config['ppo']['n_steps']
    diagnostics=[json.loads(x) for x in (folder/'optimizer_updates.jsonl').read_text().splitlines()]
    assert [d['steps'] for d in diagnostics]==list(range(rollout,config['total_timesteps']+1,rollout))
    assert all(all(np.isfinite(v) for v in d['metrics'].values()) for d in diagnostics)
    episodes=[json.loads(x) for x in (folder/'episodes.jsonl').read_text().splitlines()]
    assert episodes and all(e['initial_state_id'] in range(30) for e in episodes)
    assert set(e['initial_state_id'] for e in episodes)==set(range(30))
    ffprobe=shutil.which('ffprobe');assert ffprobe,'Video frame audit requires ffprobe'
    evaluations=[]
    for step in config['evaluation_steps']:
        checkpoint=folder/f'step{step}';ev=json.loads((checkpoint/'evaluation/summary.json').read_text())
        assert ev['complete'] and ev['completed_episodes']==50 and ev['steps']==step
        assert ev['frozen_policy_verified'] and ev['frozen_normalization_verified']
        assert [e['initial_state_id'] for e in ev['episodes']]==list(range(50))
        model=PPO.load(checkpoint/'model.zip',device='cpu')
        assert model.num_timesteps==step and policy_hash(model)==ev['policy_sha256']
        assert sum(p.numel() for p in model.policy.parameters())==793871
        assert model.action_space.shape==(7,) and model.observation_space['state'].shape==(8,)
        assert model.clip_range(1.)==config['ppo']['clip_range']
        for key in ['n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef','vf_coef','max_grad_norm','target_kl']:
            assert getattr(model,key)==config['ppo'][key],key
        assert all(g['lr']==config['ppo']['learning_rate'] for g in model.policy.optimizer.param_groups)
        with (checkpoint/'normalization.pkl').open('rb') as stream:norm=pickle.load(stream)
        assert not norm.norm_reward and set(norm.obs_rms)=={'state'} and norm.obs_rms['state'].mean.shape==(8,)
        for ep in ev['episodes']:
            sid=ep['initial_state_id'];n=ep['steps'];trace=checkpoint/'evaluation'/ep['trace']
            with np.load(trace) as d:
                assert d['actions'].shape==(n,7) and d['state'].shape==(n+1,8)
                assert all(np.isfinite(d[k]).all() for k in d.files)
                assert 1<=n<=400 and len(d['reward'])==n
                assert np.isclose(d['reward'].sum(),ep['return_value'],atol=1e-6)
                base=config['alpha']*np.diff(np.r_[0.,d['progress']])-config['time_cost']
                expected=base.copy()
                if config.get('reach_beta',0.):
                    phi=d['shaping_potential'];assert len(phi)==n+1
                    reach=config['reach_beta']*(config['ppo']['gamma']*phi[1:]-phi[:-1])
                    assert np.allclose(d['base_reward'],base) and np.allclose(d['reach_reward'],reach)
                    if ep['success']:assert phi[-1]==0.
                    expected+=reach
                assert np.allclose(d['reward'],expected,atol=1e-6)
                # These joint thresholds are pinned by the audited LIBERO task source.
                flags=d['q']>0 if config['task']=='close' else d['q']<-.14
                assert bool(flags[-1])==ep['success'] and not flags[:-1].any()
                assert ep['timeout']==(not ep['success']) and (ep['success'] or n==400)
            video=checkpoint/'evaluation'/ep['video']
            info=json.loads(subprocess.check_output([ffprobe,'-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,width,height','-of','json',str(video)],text=True))['streams'][0]
            assert int(info['nb_frames'])==n+1 and info['width']==448 and info['height']==224
        groups=evaluation_groups(ev['episodes'])
        assert groups==ev['groups'] and ev['successes']==groups['all']['successes']
        evaluations.append(dict(steps=step,successes=ev['successes'],episodes=50,mean_return=ev['mean_return'],groups=groups,policy_sha256=ev['policy_sha256'],video_frames_verified=True))
    assert complete['policy_sha256']==evaluations[-1]['policy_sha256']
    result=dict(passed=True,id=config['id'],protocol_sha256=config['protocol_sha256'],training_steps=config['total_timesteps'],optimizer_updates=len(diagnostics),evaluation_episodes=200,video_count=200,checkpoint_count=4,normal_conda_verified=True,training_ids=list(range(30)),evaluations=evaluations)
    write(folder/'artifact_audit.json',result);return result


def main():
    """Audit exactly one completed run, without training or policy evaluation."""
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args()
    print(json.dumps(audit(args.folder)))


if __name__=='__main__':main()
