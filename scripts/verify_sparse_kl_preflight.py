"""Verify sparse PPO reloading, probabilities and native reward on real LIBERO."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from stable_baselines3 import PPO
from rl_project.ladder_env import LadderEnv
from rl_project.native_train import training_env
from rl_project.sparse_kl_train import validate_config
from rl_project.paths import ROOT


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def observation_hash(obs):
    h=hashlib.sha256()
    for key in sorted(obs):h.update(key.encode()+obs[key].tobytes())
    return h.hexdigest()


def rollout(env,model,norm,state,mode,seed,zero=False):
    obs,_=env.reset(seed=10000+state,options={'initial_state_id':state})
    torch.manual_seed(910000+seed*100+state)
    rows=[]
    for step in range(250):
        action=np.zeros(7,dtype=np.float32) if zero else model.predict(norm.normalize_obs(obs),deterministic=mode=='deterministic')[0]
        before=observation_hash(obs)
        obs,reward,done,truncated,info=env.step(action)
        if reward!=float(info['is_success']) or bool(done)!=bool(info['is_success']):
            raise ValueError('Sparse transition reward or success termination changed')
        rows.append(dict(step=step+1,observation_sha256=before,action=action.tolist(),reward=float(reward),
                         terminated=bool(done),truncated=bool(truncated),success=bool(info['is_success']),
                         goal_gap=float(info['goal_gap']),next_observation_sha256=observation_hash(obs)))
        if done or truncated:break
    else:raise ValueError('Episode exceeded the native horizon')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True);args=p.parse_args()
    stage=args.stage;target=stage/'verification.json'
    if target.exists():raise FileExistsError(target)
    summary=json.loads((stage/'audit/summary.json').read_text());config=summary['config'];validate_config(config)
    status=json.loads((stage/'status.json').read_text())
    if (status['phase']!='complete' or len(status['completed'])!=6 or any(r['exit_code'] for r in status['completed'])
            or not config['engineering_smoke'] or config['seeds']!=[997,998,999] or config['steps']!=2048):
        raise ValueError('Require the completed engineering experiment')
    output=stage/'verification_trajectories';output.mkdir(exist_ok=False)
    result=dict(engineering_only=True,verification_source_sha256=sha(Path(__file__)),models=[],repeated_episodes=0)
    torch.set_num_threads(1)
    capture_env=LadderEnv('open_drawer','train',250,True)
    try:observations=[capture_env.reset(seed=997+i,options={'initial_state_id':i})[0] for i in range(4)]
    finally:capture_env.close()
    dataset={k:np.stack([o[k] for o in observations]) for k in observations[0]}
    np.savez_compressed(stage/'training_observations.npz',**dataset)
    result['training_capture_sha256']=sha(stage/'training_observations.npz')
    for seed in config['seeds']:
        run=stage/'runs'/f'seed{seed}';digest=sha(run/'final_model.zip')
        with (run/'final_vecnormalize.pkl').open('rb') as stream:norm=pickle.load(stream)
        norm.training=False;norm.norm_reward=False
        count_before=float(norm.obs_rms['state'].count)
        expected=next(r for r in summary['seeds'] if r['seed']==seed)
        if digest!=expected['checkpoint_sha256']['final_model.zip']:raise ValueError('Model differs from audit')
        # Reload separately for every repeat; no learning or statistics updates.
        for mode in ('deterministic','sampled'):
            for repeat in range(2):
                model=PPO.load(run/'final_model.zip',device='cuda')
                env=LadderEnv('open_drawer','validation',config['horizon'],True)
                try:
                    for initial in config['eval_state_ids']:
                        rows=rollout(env,model,norm,initial,mode,seed)
                        name=f'seed{seed}_{mode}_state{initial}'
                        payload=json.dumps(rows,sort_keys=True).encode()
                        path=output/f'{name}_repeat{repeat}.json';path.write_bytes(payload)
                        if repeat and payload!=(output/f'{name}_repeat0.json').read_bytes():
                            raise ValueError('Independent model/environment reload changed trajectory')
                        if repeat:result['repeated_episodes']+=1
                finally:env.close()
        model=PPO.load(run/'final_model.zip',device='cuda')
        features=model.policy.obs_to_tensor(norm.normalize_obs(dataset))[0]
        torch.manual_seed(910000+seed)
        model.policy.set_training_mode(False)
        with torch.no_grad():
            actions,_,lp=model.policy(features)
            expanded={k:v.repeat((64,)+(1,)*(v.ndim-1)) for k,v in features.items()}
            model.policy.set_training_mode(True)
            _,lp2,_=model.policy.evaluate_actions(expanded,actions.repeat(64,1))
            delta=lp2-lp.repeat(64);kl=float((torch.expm1(delta)-delta).mean())
        parameters=sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
        if not np.isfinite(kl) or abs(kl)>=1e-4 or parameters!=997711 or model.use_sde or model.target_kl!=.02:
            raise ValueError('Probability or architecture check failed')
        if float(norm.obs_rms['state'].count)!=count_before or sha(run/'final_model.zip')!=digest:
            raise ValueError('Frozen model or normalization changed')
        result['models'].append(dict(seed=seed,model_sha256=digest,normalization_sha256=sha(run/'final_vecnormalize.pkl'),
            norm_observation_count=count_before,trainable_parameters=parameters,frozen_logprob_approx_kl_4_to_256=kl))
    # A previously trained shaped policy is only a fixed action source for reward semantics.
    # It is never used to initialize or score the new learner.
    formal=json.loads((ROOT/'configs/native-5090/sparse-kl-drawer/formal.json').read_text())
    control=ROOT/formal['control_runs']/'seed601'
    with (control/'final_vecnormalize.pkl').open('rb') as stream:norm=pickle.load(stream)
    norm.training=False;norm.norm_reward=False;model=PPO.load(control/'final_model.zip',device='cuda')
    env=training_env(formal,str(stage/'reward_semantics'))
    semantics=[]
    try:
        for initial in range(4):
            rows=rollout(env,model,norm,initial,'deterministic',601)
            (output/f'reward_control_state{initial}.json').write_text(json.dumps(rows,sort_keys=True))
            semantics.append(dict(initial_state_id=initial,steps=len(rows),success=rows[-1]['success'],total_reward=sum(r['reward'] for r in rows)))
        timeout=rollout(env,model,norm,0,'deterministic',601,zero=True)
        (output/'reward_zero_action_timeout.json').write_text(json.dumps(timeout,sort_keys=True))
    finally:env.close()
    if (not any(r['success'] for r in semantics) or len(timeout)!=250 or timeout[-1]['terminated']
            or not timeout[-1]['truncated'] or any(r['reward'] for r in timeout)):
        raise ValueError('Need real native success and zero-reward physical timeout')
    result['native_reward_semantics']=dict(control_model_sha256=sha(control/'final_model.zip'),
        training_states=semantics,zero_action_timeout_steps=len(timeout),no_optimizer_updates=True)
    result['trajectory_sha256']={p.name:sha(p) for p in sorted(output.glob('*.json'))}
    if result['repeated_episodes']!=60:raise ValueError('Incomplete repeated coverage')
    result['passed']=True;target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='trajectory_sha256'},indent=2))


if __name__=='__main__':main()
