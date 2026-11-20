"""Verify curriculum PPO models, original-state replays and teacher accounting."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from stable_baselines3 import PPO
from rl_project.paths import ROOT
from rl_project.curriculum_train import validate_config
from rl_project.curriculum_audit import audit_curriculum_run
from rl_project.ladder_env import LadderEnv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True)
    args=parser.parse_args();stage=args.stage
    target=stage/'verification.json'
    if target.exists():raise FileExistsError(target)
    status=json.loads((stage/'status.json').read_text())
    summary=json.loads((stage/'audit/summary.json').read_text())
    config=summary['config'];validate_config(config)
    if (not config['engineering_smoke'] or config['seeds']!=[997,998,999] or config['steps']!=2048
            or status['phase']!='complete' or status['active_pid'] is not None
            or len(status['completed'])!=6 or any(r['exit_code'] for r in status['completed'])):
        raise ValueError('Require completed three-seed curriculum engineering stage')
    hashes={str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in summary['seeds']}
    result=dict(engineering_only=True,models=[],verification_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for mode in ('deterministic','sampled'):
        first,second=stage/f'diagnosis_{mode}',stage/f'diagnosis_{mode}_repeat'
        paths=sorted(first.glob('*_trajectory.json'))
        if len(paths)!=30 or {p.name for p in paths}!={p.name for p in second.glob('*_trajectory.json')}:
            raise ValueError('Missing independently repeated trajectories')
        if any(p.read_bytes()!=(second/p.name).read_bytes() for p in paths):
            raise ValueError('Repeated trajectory differs')
        data=json.loads((first/'summary.json').read_text())
        if ((first/'summary.json').read_bytes()!=(second/'summary.json').read_bytes()
                or data['action_mode']!=mode or data['model_sha256']!=hashes or data['config']!=config
                or {(r['seed'],r['initial_state_id']) for r in data['episodes']}
                   !={(s,i) for s in config['seeds'] for i in config['eval_state_ids']}):
            raise ValueError('Repeated diagnosis identity or coverage differs')
        result[mode+'_repeat_exact']=True
    torch.set_num_threads(1)
    env=LadderEnv('place_bowl','train',250,True)
    observations=[]
    try:
        for state in range(4):
            obs,_=env.reset(seed=997+state,options={'initial_state_id':state})
            observations.append(obs)
    finally:env.close()
    dataset={key:np.stack([row[key] for row in observations]) for key in observations[0]}
    capture=stage/'training_observations.npz'
    np.savez_compressed(capture,**dataset)
    result['training_capture_sha256']=hashlib.sha256(capture.read_bytes()).hexdigest()
    for seed in config['seeds']:
        run=stage/'runs'/f'seed{seed}'
        accounting=audit_curriculum_run(run,config,seed)
        # Trusted checkpoint produced by this local engineering job.
        with (run/'final_vecnormalize.pkl').open('rb') as stream:norm=pickle.load(stream)
        if any(norm.observation_space[c].shape!=(3,84,84) for c in ('agentview','wrist')):
            raise ValueError('Checkpoint normalization does not carry 84-pixel images')
        norm.training=False;norm.norm_reward=False
        features=norm.normalize_obs(dataset)
        model=PPO.load(run/'final_model.zip',device='cuda')
        model.policy.set_training_mode(False);tensors=model.policy.obs_to_tensor(features)[0]
        torch.manual_seed(910000+seed)
        with torch.no_grad():
            actions,_,logprob=model.policy(tensors)
            expanded={k:v.repeat((64,)+(1,)*(v.ndim-1)) for k,v in tensors.items()}
            model.policy.set_training_mode(True)
            _,recomputed,_=model.policy.evaluate_actions(expanded,actions.repeat(64,1))
            delta=recomputed-logprob.repeat(64)
            kl=float((torch.expm1(delta)-delta).mean())
        if not np.isfinite(kl) or abs(kl)>=1e-4:
            raise ValueError('Frozen model probability recalculation failed')
        parameters=sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
        if parameters!=997711 or model.use_sde or model.target_kl!=.02:
            raise ValueError('Unexpected CNN policy or PPO parameters')
        digest=hashlib.sha256((run/'final_model.zip').read_bytes()).hexdigest()
        if digest!=hashes[str(seed)]:raise ValueError('Model changed after original audit')
        result['models'].append(dict(seed=seed,model_sha256=digest,raw_camera_shape=[3,84,84],
            training_initialization=accounting,
            trainable_policy_parameters=parameters,frozen_logprob_approx_kl_4_to_256=kl,
            max_abs_logprob_difference=float(delta.abs().max())))
    result['passed']=True
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
