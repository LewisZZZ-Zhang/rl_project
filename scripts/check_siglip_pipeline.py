"""Engineering gates for frozen features, timeout bootstrapping and PPO reload."""
import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from rl_project.ladder_env import LadderEnv
from rl_project.paths import ROOT
from rl_project.siglip_features import FrozenSiglip, SiglipProjection, SiglipVectorObservations


def weight_hash(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode()+b'\0'+value.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


class OneStepTimeout(gym.Env):
    """Explicit synthetic timeout fixture, never counted as a LIBERO result."""
    def __init__(self,frames):
        self.frames=frames
        self.action_space=gym.spaces.Box(-1.,1.,(7,),np.float32)
        self.observation_space=gym.spaces.Dict(state=gym.spaces.Box(-np.inf,np.inf,(8,),np.float32),
            agentview=gym.spaces.Box(0,255,(3,84,84),np.uint8),wrist=gym.spaces.Box(0,255,(3,84,84),np.uint8))
    def observation(self,terminal):
        return dict(state=np.full(8,float(terminal),np.float32),agentview=self.frames[0].copy(),wrist=self.frames[1].copy())
    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        return self.observation(False),{}
    def step(self,action):
        return self.observation(True),0.,False,True,{}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--precision',choices=['float32','bfloat16'],default='bfloat16')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    encoder=FrozenSiglip(ROOT,ROOT/'outputs/siglip/assets.json',args.precision)
    before_hash=weight_hash(encoder.model)
    env=LadderEnv('place_bowl','validation',250,True);frames=[]
    try:
        obs,_=env.reset(seed=10000,options={'initial_state_id':30})
        for _ in range(4):
            frames.extend([obs['agentview'].copy(),obs['wrist'].copy()])
            obs,_,_,_,_=env.step(np.zeros(7,np.float32))
    finally:
        env.close()
    frames=np.stack(frames);batch=encoder.encode_images(frames)
    singles=np.concatenate([encoder.encode_images(frame[None]) for frame in frames])
    reverse=encoder.encode_images(frames[::-1].copy())[::-1]
    differences=dict(single_max_abs=float(np.max(np.abs(batch-singles))),reordered_max_abs=float(np.max(np.abs(batch-reverse))))
    result=dict(engineering_only=True,precision=args.precision,batch_size=8,feature_differences=differences)
    if max(differences.values())>1e-6:
        (args.output/'failure.json').write_text(json.dumps(result,indent=2)+'\n')
        raise ValueError('Fixed-batch features differ across evaluation size or ordering')
    raw=DummyVecEnv([lambda:OneStepTimeout(frames[:2]),lambda:OneStepTimeout(frames[2:4])])
    norm=VecNormalize(raw,norm_reward=False,norm_obs_keys=['state'])
    wrapped=SiglipVectorObservations(norm,encoder)
    try:
        obs=wrapped.reset();current,rewards,dones,infos=wrapped.step(np.zeros((2,7),np.float32))
        assert dones.all() and all(info['TimeLimit.truncated'] for info in infos)
        for i,info in enumerate(infos):
            terminal=info['terminal_observation']
            assert terminal['agentview'].shape==(3072,) and terminal['wrist'].shape==(3072,)
            assert np.all(current['state'][i]==0) and np.all(terminal['state']==10)
            assert np.array_equal(terminal['agentview'],batch[2*i])
        model=PPO('MultiInputPolicy',wrapped,seed=997,device='cuda',n_steps=256,batch_size=256,n_epochs=10,
            learning_rate=.0003,target_kl=.02,policy_kwargs=dict(features_extractor_class=SiglipProjection,
            net_arch=dict(pi=[64,64],vf=[64,64])),verbose=0)
        assert model.get_vec_normalize_env() is norm
        assert weight_hash(encoder.model)==before_hash
        policy_before=weight_hash(model.policy)
        model.learn(512)
        assert weight_hash(encoder.model)==before_hash and weight_hash(model.policy)!=policy_before
        obs=wrapped.reset()
        predicted,_=model.predict(obs,deterministic=True)
        model.save(args.output/'model');norm.save(args.output/'vecnormalize.pkl')
        loaded=PPO.load(args.output/'model.zip',device='cuda')
        restored_norm=VecNormalize.load(args.output/'vecnormalize.pkl',
            DummyVecEnv([lambda:OneStepTimeout(frames[:2]),lambda:OneStepTimeout(frames[2:4])]))
        restored_norm.training=False
        restored_norm.norm_reward=False
        restored=SiglipVectorObservations(restored_norm,encoder)
        try:
            restored_obs=restored.reset()
            for key in obs:
                assert np.array_equal(obs[key],restored_obs[key])
            again,_=loaded.predict(restored_obs,deterministic=True)
        finally:
            restored.close()
        assert np.array_equal(predicted,again)
        model.policy.set_training_mode(False)
        tensors=model.policy.obs_to_tensor(obs)[0]
        with torch.no_grad():
            actions,_,log_prob=model.policy(tensors,deterministic=False)
            expanded={key:value.repeat((128,1)) for key,value in tensors.items()}
            _,recomputed,_=model.policy.evaluate_actions(expanded,actions.repeat(128,1))
            delta=recomputed-log_prob.repeat(128)
            kl=float(((torch.exp(delta)-1)-delta).mean())
        assert abs(kl)<1e-4
        result.update(passed=True,synthetic_training_steps=512,timeout_observations_encoded=True,
                      normalized_terminal_state_preserved=True,encoder_weight_sha256=before_hash,
                      encoder_unchanged_after_policy_initialization_and_update=True,policy_updated=True,
                      reload_actions_exact=True,normalization_reload_observations_exact=True,
                      pretrained_loading_info=encoder.loading_info,frozen_logprob_approx_kl=kl,
                      policy_parameters=sum(p.numel() for p in model.policy.parameters()),
                      encoder_parameters=sum(p.numel() for p in encoder.model.parameters()),
                      encoder_trainable_parameters=sum(p.numel() for p in encoder.model.parameters() if p.requires_grad),
                      source_sha256=hashlib.sha256((ROOT/'src/rl_project/siglip_features.py').read_bytes()).hexdigest(),
                      note='Synthetic one-step timeout fixture uses captured LIBERO images. This is an implementation check, not an experiment score.')
        (args.output/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
    finally:
        wrapped.close()


if __name__=='__main__':
    main()
