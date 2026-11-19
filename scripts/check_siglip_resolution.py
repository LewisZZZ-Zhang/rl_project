"""Check native 224 cameras without treating engineering fixtures as task results."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
from PIL import Image
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from check_siglip_pipeline import OneStepTimeout, weight_hash
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT
from rl_project.siglip_features import FrozenSiglip, SiglipProjection, SiglipVectorObservations
from rl_project.siglip_resolution import Native224LadderEnv, Native224Siglip


class ResolutionTimeout(OneStepTimeout):
    def __init__(self,frames):
        super().__init__(frames)
        self.observation_space = gym.spaces.Dict(state=self.observation_space['state'],
            agentview=gym.spaces.Box(0,255,(3,224,224),np.uint8),
            wrist=gym.spaces.Box(0,255,(3,224,224),np.uint8))


def capture(output):
    environments = [LadderEnv('place_bowl','train',250,True),Native224LadderEnv('place_bowl','train',250)]
    datasets = [[],[]]
    times = [[],[]]
    rng = np.random.default_rng(997)
    try:
        for state in range(4):
            observations = [env.reset(seed=997+state,options={'initial_state_id':state}) for env in environments]
            for step in range(8):
                assert observations[0][1]==observations[1][1]
                assert np.array_equal(observations[0][0]['state'],observations[1][0]['state'])
                assert np.array_equal(environments[0].native.sim.get_state().flatten(),environments[1].native.sim.get_state().flatten())
                for index,(obs,_) in enumerate(observations):
                    expected = 84 if index==0 else 224
                    assert set(obs)=={'state','agentview','wrist'} and obs['state'].shape==(8,)
                    assert all(obs[c].shape==(3,expected,expected) for c in ('agentview','wrist'))
                    datasets[index].append({k:v.copy() for k,v in obs.items()})
                action=rng.uniform(-.2,.2,7).astype(np.float32)
                results=[]
                for index,env in enumerate(environments):
                    start=time.perf_counter();results.append(env.step(action));times[index].append(time.perf_counter()-start)
                assert results[0][1:]==results[1][1:]
                observations=[(r[0],r[-1]) for r in results]
        arrays=[{k:np.stack([r[k] for r in dataset]) for k in dataset[0]} for dataset in datasets]
        for size,values in zip((84,224),arrays):
            np.savez_compressed(output/f'training_observations_{size}.npz',**values)
            for camera in ('agentview','wrist'):
                Image.fromarray(values[camera][0].transpose(1,2,0)).save(output/f'{camera}_native_{size}.png')
        return arrays,dict(split='train',initial_state_ids=list(range(4)),observations_per_resolution=32,
            paired_physics_states_exact=True,paired_robot_states_exact=True,paired_reward_info_and_done_exact=True,
            step_wall_median_ms={str(size):1000*float(np.median(values)) for size,values in zip((84,224),times)},
            timing_note='Paired sequential physics plus camera observation calls; not full PPO throughput.')
    finally:
        for env in environments:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    reference=json.loads((ROOT/'configs/native-5090/siglip/formal.json').read_text())
    if not torch.cuda.is_available() or fingerprint()!=reference['fingerprint']:
        raise RuntimeError('Require unchanged 5090 native runtime')
    torch.set_num_threads(1)
    result=dict(engineering_only=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                module_sha256=hashlib.sha256((ROOT/'src/rl_project/siglip_resolution.py').read_bytes()).hexdigest(),
                parent_module_sha256=hashlib.sha256((ROOT/'src/rl_project/siglip_features.py').read_bytes()).hexdigest(),
                reference_config_sha256=hashlib.sha256((ROOT/'configs/native-5090/siglip/formal.json').read_bytes()).hexdigest(),
                fingerprint=fingerprint())
    wrapped=None
    try:
        (small,large),result['capture']=capture(args.output)
        manifest=ROOT/'doc/results/siglip/preflight/assets.json'
        old=FrozenSiglip(ROOT,manifest)
        encoder=Native224Siglip(ROOT,manifest)
        expected=reference['visual_representation']['expected_encoder_weight_sha256']
        assert weight_hash(old.model)==weight_hash(encoder.model)==expected
        frames=np.stack([large[c] for c in ('agentview','wrist')],axis=1).reshape(-1,3,224,224)
        batch=encoder.encode_images(frames[:8])
        single=np.concatenate([encoder.encode_images(f[None]) for f in frames[:8]])
        reverse=encoder.encode_images(frames[:8][::-1].copy())[::-1]
        np.testing.assert_array_equal(batch,single);np.testing.assert_array_equal(batch,reverse)
        # Calling the parent on the 84 input reproduces the original feature path.
        old_vectors=old.encode_observations({k:v[:4] for k,v in small.items()})
        new_vectors=encoder.encode_observations({k:v[:4] for k,v in large.items()})
        assert np.array_equal(old_vectors['state'],new_vectors['state'])
        result['feature_difference_l2_per_camera']={c:float(np.linalg.norm(old_vectors[c]-new_vectors[c],axis=1).mean())
            for c in ('agentview','wrist')}
        for name,model,data in [('from84',old,{k:v[:4] for k,v in small.items()}),
                                ('native224',encoder,{k:v[:4] for k,v in large.items()})]:
            for _ in range(3):model.encode_observations(data)
            measurements=[]
            for _ in range(20):
                start=time.perf_counter();model.encode_observations(data);measurements.append(time.perf_counter()-start)
            result[name+'_encode_wall_median_ms']=1000*float(np.median(measurements))
        raw=DummyVecEnv([lambda i=i:ResolutionTimeout(frames[2*i:2*i+2]) for i in range(4)])
        norm=VecNormalize(raw,norm_reward=False,norm_obs_keys=['state'])
        wrapped=SiglipVectorObservations(norm,encoder)
        obs=wrapped.reset();current,_,dones,infos=wrapped.step(np.zeros((4,7),np.float32))
        assert dones.all()
        for i,info in enumerate(infos):
            terminal=info['terminal_observation']
            assert info['TimeLimit.truncated'] and np.all(current['state'][i]==0) and np.all(terminal['state']==10)
            assert np.array_equal(terminal['agentview'],batch[2*i]) and np.array_equal(terminal['wrist'],batch[2*i+1])
        model=PPO('MultiInputPolicy',wrapped,seed=997,device='cuda',n_steps=256,batch_size=256,n_epochs=10,
            learning_rate=.0003,target_kl=.02,policy_kwargs=dict(features_extractor_class=SiglipProjection,
            net_arch=dict(pi=[64,64],vf=[64,64])),verbose=0)
        assert model.get_vec_normalize_env() is norm
        before=weight_hash(model.policy)
        model.learn(1024)
        assert weight_hash(model.policy)!=before and weight_hash(encoder.model)==expected
        norm.training=False;obs=wrapped.reset()
        model.save(args.output/'model');norm.save(args.output/'vecnormalize.pkl')
        restored_norm=VecNormalize.load(args.output/'vecnormalize.pkl',
            DummyVecEnv([lambda i=i:ResolutionTimeout(frames[2*i:2*i+2]) for i in range(4)]))
        restored_norm.training=False;restored_norm.norm_reward=False
        restored=SiglipVectorObservations(restored_norm,encoder)
        try:
            restored_obs=restored.reset();loaded=PPO.load(args.output/'model.zip',device='cuda')
            assert all(np.array_equal(obs[k],restored_obs[k]) for k in obs)
            assert np.array_equal(model.predict(obs,deterministic=True)[0],loaded.predict(restored_obs,deterministic=True)[0])
        finally:restored.close()
        model.policy.set_training_mode(False);tensors=model.policy.obs_to_tensor(obs)[0]
        with torch.no_grad():
            actions,_,lp=model.policy(tensors)
            expanded={k:v.repeat(64,1) for k,v in tensors.items()}
            _,again,_=model.policy.evaluate_actions(expanded,actions.repeat(64,1))
            delta=again-lp.repeat(64);kl=float((torch.expm1(delta)-delta).mean())
        assert np.isfinite(kl) and abs(kl)<1e-4
        result.update(passed=True,synthetic_training_steps=1024,encoder_weight_sha256=expected,
            fixed_batch_features_exact=True,timeout_observations_encoded=True,normalized_terminal_state_preserved=True,
            encoder_unchanged_after_policy_initialization_and_update=True,policy_updated=True,
            reload_actions_exact=True,reload_normalized_observations_exact=True,frozen_logprob_approx_kl=kl,
            policy_parameters=sum(p.numel() for p in model.policy.parameters()),
            encoder_trainable_parameters=sum(p.numel() for p in encoder.model.parameters() if p.requires_grad),
            note='Paired capture uses only training initial states. Synthetic one-step timeouts are not LIBERO training scores. No fixture normalization is transferred to formal runs.')
        assert result['policy_parameters']==829455 and result['encoder_trainable_parameters']==0
        (args.output/'checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    except BaseException as error:
        result.update(passed=False,error=repr(error));(args.output/'failure.json').write_text(json.dumps(result,indent=2)+'\n');raise
    finally:
        if wrapped is not None:wrapped.close()


if __name__=='__main__':main()
