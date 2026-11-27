"""Verify fresh-optimizer BC reuse and frozen/adaptive state statistics on real PPO."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.multimodal_bc import initialize_actor
from rl_project.multimodal_encoder import MultimodalVecObservations
from rl_project.multimodal_policy import parameter_counts, policy_kwargs
from rl_project.report_native_env import task_spec
from run_report_ppo import make_encoder, make_environment, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    config=json.loads(args.config.read_text());encoder=make_encoder('cuda');torch.set_num_threads(2)
    rows=[]
    for frozen in [False,True]:
        output=args.output/('frozen' if frozen else 'adaptive');output.mkdir()
        raw=DummyVecEnv([lambda:make_environment(config['task'],8)])
        norm=VecNormalize(raw,norm_obs_keys=['state'],norm_reward=False)
        env=MultimodalVecObservations(norm,encoder,[task_spec(config['task'])['instruction']])
        try:
            model=PPO('MultiInputPolicy',env,policy_kwargs=policy_kwargs(),seed=config['seed'],device='cuda',
                      n_steps=8,batch_size=8,n_epochs=1,learning_rate=3e-5)
            rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state_all()
            bc=initialize_actor(model,norm,config['bc'],output,config['task'],config['seed'])
            assert torch.equal(rng,torch.get_rng_state())
            assert all(torch.equal(a,b) for a,b in zip(cuda_rng,torch.cuda.get_rng_state_all()))
            assert bc['all_policy_tensors_copied_exactly'] and bc['performed_bc_updates_this_run']==0
            assert not model.policy.optimizer.state and model.num_timesteps==0 and model._n_updates==0
            assert parameter_counts(model.policy)['trainable']==2324623
            with torch.no_grad():model.policy.log_std.fill_(np.log(.1))
            norm.training=not frozen
            before=(norm.obs_rms['state'].count,norm.obs_rms['state'].mean.copy(),norm.obs_rms['state'].var.copy())
            weight=model.policy.features_extractor.visual.weight.detach().clone()
            model.learn(16)
            assert model.num_timesteps==16 and model._n_updates==2 and model.policy.optimizer.state
            assert not torch.equal(weight,model.policy.features_extractor.visual.weight)
            after=norm.obs_rms['state']
            if frozen:
                assert after.count==before[0] and np.array_equal(after.mean,before[1]) and np.array_equal(after.var,before[2])
            else:
                assert after.count>before[0]
            try:
                initialize_actor(model,norm,config['bc'],output,config['task'],config['seed'])
            except ValueError:
                pass
            else:
                raise AssertionError('Reinitializing an already trained PPO model must fail')
            encoder.assert_frozen()
            rows.append(dict(frozen=frozen,initial_norm_count=before[0],final_norm_count=after.count,
                             actual_ppo_steps=16,ppo_updates=2,shared_features_updated=True,already_trained_reuse_rejected=True))
        finally:
            env.close()
    write(args.output/'gate.json',dict(passed=True,engineering_only=True,experiment_success_rate=None,
          exact_bc_weights_and_normalizer_reused=True,fresh_ppo_optimizer_and_rng_verified=True,
          parameter_count=2324623,variants=rows))


if __name__=='__main__':main()
