"""Verify BC-to-PPO handoff with a real native224 demonstration probe."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.multimodal_bc import initialize_actor, protected_hash
from rl_project.multimodal_encoder import MultimodalVecObservations
from rl_project.multimodal_policy import policy_kwargs, parameter_counts
from rl_project.report_native_env import task_spec
from run_report_ppo import make_encoder, make_environment, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    encoder=make_encoder('cuda')
    norm=VecNormalize(DummyVecEnv([lambda:make_environment('T1',8)]), norm_obs_keys=['state'], norm_reward=False)
    env=MultimodalVecObservations(norm,encoder,[task_spec('T1')['instruction']])
    try:
        model=PPO('MultiInputPolicy',env,policy_kwargs=policy_kwargs(),seed=1198,device='cuda',n_steps=8,batch_size=8,n_epochs=1)
        before=model.policy.features_extractor.visual.weight.detach().clone()
        spec=dict(cache=str(args.cache),epochs=2,batch_size=4,learning_rate=1e-4,max_grad_norm=.5,
                  loss='action_mean_mse',log_std='unchanged')
        result=initialize_actor(model,norm,spec,args.output,'T1',1198,allow_probe=True)
        assert result['metrics'][-1]['training_mse'] < result['metrics'][0]['training_mse']
        assert not torch.equal(before,model.policy.features_extractor.visual.weight)
        assert result['critic_heads_and_log_std_unchanged'] and not model.policy.optimizer.state
        assert parameter_counts(model.policy)['trainable']==2324623
        model.save(args.output/'bc_model.zip'); norm.save(args.output/'bc_normalization.pkl')
        obs=env.reset()
        action_before=model.predict(obs,deterministic=True)[0]
        loaded=PPO.load(args.output/'bc_model.zip',device='cuda')
        np.testing.assert_allclose(action_before,loaded.predict(obs,deterministic=True)[0],atol=1e-6)
        del loaded
        protected_before=protected_hash(model.policy)
        model.learn(16)
        assert model.num_timesteps==16 and model._n_updates==2 and model.policy.optimizer.state
        assert protected_before!=protected_hash(model.policy)
        encoder.assert_frozen()
        write(args.output/'gate.json',dict(passed=True,engineering_only=True,bc_to_ppo=True,
              actual_bc_changes_shared_features=True,bc_protects_critic_and_log_std=True,
              fresh_ppo_optimizer_verified=True,save_reload_actions_match=True,
              actual_native_ppo_steps=16,ppo_updates=2,trainable_parameters=2324623,
              no_auxiliary_bc=True,experiment_success_rate=None))
    finally:
        env.close()


if __name__=='__main__':
    main()
