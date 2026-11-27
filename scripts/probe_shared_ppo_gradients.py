"""Engineering-only gradient measurement on one real rollout, without updates."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from rl_project.multimodal_encoder import MultimodalVecObservations
from rl_project.report_native_env import task_spec
from run_report_ppo import make_encoder, make_environment, sha, write


class GradientProbe(PPO):
    """Replace optimization with separate shared-feature gradient measurements."""

    def train(self):
        """Measure the four minibatches once; never call optimizer.step."""
        self.policy.set_training_mode(True)
        parameters = list(self.policy.features_extractor.parameters())
        self.gradient_rows = []
        for batch in self.rollout_buffer.get(self.batch_size):
            values, log_prob, _ = self.policy.evaluate_actions(batch.observations, batch.actions)
            advantages = batch.advantages
            if self.normalize_advantage:
                advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
            ratio = (log_prob-batch.old_log_prob).exp()
            clipping = self.clip_range(self._current_progress_remaining)
            actor = -torch.minimum(advantages*ratio, advantages*ratio.clamp(1-clipping,1+clipping)).mean()
            critic = torch.nn.functional.mse_loss(values.flatten(),batch.returns)
            ag = torch.autograd.grad(actor,parameters,retain_graph=True)
            cg = torch.autograd.grad(self.vf_coef*critic,parameters)
            an = torch.sqrt(sum(g.square().sum() for g in ag))
            cn = torch.sqrt(sum(g.square().sum() for g in cg))
            dot = sum((a*c).sum() for a,c in zip(ag,cg))
            self.gradient_rows.append(dict(batch_size=len(advantages),actor_loss=float(actor.detach()),
                unweighted_value_loss=float(critic.detach()),vf_coef=self.vf_coef,
                shared_actor_gradient_norm=float(an),shared_weighted_critic_gradient_norm=float(cn),
                critic_to_actor_norm_ratio=float(cn/(an+1e-12)),
                gradient_cosine=float(dot/(an*cn+1e-12)),
                initial_ratio_max_deviation=float((ratio.detach()-1).abs().max())))


def main():
    """Collect 1024 transitions from an existing BC-only checkpoint for analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    protocol = json.loads((args.run/'protocol.json').read_text())
    assert protocol['freeze_state_normalization'] and protocol['initialization']=='bc'
    torch.set_num_threads(2)
    encoder = make_encoder('cuda')
    spec = task_spec(protocol['task'])
    encoder.encode_instruction(spec['instruction'])
    raw = SubprocVecEnv([partial(make_environment,protocol['task'],protocol['horizon'])
                        for _ in range(protocol['n_envs'])],start_method='spawn')
    norm = VecNormalize.load(args.run/'initial_normalization.pkl',raw)
    norm.training = False
    env = MultimodalVecObservations(norm,encoder,[spec['instruction']]*protocol['n_envs'])
    source = {name:sha(args.run/name) for name in ['initial_model.zip','initial_normalization.pkl']}
    try:
        model = GradientProbe.load(args.run/'initial_model.zip',env=env,device='cuda')
        assert model.num_timesteps==0 and model._n_updates==0 and not model.policy.optimizer.state
        before = {k:v.detach().cpu().clone() for k,v in model.policy.state_dict().items()}
        rms = norm.obs_rms['state']
        before_rms = (rms.count,rms.mean.copy(),rms.var.copy())
        budget = model.n_steps*env.num_envs
        model.learn(budget)
        assert all(torch.equal(v,model.policy.state_dict()[k].detach().cpu()) for k,v in before.items())
        assert model._n_updates==0 and not model.policy.optimizer.state
        assert rms.count==before_rms[0] and np.array_equal(rms.mean,before_rms[1]) and np.array_equal(rms.var,before_rms[2])
        assert all(sha(args.run/name)==digest for name,digest in source.items())
        assert len(model.gradient_rows)==budget//model.batch_size
        write(args.output/'result.json',dict(complete=True,engineering_only=True,experiment_success_rate=None,
            task=protocol['task'],source_run=str(args.run),source_sha256=source,
            transitions=budget,optimizer_updates=0,weights_and_normalizer_unchanged=True,
            scope='first rollout, before first optimizer step; not evidence of whole-training dominance',
            minibatches=model.gradient_rows))
    finally:
        env.close()


if __name__=='__main__':
    main()
