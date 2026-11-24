"""Match the first PPO pilot's actual optimizer steps with additional official BC."""
import argparse,json
from pathlib import Path
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,sha
from rl_project.bc_initialize import tensor_data,value_head_hash
from train_official_bc import load_data


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    source=ROOT/'outputs/official_bc_shared_rl224_seed901';pilot=ROOT/'outputs/learned_progress_ppo_seed901_v1'
    evidence=json.loads((pilot/'training.json').read_text());assert evidence['complete'] and evidence['transitions']==20480
    pilot_protocol=json.loads((pilot/'protocol.json').read_text())
    assert sha(source/'bc_model.zip')==pilot_protocol['initial_model_sha256']
    assert sha(source/'bc_vecnormalize.pkl')==pilot_protocol['initial_norm_sha256']
    steps=evidence['optimizer_steps'];assert steps>0
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    data,ids=load_data();norm=VecNormalize.load(source/'bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False;norm.norm_reward=False
    model=PPO.load(source/'bc_model.zip',device='cuda');model.policy.set_training_mode(True)
    assert not model.policy.optimizer.state and model.num_timesteps==0
    assert all(group['lr']==3e-5 for group in model.policy.optimizer.param_groups)
    state_count=float(norm.obs_rms['state'].count);critic_hash=value_head_hash(model.policy)
    obs,actions=tensor_data(data,norm,model.device);rng=np.random.default_rng(201901)
    protocol=dict(engineering_only=False,kind='continued official BC; PPO optimizer-update-matched control',seed=901,
        initial_model_sha256=sha(source/'bc_model.zip'),ppo_training_evidence_sha256=sha(pilot/'training.json'),
        extra_optimizer_steps=steps,batch_size=256,learning_rate=3e-5,grad_clip_norm=.5,
        optimizer='Fresh original PPO Adam state, same LR as PPO; supervised NLL only; critic heads receive no gradients',
        log_std_bounds='Same BC bounds log(.1)..0',training_demo_ids=ids,training_frames=5584,
        normalization='Frozen original BC state RMS; no refit',checkpoint_selection='fixed final',
        script_sha256=sha(__file__),evaluation='Same ten historical validation states, fixed250 actions; no model selection')
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    before=None;after=None;started=time.time()
    for step in range(steps):
        idx=torch.as_tensor(rng.integers(len(actions),size=256),device=model.device)
        batch={k:v[idx] for k,v in obs.items()};loss=-model.policy.get_distribution(batch).log_prob(actions[idx]).mean()
        if before is None:before=float(loss)
        assert torch.isfinite(loss)
        model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(),.5,error_if_nonfinite=True);model.policy.optimizer.step()
        with torch.no_grad():model.policy.log_std.clamp_(np.log(.1),0.)
        after=float(loss)
    assert value_head_hash(model.policy)==critic_hash and float(norm.obs_rms['state'].count)==state_count
    model.save(a.output/'bc_model.zip');norm.save(a.output/'bc_vecnormalize.pkl');norm.close()
    result=dict(complete=True,engineering_only=False,extra_optimizer_steps=steps,prior_bc_steps=10000,
        extra_demo_exposures=steps*256,ppo_transitions=0,training_seconds=time.time()-started,
        first_sampled_batch_nll=before,last_sampled_batch_nll=after,critic_heads_unchanged=True,
        state_rms_count=state_count,model_sha256=sha(a.output/'bc_model.zip'),norm_sha256=sha(a.output/'bc_vecnormalize.pkl'))
    (a.output/'training.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
