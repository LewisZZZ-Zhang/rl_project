"""M31: matched BC/PPO budgets, full visual tokens, and official50 evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,learner_parameters,sha
from rl_project.bc_initialize import value_head_hash
from rl_project.token_fusion import TokenFusion,TokenSpaceEnv,TokenProgressVecEnv,TokenEvaluationEncoder
from train_official_bc import load_data,CACHE
from run_capacity_pilot import write


def dataset(test=False):
    """Use the same official samples and actions as M29/M30, retaining cached patch tokens."""
    data,ids=load_data(test)
    tokens=[]
    for name in ids:
        sample=torch.load(CACHE/(name+'.pt'),map_location='cpu',weights_only=True,mmap=True)
        assert sample['tokens'].dtype==torch.bfloat16 and sample['tokens'].shape[1:]==(2,196,768)
        tokens.append(sample['tokens'])
    patches=torch.cat(tokens)
    assert len(patches)==len(data['actions'])
    return data,patches,ids


def batch(data,tokens,indices,norm,device):
    """Stage only one microbatch on GPU; preserve the full training-frame sampler."""
    states=norm.normalize_obs({'state':data['state'][indices]})['state']
    selected=tokens[torch.as_tensor(indices)].to(device=device,dtype=torch.float32)
    return dict(state=torch.as_tensor(states,device=device),agentview=selected[:,0],wrist=selected[:,1]),torch.as_tensor(data['actions'][indices],device=device)


def fit(out,smoke=False):
    """Fit 10,000 logical batches of 256 using accumulation, without auxiliary PPO BC."""
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    data,tokens,ids=dataset();norm=VecNormalize(DummyVecEnv([Raw224SpaceEnv]),norm_obs_keys=['state'],norm_reward=False)
    env=DummyVecEnv([TokenSpaceEnv]);params=learner_parameters(901)
    params['policy_kwargs']=dict(net_arch=dict(pi=[256,256],vf=[256,256]),features_extractor_class=TokenFusion)
    # Default SB3 recursive orthogonal initialization is kept identical for registered Linear modules.
    model=PPO('MultiInputPolicy',env,**params,verbose=0);model.policy.set_training_mode(True)
    norm.obs_rms['state'].update(data['state']);norm.training=False
    old_value=value_head_hash(model.policy)
    parameters=list(model.policy.features_extractor.parameters())+list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())+[model.policy.log_std]
    optimizer=torch.optim.Adam(parameters,lr=3e-4,eps=1e-5)
    rng=np.random.default_rng(100901);steps=2 if smoke else 10000
    protocol=dict(method=31,control=30,seed=901,engineering_only=smoke,gradient_steps=steps,
        batch_size=256,microbatch_size=32,accumulation_steps=8,learning_rate=3e-4,
        train_demo_ids=ids,training_frames=len(tokens),cache_summary_sha256=sha(CACHE/'summary.json'),
        token_shape=[393,256],transformer_layers=2,attention_heads=4,ffn_width=1024,
        net_arch=dict(pi=[256,256],vf=[256,256]),language=False,auxiliary_bc_coefficient=0.,
        source_sha256=sha(__file__),module_sha256=sha(ROOT/'src/rl_project/token_fusion.py'),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write(out/'protocol.json',protocol);started=time.time()
    try:
        for step in range(steps):
            indices=rng.integers(len(tokens),size=256);optimizer.zero_grad(set_to_none=True);total=0.
            for first in range(0,256,32):
                obs,actions=batch(data,tokens,indices[first:first+32],norm,model.device)
                loss=-model.policy.get_distribution(obs).log_prob(actions).mean()/8
                assert torch.isfinite(loss);loss.backward();total+=float(loss.detach())
            torch.nn.utils.clip_grad_norm_(parameters,.5);optimizer.step()
            with torch.no_grad():model.policy.log_std.clamp_(np.log(.1),0.)
            if (step+1)%100==0 or step+1==steps:
                write(out/'bc_progress.json',dict(step=step+1,loss=total,elapsed_seconds=time.time()-started,
                                                peak_gpu_bytes=torch.cuda.max_memory_allocated()))
            if (step+1)%500==0:
                temporary=out/'bc_resume.tmp'
                torch.save(dict(step=step+1,policy=model.policy.state_dict(),optimizer=optimizer.state_dict(),
                                sampling_rng=rng.bit_generator.state,protocol=protocol),temporary)
                temporary.replace(out/'bc_resume.pt')
        assert value_head_hash(model.policy)==old_value and not model.policy.optimizer.state
        assert model.num_timesteps==0 and model._n_updates==0
        model.save(out/'bc_model.zip');norm.save(out/'bc_vecnormalize.pkl')
        result=dict(complete=True,engineering_only=smoke,gradient_steps=steps,batch_size=256,
                    training_samples=len(tokens),training_seconds=time.time()-started,
                    model_sha256=sha(out/'bc_model.zip'),norm_sha256=sha(out/'bc_vecnormalize.pkl'),
                    value_heads_unchanged=True,ppo_optimizer_empty=True,peak_gpu_bytes=torch.cuda.max_memory_allocated())
        write(out/'training.json',result)
    finally:norm.close();env.close()


def gate(out):
    """Exercise PPO-sized batches with the frozen VFE resident, and verify attention gradients."""
    from rl_project.learned_progress_env import FrozenVFEClient
    from rl_project.critic_detached_policy import CriticDetachedPolicy
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    env=DummyVecEnv([TokenSpaceEnv]);params=learner_parameters(901)
    params['policy_kwargs']=dict(net_arch=dict(pi=[256,256],vf=[256,256]),features_extractor_class=TokenFusion)
    client=FrozenVFEClient(out/'vfe_worker.log')
    try:
        model=PPO(CriticDetachedPolicy,env,**params,verbose=0);model.policy.set_training_mode(True)
        data,patches,_=dataset();norm=VecNormalize(DummyVecEnv([Raw224SpaceEnv]),norm_obs_keys=['state'],norm_reward=False)
        norm.obs_rms['state'].update(data['state']);norm.training=False
        obs,actions=batch(data,patches,np.arange(256),norm,model.device)
        values,logp,_=model.policy.evaluate_actions(obs,actions)
        assert values.shape==(256,1) and logp.shape==(256,)
        values.sum().backward()
        assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in model.policy.features_extractor.parameters())
        model.policy.optimizer.zero_grad(set_to_none=True)
        values,logp,_=model.policy.evaluate_actions(obs,actions)
        (-logp.mean()+values.square().mean()).backward();model.policy.optimizer.step()
        assert any(p.grad is not None and torch.count_nonzero(p.grad)>0 for p in model.policy.features_extractor.parameters())
        model.policy.set_training_mode(False)
        with torch.no_grad():
            small={k:v[:2] for k,v in obs.items()};one=model.policy.get_distribution(small).distribution.mean
            model.save(out/'roundtrip.zip');other=PPO.load(out/'roundtrip.zip',device='cuda')
            other.policy.set_training_mode(False)
            two=other.policy.get_distribution(small).distribution.mean
            assert torch.equal(one,two)
        # Use actual frozen frames to verify inference/rollout adapters see identical tokens and rewards.
        from rl_project.official_success_env import OfficialSuccessEnv
        raw=DummyVecEnv([lambda:OfficialSuccessEnv(horizon=3)])
        wrapped=TokenProgressVecEnv(raw,client,allow_timeouts=True)
        first=raw.reset()
        encoded,progress=wrapped.encode(first)
        adapter=TokenEvaluationEncoder();evaluation=adapter.encode_observations(first)
        assert all(np.array_equal(encoded[k],evaluation[k]) for k in encoded)
        predicted=client.predict(torch.stack([torch.from_numpy(encoded['agentview']),torch.from_numpy(encoded['wrist'])],dim=1).bfloat16(),first['state'])
        assert np.array_equal(progress,predicted)
        wrapped.close();norm.close()
        write(out/'gate.json',dict(passed=True,ppo_batch_size=256,full_tokens=True,actor_critic_shapes_passed=True,
              critic_gradient_isolated=True,actor_gradient_reaches_fusion=True,save_reload_exact=True,
              rollout_evaluation_tokens_exact=True,vfe_reward_exact=True,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    finally:
        client.close();env.close()


def train(out,initial,smoke=False):
    """Select the token adapter in the existing official-success PPO runner."""
    import run_learned_progress_pilot as pilot
    pilot.INITIAL=initial;pilot.SharedProgressVecEnv=TokenProgressVecEnv
    pilot.train(out,smoke,detach_critic=True,reward_kind='vfe',official_success=True)
    protocol=json.loads((out/'protocol.json').read_text());protocol.update(method=31,direct_control=30,
        architecture='full_siglip_tokens_transformer2_width256',capacity_runner_sha256=sha(__file__),
        token_module_sha256=sha(ROOT/'src/rl_project/token_fusion.py'))
    write(out/'protocol.json',protocol)


def main():
    """Run one isolated stage with fixed output paths and explicit initialization."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['gate','fit','train','evaluate-initial','evaluate-final','evaluate-midpoint'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--initial',type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.stage=='gate':gate(a.output)
    elif a.stage=='fit':fit(a.output,a.smoke)
    elif a.stage=='train':
        assert a.initial is not None;train(a.output,a.initial,a.smoke)
    else:
        import evaluate_official50 as evaluator
        evaluator.make_encoder=TokenEvaluationEncoder
        if a.stage=='evaluate-initial':
            from run_capacity_pilot import evaluate_initial
            evaluate_initial(a.initial,a.output)
        else:evaluator.evaluate(a.output,midpoint=a.stage=='evaluate-midpoint')


if __name__=='__main__':
    main()
