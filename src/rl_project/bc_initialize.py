"""Supervised initialization of the existing PPO actor; never an on-policy update."""
import hashlib
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch


class ObservationSpaceEnv(gym.Env):
    """Declare audited spaces without accidentally collecting simulator rollouts."""
    def __init__(self):
        self.observation_space=gym.spaces.Dict(dict(state=gym.spaces.Box(-np.inf,np.inf,(8,),np.float32),
            agentview=gym.spaces.Box(0,255,(3,84,84),np.uint8),wrist=gym.spaces.Box(0,255,(3,84,84),np.uint8)))
        self.action_space=gym.spaces.Box(-1.,1.,(7,),np.float32)
    def reset(self,*,seed=None,options=None):raise RuntimeError('Space-only BC environment must not be reset')
    def step(self,action):raise RuntimeError('BC must not collect PPO rollouts')


def tensor_hash(tensors):
    h=hashlib.sha256()
    for name,tensor in sorted(tensors.items()):
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def value_head_hash(policy):
    return tensor_hash({name:value for name,value in policy.state_dict().items()
        if name.startswith(('value_net.','mlp_extractor.value_net.'))})


def load_data(root,state_ids):
    root=Path(root);summary=json.loads((root/'summary.json').read_text())
    if (summary['protocol']['initial_state_split']!='train' or not summary['all_repeats_exact']
            or len(set(state_ids))!=len(state_ids) or not state_ids or not set(state_ids)<=set(range(30))):
        raise ValueError('Only distinct training-state demonstrations are allowed')
    values={k:[] for k in ('state','agentview','wrist','actions')}
    for state in state_ids:
        row=next(r for r in summary['episodes'] if r['initial_state_id']==state)
        path=root/row['file']
        if not row['native_success'] or hashlib.sha256(path.read_bytes()).hexdigest()!=row['file_sha256']:
            raise ValueError('BC selection requires an intact explicitly selected successful trajectory')
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!={'state','agentview','wrist','actions','rewards','terminated','truncated'}:
                raise ValueError('Unexpected field in policy dataset')
            for key in values:values[key].append(z[key] if key=='actions' else z[key][:-1])
    return {k:np.concatenate(v) for k,v in values.items()}


def tensor_data(data,norm,device):
    observations={k:v for k,v in data.items() if k!='actions'}
    normalized=norm.normalize_obs(observations)
    return {k:torch.as_tensor(v,device=device) for k,v in normalized.items()},torch.as_tensor(data['actions'],device=device)


def fit_actor(model,norm,training,development,*,steps,seed,log_path):
    if steps<=0 or model.num_timesteps!=0 or model._n_updates!=0 or model.policy.optimizer.state:
        raise ValueError('Require a fresh PPO model before supervised initialization')
    norm.obs_rms['state'].update(training['state'])
    norm.training=False
    train,actions=tensor_data(training,norm,model.device)
    dev,dev_actions=tensor_data(development,norm,model.device) if development is not None else (None,None)
    old_value=value_head_hash(model.policy)
    parameters=list(model.policy.features_extractor.parameters())+list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())+[model.policy.log_std]
    if len({id(p) for p in parameters})!=len(parameters):raise ValueError('Duplicated actor parameter')
    optimizer=torch.optim.Adam(parameters,lr=3e-4,eps=1e-5)
    rng=np.random.default_rng(seed+100000)
    minimum=np.log(.1);maximum=0.;rows=[]
    def metrics(obs,target):
        total_nll=total_mse=0.
        with torch.no_grad():
            for start in range(0,len(target),256):
                end=min(start+256,len(target));batch={k:v[start:end] for k,v in obs.items()}
                distribution=model.policy.get_distribution(batch)
                total_nll+=float(-distribution.log_prob(target[start:end]).sum())
                total_mse+=float((distribution.distribution.mean-target[start:end]).square().sum())
        return dict(nll=total_nll/len(target),action_mse=total_mse/(len(target)*7))
    with Path(log_path).open('x') as log:
        for step in range(steps+1):
            if step in {0,100,500,steps}:
                row=dict(gradient_steps=step,training=metrics(train,actions),development=metrics(dev,dev_actions) if dev is not None else None,
                         action_std=model.policy.log_std.detach().exp().cpu().tolist())
                rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
            if step==steps:break
            indices=torch.as_tensor(rng.integers(len(actions),size=256),device=model.device)
            obs={k:v[indices] for k,v in train.items()}
            loss=-model.policy.get_distribution(obs).log_prob(actions[indices]).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite supervised loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,.5);optimizer.step()
            with torch.no_grad():model.policy.log_std.clamp_(minimum,maximum)
    if (value_head_hash(model.policy)!=old_value or model.num_timesteps!=0 or model._n_updates!=0
            or model.policy.optimizer.state or not np.isclose(norm.obs_rms['state'].count,len(actions)+1e-4)):
        raise ValueError('BC changed PPO counters/optimizer, critic heads or normalization scope')
    return dict(gradient_steps=steps,batch_size=256,training_samples=len(actions),development_samples=len(dev_actions) if dev_actions is not None else 0,
                metrics=rows,value_heads_unchanged=True,shared_visual_features_trained=True,
                ppo_optimizer_empty=True,ppo_transitions=0,norm_observation_count=float(norm.obs_rms['state'].count)),optimizer.state_dict()
