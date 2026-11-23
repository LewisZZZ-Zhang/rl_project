"""Demonstration-initialized direct continuous-action visual PPO.

Frozen Diffusion is called only during the actual SFT prefix. After handoff,
the independent policy outputs the whole7D action at every control step.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse,json,copy
from pathlib import Path
import numpy as np
import torch,h5py
from torch import nn
from dp_model import VisualDiffusionPolicy
from action_model import ActionPolicy
from direct_env import DirectActionEnv,ACTION_SCALE

ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--data',default='/data1/yl11949/physical-rl/distance-diffusion-v2/output/data');args=ap.parse_args()
out=Path(args.out);out.mkdir(exist_ok=True,parents=True);root=Path(__file__).resolve().parent.parent
torch.set_num_threads(4);torch.manual_seed(42);rng=np.random.default_rng(42)

def save(name,d):
    p=out/(name+'.tmp');p.write_text(json.dumps(d,indent=2));p.replace(out/name)

def batch_observations(obs):
    return tuple(torch.as_tensor(np.stack(x)) for x in zip(*obs))

sft=VisualDiffusionPolicy()
c=torch.load(root/'sft.pt',map_location='cpu',weights_only=False);assert c['step']==10000
sft.load_state_dict(c['ema']);del c
sft.eval()
for p in sft.parameters():p.requires_grad_(False)
policy=ActionPolicy(sft)
assert next(policy.encoder.parameters()).data_ptr()!=next(sft.encoder.parameters()).data_ptr()

# Real-action and gradient contract, before any optimization.
preflight_env=DirectActionEnv(sft);obs=preflight_env.reset(family=0,goal=10.,regime='development')
inputs=batch_observations([obs])
with torch.no_grad():action,z,oldlog,value=policy.act(inputs)
assert action.shape==(1,7) and torch.isfinite(action).all() and action.abs().max()<=1
dist,value=policy(*inputs);log=policy.log_prob(dist,z)
assert torch.allclose(log,oldlog,atol=1e-5,rtol=1e-5)
(-log.mean()).backward()
assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.encoder.parameters())
assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.actor.parameters())
assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.goal.parameters())
assert all(p.grad is None for p in sft.parameters())
calls=preflight_env.sft_calls;preflight_env.step(action[0].numpy())
assert preflight_env.sft_calls==calls==40
assert np.allclose(preflight_env.trace[-1]['action'],action[0].numpy()*ACTION_SCALE,atol=1e-9)
save('direct-action-contract.json',dict(passed=True,action_dim=7,policy_parameters=sum(p.numel() for p in policy.parameters()),
    trainable_visual_encoder=True,independent_from_sft=True,actor_gradient=True,vision_gradient=True,goal_gradient=True,
    sft_frozen=True,diffusion_calls_after_handoff=0,executes_policy_action_without_residual=True,
    candidate_selection=False,denoiser_updates=False,force_input=False,optimizer_updates=0,preflight_simulation_actions=161))
policy.zero_grad();preflight_env.close()

# Supervised initialize only the direct action readout from the same200 saved
# demonstrations. Visual weights are inherited; no task regeneration required.
cache_path=out/'bc-features.pt'
if not cache_path.exists():
    xs=[];ys=[];episodes=[]
    data=Path(args.data)
    files=sorted(data.glob('*.h5'));assert len(files)==200
    for i,p in enumerate(files):
        with h5py.File(p,'r') as f:
            assert json.loads(f.attrs['metrics'])['success_1cm']
            for start in range(0,200,32):
                observations=[]
                for t in range(start,min(start+32,200)):
                    observations.append((np.stack([f['images'][max(t-1,0)],f['images'][t]]),
                        np.stack([f['state'][max(t-1,0)],f['state'][t]]),f['state'][0],
                        np.float32(f.attrs['goal']),np.float32(t/200.)))
                with torch.no_grad():features=policy.cache_features(*batch_observations(observations))
                xs.append(features);ys.append(torch.tensor(f['actions'][start:min(start+32,200)]/ACTION_SCALE))
        episodes.append(p.name)
        save('stage.json',dict(stage='action_readout_initialization_features',episodes=i+1,planned=200))
    x=torch.cat(xs);y=torch.cat(ys).clamp(-.999,.999)
    torch.save(dict(features=x,actions=y,episodes=episodes,frames=len(x)),cache_path)
else:
    c=torch.load(cache_path,weights_only=False);x,y=c['features'],c['actions'];del c
assert len(x)==40000 and x.shape[1]==535 and y.shape==(40000,7)
bc_params=list(policy.actor.parameters())+list(policy.goal.parameters())+list(policy.proprio.parameters())
bc_optimizer=torch.optim.Adam(bc_params,lr=3e-4)
for update in range(5000):
    ids=torch.randint(len(x),(256,));dist,_=policy.from_cache(x[ids]);loss=(dist.mean.tanh()-y[ids]).square().mean()
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite action BC loss')
    bc_optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(bc_params,1.);bc_optimizer.step()
    if (update+1)%500==0:save('stage.json',dict(stage='direct_action_supervised_initialization',updates=update+1,loss=float(loss.detach())))
torch.save(dict(policy=policy.state_dict(),updates=5000,frames=40000,demonstrations=200),out/'bc-policy.pt')
del x,y,bc_optimizer

env=DirectActionEnv(sft)
cases=[(family,goal) for family in range(3) for goal in [5.,10.,15.,20.]]
def evaluate(tag,prefix):
    policy.eval();env.prefix_steps=prefix;rows=[]
    for family,goal in cases:
        obs=env.reset(family=family,goal=goal,regime='development')
        while True:
            with torch.no_grad():action,_,_,_=policy.act(batch_observations([obs]),deterministic=True)
            obs,_,done,metric=env.step(action[0].numpy())
            if done:break
        row=dict(family=family,goal=goal,metrics=metric,handoff=env.handoff);rows.append(row)
        save('{}-{}-{}.json'.format(tag,family,goal),dict(**row,trace=env.trace,time=env.time,block_position=np.array(env.positions).tolist(),diffusion_calls_after_handoff=env.sft_calls-env.calls_at_handoff))
    save(tag+'.json',rows);policy.train();return rows

baseline=evaluate('direct-bc-baseline',160)
save('baseline-summary.json',dict(status='completed',episodes=12,successes=sum(r['metrics']['success_1cm'] for r in baseline),
    mean_error_cm=float(np.mean([r['metrics']['mae_m'] for r in baseline])*100),
    scope='New direct-action BC initializer, not historical Diffusion SFT baseline; noRLupdates'))

encoder_params=list(policy.encoder.parameters());encoder_ids={id(p) for p in encoder_params}
other_params=[p for p in policy.parameters() if id(p) not in encoder_ids]
optimizer=torch.optim.Adam([dict(params=encoder_params,lr=3e-5),dict(params=other_params,lr=3e-4)],eps=1e-5)
stages=[];episodes=[]
for prefix in [160,128,96,64,32,16,0]:
    env.prefix_steps=prefix;obs=env.reset();stage_steps=0
    for update in range(64):
        buffer=[]
        for _ in range(512):
            with torch.no_grad():action,z,log,value=policy.act(batch_observations([obs]))
            nextobs,reward,done,metric=env.step(action[0].numpy())
            buffer.append((obs,z[0],float(log[0]),float(value[0]),reward,done));obs=nextobs
            stage_steps+=1
            if done:episodes.append(dict(prefix=prefix,metrics=metric));obs=env.reset()
        with torch.no_grad():next_value=float(policy(*batch_observations([obs]))[1][0])
        advantages=np.zeros(512,np.float32);gae=0.
        for i in reversed(range(512)):
            keep=1.-float(buffer[i][5]);delta=buffer[i][4]+.99*next_value*keep-buffer[i][3]
            gae=delta+.99*.95*keep*gae;advantages[i]=gae;next_value=buffer[i][3]
        returns=torch.tensor(advantages+np.array([b[3] for b in buffer],np.float32))
        adv=torch.tensor((advantages-advantages.mean())/(advantages.std()+1e-8))
        zs=torch.stack([b[1] for b in buffer]);oldlogs=torch.tensor([b[2] for b in buffer])
        for epoch in range(2):
            for ids in torch.randperm(512).split(32):
                dist,value=policy(*batch_observations([buffer[int(i)][0] for i in ids]))
                log=policy.log_prob(dist,zs[ids]);difference=log-oldlogs[ids];ratio=difference.exp()
                actor_loss=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                value_loss=(value-returns[ids]).square().mean();entropy=dist.entropy().sum(-1).mean()
                loss=actor_loss+.5*value_loss-.001*entropy
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite direct-action PPO loss')
                optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(policy.parameters(),1.);optimizer.step()
        progress=dict(stage_prefix_steps=prefix,update=update+1,rl_control_steps=stage_steps,
            complete_training_episodes=len(episodes),training_successes=sum(e['metrics']['success_1cm'] for e in episodes),
            normalized_action_std=policy.logstd.detach().clamp(-4,1).exp().tolist(),last_policy_loss=float(actor_loss.detach()),last_value_loss=float(value_loss.detach()))
        save('rl-progress.json',progress);print('DIRECT_ACTION_RL_UPDATE',progress,flush=True)
        if (update+1)%16==0:
            torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),prefix=prefix,update=update+1,
                torch_rng=torch.get_rng_state(),numpy_rng=env.rng.bit_generator.state),out/'rl-checkpoint.tmp');(out/'rl-checkpoint.tmp').replace(out/'rl-checkpoint.pt')
    rows=evaluate('direct-rl-prefix'+str(prefix),prefix);successes=sum(r['metrics']['success_1cm'] for r in rows)
    stages.append(dict(prefix_steps=prefix,successes=successes,episodes=12,rl_control_steps=32768,
                       mean_error_cm=float(np.mean([r['metrics']['mae_m'] for r in rows])*100)))
    save('curriculum.json',stages)
    if successes<10:break
save('result.json',dict(status='completed',seed=42,method='goal-conditioned direct7DactionvisualPPO',
    stages=stages,baseline_successes=sum(r['metrics']['success_1cm'] for r in baseline),baseline_episodes=12,
    policy_parameters=sum(p.numel() for p in policy.parameters()),vision_updated_by_RL=True,
    candidate_selection=False,residual=False,denoiser_updates=False,force_input=False,
    scope='FrozenDiffusionactualSFTprefix only, independent continuous actor thereafter. NewBCinitializer and dense object-progress training reward; native scoring unchanged. One seed and reused development cases.'))
env.close()
