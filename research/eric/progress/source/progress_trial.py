"""Finite matched baseline/oracle/learned-progress direct-action PPO experiment."""
import bootstrap  # shared copied task and policy modules
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
import json,time,copy,hashlib
import numpy as np
import torch
from torch import nn
from dp_model import VisualDiffusionPolicy
from action_model import ActionPolicy
from direct_env import DirectActionEnv,image
from progress_model import VisualProgress,ProgressActionPolicy,progress_signal

root=Path(__file__).resolve().parent.parent;out=root/'output';out.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(42);device=torch.device('cuda:0')

def save(name,obj):
 p=out/(name+'.tmp');p.write_text(json.dumps(obj,indent=2));p.replace(out/name)
def batch(obs,dev=device):return tuple(torch.as_tensor(np.stack(x),device=dev) for x in zip(*obs))
def statecopy(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
sft=VisualDiffusionPolicy();ck=torch.load(root/'sft.pt',map_location='cpu',weights_only=False);sft.load_state_dict(ck['ema']);del ck
sft.to(device).eval()
for p in sft.parameters():p.requires_grad_(False)
bc_state=torch.load(root/'bc.pt',map_location='cpu',weights_only=False)['policy']
bc=ActionPolicy(sft);bc.load_state_dict(bc_state);bc.to(device).eval()
estimator=VisualProgress(sft).to(device).eval();env=DirectActionEnv(sft);env.prefix_steps=160
initial_rgb=None
save('stage.json',dict(stage='models_loaded',sft_device=str(next(sft.parameters()).device),policy_device=str(next(bc.parameters()).device),progress_parameters=sum(p.numel() for p in estimator.parameters())))

def reset(family=None,goal=None,regime='train'):
 global initial_rgb
 ob=env.reset(family,goal,regime)
 # This is a real saved initial observation from the current episode, not a goal/future frame.
 initial_rgb=env.initial_rgb.copy()
 return ob

def feature(ob):
 rgb,eef,initial,g,clock=batch([ob]);ref=torch.as_tensor(initial_rgb[None],device=device)
 return estimator.features(rgb,eef,initial,g,ref)
def truth_progress():return float((env.positions[-1]-env.positions[0])@env.scene.axis/env.scene.distance_m)

# Real SFT-to-independent-action contract on training family only.
ob=reset(0,10.)
assert env.sft_calls==40 and env.t==160
with torch.no_grad():a=bc.act(batch([ob]),deterministic=True)[0][0].cpu().numpy()
calls=env.sft_calls;env.step(a)
assert env.sft_calls==calls and env.t==161
assert np.allclose(np.array(env.trace[-1]['action']),a*np.array([.025,.025,.025,.35,.35,.35,1.]),atol=1e-7)
save('handoff-contract.json',dict(passed=True,actual_sft_controls=160,independent_full_rl_controls=1,additional_sft_calls_after_handoff=0,candidates=False,residual=False,denoiser_updates=False,FT=False,progress_reference='actual initialcamera observation',sft_device='CUDA; allarms share same seededprefixruntime'))

# Data comes from our copied simulator and actual frozen SFT prefixes.
# Families0..23 train,32..39 validation; development0..2 uses a distinct scene regime.
features=[];labels=[];groups=[];goals=[];directions=[]
collect_rng=np.random.default_rng(5042)
for group,family in enumerate(list(range(24))+list(range(32,40))):
 for repeat in range(2):
  goal=float(collect_rng.choice([5.,7.5,10.,15.,20.]));ob=reset(family,goal)
  direction=float(collect_rng.choice([-1.,0.,1.]))
  for t in range(41):
   features.append(feature(ob).cpu());labels.append(float((env.positions[-1]-env.positions[0])@env.scene.axis/.20));groups.append(family);goals.append(goal);directions.append(direction)
   if t==40:break
   with torch.no_grad():action=bc.act(batch([ob]),deterministic=True)[0][0].cpu().numpy()
   # Dataset coverage only: mix full BC actions with forward/backward exploration.
   if repeat==1:
    action[:3]+=.35*direction*env.scene.axis
    action[:3]+=collect_rng.normal(0,.08,3)
   ob,_,done,_=env.step(np.clip(action,-1,1))
  save('stage.json',dict(stage='collect_visual_progress_labels',episodes=group*2+repeat+1,planned=64))
x=torch.cat(features).to(device);y=torch.tensor(labels,device=device);g=torch.tensor(goals,device=device);families=np.array(groups)
train=torch.tensor(np.flatnonzero(families<24),device=device);val=torch.tensor(np.flatnonzero(families>=32),device=device)
assert len(set(families[train.cpu().numpy()])&set(families[val.cpu().numpy()]))==0
optimizer=torch.optim.AdamW(estimator.head.parameters(),lr=3e-4,weight_decay=1e-4)
torch.manual_seed(42);losses=[]
for update in range(3000):
 ids=train[torch.randint(len(train),(256,),device=device)];prediction=estimator.head(x[ids]).squeeze(-1)
 loss=nn.functional.smooth_l1_loss(prediction,y[ids],beta=.02);optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(estimator.head.parameters(),1.);optimizer.step()
 if (update+1)%500==0:save('stage.json',dict(stage='train_visual_progress',updates=update+1,loss=float(loss.detach())))
with torch.no_grad():prediction=estimator.head(x[val]).squeeze(-1);error_cm=(prediction-y[val]).abs()*20
predp=prediction*20/g[val];truep=y[val]*20/g[val];overshot=truep>1.10;under=truep<.90
coverage=int(overshot.sum());overshot_recall=float((predp[overshot]>1.05).float().mean()) if coverage else None
valmetrics=dict(status='completed',train_families=list(range(24)),validation_families=list(range(32,40)),train_samples=len(train),validation_samples=len(val),
 mae_cm=float(error_cm.mean()),p95_error_cm=float(torch.quantile(error_cm,.95)),overshot_samples=coverage,overshot_recall=overshot_recall,
 under_target_samples=int(under.sum()),under_target_recall=float((predp[under]<.95).float().mean()) if under.any() else None,
 inputs='two camera histories, actual initial image, EEF states, numeric goal; no time/FT/objecttruth/future',
 scale='unbounded predicted distance divided by requested distance; above100percent retained',scope='Task-specific ResNet18GN+learnedhead inspired byICVFE; not released Gemma model or referencevideo architecture reproduction')
valmetrics['learned_arm_gate']=bool(valmetrics['mae_cm']<=1 and coverage>=10 and overshot_recall>=.90)
save('progress-evaluation.json',valmetrics)
np.savez_compressed(out/'progress-validation.npz',predicted_cm=prediction.cpu().numpy()*20,true_cm=y[val].cpu().numpy()*20,goal_cm=g[val].cpu().numpy())
torch.save(dict(model=statecopy(estimator),validation=valmetrics),out/'progress-estimator.pt')
for p in estimator.parameters():p.requires_grad_(False)
estimator.eval();del x,y,features,optimizer,bc

cases=[(i,g) for i in range(3) for g in [5.,10.,15.,20.]]
def signal(mode,ob,previous):
 if mode=='none':return torch.zeros((1,3),device=device),0.
 if mode=='oracle':p=truth_progress()
 else:
  with torch.no_grad():p=float(estimator.head(feature(ob)).squeeze())*20/float(ob[3])
 prev=p if previous is None else previous
 return progress_signal(torch.tensor([p],device=device),torch.tensor([prev],device=device)),p

def evaluate(policy,mode,tag):
 rows=[]
 for family,goal in cases:
  ob=reset(family,goal,'development');s,previous=signal(mode,ob,None)
  while True:
   with torch.no_grad():action,_,_,_=policy.act_signal(batch([ob]),s,True)
   ob,_,done,metric=env.step(action[0].cpu().numpy());s,previous=signal(mode,ob,previous)
   if done:break
  rows.append(dict(family=family,goal=goal,metrics=metric,handoff={k:v for k,v in env.handoff.items() if k!='sft_calls'}))
  save(f'{mode}-{tag}-{family}-{goal}.json',dict(**rows[-1],trace=env.trace,time=env.time,block_position=np.array(env.positions).tolist(),diffusion_calls_after_handoff=env.sft_calls-env.calls_at_handoff))
 summary=dict(status='completed',mode=mode,episodes=12,successes=int(sum(r['metrics']['success_1cm'] for r in rows)),mean_error_cm=float(np.mean([r['metrics']['mae_m'] for r in rows])*100),rows=rows)
 save(f'{mode}-{tag}.json',summary);return summary

results=[]
for mode in ['none','oracle','learned']:
 torch.manual_seed(42);policy=ProgressActionPolicy(sft,bc_state).to(device)
 baseline=evaluate(policy,mode,'baseline')
 torch.manual_seed(42);env.rng=np.random.default_rng(42);env.prefix_steps=160
 ob=reset();s,previous=signal(mode,ob,None)
 opt=torch.optim.Adam([dict(params=list(policy.encoder.parameters()),lr=3e-6),dict(params=[p for n,p in policy.named_parameters() if not n.startswith('encoder.')],lr=3e-5)],eps=1e-5)
 start=time.monotonic();timings=[]
 for update in range(32):
  ustart=time.monotonic();buffer=[]
  for _ in range(512):
   with torch.no_grad():a,z,log,v=policy.act_signal(batch([ob]),s)
   nextob,reward,done,metric=env.step(a[0].cpu().numpy())
   buffer.append((ob,s[0].detach(),z[0].detach(),float(log[0]),float(v[0]),reward,done));ob=nextob;s,previous=signal(mode,ob,previous)
   if done:ob=reset();s,previous=signal(mode,ob,None)
  with torch.no_grad():nv=float(policy.with_signal(batch([ob]),s)[1][0])
  adv=np.zeros(512,np.float32);gae=0.
  for i in reversed(range(512)):
   keep=1-float(buffer[i][6]);delta=buffer[i][5]+.99*nv*keep-buffer[i][4];gae=delta+.99*.95*keep*gae;adv[i]=gae;nv=buffer[i][4]
  returns=torch.tensor(adv+np.array([b[4] for b in buffer],np.float32),device=device)
  advantages=torch.tensor((adv-adv.mean())/(adv.std()+1e-8),device=device);zs=torch.stack([b[2] for b in buffer]);signals=torch.stack([b[1] for b in buffer]);oldlog=torch.tensor([b[3] for b in buffer],device=device)
  early=False;kl=0.
  for epoch in range(2):
   for ids in torch.randperm(512,device=device).split(32):
    dist,v=policy.with_signal(batch([buffer[int(i)][0] for i in ids]),signals[ids]);log=policy.log_prob(dist,zs[ids]);difference=log-oldlog[ids];ratio=difference.exp();kl=float(((ratio-1)-difference).mean().detach())
    if kl>.03:early=True;break
    actor=-torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids]).mean();vl=(v-returns[ids]).square().mean()
    loss=actor+.5*vl-.001*dist.entropy().sum(-1).mean()
    assert torch.isfinite(loss)
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(policy.parameters(),.5);opt.step()
   if early:break
  torch.cuda.synchronize();timings.append(time.monotonic()-ustart)
  save('rl-progress.json',dict(mode=mode,update=update+1,rl_controls=(update+1)*512,seconds_per_update=timings[-1],kl=kl,early_stop=early,model_device=str(device)))
  if (update+1)%8==0:torch.save(dict(policy=statecopy(policy),optimizer=opt.state_dict(),mode=mode,update=update+1),out/f'{mode}-checkpoint.pt')
 final=evaluate(policy,mode,'final');results.append(dict(mode=mode,status='completed',baseline_successes=baseline['successes'],final_successes=final['successes'],baseline_error_cm=baseline['mean_error_cm'],final_error_cm=final['mean_error_cm'],rl_controls=16384,mean_seconds_per_update=float(np.mean(timings)),total_seconds=time.monotonic()-start))
 save('comparison.json',results);del policy,opt;torch.cuda.empty_cache()
save('result.json',dict(status='completed',arms=results,visual_progress_validation=valmetrics,seed=42,
 protocol='160actualfrozenSFTprefix+40directRLcontrols; full7D action; same native scorer, reward, initialization, PPO settings and16384controlbudget perarm',
 changes_from_v2='Allarms use tenfoldlowerlearningrates and sampledKLearlystop. Must compare arms withinthisrun, not attributev2difference solelytoprogress.',
 oracle='Privileged objecttruth diagnostic upperbound only; noFT. Learnedarm never receives objecttruth.',
 curriculum='Fixed prefix160 controlledmechanismtest; do not advance until benefit demonstrated.'))
env.close()
