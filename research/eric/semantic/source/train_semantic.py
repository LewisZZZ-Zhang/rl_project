"""Main model only: frozen general semantic IC-VFE + actual SFT/direct-action RL."""
import bootstrap
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
import json,time,copy,numpy as np,torch
from torch import nn
from dataclasses import replace
from dp_model import VisualDiffusionPolicy
from semantic_policy import ProgressActionPolicy,progress_signal
from semantic_vfe import FrozenSemanticVFE
from direct_env import DirectActionEnv
from forcevla_distance.environment import make_distance_env
from forcevla_distance.protocol import DistanceEpisode
ROOT=Path(__file__).resolve().parent.parent;O=ROOT/'output';O.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(42);D=torch.device('cuda:0')
def save(n,x):
 p=O/(n+'.tmp');p.write_text(json.dumps(x,indent=2));p.replace(O/n)
def batch(obs):return tuple(torch.as_tensor(np.stack(z),device=D) for z in zip(*obs))
def snapshot(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def semantic_ob(sim,ob):
 robot=sim.robots[0];controller=robot.part_controllers['right']
 side=sim.sim.render(camera_name='semantic_side',height=256,width=256)[::-1].copy()
 rgb=np.stack([ob['images']['distance_front'],ob['images']['robot0_eye_in_hand'],side]).transpose(0,3,1,2)
 proprio=np.r_[sim.sim.data.qpos[controller.qpos_index],sim.sim.data.qvel[controller.qvel_index],ob['state'][6]].astype(np.float32)
 return rgb,proprio
save('stage.json',dict(stage='loading_original_semantic_ICVFE',model_device='CUDA',model_only=True))
vfe=FrozenSemanticVFE(ROOT,D)
# Reference episodes precede policy execution. Their saved teacher actions are
# replayed once to produce matching camera observations in our copied task.
refs=np.load(ROOT/'assets/reference-actions.npz')
for goal in [5.,7.5,10.,15.,20.]:
 key=f'{goal:g}';scene=DistanceEpisode(**json.loads(str(refs['scene_'+key])))
 sim=make_distance_env(scene,render=True);ob=sim.observe();images=[];proprio=[]
 indices=list(range(200,-1,-30))[::-1]
 for t in range(201):
  if t in indices:
   a,b=semantic_ob(sim,ob);images.append(a);proprio.append(b)
  if t<200:ob=sim.step(refs['actions_'+key][t])
 vfe.add_reference(goal,np.stack(images),np.stack(proprio));sim.close()
 save('stage.json',dict(stage='cached_reference_demo',goal_cm=goal,valid_context_frames=len(images),original_slots=vfe.slots))
sft=VisualDiffusionPolicy();ck=torch.load(ROOT/'assets/sft.pt',map_location='cpu',weights_only=False);sft.load_state_dict(ck['ema']);del ck;sft.to(D).eval()
for p in sft.parameters():p.requires_grad_(False)
init=torch.load(ROOT/'assets/bc.pt',map_location='cpu',weights_only=False)['policy'];policy=ProgressActionPolicy(sft,init).to(D);del init
env=DirectActionEnv(sft);env.prefix_steps=160
last_progress=None;current_signal=None;vfe_calls=0

def observe_signal(ob,reset=False):
 global last_progress,current_signal,vfe_calls
 if reset or env.t%4==0:
  rgb,state=semantic_ob(env.sim,env.ob);p=vfe.predict(rgb,state,float(ob[3]));previous=p if reset or last_progress is None else last_progress
  current_signal=progress_signal(torch.tensor([p],device=D),torch.tensor([previous],device=D));last_progress=p;vfe_calls+=1
 return current_signal

def reset(family=None,goal=None,regime='train'):
 ob=env.reset(family,goal,regime);return ob,observe_signal(ob,True)

def evaluate(prefix):
 rows=[]
 for family in range(3):
  for goal in [5.,10.,15.,20.]:
   ob,s=reset(family,goal,'development');predictions=[]
   while True:
    predictions.append(dict(step=env.t,semantic_progress=last_progress))
    with torch.no_grad():a,_,_,_=policy.act_signal(batch([ob]),s,True)
    ob,_,done,metric=env.step(a[0].cpu().numpy());s=observe_signal(ob)
    if done:break
   row=dict(family=family,goal=goal,metrics=metric);rows.append(row)
   save(f'eval-prefix{prefix}-{family}-{goal}.json',dict(**row,semantic_progress=predictions,trace=env.trace,time=env.time,block_position=np.array(env.positions).tolist(),sft_calls_after_handoff=env.sft_calls-env.calls_at_handoff))
 return dict(prefix=prefix,successes=int(sum(x['metrics']['success_1cm'] for x in rows)),episodes=12,mean_error_cm=float(np.mean([x['metrics']['mae_m'] for x in rows])*100),rows=rows)

opt=torch.optim.Adam([dict(params=list(policy.encoder.parameters()),lr=3e-6),dict(params=[p for n,p in policy.named_parameters() if not n.startswith('encoder.')],lr=3e-5)],eps=1e-5)
stages=[]
for prefix in [160,128,96,64,32,16,0]:
 env.prefix_steps=prefix;ob,s=reset()
 for update in range(32):
  started=time.monotonic();buf=[]
  for _ in range(512):
   with torch.no_grad():a,z,log,v=policy.act_signal(batch([ob]),s)
   nextob,reward,done,metric=env.step(a[0].cpu().numpy());buf.append((ob,s[0].detach(),z[0].detach(),float(log[0]),float(v[0]),reward,done))
   ob=nextob;s=observe_signal(ob)
   if done:ob,s=reset()
  with torch.no_grad():nv=float(policy.with_signal(batch([ob]),s)[1][0])
  adv=np.zeros(512,np.float32);gae=0
  for i in reversed(range(512)):
   keep=1-float(buf[i][6]);delta=buf[i][5]+.99*nv*keep-buf[i][4];gae=delta+.99*.95*keep*gae;adv[i]=gae;nv=buf[i][4]
  returns=torch.tensor(adv+np.array([b[4] for b in buf],np.float32),device=D);advantages=torch.tensor((adv-adv.mean())/(adv.std()+1e-8),device=D)
  zs=torch.stack([b[2] for b in buf]);signals=torch.stack([b[1] for b in buf]);oldlogs=torch.tensor([b[3] for b in buf],device=D)
  stop=False
  for epoch in range(2):
   for ids in torch.randperm(512,device=D).split(32):
    dist,values=policy.with_signal(batch([buf[int(i)][0] for i in ids]),signals[ids]);logs=policy.log_prob(dist,zs[ids]);diff=logs-oldlogs[ids];ratio=diff.exp();kl=float(((ratio-1)-diff).mean().detach())
    if kl>.03:stop=True;break
    actor=-torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids]).mean();vl=(values-returns[ids]).square().mean();loss=actor+.5*vl-.001*dist.entropy().sum(-1).mean()
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite main-model trainingloss')
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(policy.parameters(),.5);opt.step()
   if stop:break
  torch.cuda.synchronize();save('rl-progress.json',dict(prefix=prefix,update=update+1,RL_controls=(update+1)*512,seconds_per_update=time.monotonic()-started,VFE_calls=vfe_calls,last_semantic_progress=last_progress,approximate_KL=kl))
  if (update+1)%8==0:torch.save(dict(policy=snapshot(policy),optimizer=opt.state_dict(),prefix=prefix,update=update+1),O/'main-checkpoint.pt')
 result=evaluate(prefix);stages.append(result);save('curriculum.json',stages)
 if result['successes']<10:break
save('result.json',dict(status='completed',method='frozen original shared semanticICVFE + direct full-action PPO',main_model_only=True,seed=42,stages=stages,progress_definition='1+E[201valuebins], conditioned on current observation, language, and preavailable reference demo; no displacementfraction',VFE_calls=vfe_calls,scope='Panda3camera/jointpositionvelocitygripper15 mapping differs from pretrained embodiment; crossdomain behavior measured here, not assumed. VFE5Hz cachedsignal; actions20Hz. Native reward/scorer unchanged.'))
env.close()
