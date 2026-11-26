"""Main model only: existing DP backbone and learned reference-stage progress + direct-actionRL."""
import bootstrap
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
import json,time,copy,numpy as np,torch
from torch import nn
from dataclasses import replace
from dp_model import VisualDiffusionPolicy
from semantic_policy import ProgressActionPolicy,progress_signal
from learned_progress import DemonstrationProgress
from rollout_video import RolloutVideo
from direct_env import DirectActionEnv
from forcevla_distance.environment import make_distance_env
from forcevla_distance.protocol import DistanceEpisode
ROOT=Path(__file__).resolve().parent.parent;O=ROOT/'output';O.mkdir(exist_ok=True)
run_config=json.loads((ROOT/'run-config.json').read_text()) if (ROOT/'run-config.json').exists() else {}
torch.set_num_threads(4);torch.manual_seed(42);D=torch.device('cuda:0')
rollout_controls=int(run_config.get('rollout_controls',512))
updates_per_stage=int(run_config.get('updates_per_stage',128))
minibatch_size=int(run_config.get('minibatch_size',32))
progress_enabled=bool(run_config.get('progress_enabled',True))
def save(n,x):
 p=O/(n+'.tmp');p.write_text(json.dumps(x,indent=2));p.replace(O/n)
def batch(obs):return tuple(torch.as_tensor(np.stack(z),device=D) for z in zip(*obs))
def snapshot(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def save_checkpoint(payload,name='main-checkpoint.pt'):
 temporary=O/(name+'.tmp');torch.save(payload,temporary);temporary.replace(O/name)

sft=VisualDiffusionPolicy();ck=torch.load(ROOT/'assets/sft.pt',map_location='cpu',weights_only=False);sft.load_state_dict(ck['ema']);del ck;sft.to(D).eval()
init=torch.load(ROOT/'assets/bc.pt',map_location='cpu',weights_only=False)['policy']
policy=ProgressActionPolicy(sft,init).to(D)
policy.load_state_dict(torch.load(ROOT/'assets/eval-policy.pt',map_location=D,weights_only=False)['policy']);policy.eval()
env=DirectActionEnv(sft);env.prefix_steps=24;env.sft_handoff_ready=None
rows=[]
for family in range(3):
 video=RolloutVideo(O/f'rollout-{family}-12cm.mp4',12.)
 env.frame_callback=video.write
 ob=env.reset(family,12.,'development')
 while True:
  with torch.no_grad():a,_,_,_=policy.act_signal(batch([ob]),torch.zeros((1,3),device=D),True)
  ob,_,done,metric=env.step(a[0].cpu().numpy())
  if done:break
 env.frame_callback=None;video.close()
 row=dict(family=family,goal_cm=12.,metrics=metric,handoff=env.handoff,sft_calls_after_handoff=env.sft_calls-env.calls_at_handoff)
 rows.append(row)
 save(f'eval-{family}-12cm.json',dict(**row,trace=env.trace,time=env.time,block_position=np.array(env.positions).tolist()))
 save('stage.json',dict(completed_episodes=len(rows),total_episodes=3))
env.close()
save('result.json',dict(status='completed',evaluation_only=True,optimizer_updates=0,progress_enabled=False,VFE_calls=0,checkpoint='no-vfe-ablation-v1/output/checkpoint-prefix24.pt',training_goals_cm=[5,7.5,10,15,20],evaluation_goal_cm=12.,prefix_controls=24,episodes=3,successes=sum(r['metrics']['success_1cm'] for r in rows),mean_error_cm=float(np.mean([r['metrics']['mae_m'] for r in rows])*100),rows=rows))
