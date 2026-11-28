"""Main model only: existing DP backbone and learned reference-stage progress + direct-actionRL."""
import bootstrap
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
import json,time,copy,numpy as np,torch
from torch import nn
from dataclasses import replace
from dp_model import VisualDiffusionPolicy
from language_policy import LanguageActionPolicy, instruction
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
def batch(obs):return tuple(list(z) if i==3 else torch.as_tensor(np.stack(z),device=D) for i,z in enumerate(zip(*obs)))
def snapshot(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def save_checkpoint(payload,name='main-checkpoint.pt'):
 temporary=O/(name+'.tmp');torch.save(payload,temporary);temporary.replace(O/name)

sft=VisualDiffusionPolicy();ck=torch.load(ROOT/'assets/sft.pt',map_location='cpu',weights_only=False);sft.load_state_dict(ck['ema']);del ck;sft.to(D).eval()
init=torch.load(ROOT/'assets/bc.pt',map_location='cpu',weights_only=False)['policy']
policy=LanguageActionPolicy(sft,init).to(D)
policy.load_state_dict(torch.load(ROOT/'assets/eval-policy.pt',map_location=D,weights_only=False)['policy']);policy.eval();policy.freeze_text()
env=DirectActionEnv(sft);env.prefix_steps=0;env.sft_handoff_ready=None
rows=[]
cases=[(f,g,v) for f in range(3) for g in [5.,10.,15.,20.] for v in [1,3,6]]+[(f,g,0) for f in range(3) for g in [6.,12.]]
for family,goal,variant in cases:
 text=instruction(goal,variant) if variant!=6 else f'Please push the block forward a distance of {goal:g} centimeters.'
 video=RolloutVideo(O/f'rollout-{family}-{goal:g}cm-v{variant}.mp4',goal)
 env.frame_callback=video.write;ob=env.reset(family,goal,'development')
 while True:
  textob=(ob[0],ob[1],ob[2],text,ob[4])
  with torch.no_grad():a,_,_,_=policy.act_signal(batch([textob]),None,True)
  ob,_,done,metric=env.step(a[0].cpu().numpy())
  if done:break
 env.frame_callback=None;video.close()
 row=dict(family=family,goal_cm=goal,variant=variant,instruction=text,metrics=metric,handoff=env.handoff,sft_calls_after_handoff=env.sft_calls-env.calls_at_handoff)
 rows.append(row)
 save(f'eval-{family}-{goal:g}cm-v{variant}.json',dict(**row,trace=env.trace,time=env.time,block_position=np.array(env.positions).tolist()))
 save('stage.json',dict(completed_episodes=len(rows),total_episodes=len(cases)))
env.close()
save('result.json',dict(status='completed',evaluation_only=True,optimizer_updates=0,scalar_goal_input=False,VFE_calls=0,prefix_controls=0,checkpoint='language-direct-v2/output/checkpoint-prefix0.pt',episodes=len(rows),successes=sum(r['metrics']['success_1cm'] for r in rows),mean_error_cm=float(np.mean([r['metrics']['mae_m'] for r in rows])*100),rows=rows))
