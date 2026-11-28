"""Frozen BC actor evaluation on the same 150 initial states as RL; no updates."""
from joint_common import *
import joint_common as common
O=B/'bc-actor-eval';O.mkdir(exist_ok=True);common.O=O
torch.set_num_threads(4);torch.manual_seed(42)
sft,policy=load_models();policy.load_state_dict(torch.load(B/'output/joint-bc.pt',map_location=D,weights_only=False)['policy']);policy.freeze_text();policy.eval()
env=JointEnv(policy,None);env.prefix=0
def batch(obs):return tuple(list(z) if i==3 else torch.as_tensor(np.stack(z),device=D) for i,z in enumerate(zip(*obs)))
def evaluate(prefix):
 rows=[]
 for task in range(3):
  for initial in range(50):
   video=JointVideo(O/f'rollout-prefix{prefix}-task{task}-init{initial}.mp4',TEXTS[task]) if initial in [30,31,32] else None
   env.video=video;ob=env.reset(task,initial)
   while not env.done:
    with torch.no_grad():a,_,_,_=policy.act_signal(batch([ob]),None,True)
    env.execute(a[0].cpu().numpy(),'bc');ob=env.obs()
   if video:video.close()
   env.video=None
   row=dict(task=task,instruction=TEXTS[task],initial_state=initial,success=env.success,actual_SFT_controls=env.handoff,BC_actor_controls=sum(t['phase']=='bc' for t in env.trace),total_controls=env.t)
   rows.append(row);save(f'eval-prefix{prefix}-task{task}-init{initial}.json',dict(**row,trace=env.trace))
 return dict(prefix=prefix,episodes=len(rows),successes=sum(r['success'] for r in rows),by_task={str(i):dict(successes=sum(r['success'] for r in rows if r['task']==i),episodes=50,reserved_initial_state_successes=sum(r['success'] for r in rows if r['task']==i and r['initial_state']>=30),reserved_initial_state_episodes=20) for i in range(3)},rows=rows)
try:
 result=evaluate(0);result.update(status='completed',scope='frozen pre-PPO BC actor; zero SFT prefix; no optimizer updates; official 150 initial states',checkpoint='output/joint-bc.pt')
 save('result.json',result)
finally:env.close()
