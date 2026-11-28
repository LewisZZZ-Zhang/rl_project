import os,sys,json
from pathlib import Path
BASE=Path(os.environ['BC_WORKSPACE']);B=Path(os.environ['WARP_WORKSPACE']);O=B/'output';sys.path.insert(0,str(BASE/'source'))
from joint_common import load_models,torch,D,JointEnv,JointVideo,TEXTS
O=B/'output'
_,policy=load_models();policy.load_state_dict(torch.load(O/'warp-checkpoint.pt',map_location=D,weights_only=False)['policy']);policy.eval();policy.freeze_text();e=JointEnv(policy,None);rows=[]
try:
 for task in range(3):
  for initial in range(50):
   video=JointVideo(O/f'rollout-task{task}-init{initial}.mp4',TEXTS[task]) if initial in [30,31,32] else None;e.video=video;ob=e.reset(task,initial)
   while not e.done:
    with torch.no_grad():a,_,_,_=policy.act_signal(e.batch(ob),None,True)
    ob,_,_,_=e.step(a[0].cpu().numpy())
   if video:video.close()
   e.video=None;row=dict(task=task,initial=initial,success=e.success,controls=e.t);rows.append(row);(O/f'eval-task{task}-init{initial}.json').write_text(json.dumps(row))
finally:e.close()
(O/'result.json').write_text(json.dumps(dict(status='completed',episodes=150,successes=sum(r['success'] for r in rows),by_task={str(t):sum(r['success'] for r in rows if r['task']==t) for t in range(3)},rows=rows),indent=2))
