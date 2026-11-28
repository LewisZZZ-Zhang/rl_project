import os,time,json,traceback
from pathlib import Path
B=Path(os.environ['WARP_WORKSPACE']);r=dict(started_at=time.time());rows=[]
try:
 from warp_control import WarpControl,torch,wp
 from PIL import Image
 for task in range(3):
  env=WarpControl(task,128);before=env.render()[0].cpu().numpy()
  for i,im in enumerate(before):Image.fromarray(im).save(B/f'output/visual-task{task}-camera{i}.png')
  action=torch.zeros((128,7),device='cuda');action[:,6]=-1
  env.step(action);torch.cuda.synchronize();start=time.monotonic()
  for _ in range(3):env.step(action);env.render()
  torch.cuda.synchronize();duration=time.monotonic()-start
  assert bool(torch.isfinite(wp.to_torch(env.d.qpos)).all())
  rows.append(dict(task=task,nworld=128,control_hz=20,batched_controls_per_second=128*3/duration,scope='zero-action OSC plus physics plus cameras; excludes policy inference and learning'))
  del env
 (B/'output/warp-control-result.json').write_text(json.dumps(rows,indent=2));r['status']='completed'
except BaseException:r.update(status='failed',error=traceback.format_exc());traceback.print_exc()
r['finished_at']=time.time();p=B/'output/warp-control-terminal.tmp';p.write_text(json.dumps(r));p.replace(B/'output/warp-control-terminal.json')
