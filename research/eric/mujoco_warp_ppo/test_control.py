import os,json,time
from pathlib import Path
import numpy as np
import torch
from batched_osc import torque
B=Path(os.environ['WARP_WORKSPACE']);torch.set_num_threads(4);rows=[]
for task in range(3):
 for case in range(2):
  r=np.load(B/f'assets/control-task{task}-case{case}.npz')
  args={k:torch.tensor(r[k],device='cuda',dtype=torch.float64) for k in r.files if k!='expected'}
  for k in args:
   if k not in ['kp','kd']:args[k]=args[k][None].expand(128,*args[k].shape)
  actual=torque(**args);error=float((actual[0]-torch.tensor(r['expected'],device='cuda')).abs().max())
  assert error<1e-4,(task,case,error)
  args={k:v.float() for k,v in args.items()}
  for _ in range(3):torque(**args)
  torch.cuda.synchronize();t=time.monotonic()
  for _ in range(20):torque(**args)
  torch.cuda.synchronize();rows.append(dict(task=task,case=case,max_torque_error=error,batch128_seconds=(time.monotonic()-t)/20))
(B/'output/controller-result.json').write_text(json.dumps(rows,indent=2))
