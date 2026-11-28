import os,sys,json
from pathlib import Path
import numpy as np
B=Path(os.environ['WARP_WORKSPACE']);BASE=Path(os.environ['BC_WORKSPACE']);sys.path.insert(0,str(BASE/'source'))
from joint_common import JointEnv,state7
from PIL import Image
e=JointEnv(None,None)
try:
 for task in range(3):
  rows=[]
  for initial in range(50):
   e.reset(task,initial);native=e.env.env;robot=e.env.robots[0]
   rows.append((native.sim.data.qpos.copy(),native.sim.data.qvel.copy(),native.sim.data.ctrl.copy(),robot.gripper.current_action.copy(),state7(e.ob)))
  joints=native.get_object('microwave_1').joints if task==1 else native.object_sites_dict['wooden_cabinet_1_top_region'].joints
  meta=json.loads((B/f'assets/controller{task}.json').read_text());meta.update(eef_body=robot.robot_model.eef_name,gripper_qpos=list(robot._ref_gripper_joint_pos_indexes),goal_qpos=int(native.sim.model.get_joint_qpos_addr(joints[0])))
  (B/f'assets/controller{task}.json').write_text(json.dumps(meta,default=int,indent=2))
  np.savez(B/f'assets/resets{task}.npz',**{k:np.stack([r[j] for r in rows]) for j,k in enumerate(['qpos','qvel','ctrl','grip','state'])})
finally:e.close()
