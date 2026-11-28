import os,sys,json
from pathlib import Path
import numpy as np
from PIL import Image
B=Path(os.environ['WARP_WORKSPACE']);BASE=Path(os.environ['BC_WORKSPACE']);sys.path.insert(0,str(BASE/'source'))
from joint_common import JointEnv
env=JointEnv(None,None)
try:
 for task in range(3):
  env.reset(task,0);robot=env.env.robots[0];c=robot.controller;c.update(force=True)
  native=env.env.env
  info=dict(qpos_index=list(c.qpos_index),qvel_index=list(c.qvel_index),eef_name=c.eef_name,
            kp=c.kp.tolist(),kd=c.kd.tolist(),scale_max=c.output_max.tolist(),scale_min=c.output_min.tolist(),
            arm_actuators=list(robot._ref_joint_actuator_indexes),gripper_actuators=list(robot._ref_gripper_joint_actuator_indexes),
            initial_joint=c.initial_joint.tolist())
  (B/f'assets/controller{task}.json').write_text(json.dumps(info,indent=2,default=int))
  for camera in ['agentview','robot0_eye_in_hand']:
   Image.fromarray(env.ob[camera+'_image'][::-1]).save(B/f'output/native-task{task}-{camera}.png')
  for case,action in enumerate([np.array([.1,-.2,.1,.02,-.03,.04]),np.zeros(6)]):
   c.set_goal(action);expected=c.run_controller()
   np.savez(B/f'assets/control-task{task}-case{case}.npz',mass=c.mass_matrix,jac=c.J_full,pos=c.ee_pos,ori=c.ee_ori_mat,
            velocity=np.r_[c.ee_pos_vel,c.ee_ori_vel],qpos=c.joint_pos,qvel=c.joint_vel,initial=c.initial_joint,
            bias=c.torque_compensation,goalpos=c.goal_pos,goalori=c.goal_ori,kp=c.kp,kd=c.kd,expected=expected)
finally:env.close()
