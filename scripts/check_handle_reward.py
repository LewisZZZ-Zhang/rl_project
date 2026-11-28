"""Real simulator checks for handle shaping; these are not policy evaluations."""
import json
from pathlib import Path
import numpy as np
from ppo_report.env import DrawerEnv, DUMMY, JOINT, proximity, potential_reward

def main():
 e=DrawerEnv('open',time_cost=.001,horizon=2,reach_beta=.25)
 try:
  obs,info=e.reset(seed=7,options={'initial_state_id':0})
  sim=e.native.sim;handle=sim.data.geom_xpos[e.handle_geom].copy();grip=sim.data.site_xpos[e.grip_site].copy()
  assert obs['state'].shape==(8,) and obs['agentview'].shape==(3,224,224)
  q=float(sim.data.get_joint_qpos(JOINT));sim.data.set_joint_qpos(JOINT,q-.02);sim.forward()
  moved=sim.data.geom_xpos[e.handle_geom].copy()-handle
  assert np.isclose(np.linalg.norm(moved),.02)
  sim.data.set_joint_qpos(JOINT,q);sim.forward()
  phi=info['reach_potential'];timesteps=[]
  for i in range(2):
   _,reward,done,truncated,info=e.step(DUMMY)
   assert not done and truncated==(i==1)
   expected=potential_reward(phi,info['reach_potential'],.25,.99,False)
   assert np.isclose(reward,info['base_reward']+expected)
   assert info['shaping_next_potential']>0
   timesteps.append(dict(reward=reward,**info));phi=info['reach_potential']
  e.reset(seed=7,options={'initial_state_id':0})
  # Construct a success only to test terminal accounting, never count it as learned behavior.
  e.native.sim.data.set_joint_qpos(JOINT,-.15);e.native.sim.forward()
  previous=e.reach_phi
  _,reward,done,truncated,success_info=e.step(DUMMY)
  assert done and not truncated and success_info['shaping_next_potential']==0
  assert np.isclose(success_info['reach_reward'],-.25*previous)
  record=dict(passed=True,scope='engineering only; manipulated joint for terminal test; no research success score',handle_geom=e.native.sim.model.geom_id2name(e.handle_geom),grip_site=e.native.sim.model.site_id2name(e.grip_site),handle_world=handle.tolist(),grip_world=grip.tolist(),initial_distance=float(np.linalg.norm(handle-grip)),handle_motion_for_minus_002_joint=moved.tolist(),timeout_preserves_potential=True,success_zeroes_potential=True,observation_state_dim=8,timeout_steps=timesteps,success_boundary=success_info)
  Path('.runtime/handle_reward_check.json').write_text(json.dumps(record,indent=2)+'\n')
  print(json.dumps({k:v for k,v in record.items() if k not in ['timeout_steps','success_boundary']}))
 finally:e.close()

if __name__=='__main__':main()
