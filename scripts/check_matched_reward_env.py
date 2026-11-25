"""Engineering-only parity of physics/observations and legacy reward arithmetic."""
import argparse
import json
import numpy as np
from rl_project.matched_reward_env import HandcraftedFixedHorizonEnv
from rl_project.learned_progress_env import FixedHorizonProgressEnv,progress_transition
from rl_project.grasp_pose_reward import potential_value,GRASP_OFFSET,TARGET_ORIENTATIONS
from rl_project.grasp_clearance_reward import CLEARANCE_MARGIN

def independent_potential(env):
    data=env.native.sim.data;robot=env.native.robots[0]
    bowl=data.body_xpos[env.native.obj_body_id['akita_black_bowl_1']]
    target=data.get_site_xpos('wooden_cabinet_1_top_region')
    distance=np.linalg.norm(data.site_xpos[robot.eef_site_id]-(bowl+GRASP_OFFSET))
    rot=data.site_xmat[robot.eef_site_id].reshape(3,3)
    alignment=(1+max(np.clip((np.trace(t@rot.T)-1)/2,-1,1) for t in TARGET_ORIENTATIONS))/2
    grasp=float(env.native._check_grasp(robot.gripper,env.native.objects_dict['akita_black_bowl_1']))
    clearance=1-np.tanh(max(0.,target[2]+CLEARANCE_MARGIN-bowl[2])/.20)
    return .20*(1-np.tanh(distance/.18))*alignment+.25*grasp+.25*grasp*clearance+.30*(1-np.tanh(np.linalg.norm(bowl-target)/.30))-1

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args()
    a=HandcraftedFixedHorizonEnv(horizon=3);b=FixedHorizonProgressEnv(horizon=3);rows=[]
    try:
        for sid in [0,1,2]:
            oa,ia=a.reset(seed=991+sid,options={'initial_state_id':sid})
            ob,ib=b.reset(seed=991+sid,options={'initial_state_id':sid})
            assert ia==ib=={} and all(np.array_equal(oa[k],ob[k]) for k in oa)
            for step in range(3):
                previous=independent_potential(a)
                action=np.array([.01,-.01,.01,0.,0.,0.,(-1 if step<2 else 1)],np.float32)
                oa,ra,ta,xa,ia=a.step(action);ob,rb,tb,xb,ib=b.step(action)
                assert all(np.array_equal(oa[k],ob[k]) for k in oa)
                assert np.array_equal(a.native.sim.get_state().flatten(),b.native.sim.get_state().flatten())
                assert ta==tb==(step==2) and not xa and not xb and ia==ib=={} and rb==0
                # Only this engineering audit queries the outcome on both clones.
                native=float(b.native.reward(action))
                expected=native+.99*(0. if ta else independent_potential(b))-previous
                assert abs(ra-expected)<1e-12,(ra,expected)
                rows.append(dict(initial_state_id=sid,step=step,reward=ra,expected=expected,terminal=ta))
        rew,previous,ending=progress_transition(np.array([.8],np.float32),np.array([.1],np.float32),np.array([True]),{0:np.float32(.3)})
        assert np.allclose(rew,[-.5]) and np.allclose(previous,[.1]) and np.allclose(ending,[.3])
        result=dict(passed=True,engineering_only=True,transitions_per_branch=9,observations_and_physics_bitwise_equal=True,
            legacy_formula_verified=True,fixed_terminal_verified=True,negative_vfe_terminal_reward_verified=True,rows=rows)
        from pathlib import Path
        Path(args.output).write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:a.close();b.close()
if __name__=='__main__':main()
