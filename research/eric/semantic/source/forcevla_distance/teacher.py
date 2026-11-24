"""Privileged demonstration teacher; target controls pose, never force."""
import numpy as np
from scipy.spatial.transform import Rotation
from forcevla_distance.protocol import score_episode

def run_teacher(scene,*,env=None,render=False):
    from forcevla_distance.environment import make_distance_env
    owned=env is None
    if owned:env=make_distance_env(scene,render)
    try:
        obs=env.observe();observations=[obs];actions=[];positions=[env.truth()['block_position']];times=[obs['time_s']]
        start=positions[0].copy();initial=obs['state'].copy();contact_steps=0
        hold=None
        for i in range(200):
            current=obs['state'];truth=env.truth();progress=(truth['block_position']-start)@scene.axis
            error=scene.distance_m-progress
            if hold is None and error<=.0015:hold=current[:3].copy()
            if hold is None:
                # Bounded OSC pose lead; slows over final centimeter, identical rule for all targets.
                travel=min(.012,max(.001,error*.5))
                goal=current[:3]+scene.axis*travel
                goal+=initial[:3]-current[:3]-scene.axis*((initial[:3]-current[:3])@scene.axis)
            else:goal=hold
            rotation=Rotation.from_rotvec(initial[3:6])*Rotation.from_rotvec(current[3:6]).inv()
            action=np.r_[np.clip(goal-current[:3],-.025,.025),rotation.as_rotvec(),1.].astype(np.float32)
            obs=env.step(action);actions.append(action);observations.append(obs)
            truth=env.truth();positions.append(truth['block_position']);times.append(obs['time_s']);contact_steps+=int(truth['gripper_contact'])
        return {'observations':observations,'actions':np.stack(actions),'block_position':np.stack(positions),'time_s':np.array(times),
            'contact_steps':contact_steps,'metrics':score_episode(scene,times,positions,initial_position=start)}
    finally:
        if owned:env.close()
