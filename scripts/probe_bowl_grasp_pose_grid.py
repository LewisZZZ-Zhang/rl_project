"""Engineering-only fixed grasp-position grid at the reviewed minus-90-degree yaw."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from robosuite.utils import transform_utils as transforms
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT
from probe_bowl_grasp_geometry import record,geometry


def rotation_error(target,current):
    q=transforms.mat2quat(target@current.T)
    if q[3]<0:q=-q
    return transforms.quat2axisangle(q)


def cabinet_contacts(env):
    model,data=env.native.sim.model,env.native.sim.data;rows=[]
    for i in range(data.ncon):
        c=data.contact[i];names=[model.geom_id2name(int(g)) or '' for g in (c.geom1,c.geom2)]
        if any(n.startswith(('robot0_','gripper0_')) for n in names) and any(n.startswith('wooden_cabinet_1_') for n in names):
            force=np.zeros(6);mujoco.mj_contactForce(model._model,data._data,i,force)
            rows.append(dict(geoms=names,normal_force=float(force[0])))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    config=json.loads((ROOT/'configs/native-5090/kl-bowl/long.json').read_text())
    if config['fingerprint']!=fingerprint() or '5090' not in torch.cuda.get_device_name(0):raise ValueError('Require native 5090 runtime')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(1);episodes=[];geometries={}
    env=LadderEnv('place_bowl','train',250,False,render_mode='rgb_array')
    try:
        c=env.native.robots[0].controller
        if not c.use_delta or not np.allclose(c.output_max,[.05,.05,.05,.5,.5,.5]):raise ValueError('Unexpected action scaling')
        for x_offset,z_offset in ((x,z) for x in (-.04,0.,.04) for z in (.015,.03)):
            yaw=-90
            label=f"yaw{yaw}_x{x_offset:+.3f}_z{z_offset:.3f}"
            for state in range(4):
                env.reset(seed=997+state,options={'initial_state_id':state})
                native=env.native;robot=native.robots[0];data=native.sim.data
                initial_z=float(data.body_xpos[native.obj_body_id['akita_black_bowl_1']][2]);initial=record(env,initial_z)
                g=geometry(env)
                if state in geometries and geometries[state]!=g:raise ValueError('Unpaired resets')
                geometries[state]=g
                a=np.deg2rad(yaw);rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
                orientation=rz@data.site_xmat[robot.eef_site_id].reshape(3,3).copy()
                grip=np.array(initial['bowl_xyz'])+[x_offset,0,z_offset]
                hover=grip.copy();hover[2]=initial_z+.15
                lift=grip.copy();lift[2]=initial_z+.25
                trace=[];writer=imageio.get_writer(args.output/f'{label}_state{state}.mp4',fps=20) if state==0 else None
                try:
                    if writer is not None:writer.append_data(env.render())
                    for step in range(250):
                        phase='hover' if step<40 else 'descend' if step<80 else 'close' if step<100 else 'lift' if step<200 else 'hold'
                        target=hover if phase=='hover' else grip if phase in ('descend','close') else lift
                        action=np.zeros(7,dtype=np.float32)
                        action[:3]=np.clip(.5*(target-data.site_xpos[robot.eef_site_id])/.05,-.5,.5)
                        error=rotation_error(orientation,data.site_xmat[robot.eef_site_id].reshape(3,3))
                        action[3:6]=np.clip(error/.5,-.5,.5)
                        action[6]=-1 if step<80 else 1
                        _,reward,done,truncated,_=env.step(action)
                        trace.append(dict(step=step+1,phase=phase,action=action.tolist(),native_reward=reward,
                            orientation_error_rad=float(np.linalg.norm(rotation_error(orientation,data.site_xmat[robot.eef_site_id].reshape(3,3)))),
                            cabinet_contacts=cabinet_contacts(env),**record(env,initial_z)))
                        if writer is not None:writer.append_data(env.render())
                        if done or truncated:break
                finally:
                    if writer is not None:writer.close()
                raw=json.dumps(dict(initial=initial,target_orientation=orientation.tolist(),grip_target=grip.tolist(),trajectory=trace),indent=2)+'\n'
                (args.output/f'{label}_state{state}_trajectory.json').write_text(raw)
                episodes.append(dict(yaw_degrees=yaw,x_offset_m=x_offset,z_offset_m=z_offset,label=label,initial_state_id=state,steps=len(trace),ever_grasp=any(r['grasp_contact'] for r in trace),
                    max_lift=max(r['bowl_lift'] for r in trace),final_lift=trace[-1]['bowl_lift'],final_contact=trace[-1]['grasp_contact'],
                    cabinet_contact_steps=sum(bool(r['cabinet_contacts']) for r in trace),
                    close_phase_final_eef_xyz=trace[99]['eef_xyz'],success=trace[-1]['is_success'],trajectory_sha256=hashlib.sha256(raw.encode()).hexdigest()))
    finally:env.close()
    result=dict(engineering_only=True,privileged_scripted_actions=True,learned_policy=False,training_steps=0,
        initial_state_split='train',initial_state_ids=list(range(4)),yaw_degrees=[-90],x_offsets_m=[-.04,0.,.04],height_offsets_m=[.015,.03],
        episodes=episodes,initial_geometries=geometries,fingerprint=fingerprint(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256((ROOT/'scripts/probe_bowl_grasp_geometry.py').read_bytes()).hexdigest(),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        note='Six position targets were fixed before this run after the yaw probes showed reduced cabinet contact at -90 degrees. This is an exploratory training-state engineering grid, not a preregistered learning experiment. Same 40/40/20/100/50-step phases, four training states and action bounds. Privileged scripted targets are not a learned policy; no placement phase, no formal score, no validation tuning.')
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(episodes,indent=2))


if __name__=='__main__':main()
