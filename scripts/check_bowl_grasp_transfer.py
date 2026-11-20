"""Repeat fixed center/edge scripted probes on all training states; no PPO score."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import numpy as np
import torch

from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT
from probe_bowl_grasp_geometry import record, geometry
from probe_bowl_grasp_pose_grid import rotation_error, cabinet_contacts


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((ROOT/'configs/native-5090/kl-bowl/long.json').read_text())
    if config['fingerprint'] != fingerprint() or '5090' not in torch.cuda.get_device_name(0):
        raise ValueError('Require frozen native 5090 runtime')
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), ROOT/'scripts/probe_bowl_grasp_geometry.py',
               ROOT/'scripts/probe_bowl_grasp_pose_grid.py', ROOT/'scripts/diagnose_bowl_policy.py']
    for source in sources:
        (args.output/source.name).write_bytes(source.read_bytes())
    protocol = dict(engineering_only=True, privileged_scripted_actions=True, learned_policy=False,
        training_steps=0, initial_state_split='train', initial_state_ids=list(range(30)),
        discovery_state_ids=list(range(4)), additional_state_ids=list(range(4,30)), repeats=2,
        positions={'center': [0,0,.015], 'edge': [.04,0,.015]}, yaw_degrees=-90,
        hold_lift_threshold_m=.10, fingerprint=fingerprint(),
        source_sha256={p.name:sha(p) for p in sources},
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip()),
        note='Center and positive-x edge at 1.5 cm were fixed before extension. Same controller, '
        '40/40/20/100/50-step phases and 250-step horizon as discovery. Two independently '
        'constructed environments; full trajectories must repeat exactly. No validation states, '
        'no placement phase, no formal learning score. Discovery states are reported separately.')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    torch.set_num_threads(1)
    episodes=[]
    for repeat in range(2):
        env=LadderEnv('place_bowl','train',250,False,render_mode='rgb_array')
        try:
            controller=env.native.robots[0].controller
            if not controller.use_delta or not np.allclose(controller.output_max,[.05,.05,.05,.5,.5,.5]):
                raise ValueError('Unexpected action scaling')
            for label,offset in protocol['positions'].items():
                for state in protocol['initial_state_ids']:
                    env.reset(seed=997+state,options={'initial_state_id':state})
                    native=env.native;robot=native.robots[0];data=native.sim.data
                    initial_z=float(data.body_xpos[native.obj_body_id['akita_black_bowl_1']][2])
                    initial=record(env,initial_z)
                    yaw=np.deg2rad(-90)
                    rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
                    orientation=rz@data.site_xmat[robot.eef_site_id].reshape(3,3).copy()
                    grip=np.array(initial['bowl_xyz'])+offset
                    hover=grip.copy();hover[2]=initial_z+.15
                    lift=grip.copy();lift[2]=initial_z+.25
                    name=f'{label}_state{state}_repeat{repeat}'
                    trace=[]
                    writer=imageio.get_writer(args.output/f'{name}.mp4',fps=20) if state==0 and repeat==0 else None
                    initial_geometry=geometry(env)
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
                                cabinet_contacts=cabinet_contacts(env),**record(env,initial_z)))
                            if writer is not None:writer.append_data(env.render())
                            if done or truncated:break
                    finally:
                        if writer is not None:writer.close()
                    raw=json.dumps(dict(initial=initial,geometry=initial_geometry,
                        target_orientation=orientation.tolist(),grip_target=grip.tolist(),trajectory=trace),indent=2)+'\n'
                    path=args.output/f'{name}_trajectory.json';path.write_text(raw)
                    if repeat and raw != (args.output/f'{label}_state{state}_repeat0_trajectory.json').read_text():
                        raise ValueError(f'Nonrepeating physics: {label}, {state}')
                    hold=[r for r in trace if r['phase']=='hold']
                    row=dict(label=label,initial_state_id=state,repeat=repeat,steps=len(trace),
                        discovery_state=state<4,ever_grasp=any(r['grasp_contact'] for r in trace),
                        final_contact=trace[-1]['grasp_contact'],max_lift=max(r['bowl_lift'] for r in trace),
                        final_lift=trace[-1]['bowl_lift'],
                        final_contact_and_lift=bool(trace[-1]['grasp_contact'] and trace[-1]['bowl_lift']>.10),
                        continuous_hold=bool(len(hold)==50 and all(r['grasp_contact'] and r['bowl_lift']>.10 for r in hold)),
                        cabinet_contact_steps=sum(bool(r['cabinet_contacts']) for r in trace),
                        success=trace[-1]['is_success'],trajectory_sha256=sha(path))
                    episodes.append(row)
                    print(json.dumps(row),flush=True)
        finally:env.close()
    groups=[]
    for label in protocol['positions']:
        for split,ids in [('discovery',range(4)),('additional',range(4,30)),('all',range(30))]:
            rows=[r for r in episodes if r['repeat']==0 and r['label']==label and r['initial_state_id'] in ids]
            groups.append(dict(label=label,split=split,episodes=len(rows),
                ever_grasp=sum(r['ever_grasp'] for r in rows),final_contact_and_lift=sum(r['final_contact_and_lift'] for r in rows),
                continuous_hold=sum(r['continuous_hold'] for r in rows),success=sum(r['success'] for r in rows)))
    result=dict(protocol=protocol,all_repeats_exact=True,episodes=episodes,groups=groups)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(groups,indent=2),flush=True)


if __name__=='__main__':main()
