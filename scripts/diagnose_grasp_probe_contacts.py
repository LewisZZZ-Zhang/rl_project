"""Read contact and joint-limit evidence while exactly replaying scripted probes."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import mujoco
import numpy as np
import torch
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from probe_bowl_grasp_geometry import record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    s=json.loads((args.probe_dir/'summary.json').read_text())
    if not s['engineering_only'] or s['fingerprint']!=fingerprint():raise ValueError('Require matched native probes')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(1); summaries=[]
    env=LadderEnv('place_bowl','train',250,vision=False,render_mode='rgb_array')
    try:
        for episode in s['episodes']:
            state=episode['initial_state_id'];name=episode['probe']
            source=args.probe_dir/f'{name}_state{state}_trajectory.json';raw=source.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=episode['trajectory_sha256']:raise ValueError('Changed source trajectory')
            source=json.loads(raw)
            env.reset(seed=997+state,options={'initial_state_id':state})
            native=env.native;sim=native.sim;model=sim.model;data=sim.data;robot=native.robots[0]
            initial_z=source['initial']['bowl_xyz'][2]
            if record(env,initial_z)!=source['initial']:raise ValueError('Initial replay differs')
            controller=robot.controller
            joint_names=robot.robot_model.joints
            ranges=np.array([model.jnt_range[model.joint_name2id(j)] for j in joint_names])
            pairs=defaultdict(lambda:dict(steps=0,max_normal_force=0.)); minimum=np.full(len(joint_names),np.inf);trace=[]
            for saved in source['trajectory']:
                _,reward,done,truncated,_=env.step(np.array(saved['action'],dtype=np.float32))
                measured=record(env,initial_z)
                if any(saved[k]!=v for k,v in measured.items()) or reward!=saved['native_reward']:
                    raise ValueError(f'Read-only replay differs: {name}/{state}/{saved["step"]}')
                contacts=[];seen=set()
                for i in range(data.ncon):
                    contact=data.contact[i];names=[model.geom_id2name(int(g)) or f'geom{int(g)}' for g in (contact.geom1,contact.geom2)]
                    if not any(n.startswith(('robot0_','gripper0_')) for n in names):continue
                    force=np.zeros(6);mujoco.mj_contactForce(model._model,data._data,i,force)
                    pair=' | '.join(sorted(names));seen.add(pair)
                    pairs[pair]['max_normal_force']=max(pairs[pair]['max_normal_force'],float(force[0]))
                    contacts.append(dict(geoms=names,distance=float(contact.dist),normal_force=float(force[0])))
                for pair in seen:pairs[pair]['steps']+=1
                qpos=np.array([data.get_joint_qpos(j) for j in joint_names]);margin=np.minimum(qpos-ranges[:,0],ranges[:,1]-qpos)
                minimum=np.minimum(minimum,margin)
                trace.append(dict(step=saved['step'],phase=saved['phase'],eef_xyz=measured['eef_xyz'],
                    controller_goal_xyz=controller.goal_pos.tolist(),joint_qpos=qpos.tolist(),joint_limit_margin=margin.tolist(),contacts=contacts))
            out=args.output/f'{name}_state{state}_contacts.json'
            raw=json.dumps(dict(joints=joint_names,joint_ranges=ranges.tolist(),
                controller_position_limits=None if controller.position_limits is None else controller.position_limits.tolist(),trajectory=trace),indent=2)+'\n'
            out.write_text(raw)
            summaries.append(dict(probe=name,initial_state_id=state,replay_exact=True,minimum_joint_limit_margin=minimum.tolist(),
                joints=joint_names,contacts=dict(pairs),trajectory_sha256=hashlib.sha256(raw.encode()).hexdigest()))
    finally:env.close()
    result=dict(engineering_only=True,all_replays_exact=True,probe_summary_sha256=hashlib.sha256((args.probe_dir/'summary.json').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),episodes=summaries,
        note='Read-only diagnostics at each control-step boundary; contacts during intermediate physics substeps can be missed. Joint limits do not by themselves prove blockage cause. Uses privileged scripted probes, no learned-policy success claim.')
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps([r for r in summaries if r['initial_state_id']==0],indent=2))


if __name__=='__main__':main()
