"""Reconstruct frozen shaping on all method17 action traces; no policy updates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

import gymnasium as gym
import numpy as np
import torch
from rl_project.paths import ROOT
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.grasp_pose_reward import GraspPoseReward, orientation_alignment, GRASP_OFFSET
from diagnose_bowl_policy import measure


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())


class DiagnosticReward(GraspPoseReward):
    """Apply the unchanged training formula to saved validation actions, never learn."""
    def __init__(self, env):
        gym.Wrapper.__init__(self, env)
        self.bowl=env.native.obj_body_id['akita_black_bowl_1']


def components(env):
    native=env.native;data=native.sim.data;robot=native.robots[0]
    bowl=data.body_xpos[native.obj_body_id['akita_black_bowl_1']]
    target=data.get_site_xpos('wooden_cabinet_1_top_region')
    eef=data.site_xpos[robot.eef_site_id]
    alignment=orientation_alignment(data.site_xmat[robot.eef_site_id].reshape(3,3))
    contact=bool(native._check_grasp(robot.gripper,native.objects_dict['akita_black_bowl_1']))
    pose=float((1-np.tanh(np.linalg.norm(eef-bowl-GRASP_OFFSET)/.18))*alignment)
    clearance=float(1-np.tanh(max(0.,float(target[2]+.04-bowl[2]))/.20))
    place=float(1-np.tanh(np.linalg.norm(bowl-target)/.30))
    return dict(pose=.20*pose,grasp=.25*float(contact),grasp_clearance=.25*float(contact)*clearance,
                place=.30*place,baseline=-1.)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    base=ROOT/'doc/results/aux_bc_budget/final';hashes=read(base/'archive_sha256.json')
    for name in ('diagnostic_trajectories.zip','audit/summary.json'):
        if sha(base/name)!=hashes[name]: raise ValueError('Changed formal source '+name)
    cfg=read(base/'audit/summary.json')['config']
    if cfg['fingerprint']!=fingerprint() or subprocess.check_output(['git','status','--porcelain']).strip():
        raise ValueError('Require clean Git and unchanged physics runtime')
    args.output.mkdir(parents=True,exist_ok=False)
    sources=[Path(__file__),ROOT/'src/rl_project/grasp_pose_reward.py',ROOT/'src/rl_project/grasp_clearance_reward.py',
        ROOT/'src/rl_project/reward_train.py',ROOT/'src/rl_project/ladder_env.py',ROOT/'src/rl_project/env.py']
    protocol=dict(scope='Post-hoc frozen action replay, original validation states; no fitting or new score',
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        archive_sha256=sha(base/'archive_sha256.json'),gamma=.99,modes=['deterministic','sampled'],
        seeds=cfg['seeds'],state_ids=cfg['eval_state_ids'],gradient_updates=0,ppo_transitions=0,
        terminal_potential=0,timeout_potential='actual; SB3 value bootstrap excluded from this fixed-trace analysis')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    state=dict(phase='running',pid=os.getpid(),started_at=time.time(),physical_action_steps=0,completed=0)
    def status():
        p=args.output/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(args.output/'status.json')
    status();torch.set_num_threads(1);rows=[]
    try:
        with zipfile.ZipFile(base/'diagnostic_trajectories.zip') as z:
            for mode in protocol['modes']:
                raw=LadderEnv('place_bowl','validation',250,vision=False);env=DiagnosticReward(raw)
                try:
                    for seed in cfg['seeds']:
                        for sid in cfg['eval_state_ids']:
                            name=f'ppo_{mode}/seed{seed}_state{sid}_trajectory.json'
                            reference=json.loads(z.read(name))
                            _,info=env.reset(seed=10000+sid-30,options={'initial_state_id':sid})
                            initial_z=reference['initial']['bowl_xyz'][2]
                            if measure(raw,initial_z)!=reference['initial']: raise ValueError('Initial physics drift')
                            initial=components(raw);previous=initial.copy();phi0=sum(initial.values());trace=[]
                            if abs(phi0-env.previous)>1e-12: raise ValueError('Initial potential mismatch')
                            for i,expected in enumerate(reference['trajectory']):
                                _,reward,terminated,truncated,info=env.step(np.asarray(expected['action'],np.float32))
                                actual=dict(raw._info(),**measure(raw,initial_z))
                                if any(expected[k]!=v for k,v in actual.items()): raise ValueError(f'Physics drift {name} step {i+1}')
                                if (terminated or truncated)!=(i+1==len(reference['trajectory'])): raise ValueError('Changed trajectory length')
                                raw_components=components(raw)
                                effective={k:0. for k in raw_components} if terminated else raw_components.copy()
                                changes={k:.99*effective[k]-previous[k] for k in previous}
                                native=float(terminated)
                                if abs(reward-native-sum(changes.values()))>1e-12: raise ValueError('Actual wrapper differs from decomposed reward')
                                trace.append(dict(step=i+1,native_reward=native,shaped_reward=reward,
                                    potential_components=raw_components,effective_components=effective,
                                    shaping_components=changes,terminated=terminated,truncated=truncated,**actual))
                                previous=effective;state['physical_action_steps']+=1
                            n=len(trace);discounted_native=sum(.99**i*r['native_reward'] for i,r in enumerate(trace))
                            discounted_shaped=sum(.99**i*r['shaped_reward'] for i,r in enumerate(trace))
                            endpoint=.99**n*sum(previous.values())
                            residual=discounted_shaped-discounted_native+phi0-endpoint
                            if abs(residual)>1e-10: raise ValueError('Discounted potential telescoping failed')
                            lengths=[];length=0;contact_changes=[]
                            for i,r in enumerate(trace):
                                if r['grasp_contact']: length+=1
                                elif length: lengths.append(length);length=0
                                before=reference['initial']['grasp_contact'] if i==0 else trace[i-1]['grasp_contact']
                                if before!=r['grasp_contact']:
                                    contact_changes.append(dict(step=i+1,entering=r['grasp_contact'],shaped_reward=r['shaped_reward'],
                                        grasp_shaping=r['shaping_components']['grasp'],clearance_shaping=r['shaping_components']['grasp_clearance']))
                            if length:lengths.append(length)
                            successes=bool(trace[-1]['is_success']);max_lift=max(r['bowl_lift'] for r in trace)
                            row=dict(mode=mode,seed=seed,initial_state_id=sid,steps=n,success=successes,
                                failure_stage=None if successes else ('no_lift_above_2cm' if max_lift<=.02 else 'lift_without_completion'),
                                grasp_contact_segments=lengths,brief_contact_segments_le_3=sum(x<=3 for x in lengths),
                                longest_contact=max(lengths,default=0),max_lift=max_lift,initial_potential=phi0,
                                final_raw_potential=sum(trace[-1]['potential_components'].values()),
                                discounted_native=discounted_native,discounted_shaped=discounted_shaped,
                                endpoint_term=endpoint,telescoping_residual=residual,
                                discounted_component_sums={k:sum(.99**i*r['shaping_components'][k] for i,r in enumerate(trace)) for k in initial},
                                contact_events=contact_changes,source_trace_sha256=hashlib.sha256(z.read(name)).hexdigest())
                            out=args.output/f'{mode}_seed{seed}_state{sid}.json'
                            out.write_text(json.dumps(dict(initial=initial,summary=row,trajectory=trace),indent=2)+'\n')
                            row['trace_sha256']=sha(out);rows.append(row);state['completed']=len(rows);status()
                finally:env.close()
        groups={}
        for mode in protocol['modes']:
            group=[r for r in rows if r['mode']==mode]
            groups[mode]=dict(episodes=len(group),successes=sum(r['success'] for r in group),
                failures_no_lift=sum(r['failure_stage']=='no_lift_above_2cm' for r in group),
                failures_after_lift=sum(r['failure_stage']=='lift_without_completion' for r in group),
                episodes_with_brief_contact=sum(r['brief_contact_segments_le_3']>0 for r in group),
                max_absolute_telescoping_residual=max(abs(r['telescoping_residual']) for r in group))
        result=dict(protocol=protocol,groups=groups,episodes=rows,physical_action_steps=state['physical_action_steps'],
            ppo_transitions=0,gradient_updates=0,all_original_physics_and_results_exact=True,
            limitations=['Frozen recorded actions, not a new evaluation or intervention.',
                'Contact means two fingerpad groups touching, not stable force closure.',
                'Timeout returns omit value bootstrap; raw finite discounted sums cannot diagnose reward hacking.',
                'Potential identity and correct implementation do not imply good PPO credit assignment or sufficient observations.'])
        (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        state.update(phase='complete',ended_at=time.time(),summary_sha256=sha(args.output/'summary.json'));status()
        print(json.dumps(groups),flush=True)
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());status();raise


if __name__=='__main__':main()
