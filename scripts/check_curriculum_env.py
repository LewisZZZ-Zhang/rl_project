"""Native physics, pixel, accounting and shaping checks for scripted-prefix resets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.curriculum_env import CurriculumLadderEnv, PREFIXES, curriculum_stage
from rl_project.grasp_pose_reward import GraspPoseReward
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT
from probe_bowl_grasp_geometry import record


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(env,observation):
    h=hashlib.sha256()
    for value in [env.native.sim.data.qpos,env.native.sim.data.qvel,
                  env.native.robots[0].gripper.current_action,
                  *(observation[key] for key in sorted(observation))]:
        h.update(str((value.shape,str(value.dtype))).encode());h.update(value.tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    config=json.loads((ROOT/'configs/native-5090/grasp-pose/formal.json').read_text())
    if config['fingerprint']!=fingerprint() or '5090' not in torch.cuda.get_device_name(0):
        raise ValueError('Require frozen native 5090 runtime')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    sources=[Path(__file__),ROOT/'src/rl_project/curriculum_env.py',ROOT/'src/rl_project/grasp_pose_reward.py']
    for source in sources:(args.output/source.name).write_bytes(source.read_bytes())
    budget=config['steps']//config['envs']
    assert [curriculum_stage(s,budget) for s in (0,50175,50176,100351,100352,150527,150528,200703,200704,250880)]==[0,0,1,1,2,2,3,3,4,4]
    root=ROOT/'outputs/bowl_grasp_geometry/full_placement_transfer_v1'
    evidence=json.loads((root/'summary.json').read_text())
    assert evidence['all_repeats_exact'] and evidence['protocol']['initial_state_ids']==list(range(30))
    checks=[];first={}
    for repeat in range(2):
        env=CurriculumLadderEnv(budget,ledger_path=args.output/f'reset_repeat{repeat}.jsonl')
        original=LadderEnv('place_bowl','train',250,True)
        try:
            for prefix in PREFIXES:
                for state in range(30):
                    ref=json.loads((root/f'state{state}_repeat0_trajectory.json').read_text())
                    obs,info=env.reset(seed=997+state,options={'initial_state_id':state,'curriculum_prefix_steps':prefix})
                    assert set(obs)=={'state','agentview','wrist'} and obs['state'].shape==(8,)
                    assert all(obs[c].shape==(3,84,84) and obs[c].dtype==np.uint8 for c in ('agentview','wrist'))
                    expected=ref['trajectory'][prefix-1] if prefix else ref['initial']
                    actual=record(env,ref['initial']['bowl_xyz'][2])
                    for key,value in actual.items():
                        assert value==expected[key],(repeat,prefix,state,key,value,expected[key])
                    assert env.steps==prefix and env.learner_steps==0
                    if prefix==0:
                        base,_=original.reset(seed=997+state,options={'initial_state_id':state})
                        assert snapshot(env,obs)==snapshot(original,base)
                    digest=snapshot(env,obs);key=f'{prefix}:{state}'
                    if repeat:assert first[key]==digest,(key,'repeat differs')
                    else:first[key]=digest
                    checks.append(dict(repeat=repeat,prefix=prefix,initial_state_id=state,snapshot_sha256=digest,
                        teacher_steps_total=env.teacher_steps,learner_steps_total=env.learner_steps))
                print(json.dumps(dict(repeat=repeat,prefix=prefix,states=30,passed=True)),flush=True)
            assert env.teacher_steps==sum(PREFIXES)*30 and env.learner_steps==0
            try:env.reset(seed=1000,options={'initial_state_id':30,'curriculum_prefix_steps':200})
            except ValueError:pass
            else:raise AssertionError('Validation state accepted for teacher prefix')
        finally:env.close();original.close()
    # A real terminal from the known scripted continuation; teacher return excluded.
    wrapped=GraspPoseReward(CurriculumLadderEnv(budget,ledger_path=args.output/'terminal.jsonl'))
    try:
        _,info=wrapped.reset(seed=997,options={'initial_state_id':0,'curriculum_prefix_steps':200})
        start=wrapped.previous;assert start==wrapped.potential(info) and wrapped.native_return==0
        ref=json.loads((root/'state0_repeat0_trajectory.json').read_text())
        discounted=0.;native_discounted=0.;count=0
        for row in ref['trajectory'][200:]:
            _,reward,done,truncated,info=wrapped.step(np.array(row['action'],dtype=np.float32))
            discounted+=.99**count*reward;native_discounted+=.99**count*row['native_reward'];count+=1
            if done or truncated:break
        assert done and not truncated and count==17 and wrapped.previous==0 and wrapped.native_return==1
        assert abs(discounted-(native_discounted-start))<1e-10
        assert wrapped.env.learner_steps==17 and wrapped.env.teacher_steps==200 and wrapped.env.steps==217
        terminal=dict(policy_steps=count,teacher_steps=200,native_return=wrapped.native_return,telescoping_error=abs(discounted-(native_discounted-start)))
    finally:wrapped.close()
    # Real timeout: physical budget includes prefix; Monitor records only policy steps.
    base=CurriculumLadderEnv(budget,ledger_path=args.output/'timeout.jsonl')
    shaping=GraspPoseReward(base)
    monitor=Monitor(shaping,filename=str(args.output/'timeout_monitor'),info_keywords=('curriculum_prefix_steps','native_return'))
    try:
        _,info=monitor.reset(seed=997,options={'initial_state_id':0,'curriculum_prefix_steps':200})
        start=shaping.previous;discounted=0.
        for count in range(1,51):
            _,reward,done,truncated,info=monitor.step(np.zeros(7,dtype=np.float32));discounted+=.99**(count-1)*reward
            if done or truncated:break
        assert truncated and not done and count==50 and base.steps==250
        assert info['episode']['l']==50 and info['episode']['curriculum_prefix_steps']==200 and info['native_return']==0
        assert shaping.previous==shaping.potential(info)!=0
        assert abs(discounted-(-start+.99**count*shaping.previous))<1e-10
        timeout=dict(policy_steps=count,teacher_steps=200,monitor_steps=info['episode']['l'],physical_steps=base.steps,
                     telescoping_error=abs(discounted-(-start+.99**count*shaping.previous)))
    finally:monitor.close()
    # VecNormalize receives one reset observation and one policy transition, never 200 prefix frames.
    base=CurriculumLadderEnv(budget)
    vector=VecNormalize(DummyVecEnv([lambda:GraspPoseReward(base)]),norm_reward=False,norm_obs_keys=['state'])
    try:
        vector.seed(997);vector.set_options({'initial_state_id':0,'curriculum_prefix_steps':200});vector.reset()
        assert abs(vector.obs_rms['state'].count-1.0001)<1e-8
        vector.step(np.zeros((1,7),dtype=np.float32))
        assert abs(vector.obs_rms['state'].count-2.0001)<1e-8 and base.learner_steps==1 and base.teacher_steps==200
        normalization=dict(observation_count=float(vector.obs_rms['state'].count),teacher_steps=base.teacher_steps,learner_steps=base.learner_steps)
    finally:vector.close()
    result=dict(passed=True,engineering_only=True,training_steps=0,physics_cases=len(checks),
        checks=checks,all_pixels_physics_repeats_exact=True,original_reset_equal=True,teacher_matches_frozen_script=True,
        terminal=terminal,timeout=timeout,normalization=normalization,
        source_sha256={str(p.resolve().relative_to(ROOT)):sha(p) for p in sources},
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip()))
    (args.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','source_sha256')}),flush=True)


if __name__=='__main__':main()
