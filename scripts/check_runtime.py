"""Smoke-check real LIBERO observations/rewards and frozen ResNet before training."""
import json
from pathlib import Path
import numpy as np
import torch
from ppo_report.assets import ROOT
from ppo_report.env import DrawerEnv, DUMMY, JOINT
from ppo_report.vision import FrozenResNet


def main():
    """Use only training initial states, and do not create a research success score."""
    torch.set_num_threads(1)
    results=[]
    encoder=FrozenResNet()
    buffers={k:v.clone() for k,v in encoder.network.named_buffers()}
    for task in ['close','open']:
        env=DrawerEnv(task,horizon=4)
        try:
            rows=[]
            for sid in [0,1,2]:
                obs,info=env.reset(seed=7 if sid==0 else None,options={'initial_state_id':sid})
                features=encoder.encode({k:v[None] for k,v in obs.items()})
                assert features['agent_features'].shape==(1,2048)
                assert features['state'].shape==(1,8)
                assert np.isfinite(features['agent_features']).all()
                total=0
                for _ in range(4):
                    obs,r,done,trunc,info=env.step(DUMMY);total+=r
                    if done or trunc:break
                assert abs(total-(info['progress']-.001*env.steps))<1e-6
                assert done or trunc
                try:env.step(DUMMY)
                except RuntimeError:pass
                else:raise AssertionError('Step after episode end accepted')
                rows.append({'id':sid,'start_q':env.start,'final_q':info['q'],'steps':env.steps,'return':total,'terminated':done,'truncated':trunc})
            # Inspect official success across the boundary, not a substitute success condition.
            checks=[]
            for q in [env.goal-.0001,env.goal+.0001]:
                env.native.sim.data.set_joint_qpos(JOINT,q);env.native.sim.forward()
                checks.append(bool(env.control.check_success()))
            assert checks==([False,True] if task=='close' else [True,False]),checks
            results.append({'task':task,'rows':rows,'boundary':env.goal,'official_below_above':checks})
        finally:env.close()
    encoder.assert_frozen()
    assert all(torch.equal(v,buffers[k]) for k,v in encoder.network.named_buffers())
    Path(ROOT/'.runtime').mkdir(exist_ok=True)
    (ROOT/'.runtime/runtime_check.json').write_text(json.dumps({'tasks':results,'encoder_frozen':True,
        'frozen_parameter_count':sum(p.numel() for p in encoder.network.parameters()),'gpu':torch.cuda.get_device_name(0)},indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
