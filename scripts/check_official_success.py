"""Integration gate: native reset/physics/done, timeout and success endpoint handling."""
import argparse,json
from pathlib import Path
import numpy as np
from rl_project.official_success_env import OfficialSuccessEnv,OfficialHandcraftedEnv,DUMMY_ACTION
from rl_project.paths import ROOT
from rl_project.reward_train import GAMMA

def main(output):
    left=OfficialSuccessEnv(horizon=3);right=OfficialHandcraftedEnv(horizon=3)
    try:
        for sid in [0,1,2]:
            a,_=left.reset(seed=991,options={'initial_state_id':sid});b,_=right.reset(seed=991,options={'initial_state_id':sid})
            assert all(np.array_equal(a[k],b[k]) for k in a)
            for t in range(3):
                previous=right.previous_potential
                a,_,ta,ua,ia=left.step(DUMMY_ACTION);b,reward,tb,ub,ib=right.step(DUMMY_ACTION)
                assert all(np.array_equal(a[k],b[k]) for k in a)
                assert np.array_equal(left.native.sim.get_state().flatten(),right.native.sim.get_state().flatten())
                assert (ta,ua,ia)==(tb,ub,ib)
                assert ta==left.control.check_success()==right.control.check_success()
                assert ua==(t==2 and not ta)
                expected=right.native.reward(None)+GAMMA*(0. if tb else right.potential())-previous
                assert abs(reward-expected)<1e-6
                if ta or ua:break
        # Use a real archived successful simulator state, not a fabricated success predicate.
        trace=ROOT/'outputs/reward_function_ablation_shhpc_seed901_v1/handcrafted/evaluation/state30.npz'
        with np.load(trace) as z:
            index=int(np.flatnonzero(z['success'])[-1]);state=z['simulator_states'][index].copy()
        for env in [left,right]:
            env.reset(seed=991,options={'initial_state_id':0})
            env.control.set_state(state);env.native.sim.forward();env.control._post_process();env.control._update_observables(force=True)
            assert env.control.check_success()
            if isinstance(env,OfficialHandcraftedEnv):env.previous_potential=env.potential()
            _,_,terminated,truncated,info=env.step(DUMMY_ACTION)
            assert terminated and not truncated and info['is_success']
            try:env.step(DUMMY_ACTION)
            except RuntimeError:pass
            else:raise AssertionError('Post-success action accepted')
        result=dict(passed=True,native_success_terminates=True,post_terminal_step_rejected=True,
            timeout_is_truncation=True,reward_formula_verified=True,paired_physics_and_observations_bitwise_equal=True,
            successful_state_source=str(trace.relative_to(ROOT)),settling_steps=10,max_formal_actions=400)
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
    finally:left.close();right.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output)
