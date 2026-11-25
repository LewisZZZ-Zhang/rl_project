"""Replay complete BC and learned-completion PPO validation trajectories, then score them."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.shared_rl_vision import SharedRLVision
from rl_project.learned_completion_env import FrozenCompletionScore

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--policy',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2)
    sources={'official_bc':ROOT/'outputs/official_bc_shared_rl224_seed901','completion_ppo':a.policy.resolve()}
    scorer=FrozenCompletionScore(a.checkpoint);vision=SharedRLVision()
    write(a.output/'protocol.json',dict(source_sha256=sha(__file__),sources={k:str(v) for k,v in sources.items()},
        completion_checkpoint_sha256=scorer.ready['checkpoint_sha256'],evaluation_initial_states=list(range(30,40)),
        action_replays=5000,reset_settling_steps=100,selection='All ten fixed final episodes per source; no outcome selection',
        replay='Require bitwise raw robot, simulator and native success alignment',gradient_updates=0,
        scope='Historical policy validation, diagnostic only; no reward-label fitting or checkpoint selection'))
    rows=[];episodes=[]
    try:
        for kind,path in sources.items():
            summary=json.loads((path/'evaluation/summary.json').read_text());assert summary['complete']
            assert [r['initial_state_id'] for r in summary['episodes']]==list(range(30,40))
            env=Native224LadderEnv('place_bowl','validation',250,True)
            try:
                for source in summary['episodes']:
                    sid=source['initial_state_id'];trace=path/'evaluation'/f'state{sid}.npz'
                    with np.load(trace,allow_pickle=False) as z:actions=z['actions'];states=z['state'];native=z['simulator_states'];success=z['success']
                    obs,_=env.reset(seed=10000+sid-30,options={'initial_state_id':sid});images=[]
                    for step in range(251):
                        assert np.array_equal(obs['state'],states[step]) and np.array_equal(env.native.sim.get_state().flatten(),native[step])
                        assert bool(env.control.check_success())==bool(success[step])
                        images.append(np.stack([obs['agentview'],obs['wrist']]))
                        if step<250:env.control.step(actions[step]);obs=env._observation()
                    scores=[];images=np.stack(images)
                    for first in range(0,251,8):
                        batch=images[first:first+8];n=len(batch)
                        _tokens,pooled=vision.encode_images(batch.reshape(-1,3,224,224))
                        scores.extend(scorer.predict_pooled(pooled.reshape(n,2,3072),states[first:first+n]).tolist())
                    for step,score in enumerate(scores):rows.append(dict(policy=kind,initial_state_id=sid,step=step,completion_score=score,native_success_eval_only=bool(success[step])))
                    row=dict(policy=kind,**source,initial_score=scores[0],final_score=scores[-1],net_score=scores[-1]-scores[0],max_score=max(scores),trace_sha256=sha(trace),state_replay_bitwise_equal=True)
                    episodes.append(row);print(json.dumps(row),flush=True)
            finally:env.close()
        frozen=scorer.close()
    except BaseException:
        scorer.close();raise
    assert len(rows)==5020 and frozen['checkpoint_unchanged'] and frozen['gradient_updates']==0
    with (a.output/'predictions.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    means={kind:{field:float(np.mean([r[field] for r in episodes if r['policy']==kind])) for field in ['initial_score','final_score','net_score','ever_success','end_success']} for kind in sources}
    write(a.output/'summary.json',dict(complete=True,episodes=episodes,frames=len(rows),means=means,scorer=frozen,protocol_sha256=sha(a.output/'protocol.json')))

if __name__=='__main__':main()
