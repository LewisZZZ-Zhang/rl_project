"""Replay every BC/PPO validation episode and score both with the same frozen VFE."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.shared_rl_vision import SharedRLVision
from rl_project.learned_progress_env import FrozenVFEClient,CHECKPOINT

SOURCES={'bc':ROOT/'outputs/official_bc_shared_rl224_seed901',
         'ppo':ROOT/'outputs/learned_progress_ppo_seed901_v1'}


def write(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')


def main():
    global SOURCES
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',action='append',nargs=2,metavar=('LABEL','DIRECTORY'))
    a=p.parse_args()
    if a.source:
        assert len({label for label,_ in a.source})==len(a.source)
        SOURCES={label:(ROOT/Path(directory)).resolve() for label,directory in a.source}
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    protocol=dict(sources={k:str(v) for k,v in SOURCES.items()},checkpoint_sha256=sha(CHECKPOINT),
        source_files={f'{kind}/state{sid}':sha(path/'evaluation'/f'state{sid}.npz') for kind,path in SOURCES.items() for sid in range(30,40)},
        selection='All ten original validation trajectories from each specified fixed final model; no outcome selection',
        alignment='Exact replay of original recorded actions; require bitwise simulator and robot state equality',
        simulated_replay_actions=2500*len(SOURCES),reset_settling_actions=50*len(SOURCES),gradient_updates=0,source_sha256=sha(__file__))
    write(a.output/'protocol.json',protocol)
    client=FrozenVFEClient(a.output/'vfe_worker.log');assert client.ready['checkpoint_sha256']==protocol['checkpoint_sha256']
    vision=SharedRLVision();rows=[];summaries=[]
    try:
      for kind,path in SOURCES.items():
        source=json.loads((path/'evaluation/summary.json').read_text());assert source['complete']
        assert [r['initial_state_id'] for r in source['episodes']]==list(range(30,40))
        env=Native224LadderEnv('place_bowl','validation',250,True)
        try:
          for episode in source['episodes']:
            sid=episode['initial_state_id'];file=path/'evaluation'/f'state{sid}.npz'
            assert sha(file)==protocol['source_files'][f'{kind}/state{sid}']
            with np.load(file,allow_pickle=False) as z:
                actions=z['actions'];states=z['state'];native=z['simulator_states'];success=z['success']
            obs,_=env.reset(seed=10000+sid-30,options={'initial_state_id':sid});images=[]
            for i in range(251):
                assert np.array_equal(obs['state'],states[i]) and np.array_equal(env.native.sim.get_state().flatten(),native[i])
                assert bool(env.control.check_success())==bool(success[i])
                images.append(np.stack([obs['agentview'],obs['wrist']]))
                if i<250:env.control.step(actions[i]);obs=env._observation()
            images=np.stack(images);progress=[]
            for first in range(0,251,8):
                batch=images[first:first+8];n=len(batch)
                tokens,_=vision.encode_images(batch.reshape(-1,3,224,224))
                progress.extend(client.predict(tokens.reshape(n,2,196,768),states[first:first+n]).tolist())
            for i,value in enumerate(progress):rows.append(dict(kind=kind,state=sid,step=i,progress=value,success_eval_only=bool(success[i])))
            item=dict(kind=kind,**episode,initial_progress=progress[0],final_progress=progress[-1],
                net_progress=progress[-1]-progress[0],max_progress=max(progress),state_replay_bitwise_equal=True)
            summaries.append(item);print(json.dumps(item),flush=True)
        finally:env.close()
      worker=client.close();client=None
    finally:
      if client is not None:client.close()
    assert len(rows)==2510*len(SOURCES) and worker['checkpoint_unchanged']
    with (a.output/'predictions.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(a.output/'summary.json',dict(complete=True,episodes=summaries,frames=len(rows),worker=worker,
        means={kind:dict(final_progress=float(np.mean([r['final_progress'] for r in summaries if r['kind']==kind])),
            net_progress=float(np.mean([r['net_progress'] for r in summaries if r['kind']==kind])),
            ever_success=float(np.mean([r['ever_success'] for r in summaries if r['kind']==kind])),
            end_success=float(np.mean([r['end_success'] for r in summaries if r['kind']==kind]))) for kind in SOURCES},
        protocol_sha256=sha(a.output/'protocol.json')))


if __name__=='__main__':main()
