"""Audit frozen weak labels on the reward-validation split only; never edit labels."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha
from rl_project.siglip_resolution import Native224LadderEnv

DATA=ROOT/'outputs/completion_blind_training_v1'
LABELS=ROOT/'doc/results/completion_blind_training_v1/weak_labels.json'
FROZEN='66bc7ff0e1bf292a4774ea3de97e47b8e220d50cfd1d9fa600803bd3a837e1d8'

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert sha(LABELS)==FROZEN
    a.output.mkdir(parents=True,exist_ok=False)
    summary=json.loads((DATA/'summary.json').read_text());assert summary['complete'] and not summary['engineering_only']
    assert sha(DATA/'private/mapping.json')==summary['private_mapping_sha256']
    assert sha(DATA/'private/records.json')==summary['private_records_sha256']
    assert sha(DATA/'public/items.json')==summary['public_items_sha256']
    labels={r['clip_id']:r for r in json.loads(LABELS.read_text())['labels']}
    mapping=json.loads((DATA/'private/mapping.json').read_text())
    records={r['clip_id']:r for r in json.loads((DATA/'private/records.json').read_text())}
    public={r['clip_id']:r for r in json.loads((DATA/'public/items.json').read_text())}
    assert set(labels)==set(records)==set(public)=={r['clip_id'] for r in mapping}
    counts={split:dict(Counter(labels[m['clip_id']]['label'] for m in mapping if m['label_split']==split)) for split in ['train','validation']}
    selected=[m for m in mapping if m['label_split']=='validation']
    assert len(selected)==12 and {m['initial_state_id'] for m in selected}==set(range(24,30))
    write(a.output/'protocol.json',dict(label_sha256=FROZEN,source_sha256=sha(__file__),annotation_freeze_git='0b055b79',
        purpose='Evaluate frozen visual weak labels; native outcomes are evaluation-only and never correct training labels',
        replay_episodes=12,initial_states=list(range(24,30)),action_steps=3000,reset_settling_steps=60,
        label_split_counts=counts,checkpoint_updates=0,started_at=time.time()))
    rows=[];env=Native224LadderEnv('place_bowl','train',250,True)
    try:
        for item in selected:
            name=item['clip_id'];trace=DATA/'private'/f'{name}.npz'
            assert sha(trace)==records[name]['trace_sha256']
            with np.load(trace,allow_pickle=False) as z:actions=z['actions'];states=z['state'];native=z['simulator_states']
            obs,_=env.reset(seed=item['reset_seed'],options={'initial_state_id':item['initial_state_id']})
            assert actions.shape==(250,7) and len(states)==251
            for step in range(251):
                assert np.array_equal(obs['state'],states[step]),(name,step,'robot state')
                assert np.array_equal(env.native.sim.get_state().flatten(),native[step]),(name,step,'simulator state')
                if step<250:env.control.step(actions[step]);obs=env._observation()
            endpoint=DATA/'public'/public[name]['endpoint']
            assert sha(endpoint)==public[name]['endpoint_sha256']
            display=np.concatenate([obs[key].transpose(1,2,0) for key in ['agentview','wrist']],axis=1)
            assert np.array_equal(display,np.asarray(Image.open(endpoint))),(name,'terminal image')
            outcome=bool(env.control.check_success());label=labels[name]['label']
            row=dict(clip_id=name,initial_state_id=item['initial_state_id'],weak_label=label,native_end_success_eval_only=outcome,
                correct=None if label=='uncertain' else (label=='complete')==outcome,state_replay_bitwise_equal=True,endpoint_image_bitwise_equal=True)
            rows.append(row);print(json.dumps(row),flush=True)
    finally:env.close()
    known=[r for r in rows if r['correct'] is not None]
    confusion={f'{truth}/{pred}':sum(r['native_end_success_eval_only']==truth and (r['weak_label']=='complete')==pred for r in known) for truth in [False,True] for pred in [False,True]}
    assert sha(LABELS)==FROZEN
    write(a.output/'summary.json',dict(complete=True,label_sha256=FROZEN,label_split_counts=counts,episodes=rows,
        labeled_coverage=len(known)/12,conditional_accuracy=sum(r['correct'] for r in known)/len(known) if known else None,
        confusion_true_pred=confusion,uncertain_native_success=sum(r['native_end_success_eval_only'] for r in rows if r['weak_label']=='uncertain'),
        caveat='12 correlated episodes from six initial states; selective coverage, not a general reward validation',
        labels_unchanged=True,finished_at=time.time()))

if __name__=='__main__':main()
