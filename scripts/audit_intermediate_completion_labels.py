"""Validation-only exact replay audit of frozen intermediate visual weak labels."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha
from rl_project.siglip_resolution import Native224LadderEnv

DATA=ROOT/'outputs/completion_intermediate_training_v1'
SOURCE=ROOT/'outputs/completion_blind_training_v1'
LABELS=ROOT/'doc/results/completion_intermediate_training_v1/weak_labels.json'
FROZEN='4bd7536ce5eb1e1c660be1b4d9941607e20e57234252d967951c80f6e0e38277'

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert sha(LABELS)==FROZEN;a.output.mkdir(exist_ok=False,parents=True)
    summary=json.loads((DATA/'summary.json').read_text());assert summary['complete'] and not summary['engineering_only']
    for file,key in [('private/mapping.json','private_mapping_sha256'),('private/records.json','private_records_sha256'),('public/items.json','public_items_sha256')]:assert sha(DATA/file)==summary[key]
    labels={r['clip_id']:r for r in json.loads(LABELS.read_text())['labels']}
    mapping=json.loads((DATA/'private/mapping.json').read_text())
    records={r['clip_id']:r for r in json.loads((DATA/'private/records.json').read_text())}
    public={r['clip_id']:r for r in json.loads((DATA/'public/items.json').read_text())}
    assert set(labels)==set(records)==set(public)=={r['clip_id'] for r in mapping}
    counts={split:dict(Counter(labels[m['clip_id']]['label'] for m in mapping if m['label_split']==split)) for split in ['train','validation']}
    selected=[m for m in mapping if m['label_split']=='validation'];sources=sorted({r['source_clip_id'] for r in selected})
    assert len(selected)==24 and len(sources)==12 and {m['initial_state_id'] for m in selected}==set(range(24,30))
    write(a.output/'protocol.json',dict(label_sha256=FROZEN,source_sha256=sha(__file__),annotation_freeze_git='bc74cffe',
        purpose='Audit only the24 reward-validation observations; no training oracle labels or label corrections',
        replay_episodes=12,observations=24,initial_states=list(range(24,30)),action_steps=3000,reset_settling_steps=60,
        label_split_counts=counts,gradient_updates=0,started_at=time.time()))
    rows=[];env=Native224LadderEnv('place_bowl','train',250,True)
    try:
        for source_name in sources:
            targets=[r for r in selected if r['source_clip_id']==source_name];assert len(targets)==2
            path=SOURCE/'private'/f'{source_name}.npz'
            for target in targets:assert sha(path)==records[target['clip_id']]['source_trace_sha256']
            with np.load(path,allow_pickle=False) as z:actions=z['actions'];states=z['state'];native=z['simulator_states']
            seed=targets[0]['reset_seed'];sid=targets[0]['initial_state_id']
            assert all(t['reset_seed']==seed and t['initial_state_id']==sid for t in targets)
            obs,_=env.reset(seed=seed,options={'initial_state_id':sid})
            for step in range(251):
                assert np.array_equal(obs['state'],states[step]) and np.array_equal(env.native.sim.get_state().flatten(),native[step])
                for target in targets:
                    if target['frame']!=step:continue
                    name=target['clip_id'];image=DATA/'public'/public[name]['observation']
                    assert sha(image)==public[name]['observation_sha256']
                    display=np.concatenate([obs[k].transpose(1,2,0) for k in ['agentview','wrist']],axis=1)
                    assert np.array_equal(display,np.asarray(Image.open(image)))
                    native_success=bool(env.control.check_success());label=labels[name]['label']
                    row=dict(clip_id=name,source_clip_id=source_name,initial_state_id=sid,frame=step,weak_label=label,
                        native_current_success_eval_only=native_success,correct=None if label=='uncertain' else (label=='complete')==native_success,
                        state_replay_bitwise_equal=True,observation_image_bitwise_equal=True)
                    rows.append(row);print(json.dumps(row),flush=True)
                if step<250:env.control.step(actions[step]);obs=env._observation()
    finally:env.close()
    assert len(rows)==24 and sha(LABELS)==FROZEN
    known=[r for r in rows if r['correct'] is not None]
    confusion={f'{truth}/{pred}':sum(r['native_current_success_eval_only']==truth and (r['weak_label']=='complete')==pred for r in known) for truth in [False,True] for pred in [False,True]}
    write(a.output/'summary.json',dict(complete=True,label_sha256=FROZEN,label_split_counts=counts,observations=sorted(rows,key=lambda r:r['clip_id']),
        labeled_coverage=len(known)/24,conditional_accuracy=sum(r['correct'] for r in known)/len(known) if known else None,
        confusion_true_pred=confusion,uncertain_native_success=sum(r['native_current_success_eval_only'] for r in rows if r['weak_label']=='uncertain'),
        caveat='24 correlated frames from12 episodes/six initial states; same validation used in prior research, selective labels',
        labels_unchanged=True,finished_at=time.time()))

if __name__=='__main__':main()
