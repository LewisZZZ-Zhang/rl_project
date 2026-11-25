"""Audit only reward-validation observations after verifying immutable Git-frozen visual labels."""
import argparse,json,subprocess,time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha
from rl_project.siglip_resolution import Native224LadderEnv

DATA=ROOT/'outputs/completion_candidate_training_v1'
LABELS=ROOT/'doc/results/completion_candidate_training_v1/weak_labels.json'

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--freeze-commit',required=True);p.add_argument('--label-sha256',required=True);a=p.parse_args()
    frozen=subprocess.check_output(['git','show',a.freeze_commit+':'+LABELS.relative_to(ROOT).as_posix()],cwd=ROOT)
    assert frozen==LABELS.read_bytes() and sha(LABELS)==a.label_sha256
    a.output.mkdir(parents=True,exist_ok=False)
    summary=json.loads((DATA/'summary.json').read_text());assert summary['complete'] and not summary['engineering_only']
    for file,key in [('private/mapping.json','private_mapping_sha256'),('private/records.json','private_records_sha256'),('private/episode_records.json','episode_records_sha256'),('public/items.json','public_items_sha256')]:assert sha(DATA/file)==summary[key]
    document=json.loads(LABELS.read_text());assert document['dataset_summary_sha256']==sha(DATA/'summary.json')
    labels={r['clip_id']:r for r in document['labels']};mapping=json.loads((DATA/'private/mapping.json').read_text())
    public={r['clip_id']:r for r in json.loads((DATA/'public/items.json').read_text())}
    records={r['clip_id']:r for r in json.loads((DATA/'private/records.json').read_text())}
    episodes={r['episode_id']:r for r in json.loads((DATA/'private/episode_records.json').read_text())}
    assert len(labels)==180 and set(labels)==set(public)==set(records)=={r['clip_id'] for r in mapping}
    counts={split:dict(Counter(labels[m['clip_id']]['label'] for m in mapping if m['label_split']==split)) for split in ['train','validation']}
    selected=[m for m in mapping if m['label_split']=='validation'];sources=sorted({r['episode_id'] for r in selected})
    assert len(selected)==36 and len(sources)==12 and {m['initial_state_id'] for m in selected}==set(range(24,30))
    write(a.output/'protocol.json',dict(label_sha256=a.label_sha256,label_freeze_git=a.freeze_commit,source_sha256=sha(__file__),
        purpose='Audit36 reward-validation observations; no training-state native labels or frozen-label corrections',
        replay_episodes=12,observations=36,initial_states=list(range(24,30)),action_steps=3000,reset_settling_steps=60,
        label_split_counts=counts,gradient_updates=0,scores_computed=False,started_at=time.time()))
    rows=[];env=Native224LadderEnv('place_bowl','train',250,True)
    try:
        for source_name in sources:
            targets=[r for r in selected if r['episode_id']==source_name];assert len(targets)==3
            path=DATA/'private'/(source_name+'.npz');assert sha(path)==episodes[source_name]['trace_sha256']
            assert all(sha(path)==records[t['clip_id']]['source_trace_sha256'] for t in targets)
            with np.load(path,allow_pickle=False) as z:actions=z['actions'];states=z['state'];sim=z['simulator_states']
            seed=targets[0]['reset_seed'];sid=targets[0]['initial_state_id'];assert 24<=sid<30
            assert all(t['reset_seed']==seed and t['initial_state_id']==sid for t in targets)
            obs,_=env.reset(seed=seed,options={'initial_state_id':sid})
            for step in range(251):
                assert np.array_equal(obs['state'],states[step]) and np.array_equal(env.native.sim.get_state().flatten(),sim[step])
                for target in targets:
                    if target['frame']!=step:continue
                    name=target['clip_id'];image=DATA/'public'/public[name]['observation']
                    assert sha(image)==public[name]['observation_sha256']==labels[name]['observation_sha256']
                    display=np.concatenate([obs[k].transpose(1,2,0) for k in ['agentview','wrist']],axis=1)
                    assert np.array_equal(display,np.asarray(Image.open(image)))
                    native=bool(env.control.check_success());label=labels[name]['label']
                    rows.append(dict(clip_id=name,source_episode_id=source_name,initial_state_id=sid,frame=step,cohort=target['cohort'],
                        weak_label=label,native_current_success_eval_only=native,correct=None if label=='uncertain' else (label=='complete')==native,
                        state_replay_bitwise_equal=True,observation_image_bitwise_equal=True))
                if step<250:env.control.step(actions[step]);obs=env._observation()
    finally:env.close()
    assert len(rows)==36 and sha(LABELS)==a.label_sha256
    known=[r for r in rows if r['correct'] is not None]
    confusion={f'{truth}/{pred}':sum(r['native_current_success_eval_only']==truth and (r['weak_label']=='complete')==pred for r in known) for truth in [False,True] for pred in [False,True]}
    write(a.output/'summary.json',dict(complete=True,label_sha256=a.label_sha256,label_freeze_git=a.freeze_commit,label_split_counts=counts,
        observations=sorted(rows,key=lambda r:r['clip_id']),labeled_coverage=len(known)/36,
        conditional_accuracy=sum(r['correct'] for r in known)/len(known) if known else None,confusion_true_pred=confusion,
        uncertain_native_success=sum(r['native_current_success_eval_only'] for r in rows if r['weak_label']=='uncertain'),
        training_native_labels_queried=False,labels_unchanged=True,gradient_updates=0,
        caveat='36 correlated observations from12 episodes/six known initial states; selective weak labels, adaptive validation, not independent final test',finished_at=time.time()))
    print(json.dumps(dict(complete=True,observations=len(rows),known_labels=len(known),conditional_accuracy=sum(r['correct'] for r in known)/len(known),label_split_counts=counts)),flush=True)

if __name__=='__main__':main()
