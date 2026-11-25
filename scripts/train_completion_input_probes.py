"""Completion input ablation using existing frozen RL visual features and robot proprioception."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from train_completion_probe import sha,write
from train_completion_probe_augmented import COHORTS,measured

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2);torch.manual_seed(901)
    rows=[];pooled=[];states=[];counts={}
    for cohort,key,digest in COHORTS:
        root=ROOT/'outputs'/key;lp=ROOT/'doc/results'/key/'weak_labels.json';assert sha(lp)==digest
        summary=json.loads((root/'summary.json').read_text());assert summary['complete'] and not summary['engineering_only']
        for file,field in [('private/mapping.json','private_mapping_sha256'),('private/records.json','private_records_sha256')]:assert sha(root/file)==summary[field]
        labels={r['clip_id']:r for r in json.loads(lp.read_text())['labels']};mapping={r['clip_id']:r for r in json.loads((root/'private/mapping.json').read_text())}
        records={r['clip_id']:r for r in json.loads((root/'private/records.json').read_text())};assert set(labels)==set(mapping)==set(records)
        for name in sorted(labels):
            path=root/'cache'/f'{name}.pt';assert sha(path)==records[name]['cache_sha256']
            cache=torch.load(path,map_location='cpu',weights_only=True)
            assert cache['pooled'].shape==(2,3072) and cache['state'].shape==(8,)
            assert cache['pooled'].dtype==torch.float32 and cache['state'].dtype==torch.float32
            assert torch.isfinite(cache['pooled']).all() and torch.isfinite(cache['state']).all()
            pooled.append(cache['pooled']);states.append(cache['state'])
            rows.append(dict(clip_id=name,cohort=cohort,label_split=mapping[name]['label_split'],initial_state_id=mapping[name]['initial_state_id'],weak_label=labels[name]['label']))
    train=[i for i,r in enumerate(rows) if r['label_split']=='train' and r['weak_label']!='uncertain']
    y=torch.tensor([rows[i]['weak_label']=='complete' for i in train],dtype=torch.float32)
    assert len(rows)==180 and len(train)==106 and int(y.sum())==57
    assert all(r['initial_state_id']<24 if r['label_split']=='train' else 24<=r['initial_state_id']<30 for r in rows)
    pooled=torch.stack(pooled);states=torch.stack(states)
    mean=states[train].mean(0);std=states[train].std(0,unbiased=False).clamp_min(1e-6)
    visual=F.layer_norm(pooled,(3072,),eps=1e-5).flatten(1);proprio=(states-mean)/std
    features={'rl_visual_state_linear':torch.cat([visual,proprio],dim=1),'rl_visual_only_linear':visual,'robot_state_linear':proprio}
    protocol=dict(seed=901,source_sha256=sha(__file__),metric_helper_sha256=sha(ROOT/'scripts/train_completion_probe_augmented.py'),
        label_sha256={key:digest for _,key,digest in COHORTS},primary_candidate='rl_visual_state_linear',comparators=['rl_visual_only_linear','robot_state_linear'],
        selection='Primary fixed before observing validation predictions; no selecting winner post hoc',
        initialization='zero weights and bias',optimizer='Adam',lr=.01,updates=1000,effective_batch=106,microbatch_max=64,
        loss='0.5*mean positive BCE+0.5*mean negative BCE+0.01*sum weight^2; bias unpenalized',
        feature_transform='Each camera3072 pooled features: per-sample non-affine LayerNorm; raw8-state standardized using training-only mean/std; concatenate without learned encoders',
        feature_dimensions={k:v.shape[1] for k,v in features.items()},train_positive=57,train_negative=49,
        threshold=.5,checkpoint_selection='Fixed final1000 updates; no early stopping or validation tuning',
        native_labels_used_in_fit=False,vfe_updates=0,vision_updates=0,policy_updates=0,
        compute='Cached frozen RL features; only tiny linear heads trained on CPU',
        scope='Single-task diagnostic completion classifier, no language conditioning; not a demonstrated universal reward',
        caveat='Same adaptive validation and correlated frames; uncertain labels excluded from fit; scores not calibrated probabilities',started_at=time.time())
    write(a.output/'protocol.json',protocol)
    weights=torch.where(y==1,.5/(y==1).sum(),.5/(y==0).sum());predictions={};heads={};training={};gradient_check={};started=time.time()
    for kind,xall in features.items():
        head=torch.nn.Linear(xall.shape[1],1);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias);opt=torch.optim.Adam(head.parameters(),lr=.01);x=xall[train]
        full=(F.binary_cross_entropy_with_logits(head(x).squeeze(1),y,reduction='none')*weights).sum()+.01*head.weight.square().sum();full.backward()
        reference=[p.grad.clone() for p in head.parameters()];opt.zero_grad(set_to_none=True)
        for first in range(0,len(train),64):
            loss=(F.binary_cross_entropy_with_logits(head(x[first:first+64]).squeeze(1),y[first:first+64],reduction='none')*weights[first:first+64]).sum();loss.backward()
        (.01*head.weight.square().sum()).backward();error=max(float((p.grad-g).abs().max()) for p,g in zip(head.parameters(),reference));assert error<1e-5;gradient_check[kind]=error
        history=[]
        for step in range(1000):
            opt.zero_grad(set_to_none=True);total=0.
            for first in range(0,len(train),64):
                loss=(F.binary_cross_entropy_with_logits(head(x[first:first+64]).squeeze(1),y[first:first+64],reduction='none')*weights[first:first+64]).sum();loss.backward();total+=float(loss.detach())
            penalty=.01*head.weight.square().sum();penalty.backward();opt.step()
            assert np.isfinite(total) and all(torch.isfinite(p).all() for p in head.parameters())
            if step in {0,99,499,999}:history.append(dict(step=step+1,loss=total+float(penalty.detach()),balanced_bce=total))
        with torch.no_grad():predictions[kind]=torch.sigmoid(head(xall)).squeeze(1).numpy()
        training[kind]=dict(train=measured(y.numpy(),predictions[kind][train]),loss_history=history)
        heads[kind]=dict(state_dict=head.state_dict(),feature_dim=xall.shape[1])
    training_seconds=time.time()-started
    # Task-native outcomes become visible to this program only after predictions are fixed.
    endpoint=json.loads((ROOT/'outputs/completion_weak_label_audit_v1/summary.json').read_text());middle=json.loads((ROOT/'outputs/completion_intermediate_audit_v1/summary.json').read_text())
    assert endpoint['complete'] and middle['complete'] and endpoint['label_sha256']==COHORTS[0][2] and middle['label_sha256']==COHORTS[1][2]
    native={r['clip_id']:r['native_end_success_eval_only'] for r in endpoint['episodes']};native.update({r['clip_id']:r['native_current_success_eval_only'] for r in middle['observations']})
    assert len(native)==36 and set(native)=={r['clip_id'] for r in rows if r['label_split']=='validation'}
    evaluation={}
    for cohort in ['endpoint','intermediate','combined']:
        ids=[i for i,r in enumerate(rows) if r['label_split']=='validation' and (cohort=='combined' or r['cohort']==cohort)]
        known=[i for i in ids if rows[i]['weak_label']!='uncertain'];truth=[native[rows[i]['clip_id']] for i in ids]
        evaluation[cohort]={kind:dict(native_audit=measured(truth,scores[ids]),weak_labels=measured([rows[i]['weak_label']=='complete' for i in known],scores[known])) for kind,scores in predictions.items()}
    for i,row in enumerate(rows):row.update(scores={kind:float(score[i]) for kind,score in predictions.items()},native_current_success_eval_only=native.get(row['clip_id']))
    for _,key,digest in COHORTS:assert sha(ROOT/'doc/results'/key/'weak_labels.json')==digest
    torch.save(dict(heads=heads,state_mean=mean,state_std=std,protocol=protocol),a.output/'completion_input_probes.pt')
    write(a.output/'predictions.json',rows)
    write(a.output/'summary.json',dict(complete=True,train=training,evaluation=evaluation,training_seconds=training_seconds,
        gradient_accumulation_max_error=gradient_check,vision_updates=0,vfe_updates=0,policy_updates=0,
        checkpoint_sha256=sha(a.output/'completion_input_probes.pt'),protocol_sha256=sha(a.output/'protocol.json'),finished_at=time.time()))
    print(json.dumps(dict(complete=True,evaluation=evaluation)),flush=True)

if __name__=='__main__':main()
