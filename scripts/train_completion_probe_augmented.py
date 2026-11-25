"""Repeat fixed completion probes with frozen endpoint plus intermediate weak labels."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from vfe.model import ValueFunctionEstimator,VfeModelConfig
from vfe.precision import configure_trainable_precision,forward_precision_context
from train_completion_probe import sha,write,metrics,CHECKPOINT,CHECKPOINT_SHA,LANGUAGE

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/completion_probe_v1'
COHORTS=[('endpoint','completion_blind_training_v1','66bc7ff0e1bf292a4774ea3de97e47b8e220d50cfd1d9fa600803bd3a837e1d8'),
         ('intermediate','completion_intermediate_training_v1','4bd7536ce5eb1e1c660be1b4d9941607e20e57234252d967951c80f6e0e38277')]

def measured(y,score):
    result=metrics(y,score);y=np.asarray(y,dtype=bool);pred=np.asarray(score)>=.5
    result.update(tp=int((pred&y).sum()),tn=int((~pred&~y).sum()),fp=int((pred&~y).sum()),fn=int((~pred&y).sum()))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    a.output.mkdir(exist_ok=False,parents=True);torch.set_num_threads(2);torch.manual_seed(901);torch.cuda.manual_seed_all(901)
    assert sha(CHECKPOINT)==CHECKPOINT_SHA
    rows=[];data={};cohort_counts={}
    for cohort,key,expected in COHORTS:
        root=ROOT/'outputs'/key;labels_path=ROOT/'doc/results'/key/'weak_labels.json';assert sha(labels_path)==expected
        summary=json.loads((root/'summary.json').read_text());assert summary['complete'] and not summary['engineering_only']
        for name,field in [('private/mapping.json','private_mapping_sha256'),('private/records.json','private_records_sha256')]:assert sha(root/name)==summary[field]
        labels={r['clip_id']:r for r in json.loads(labels_path.read_text())['labels']}
        mapping={r['clip_id']:r for r in json.loads((root/'private/mapping.json').read_text())}
        records={r['clip_id']:r for r in json.loads((root/'private/records.json').read_text())}
        assert set(labels)==set(mapping)==set(records)
        for name in sorted(labels):
            row=dict(clip_id=name,cohort=cohort,initial_state_id=mapping[name]['initial_state_id'],label_split=mapping[name]['label_split'],weak_label=labels[name]['label'])
            rows.append(row);data[name]=(root/'cache'/f'{name}.pt',records[name]['cache_sha256'])
        cohort_counts[cohort]=len(labels)
    names=[r['clip_id'] for r in rows];assert len(names)==180 and len(set(names))==180
    train=[i for i,r in enumerate(rows) if r['label_split']=='train' and r['weak_label']!='uncertain']
    y=torch.tensor([rows[i]['weak_label']=='complete' for i in train],dtype=torch.float32)
    assert len(train)==106 and int(y.sum())==57
    train_sids={rows[i]['initial_state_id'] for i in train};valid_sids={r['initial_state_id'] for r in rows if r['label_split']=='validation'}
    assert train_sids<=set(range(24)) and valid_sids==set(range(24,30)) and not train_sids&valid_sids
    old_summary=json.loads((OLD/'summary.json').read_text());assert old_summary['complete']
    assert sha(OLD/'features.pt')==old_summary['features_sha256'] and sha(OLD/'completion_probe.pt')==old_summary['checkpoint_sha256']
    protocol=dict(seed=901,checkpoint_sha256=CHECKPOINT_SHA,label_sha256={key:digest for _,key,digest in COHORTS},
        source_sha256=sha(__file__),metric_helper_sha256=sha(ROOT/'scripts/train_completion_probe.py'),
        variants=['frozen_vfe_hidden_linear','progress_scalar_linear'],initialization='zero weights and bias',optimizer='Adam',lr=.01,
        updates=1000,effective_batch=106,microbatch_max=64,train_positive=57,train_negative=49,
        loss='0.5*mean positive BCE +0.5*mean negative BCE +0.01*sum weight^2; accumulated exactly over106 samples',
        feature_transform='Same per-row non-affine LayerNorm for hidden; scalar training-only mean/std',
        checkpoint_selection='Fixed final1000 updates, no validation tuning; threshold0.5',
        change='Add frozen intermediate weak labels; keep model, loss and optimizer budget identical to endpoint probe',
        native_labels_used_in_fit=False,vfe_updates=0,policy_updates=0,
        splits='Initial-state-grouped train0..23 / validation24..29; correlated frames from same60 episodes',
        evaluation='Report endpoint12 and intermediate24 separately, plus combined36; old probe scored as frozen comparator',
        limitations='Adaptive historical validation, not pristine test; uncertain excluded from weak supervision; scores not calibrated probabilities',
        started_at=time.time())
    write(a.output/'protocol.json',protocol)
    old_features=torch.load(OLD/'features.pt',map_location='cpu',weights_only=True);assert old_features['clip_ids']==names[:60]
    payload=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    model=ValueFunctionEstimator(VfeModelConfig.from_dict(payload['model_config']));configure_trainable_precision(model,enabled=True)
    model.load_state_dict(payload['model_state'],strict=True);model=model.to('cuda').eval().requires_grad_(False);del payload
    captured=[]
    hook=model.impl.value_head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().float().cpu().clone()))
    def forbidden(*args):raise RuntimeError('Shared token path must not call vision encoder')
    vision_hook=model.impl.vision_tower.register_forward_pre_hook(forbidden)
    def encode(selected):
        states=[];tokens=[]
        for name in selected:
            path,digest=data[name];assert sha(path)==digest
            cache=torch.load(path,map_location='cpu',weights_only=True)
            assert cache['tokens'].shape==(2,196,768) and cache['state'].shape==(8,)
            states.append(cache['state']);tokens.append(cache['tokens'])
        with torch.inference_mode(),forward_precision_context('cuda',True):
            logits=model.forward_shared_visual_features(torch.stack(tokens).to('cuda'),[LANGUAGE]*len(selected),torch.stack(states).to('cuda'))
        return (model.expected_value(logits.float())+1).cpu()
    # Verify old cached representation remains identical under current environment.
    check_progress=encode(names[:8]);check_hidden=captured.pop()
    assert torch.equal(check_progress,old_features['progress'][:8]) and torch.equal(check_hidden,old_features['hidden'][:8])
    new_progress=[]
    for first in range(60,180,8):new_progress.append(encode(names[first:first+8]))
    assert len(captured)==15 and all(not p.requires_grad and p.grad is None for p in model.parameters())
    hidden=torch.cat([old_features['hidden'],torch.cat(captured)]).clone()
    progress=torch.cat([old_features['progress'],torch.cat(new_progress)]).clone()
    assert hidden.shape==(180,640) and torch.isfinite(hidden).all() and torch.isfinite(progress).all()
    hook.remove();vision_hook.remove();del model;torch.cuda.empty_cache()
    torch.save(dict(clip_ids=names,hidden=hidden,progress=progress),a.output/'features.pt')
    normalized=F.layer_norm(hidden,(640,),eps=1e-5);mean=progress[train].mean();std=progress[train].std(unbiased=False).clamp_min(1e-6)
    features={'frozen_vfe_hidden_linear':normalized,'progress_scalar_linear':((progress-mean)/std)[:,None]}
    weights=torch.where(y==1,.5/(y==1).sum(),.5/(y==0).sum())
    predictions={};heads={};fit={};started=time.time();gradient_check={}
    for kind,xall in features.items():
        head=torch.nn.Linear(xall.shape[1],1);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
        x=xall[train];opt=torch.optim.Adam(head.parameters(),lr=.01)
        # Ensure memory microbatching changes neither class weighting nor regularization.
        full=(F.binary_cross_entropy_with_logits(head(x).squeeze(1),y,reduction='none')*weights).sum()+.01*head.weight.square().sum()
        full.backward();reference=[p.grad.clone() for p in head.parameters()];opt.zero_grad(set_to_none=True)
        for first in range(0,len(train),64):
            loss=(F.binary_cross_entropy_with_logits(head(x[first:first+64]).squeeze(1),y[first:first+64],reduction='none')*weights[first:first+64]).sum();loss.backward()
        (.01*head.weight.square().sum()).backward()
        error=max(float((p.grad-g).abs().max()) for p,g in zip(head.parameters(),reference));assert error<1e-5
        gradient_check[kind]=error;history=[]
        for step in range(1000):
            opt.zero_grad(set_to_none=True);total=0.
            for first in range(0,len(train),64):
                loss=(F.binary_cross_entropy_with_logits(head(x[first:first+64]).squeeze(1),y[first:first+64],reduction='none')*weights[first:first+64]).sum()
                loss.backward();total+=float(loss.detach())
            penalty=.01*head.weight.square().sum();penalty.backward();opt.step()
            assert np.isfinite(total) and all(torch.isfinite(p).all() for p in head.parameters())
            if step in {0,99,499,999}:history.append(dict(step=step+1,loss=total+float(penalty.detach()),balanced_bce=total))
        with torch.no_grad():predictions[kind]=torch.sigmoid(head(xall)).squeeze(1).numpy()
        heads[kind]=dict(state_dict=head.state_dict(),feature_dim=xall.shape[1]);fit[kind]=dict(train=measured(y.numpy(),predictions[kind][train]),loss_history=history)
    training_seconds=time.time()-started
    # Original trained heads provide frozen comparison, without any new optimizer steps.
    old_head=torch.load(OLD/'completion_probe.pt',map_location='cpu',weights_only=False)
    for kind in features:
        original=torch.nn.Linear(old_head['heads'][kind]['feature_dim'],1);original.load_state_dict(old_head['heads'][kind]['state_dict']);original.requires_grad_(False)
        x=normalized if kind=='frozen_vfe_hidden_linear' else ((progress-old_head['scalar_mean'])/old_head['scalar_std'])[:,None]
        with torch.no_grad():predictions['old_'+kind]=torch.sigmoid(original(x)).squeeze(1).numpy()
    original_predictions=json.loads((OLD/'predictions.json').read_text())
    comparator_error=max(abs(float(predictions['old_'+kind][i])-original_predictions[i]['scores'][kind]) for i in range(60) for kind in features)
    assert comparator_error<1e-6
    # Native labels are read only after all trained and frozen comparator predictions exist.
    endpoint_audit=json.loads((ROOT/'outputs/completion_weak_label_audit_v1/summary.json').read_text())
    middle_audit=json.loads((ROOT/'outputs/completion_intermediate_audit_v1/summary.json').read_text())
    assert endpoint_audit['complete'] and middle_audit['complete']
    assert endpoint_audit['label_sha256']==COHORTS[0][2] and middle_audit['label_sha256']==COHORTS[1][2]
    native={r['clip_id']:r['native_end_success_eval_only'] for r in endpoint_audit['episodes']}
    native.update({r['clip_id']:r['native_current_success_eval_only'] for r in middle_audit['observations']})
    assert len(native)==36 and set(native)=={r['clip_id'] for r in rows if r['label_split']=='validation'}
    evaluation={}
    for cohort in ['endpoint','intermediate','combined']:
        ids=[i for i,r in enumerate(rows) if r['label_split']=='validation' and (cohort=='combined' or r['cohort']==cohort)]
        known=[i for i in ids if rows[i]['weak_label']!='uncertain'];truth=[native[names[i]] for i in ids]
        evaluation[cohort]={kind:dict(native_audit=measured(truth,scores[ids]),weak_labels=measured([rows[i]['weak_label']=='complete' for i in known],scores[known])) for kind,scores in predictions.items()}
        evaluation[cohort]['raw_progress_auc']=metrics(truth,progress.numpy()[ids])['auc']
        evaluation[cohort]['always_complete_accuracy']=float(np.mean(truth))
    for i,row in enumerate(rows):row.update(raw_progress=float(progress[i]),scores={kind:float(scores[i]) for kind,scores in predictions.items()},native_current_success_eval_only=native.get(row['clip_id']))
    for _,key,digest in COHORTS:assert sha(ROOT/'doc/results'/key/'weak_labels.json')==digest
    assert sha(CHECKPOINT)==CHECKPOINT_SHA
    torch.save(dict(heads=heads,scalar_mean=mean,scalar_std=std,protocol=protocol),a.output/'completion_probe.pt')
    write(a.output/'predictions.json',rows)
    write(a.output/'summary.json',dict(complete=True,train=fit,evaluation=evaluation,training_seconds=training_seconds,
        gradient_accumulation_max_error=gradient_check,old_comparator_max_error=comparator_error,vfe_frozen=True,
        policy_updates=0,checkpoint_unchanged=True,features_sha256=sha(a.output/'features.pt'),
        checkpoint_sha256=sha(a.output/'completion_probe.pt'),protocol_sha256=sha(a.output/'protocol.json'),finished_at=time.time()))
    print(json.dumps(dict(complete=True,evaluation=evaluation)),flush=True)

if __name__=='__main__':main()
