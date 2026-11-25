"""Refit the same primary completion head with frozen candidate-policy visual weak labels."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rl_project.completion_metrics import COHORTS,measured
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha

NEW=('candidate','completion_candidate_training_v1','b574521d01fa5d47254a888d7b43a5d9cb43c8dde1859b80aedb6226458a0522')
OLD=ROOT/'outputs/completion_input_probes_v1'
PRIMARY='rl_visual_state_linear'

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def fit(x,y):
    head=torch.nn.Linear(x.shape[1],1);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
    opt=torch.optim.Adam(head.parameters(),lr=.01);weights=torch.where(y==1,.5/(y==1).sum(),.5/(y==0).sum())
    full=(F.binary_cross_entropy_with_logits(head(x).squeeze(1),y,reduction='none')*weights).sum()+.01*head.weight.square().sum();full.backward()
    reference=[p.grad.clone() for p in head.parameters()];opt.zero_grad(set_to_none=True)
    for first in range(0,len(y),64):
        loss=(F.binary_cross_entropy_with_logits(head(x[first:first+64]).squeeze(1),y[first:first+64],reduction='none')*weights[first:first+64]).sum();loss.backward()
    (.01*head.weight.square().sum()).backward();error=max(float((p.grad-g).abs().max()) for p,g in zip(head.parameters(),reference));assert error<1e-5
    history=[]
    for step in range(1000):
        opt.zero_grad(set_to_none=True);total=0.
        for first in range(0,len(y),64):
            loss=(F.binary_cross_entropy_with_logits(head(x[first:first+64]).squeeze(1),y[first:first+64],reduction='none')*weights[first:first+64]).sum();loss.backward();total+=float(loss.detach())
        penalty=.01*head.weight.square().sum();penalty.backward();opt.step()
        assert np.isfinite(total) and all(torch.isfinite(p).all() for p in head.parameters())
        if step in {0,99,499,999}:history.append(dict(step=step+1,loss=total+float(penalty.detach()),balanced_bce=total))
    return head,dict(gradient_accumulation_max_error=error,loss_history=history)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(901);rows=[];pooled=[];states=[]
    cohorts=[*COHORTS,NEW]
    for cohort,key,digest in cohorts:
        root=ROOT/'outputs'/key;lp=ROOT/'doc/results'/key/'weak_labels.json';assert sha(lp)==digest
        summary=json.loads((root/'summary.json').read_text());assert summary['complete'] and not summary['engineering_only']
        for file,field in [('private/mapping.json','private_mapping_sha256'),('private/records.json','private_records_sha256')]:assert sha(root/file)==summary[field]
        labels={r['clip_id']:r for r in json.loads(lp.read_text())['labels']};mapping={r['clip_id']:r for r in json.loads((root/'private/mapping.json').read_text())}
        records={r['clip_id']:r for r in json.loads((root/'private/records.json').read_text())};assert set(labels)==set(mapping)==set(records)
        for name in sorted(labels):
            path=root/'cache'/(name+'.pt');assert sha(path)==records[name]['cache_sha256'];cache=torch.load(path,map_location='cpu',weights_only=True)
            assert cache['pooled'].shape==(2,3072) and cache['state'].shape==(8,)
            assert cache['pooled'].dtype==cache['state'].dtype==torch.float32 and torch.isfinite(cache['pooled']).all() and torch.isfinite(cache['state']).all()
            pooled.append(cache['pooled']);states.append(cache['state'])
            rows.append(dict(clip_id=name,cohort=cohort,observation_kind=mapping[name].get('cohort',cohort),initial_state_id=mapping[name]['initial_state_id'],label_split=mapping[name]['label_split'],weak_label=labels[name]['label']))
    train=[i for i,r in enumerate(rows) if r['label_split']=='train' and r['weak_label']!='uncertain'];old_train=[i for i in train if rows[i]['cohort']!='candidate']
    assert len(rows)==360 and len(train)==206 and len(old_train)==106
    assert all(r['initial_state_id']<24 if r['label_split']=='train' else 24<=r['initial_state_id']<30 for r in rows)
    y=torch.tensor([rows[i]['weak_label']=='complete' for i in train],dtype=torch.float32);old_y=torch.tensor([rows[i]['weak_label']=='complete' for i in old_train],dtype=torch.float32)
    assert int(y.sum())==105 and int(old_y.sum())==57
    pooled=torch.stack(pooled);states=torch.stack(states);visual=F.layer_norm(pooled,(3072,),eps=1e-5).flatten(1)
    old_summary=json.loads((OLD/'summary.json').read_text());old_digest=old_summary['checkpoint_sha256'];assert sha(OLD/'completion_input_probes.pt')==old_digest
    old_payload=torch.load(OLD/'completion_input_probes.pt',map_location='cpu',weights_only=False)
    old_mean=states[old_train].mean(0);old_std=states[old_train].std(0,unbiased=False).clamp_min(1e-6)
    assert torch.equal(old_mean,old_payload['state_mean']) and torch.equal(old_std,old_payload['state_std'])
    old_x=torch.cat([visual,(states-old_mean)/old_std],dim=1)
    gate_start=time.time();reproduced,gate=fit(old_x[old_train],old_y)
    expected=old_payload['heads'][PRIMARY]['state_dict'];assert all(torch.equal(v,expected[k]) for k,v in reproduced.state_dict().items())
    reproduced.eval().requires_grad_(False)
    with torch.inference_mode():baseline=torch.sigmoid(reproduced(old_x)).squeeze(1).numpy()
    saved=json.loads((OLD/'predictions.json').read_text());assert [r['clip_id'] for r in rows[:180]]==[r['clip_id'] for r in saved]
    old_error=float(np.max(np.abs(baseline[:180]-np.array([r['scores'][PRIMARY] for r in saved]))));assert old_error<1e-6
    gate.update(original_parameters_bitwise_equal=True,original_normalization_bitwise_equal=True,original_prediction_max_error=old_error,seconds=time.time()-gate_start)
    write(a.output/'original_fit_reproduction.json',gate)
    mean=states[train].mean(0);std=states[train].std(0,unbiased=False).clamp_min(1e-6);x=torch.cat([visual,(states-mean)/std],dim=1)
    protocol=dict(seed=901,source_sha256=sha(__file__),metric_module_sha256=sha(ROOT/"src/rl_project/completion_metrics.py"),primary_candidate=PRIMARY,baseline_checkpoint_sha256=old_digest,
        label_sha256={key:digest for _,key,digest in cohorts},new_labels_freeze_git='9a3de7af',
        initialization='zero weights and bias; original106-sample fit reproduced exactly before206-sample fit',
        optimizer='Adam',lr=.01,updates=1000,effective_batch=206,microbatch_max=64,train_positive=105,train_negative=101,
        loss='0.5*mean positive BCE+0.5*mean negative BCE+0.01*sum weight^2; bias unpenalized',
        feature_transform='Same per-camera3072 LayerNorm; raw8-state mean/std fit on current206 known training examples only',
        threshold=.5,checkpoint_selection='Fixed final1000 updates; no validation selection or tuning',
        native_labels_used_in_fit=False,vision_updates=0,vfe_updates=0,policy_updates=0,
        change='Add100 candidate-policy training observations to original106; same primary architecture and training recipe',
        evaluation='Report old36 and new36 native-audited reward validation observations separately, plus pooled72; no subset selection',
        limitations='Adaptive known initial states, correlated frames, uncertain-label exclusion, uncalibrated scores; single-task head without language',
        compute='CPU on cached frozen RL features; not retraining SigLIP or original Gemma/RECAP',started_at=time.time())
    write(a.output/'protocol.json',protocol);started=time.time();head,fit_info=fit(x[train],y);seconds=time.time()-started
    with torch.inference_mode():candidate=torch.sigmoid(head(x)).squeeze(1).numpy()
    predictions={'original_frozen':baseline,'augmented_primary':candidate}
    # Native outcomes are used only after all fitted parameters and predictions are fixed.
    audits=[json.loads((ROOT/'outputs'/key/'summary.json').read_text()) for key in ['completion_weak_label_audit_v1','completion_intermediate_audit_v1','completion_candidate_audit_v1']]
    assert all(audit['complete'] and audit['label_sha256']==cohort[2] for audit,cohort in zip(audits,cohorts))
    native={r['clip_id']:r['native_end_success_eval_only'] for r in audits[0]['episodes']}
    for audit in audits[1:]:native.update({r['clip_id']:r['native_current_success_eval_only'] for r in audit['observations']})
    assert len(native)==72 and set(native)=={r['clip_id'] for r in rows if r['label_split']=='validation'}
    evaluation={}
    selectors={'original_all':lambda r:r['cohort']!='candidate','candidate_all':lambda r:r['cohort']=='candidate',
        'original_endpoint':lambda r:r['cohort']=='endpoint','original_intermediate':lambda r:r['cohort']=='intermediate',
        'candidate_endpoint':lambda r:r['cohort']=='candidate' and r['observation_kind']=='endpoint',
        'candidate_intermediate':lambda r:r['cohort']=='candidate' and r['observation_kind']=='intermediate','pooled_all':lambda r:True}
    for name,select in selectors.items():
        ids=[i for i,r in enumerate(rows) if r['label_split']=='validation' and select(r)];known=[i for i in ids if rows[i]['weak_label']!='uncertain']
        evaluation[name]={kind:dict(native_audit=measured([native[rows[i]['clip_id']] for i in ids],scores[ids]),weak_labels=measured([rows[i]['weak_label']=='complete' for i in known],scores[known])) for kind,scores in predictions.items()}
    for i,row in enumerate(rows):row.update(scores={kind:float(scores[i]) for kind,scores in predictions.items()},native_current_success_eval_only=native.get(row['clip_id']))
    checkpoint=a.output/'completion_input_probes.pt';torch.save(dict(heads={PRIMARY:dict(state_dict=head.state_dict(),feature_dim=6152)},state_mean=mean,state_std=std,protocol=protocol),checkpoint)
    write(a.output/'predictions.json',rows)
    # Label-free reference for future online scorer parity; no native/weak targets exposed.
    write(a.output/'inference_reference.json',dict(checkpoint_sha256=sha(checkpoint),datasets=[key for _,key,_ in cohorts],predictions=[dict(clip_id=r['clip_id'],score=float(candidate[i])) for i,r in enumerate(rows)]))
    for _,key,digest in cohorts:assert sha(ROOT/'doc/results'/key/'weak_labels.json')==digest
    assert sha(OLD/'completion_input_probes.pt')==old_digest
    summary=dict(complete=True,training_seconds=seconds,training=fit_info,train=measured(y.numpy(),candidate[train]),evaluation=evaluation,
        original_fit_reproduced=True,original_prediction_max_error=old_error,checkpoint_sha256=sha(checkpoint),protocol_sha256=sha(a.output/'protocol.json'),
        vision_updates=0,vfe_updates=0,policy_updates=0,finished_at=time.time())
    write(a.output/'summary.json',summary);print(json.dumps(dict(complete=True,training_seconds=seconds,evaluation=evaluation)),flush=True)

if __name__=='__main__':main()
