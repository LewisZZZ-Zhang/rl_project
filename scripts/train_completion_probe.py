"""Fixed-budget completion probes on frozen VFE features; not a deployed PPO reward."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from vfe.model import ValueFunctionEstimator,VfeModelConfig
from vfe.precision import configure_trainable_precision,forward_precision_context

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'outputs/completion_blind_training_v1'
LABELS=ROOT/'doc/results/completion_blind_training_v1/weak_labels.json'
CHECKPOINT=ROOT/'outputs/vfe_bowl_shared_rl224_bs64_3ep_seed901/latest.pt'
LABEL_SHA='66bc7ff0e1bf292a4774ea3de97e47b8e220d50cfd1d9fa600803bd3a837e1d8'
CHECKPOINT_SHA='07a1a79aa0ca6b1416165c2b1f7af2e9a8b817b6c4809041433d00de98fd7f9b'
LANGUAGE='put the black bowl in the top drawer of the cabinet'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def metrics(y,score):
    y=np.asarray(y,dtype=bool);score=np.asarray(score,dtype=float)
    positive=score[y];negative=score[~y]
    auc=float(((positive[:,None]>negative[None,:])+.5*(positive[:,None]==negative[None,:])).mean()) if len(positive) and len(negative) else None
    pred=score>=.5
    return dict(n=len(y),positive=int(y.sum()),accuracy=float((pred==y).mean()),
        balanced_accuracy=float(.5*((pred[y]).mean()+(~pred[~y]).mean())) if len(positive) and len(negative) else None,
        auc=auc,mean_positive_score=float(positive.mean()) if len(positive) else None,
        mean_negative_score=float(negative.mean()) if len(negative) else None)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert sha(LABELS)==LABEL_SHA and sha(CHECKPOINT)==CHECKPOINT_SHA
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(901);torch.cuda.manual_seed_all(901)
    source=json.loads((DATA/'summary.json').read_text())
    assert source['complete'] and sha(DATA/'private/mapping.json')==source['private_mapping_sha256']
    assert sha(DATA/'private/records.json')==source['private_records_sha256']
    mapping={r['clip_id']:r for r in json.loads((DATA/'private/mapping.json').read_text())}
    records={r['clip_id']:r for r in json.loads((DATA/'private/records.json').read_text())}
    labels={r['clip_id']:r for r in json.loads(LABELS.read_text())['labels']}
    names=sorted(labels);assert len(names)==60 and set(names)==set(mapping)==set(records)
    train=[i for i,name in enumerate(names) if mapping[name]['label_split']=='train' and labels[name]['label']!='uncertain']
    valid=[i for i,name in enumerate(names) if mapping[name]['label_split']=='validation' and labels[name]['label']!='uncertain']
    y=torch.tensor([labels[names[i]]['label']=='complete' for i in train],dtype=torch.float32)
    assert len(train)==30 and int(y.sum())==28 and len(valid)==10
    protocol=dict(seed=901,label_sha256=LABEL_SHA,checkpoint_sha256=CHECKPOINT_SHA,source_sha256=sha(__file__),
        variants=['frozen_vfe_hidden_linear','progress_scalar_linear'],optimizer='Adam',lr=.01,updates=1000,
        batch_size=len(train),max_batch_size=64,loss='0.5*mean positive BCE + 0.5*mean negative BCE + 0.01*sum weight^2',
        head_initialization='zero weights and bias',train_clips=[names[i] for i in train],validation_clips=[names[i] for i in valid],
        feature_transform='VFE hidden: per-sample layer norm without affine; scalar: standardize using training-only mean/std',
        checkpoint_selection='Fixed final update1000, no early stopping or validation tuning',
        threshold=.5,score_interpretation='Class-balanced classifier score, not calibrated success probability',
        native_labels_used_in_fit=False,vfe_gradient_updates=0,policy_gradient_updates=0,
        caveat='Only two negative training examples, selective weak-label coverage; diagnostic probe, not ready for PPO reward',
        protocol_timing='Specified after label-quality audit, before feature/prediction inspection',started_at=time.time())
    write(a.output/'protocol.json',protocol)
    payload=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    model=ValueFunctionEstimator(VfeModelConfig.from_dict(payload['model_config']))
    configure_trainable_precision(model,enabled=True);model.load_state_dict(payload['model_state'],strict=True)
    model=model.to('cuda').eval().requires_grad_(False);del payload
    captured=[]
    hook=model.impl.value_head.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().float().cpu().clone()))
    def forbidden(*args):raise RuntimeError('Frozen shared-token inference must not invoke visual tower')
    vision_hook=model.impl.vision_tower.register_forward_pre_hook(forbidden)
    states=[];tokens=[]
    for name in names:
        path=DATA/'cache'/f'{name}.pt';assert sha(path)==records[name]['cache_sha256']
        row=torch.load(path,weights_only=True,map_location='cpu')
        assert row['tokens'].shape==(2,196,768) and row['tokens'].dtype==torch.bfloat16
        assert row['state'].shape==(8,) and torch.isfinite(row['state']).all()
        states.append(row['state']);tokens.append(row['tokens'])
    states=torch.stack(states);tokens=torch.stack(tokens);progress=[]
    with torch.inference_mode():
        for first in range(0,len(names),8):
            batch=tokens[first:first+8].to('cuda');state=states[first:first+8].to('cuda')
            with forward_precision_context('cuda',True):logits=model.forward_shared_visual_features(batch,[LANGUAGE]*len(batch),state)
            progress.append((model.expected_value(logits.float())+1).cpu())
    assert len(captured)==8 and all(not p.requires_grad and p.grad is None for p in model.parameters())
    hidden=torch.cat(captured);progress=torch.cat(progress);assert hidden.shape[0]==60 and torch.isfinite(hidden).all()
    # A capture hook must not alter the existing progress output.
    hook.remove()
    with torch.inference_mode(),forward_precision_context('cuda',True):
        repeat=model.forward_shared_visual_features(tokens[:8].to('cuda'),[LANGUAGE]*8,states[:8].to('cuda'))
    assert torch.equal((model.expected_value(repeat.float())+1).cpu(),progress[:8])
    vision_hook.remove();del model;torch.cuda.empty_cache()
    # CPU clones leave inference tensors behind; only fresh heads receive gradients.
    hidden=hidden.clone();progress=progress.clone()
    norm_hidden=F.layer_norm(hidden,(hidden.shape[1],),eps=1e-5)
    mean=progress[train].mean();std=progress[train].std(unbiased=False).clamp_min(1e-6)
    variants={'frozen_vfe_hidden_linear':norm_hidden,'progress_scalar_linear':((progress-mean)/std)[:,None]}
    torch.save(dict(clip_ids=names,hidden=hidden,progress=progress,state=states),a.output/'features.pt')
    predictions={};fit_results={};train_started=time.time();artifacts={}
    for kind,features in variants.items():
        head=torch.nn.Linear(features.shape[1],1);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
        optimizer=torch.optim.Adam(head.parameters(),lr=.01)
        x=features[train];history=[]
        for step in range(1000):
            logits=head(x).squeeze(1);losses=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
            data_loss=.5*(losses[y==1].mean()+losses[y==0].mean());penalty=.01*head.weight.square().sum();loss=data_loss+penalty
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            assert torch.isfinite(loss)
            if step in {0,99,499,999}:history.append(dict(step=step+1,loss=float(loss.detach()),balanced_bce=float(data_loss.detach())))
        with torch.no_grad():scores=torch.sigmoid(head(features)).squeeze(1).numpy()
        predictions[kind]=scores
        fit_results[kind]=dict(train=metrics(y.numpy(),scores[train]),validation_weak_labels=metrics([labels[names[i]]['label']=='complete' for i in valid],scores[valid]),loss_history=history)
        artifacts[kind]=dict(state_dict=head.state_dict(),feature_dim=features.shape[1])
    train_seconds=time.time()-train_started
    # The validation-native audit is read only after all heads and predictions are fixed.
    audit_path=ROOT/'outputs/completion_weak_label_audit_v1/summary.json'
    audit=json.loads(audit_path.read_text());assert audit['complete'] and audit['label_sha256']==LABEL_SHA
    native={r['clip_id']:r['native_end_success_eval_only'] for r in audit['episodes']}
    all_valid=[i for i,name in enumerate(names) if mapping[name]['label_split']=='validation']
    assert len(all_valid)==12 and set(native)=={names[i] for i in all_valid}
    for kind in variants:fit_results[kind]['validation_native_audit_only']=metrics([native[names[i]] for i in all_valid],predictions[kind][all_valid])
    raw=progress.numpy();baselines=dict(raw_vfe_progress_auc_weak=metrics([labels[names[i]]['label']=='complete' for i in valid],raw[valid])['auc'],
        raw_vfe_progress_auc_native=metrics([native[names[i]] for i in all_valid],raw[all_valid])['auc'],
        always_complete_weak_accuracy=float(np.mean([labels[names[i]]['label']=='complete' for i in valid])),
        always_complete_native_accuracy=float(np.mean([native[names[i]] for i in all_valid])))
    rows=[dict(clip_id=name,label_split=mapping[name]['label_split'],weak_label=labels[name]['label'],raw_progress=float(raw[i]),
        scores={kind:float(predictions[kind][i]) for kind in variants},native_end_success_eval_only=native.get(name)) for i,name in enumerate(names)]
    assert sha(CHECKPOINT)==CHECKPOINT_SHA and sha(LABELS)==LABEL_SHA
    torch.save(dict(heads=artifacts,scalar_mean=mean,scalar_std=std,protocol=protocol),a.output/'completion_probe.pt')
    write(a.output/'predictions.json',rows)
    write(a.output/'summary.json',dict(complete=True,results=fit_results,baselines=baselines,hidden_dim=hidden.shape[1],training_seconds=train_seconds,
        vfe_frozen=True,checkpoint_unchanged=True,policy_gradient_updates=0,heads_updates_each=1000,
        protocol_sha256=sha(a.output/'protocol.json'),checkpoint_sha256=sha(a.output/'completion_probe.pt'),
        native_audit_sha256=sha(audit_path),features_sha256=sha(a.output/'features.pt'),finished_at=time.time()))
    print(json.dumps(dict(complete=True,results=fit_results,baselines=baselines)),flush=True)

if __name__=='__main__':main()
