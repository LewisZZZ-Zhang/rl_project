"""Train RECAP-style VFE on frozen, provenance-checked RL visual features."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from vfe.model import VfeModelConfig, ValueFunctionEstimator
from vfe.precision import configure_trainable_precision, forward_precision_context
from vfe.train import value_loss_components

ROOT=Path(__file__).resolve().parents[1]
TEST=['demo_6','demo_9','demo_26','demo_45','demo_47']
LANGUAGE='put the black bowl in the top drawer of the cabinet'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def load_cache(directory,smoke):
    summary=json.loads((directory/'summary.json').read_text())
    protocol=json.loads((directory/'protocol.json').read_text())
    assert summary['complete'] and summary['engineering_only']==smoke
    assert summary['protocol_sha256']==sha(directory/'protocol.json')
    assert summary['hdf5_sha256']==sha(directory/'demonstrations.hdf5')
    assert protocol['representation']==json.loads((ROOT/'configs/native-5090/siglip-resolution/formal.json').read_text())['visual_representation']
    values={};total=0
    for row in summary['episodes']:
        name=row['demo'];path=directory/(name+'.pt')
        assert sha(path)==row['cache_sha256'] and row['rl_pooled_bitwise_equal']
        data=torch.load(path,map_location='cpu',weights_only=True)
        n=row['frames'];total+=n
        assert data['tokens'].shape==(n,2,196,768) and data['tokens'].dtype==torch.bfloat16
        assert data['state'].shape==(n,8) and torch.isfinite(data['state']).all()
        assert torch.equal(data['frame_indices'],torch.arange(n))
        values[name]=data
    assert total==summary['frames']
    if not smoke:
        assert total==6208 and set(values)=={f'demo_{i}' for i in range(50)}
    return values,summary,protocol


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8);random.seed(901);np.random.seed(901);torch.manual_seed(901);torch.cuda.manual_seed_all(901)
    old=json.loads((ROOT/'doc/results/vfe_bowl_holdout45_5/run_config.json').read_text())
    asset=json.loads((ROOT/'doc/results/siglip/preflight/assets.json').read_text())
    config=dict(old['model_config']);config.update(vision_model_name=str(ROOT/asset['local_path']),query_patch_tokens_per_image=196)
    cache,summary,protocol=load_cache(args.cache,args.smoke)
    train_names=sorted(set(cache)-set(TEST),key=lambda x:int(x.split('_')[1]))
    assert not (set(train_names)&set(TEST))
    tokens=torch.cat([cache[n]['tokens'] for n in train_names])
    states=torch.cat([cache[n]['state'] for n in train_names])
    targets=torch.cat([torch.linspace(-1,0,len(cache[n]['state'])) for n in train_names])
    n=len(states)
    if not args.smoke:assert len(train_names)==45 and n==5584
    run=dict(model_config=config,fp32_trainable_parameters=True,seed=901,batch_size=64,epochs=3,
        lr=old['lr'],weight_decay=old['weight_decay'],grad_clip_norm=old['grad_clip_norm'],
        loss_type=old['loss_type'],soft_label_sigma=old['soft_label_sigma'],huber_beta=old['huber_beta'],huber_weight=old['huber_weight'],
        train_demo_ids=train_names,test_demo_ids=[] if args.smoke else TEST,train_frames=n,
        engineering_only=args.smoke,cache=str(args.cache.resolve()),cache_summary_sha256=sha(args.cache/'summary.json'),
        shared_visual_contract=protocol['representation'],observation_alignment=protocol['observation_alignment'],
        initialization='fresh pretrained base16-224 SigLIP and Gemma-270M, random adapters/head; no VFE warmstart',
        parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        vfe_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'third_party/IC-VFE',text=True).strip(),
        script_sha256=sha(__file__),context_enabled=False,gradient_updates=0)
    write(args.output/'run_config.json',run)
    model=ValueFunctionEstimator(VfeModelConfig.from_dict(config))
    configure_trainable_precision(model,enabled=True)
    model=model.to('cuda')
    parameters=[p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype==torch.float32 for p in parameters)
    assert not any(p.requires_grad for p in model.impl.vision_tower.parameters())
    optimizer=torch.optim.AdamW(parameters,lr=run['lr'],weight_decay=run['weight_decay'])
    calls=[]
    def vision_forbidden(module,inputs):
        calls.append(1);raise RuntimeError('Shared-feature VFE must not invoke the vision tower')
    hook=model.impl.vision_tower.register_forward_pre_hook(vision_forbidden)
    # This guard also ensures caches cannot silently fall back to image encoding.
    initial_projector=next(model.impl.visual_projector.parameters()).detach().clone()
    started=time.time();step=0;coverage=[]
    for epoch in range(1,2 if args.smoke else 4):
        model.train()
        assert not model.impl.vision_tower.training
        permutation=torch.randperm(n)
        batches=[permutation.repeat((64+n-1)//n)[:64]]*2 if args.smoke else list(permutation.split(64))
        seen=[];weighted_loss=0.
        for indices in batches:
            features=tokens[indices].to('cuda');state=states[indices].to('cuda');target=targets[indices].to('cuda')
            with forward_precision_context('cuda',True):
                logits=model.forward_shared_visual_features(features,[LANGUAGE]*len(indices),state)
            losses=value_loss_components(logits.float(),value_bins=torch.round((target+1)*200).long(),value_continuous=target,
                bin_values=model.bin_values,loss_type=run['loss_type'],soft_label_sigma=run['soft_label_sigma'],
                huber_beta=run['huber_beta'],huber_weight=run['huber_weight'])
            optimizer.zero_grad(set_to_none=True);losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(parameters,run['grad_clip_norm'],error_if_nonfinite=True)
            optimizer.step();step+=1;seen.extend(indices.tolist());weighted_loss+=float(losses['loss'])*len(indices)
        if not args.smoke:assert sorted(seen)==list(range(n)) and len(batches)==88
        row=dict(epoch=epoch,steps=step,epoch_steps=len(batches),frames=len(seen),loss=weighted_loss/len(seen),elapsed_seconds=time.time()-started)
        coverage.append(row);print(json.dumps(row),flush=True)
        temporary=args.output/'latest.tmp'
        torch.save(dict(model_config=config,model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),
            run_config=run,epoch=epoch,global_step=step,rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all()),temporary)
        temporary.replace(args.output/'latest.pt')
        write(args.output/'epoch_coverage.json',coverage)
    assert not calls and not torch.equal(initial_projector,next(model.impl.visual_projector.parameters()))
    assert all(p.grad is None for p in model.impl.vision_tower.parameters())
    assert all(v.dtype==torch.float32 for st in optimizer.state.values() for k,v in st.items() if k in ('exp_avg','exp_avg_sq'))
    training_seconds=time.time()-started
    if args.smoke:
        # Invalid feature shapes must fail, rather than being silently pooled.
        try:model.forward_shared_visual_features(torch.zeros(1,2,195,768,device='cuda'),[LANGUAGE],states[:1].to('cuda'))
        except ValueError:pass
        else:raise AssertionError('Malformed shared features were accepted')
        write(args.output/'verification.json',dict(passed=True,batch_size=64,steps=step,visual_encoder_calls=len(calls),
            projector_updated=True,vision_gradients_absent=True,optimizer_moments='float32',
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),training_seconds=training_seconds))
        hook.remove();return
    assert step==264
    model.eval();rows=[];per_demo={}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with torch.inference_mode():
      for name in TEST:
        data=cache[name];count=len(data['state']);pred=[]
        for first in range(0,count,8):
            features=data['tokens'][first:first+8].to('cuda');state=data['state'][first:first+8].to('cuda')
            with forward_precision_context('cuda',True):logits=model.forward_shared_visual_features(features,[LANGUAGE]*len(features),state)
            pred.extend((model.expected_value(logits.float())+1).cpu().tolist())
        truth=np.linspace(0,1,count);values=np.asarray(pred)
        per_demo[name]=dict(frames=count,mae=float(np.abs(values-truth).mean()),rmse=float(np.sqrt(np.square(values-truth).mean())),start=pred[0],end=pred[-1])
        for i,p in enumerate(pred):rows.append(dict(demo_id=name,frame=i,linear_progress=float(truth[i]),predicted_progress=p))
        fig,ax=plt.subplots(figsize=(8,4.5));ax.plot(truth,'--',label='Linear annotation');ax.plot(pred,label='Shared RL vision VFE')
        ax.set(title=f'{name} | MAE {per_demo[name]["mae"]:.4f}',xlabel='Stored simulator-state index',ylabel='Progress',ylim=(-.05,1.05));ax.legend();fig.tight_layout()
        fig.savefig(args.output/(name+'_gt_prediction.png'),dpi=160);plt.close(fig)
    assert not calls;hook.remove();assert len(rows)==624
    error=np.array([r['predicted_progress']-r['linear_progress'] for r in rows])
    metrics=dict(complete=True,evaluation_split='test',scope='same-task 45/5 split; historical test demos reused; rerendered stored-state observations',
        frames=len(rows),demos=5,mae=float(np.abs(error).mean()),rmse=float(np.sqrt(np.square(error).mean())),per_demo=per_demo,
        training_seconds=training_seconds,steps=step,batch_size=64,epochs=3,visual_encoder_calls=len(calls),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),checkpoint_sha256=sha(args.output/'latest.pt'))
    write(args.output/'metrics.json',metrics)
    with (args.output/'predictions.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':main()
