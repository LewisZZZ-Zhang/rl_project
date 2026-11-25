"""Frozen visual/proprioceptive completion scores on the established RL observation path."""
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha
from rl_project.learned_progress_env import SharedProgressVecEnv,progress_transition

INPUT_PROBE=ROOT/'outputs/completion_input_probes_v1'
PRIMARY='rl_visual_state_linear'

class FrozenCompletionScore:
    """Continuous class-balanced score; neither native success nor calibrated probability."""
    def __init__(self,checkpoint):
        self.checkpoint=Path(checkpoint).resolve();self.digest=sha(self.checkpoint)
        payload=torch.load(self.checkpoint,map_location='cpu',weights_only=False)
        protocol=payload['protocol'];assert protocol['primary_candidate']==PRIMARY
        assert not protocol['native_labels_used_in_fit'] and protocol['vision_updates']==0
        assert payload['heads'][PRIMARY]['feature_dim']==6152
        self.head=torch.nn.Linear(6152,1);self.head.load_state_dict(payload['heads'][PRIMARY]['state_dict'],strict=True)
        self.head.eval().requires_grad_(False)
        self.mean=payload['state_mean'].float();self.std=payload['state_std'].float()
        assert self.mean.shape==self.std.shape==(8,) and torch.isfinite(self.mean).all() and (self.std>=1e-6).all()
        self.initial={k:v.clone() for k,v in self.head.state_dict().items()}
        self.ready=dict(ready=True,checkpoint_sha256=self.digest,primary_candidate=PRIMARY)
        self.calls=self.frames=0;self.seconds=0.

    def predict_pooled(self,pooled,state):
        pooled=np.asarray(pooled);state=np.asarray(state)
        assert pooled.dtype==np.float32 and state.dtype==np.float32
        assert pooled.shape==(len(state),2,3072) and state.shape==(len(state),8)
        assert np.isfinite(pooled).all() and np.isfinite(state).all()
        started=time.time()
        with torch.inference_mode():
            visual=F.layer_norm(torch.from_numpy(pooled),(3072,),eps=1e-5).flatten(1)
            proprio=(torch.from_numpy(state)-self.mean)/self.std
            score=torch.sigmoid(self.head(torch.cat([visual,proprio],dim=1))).squeeze(1).numpy().copy()
        assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
        self.calls+=1;self.frames+=len(state);self.seconds+=time.time()-started
        return score

    def close(self):
        unchanged=sha(self.checkpoint)==self.digest and all(torch.equal(v,self.initial[k]) for k,v in self.head.state_dict().items())
        assert unchanged and all(not p.requires_grad and p.grad is None for p in self.head.parameters())
        return dict(calls=self.calls,frames=self.frames,inference_seconds=self.seconds,gradient_updates=0,
            checkpoint_unchanged=unchanged,execution='CPU linear completion head on frozen RL features')

class SharedCompletionVecEnv(SharedProgressVecEnv):
    """Use the same signed-difference/terminal accounting, replacing temporal progress with completion score."""
    def encode(self,obs):
        images=np.stack([obs['agentview'],obs['wrist']],axis=1);n=len(images)
        _tokens,pooled=self.encoder.encode_images(images.reshape(-1,3,224,224))
        pooled=pooled.reshape(n,2,3072)
        score=self.client.predict_pooled(pooled,obs['state'])
        return dict(state=obs['state'].copy(),agentview=pooled[:,0],wrist=pooled[:,1]),score

def completion_parity(client):
    """Every manifest sample must reproduce frozen offline predictions without native-label access."""
    reference=json.loads((client.checkpoint.parent/'inference_reference.json').read_text())
    assert client.ready['checkpoint_sha256']==reference['checkpoint_sha256']
    assert all(set(r)=={'clip_id','score'} for r in reference['predictions'])
    expected={r['clip_id']:r['score'] for r in reference['predictions']};assert len(expected)==len(reference['predictions'])>0
    datasets=reference.get('datasets',['completion_blind_training_v1','completion_intermediate_training_v1'])
    assert len(datasets)==len(set(datasets)) and all(isinstance(k,str) and k and Path(k).name==k and k not in {'.','..'} for k in datasets)
    seen=set()
    maximum=0.;count=0
    for key in datasets:
        root=ROOT/'outputs'/key;record_summary=json.loads((root/'summary.json').read_text())
        assert sha(root/'private/records.json')==record_summary['private_records_sha256']
        records=sorted(json.loads((root/'private/records.json').read_text()),key=lambda r:r['clip_id'])
        for first in range(0,len(records),8):
            batch=records[first:first+8];pooled=[];states=[]
            for row in batch:
                assert row['clip_id'] in expected and row['clip_id'] not in seen;seen.add(row['clip_id'])
                path=root/'cache'/(row['clip_id']+'.pt');assert sha(path)==row['cache_sha256']
                cache=torch.load(path,map_location='cpu',weights_only=True);pooled.append(cache['pooled'].numpy());states.append(cache['state'].numpy())
            actual=client.predict_pooled(np.stack(pooled),np.stack(states))
            reference=np.asarray([expected[row['clip_id']] for row in batch])
            maximum=max(maximum,float(np.max(np.abs(actual-reference))));count+=len(batch)
    assert count==len(expected) and seen==set(expected) and maximum<1e-6
    reward,new,ending=progress_transition(np.array([.2,.4],np.float32),np.array([.1,.5],np.float32),np.array([True,False]),{0:np.float32(.8)})
    assert np.allclose(reward,[.6,.1]) and np.allclose(new,[.1,.5]) and np.allclose(ending,[.8,.5])
    return dict(offline_online_max_abs_difference=maximum,parity_frames=count,auto_reset_reward_case_passed=True)
