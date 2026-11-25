"""Frozen VFE inference in its pinned environment, via private inherited pipes."""
import argparse
import hashlib
import os
import pickle
from pathlib import Path
import time
import sys

import numpy as np
import torch
from vfe.model import ValueFunctionEstimator,VfeModelConfig
from vfe.precision import configure_trainable_precision,forward_precision_context
from rl_project.paths import ROOT
from rl_project.relocated_assets import relocated_model_config


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--request-fd',type=int,required=True);p.add_argument('--reply-fd',type=int,required=True);p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args()
    if os.environ.get('RL_REQUIRE_CLEAN_CONDA')=='1':
        assert sys.prefix==sys.base_prefix and Path(sys.prefix).name=='vfe-shhpc'
        assert not (Path(sys.prefix)/'pyvenv.cfg').exists()
    reader=os.fdopen(a.request_fd,'rb');writer=os.fdopen(a.reply_fd,'wb');torch.set_num_threads(2)
    payload=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    model=ValueFunctionEstimator(VfeModelConfig.from_dict(relocated_model_config(payload['model_config'], ROOT)))
    configure_trainable_precision(model,enabled=True);model.load_state_dict(payload['model_state'],strict=True)
    model=model.to('cuda').eval().requires_grad_(False);del payload
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    pickle.dump(dict(ready=True,checkpoint_sha256=digest,python_executable=sys.executable,python_prefix=sys.prefix,python_base_prefix=sys.base_prefix),writer,protocol=5);writer.flush()
    calls=frames=0;seconds=0.
    while True:
        batch=pickle.load(reader)
        if batch is None:break
        started=time.time();features=torch.from_numpy(batch['tokens']).view(torch.bfloat16).to('cuda')
        state=torch.from_numpy(batch['state']).to('cuda')
        assert features.shape[1:]==(2,196,768) and state.shape==(len(features),8)
        with torch.inference_mode(),forward_precision_context('cuda',True):
            logits=model.forward_shared_visual_features(features,['put the black bowl in the top drawer of the cabinet']*len(features),state)
        with torch.inference_mode():progress=(model.expected_value(logits.float())+1).cpu().numpy()
        assert np.isfinite(progress).all()
        pickle.dump(progress,writer,protocol=5);writer.flush()
        calls+=1;frames+=len(features);seconds+=time.time()-started
    pickle.dump(dict(calls=calls,frames=frames,inference_seconds=seconds,gradient_updates=0,
        checkpoint_unchanged=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==digest,
        peak_gpu_bytes=torch.cuda.max_memory_allocated()),writer,protocol=5);writer.flush()


if __name__=='__main__':main()
