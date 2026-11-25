"""Freeze independent local inference and measure drift from archived hardware."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import numpy as np
import torch
from vfe.model import ValueFunctionEstimator,VfeModelConfig
from vfe.precision import configure_trainable_precision,forward_precision_context
from rl_project.paths import ROOT
from rl_project.relocated_assets import relocated_model_config

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES'), 'Explicit assigned GPU required'
    torch.set_num_threads(2)
    checkpoint=ROOT/'outputs/vfe_bowl_shared_rl224_bs64_3ep_seed901/latest.pt'
    data_path=ROOT/'outputs/vfe_shared_rl224_diagnostics_v2/ppo_state30.pt'
    csv_path=data_path.parent/'evaluation/predictions.csv'
    data=torch.load(data_path,map_location='cpu',weights_only=True,mmap=True)
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=ValueFunctionEstimator(VfeModelConfig.from_dict(relocated_model_config(payload['model_config'],ROOT)))
    configure_trainable_precision(model,enabled=True);model.load_state_dict(payload['model_state'],strict=True)
    model=model.to('cuda').eval().requires_grad_(False);del payload
    features=data['tokens'][:8].to('cuda');state=data['state'][:8].to('cuda')
    with torch.inference_mode(),forward_precision_context('cuda',True):
        logits=model.forward_shared_visual_features(features,['put the black bowl in the top drawer of the cabinet']*8,state)
    with torch.inference_mode():values=(model.expected_value(logits.float())+1).cpu().numpy()
    with torch.inference_mode(),forward_precision_context('cuda',True):
        repeated=model.forward_shared_visual_features(features,['put the black bowl in the top drawer of the cabinet']*8,state)
    with torch.inference_mode():repeat_values=(model.expected_value(repeated.float())+1).cpu().numpy()
    assert np.array_equal(values,repeat_values)
    previous=np.array([float(x['predicted_progress']) for x in csv.DictReader(csv_path.open()) if x['episode']=='ppo_state30'][:8])
    result=dict(schema_version=1,checkpoint_sha256=sha(checkpoint),input_sha256=sha(data_path),input=str(data_path.relative_to(ROOT)),
        frame_indices=list(range(8)),predictions=values.tolist(),historical_predictions=previous.tolist(),
        max_historical_abs_difference=float(np.abs(values-previous).max()),repeat_exact=True,
        hostname=socket.gethostname(),gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
        torch=torch.__version__,cuda=torch.version.cuda,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],slurm_job_id=os.environ.get('SLURM_JOB_ID'),gradient_updates=0,
        worker_sha256=sha(ROOT/'scripts/vfe_reward_worker.py'),script_sha256=sha(Path(__file__)),created_at=time.time(),
        scope='Independent direct-model inference in the migrated environment; no weights, labels or thresholds fitted')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    assert not a.output.exists()
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
