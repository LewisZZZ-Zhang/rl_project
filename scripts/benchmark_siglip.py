"""Benchmark a pinned frozen SigLIP on real LIBERO images; no PPO training."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import SiglipImageProcessor, SiglipVisionModel
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT


def pool(tokens):
    if tokens.shape[1:] != (196,768):
        raise ValueError('Expected the pinned 14x14 patch grid with 768 channels')
    return F.adaptive_avg_pool2d(tokens.transpose(1,2).reshape(-1,768,14,14), (2,2)).flatten(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=ROOT/'outputs/siglip/assets.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Refuse to overwrite benchmark evidence')
    assets=json.loads(args.assets.read_text());directory=ROOT/assets['local_path']
    for name,meta in assets['files'].items():
        path=directory/name
        if path.stat().st_size!=meta['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError('Model asset differs from frozen download')
    reference=json.loads((ROOT/'configs/native-5090/kl-bowl/long.json').read_text())['fingerprint']
    if fingerprint()!=reference or not torch.cuda.is_available():
        raise ValueError('Need the existing native runtime and CUDA')
    torch.set_num_threads(1)
    env=LadderEnv('place_bowl','validation',250,True)
    frames=[]
    try:
        obs,_=env.reset(seed=10000,options={'initial_state_id':30})
        rng=np.random.default_rng(20261120)
        for _ in range(8):
            for name in ['agentview','wrist']:
                frames.append(obs[name].transpose(1,2,0).copy())
            obs,_,done,truncated,_=env.step(rng.uniform(-.5,.5,7).astype(np.float32))
            if done or truncated:
                raise ValueError('Unexpected termination in engineering image capture')
    finally:
        env.close()
    processor=SiglipImageProcessor.from_pretrained(directory,local_files_only=True)
    begin=time.perf_counter();pixels=processor(images=frames,return_tensors='pt')['pixel_values']
    preprocessing=time.perf_counter()-begin
    if pixels.shape!=(16,3,224,224):
        raise ValueError('Unexpected pretrained model preprocessing')
    model=SiglipVisionModel.from_pretrained(directory,local_files_only=True,attn_implementation='sdpa')
    model.requires_grad_(False).eval().to('cuda')
    results={};fp32_features=None
    for label,dtype in [('float32',torch.float32),('bfloat16',torch.bfloat16)]:
        model.to(dtype=dtype)
        x=pixels.to('cuda',dtype=dtype)
        with torch.inference_mode():
            features=pool(model(pixel_values=x).last_hidden_state).float().cpu()
            single=pool(model(pixel_values=x[:1]).last_hidden_state).float().cpu()
            stats=dict(batch_vs_single_max_abs=float((features[:1]-single).abs().max()),
                       feature_shape=list(features.shape), all_finite=bool(torch.isfinite(features).all()))
            if fp32_features is None:
                fp32_features=features
            else:
                stats.update(relative_l2_to_fp32=float(torch.linalg.vector_norm(features-fp32_features)/torch.linalg.vector_norm(fp32_features)),
                             mean_cosine_to_fp32=float(F.cosine_similarity(features,fp32_features).mean()))
            stats['throughput']=[]
            for batch in [2,8,32,64]:
                inputs=x.repeat((batch+15)//16,1,1,1)[:batch]
                for _ in range(3):
                    pool(model(pixel_values=inputs).last_hidden_state)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                for _ in range(10):
                    pool(model(pixel_values=inputs).last_hidden_state)
                torch.cuda.synchronize();elapsed=time.perf_counter()-begin
                stats['throughput'].append(dict(images=batch,iterations=10,seconds=elapsed,
                    images_per_second=batch*10/elapsed,milliseconds_per_call=1000*elapsed/10,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated()))
            results[label]=stats
    record=dict(engineering_only=True,model=assets['model'],revision=assets['revision'],asset_manifest_sha256=hashlib.sha256(args.assets.read_bytes()).hexdigest(),
                parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                raw_camera_shape=[3,84,84],preprocessed_shape=list(pixels.shape),features='2x2 average-pooled spatial patch grid, 3072 values per camera',
                preprocessing_seconds_for_16_images=preprocessing,results=results,
                environment_fingerprint=fingerprint(),versions={n:importlib.metadata.version(n) for n in ['torch','transformers','pillow']},
                gpu=torch.cuda.get_device_name(),benchmark_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                note='Single-process encoder throughput only; excludes environment sampling, PPO updates and multi-seed contention. BF16 and FP32 feature differences are diagnostics, not evidence of equal downstream policies.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:f.write(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
