"""One authorized bowl VFE experiment: prerequisites, smoke, 3 epochs, fit report."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'outputs/vfe_recap_bowl/preparation'
PYTHON=ROOT/'.runtime/envs/vfe-recap-5090/bin/python'
REPO=ROOT/'third_party/IC-VFE'
RUN='vfe_bowl_recap_3ep_seed901'
SMOKE='vfe_bowl_recap_smoke_seed901'


def status(stage, **extra):
    value={'stage':stage,'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'pid':os.getpid(),**extra}
    tmp=PREP/'workflow-status.json.tmp';tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(PREP/'workflow-status.json');print(json.dumps(value),flush=True)


def run(command, log):
    with log.open('w') as stream:
        subprocess.run([str(x) for x in command],cwd=ROOT,env={**os.environ,'WANDB_MODE':'offline',
                       'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'8',
                       'MKL_NUM_THREADS':'8'},stdout=stream,stderr=subprocess.STDOUT,check=True)


def main():
    global RUN, SMOKE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--fp32-trainable-parameters",action="store_true")
    parser.add_argument("--progress-loss",action="store_true")
    args=parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    RUN=f"vfe_bowl_recap_bs{args.batch_size}_3ep_seed901"
    SMOKE=f"vfe_bowl_recap_bs{args.batch_size}_smoke_seed901"
    if args.fp32_trainable_parameters:
        RUN += "_fp32amp"
        SMOKE += "_fp32amp"
    if args.progress_loss:
        RUN += "_softce_huber"
        SMOKE += "_softce_huber"
    steps=3*math.ceil(6208/args.batch_size)
    PREP.mkdir(parents=True,exist_ok=True)
    logs=PREP/(f"bs{args.batch_size}" + ("_fp32amp" if args.fp32_trainable_parameters else "") + ("_softce_huber" if args.progress_loss else ""))
    logs.mkdir(parents=True,exist_ok=True)
    # Never silently overwrite a previous experiment or extend a completed run.
    for name in [SMOKE,RUN]:
        if (ROOT/'outputs'/name).exists():
            raise RuntimeError(f'Output already exists: {name}; inspect before rerunning')
    deadline=time.monotonic()+6*3600
    required=['environment.json','downloads.json','gemma-download.json']
    while not all((PREP/name).exists() for name in required):
        if (PREP/'download_error.txt').exists():
            raise RuntimeError('Source download failed; see download_error.txt')
        if time.monotonic()>deadline:
            raise TimeoutError('Weights or environment not ready within six hours')
        status('waiting_for_downloads',missing=[n for n in required if not (PREP/n).exists()])
        time.sleep(600)
    status('preflight')
    launcher=["bash",REPO/"scripts/train_libero_bowl.sh","--tasks-per-batch",str(args.batch_size)]
    if args.fp32_trainable_parameters:
        launcher += ["--fp32-trainable-parameters"]
    if args.progress_loss:
        launcher += ["--vfe-preset","recap_style_libero_2cam_progress_loss"]
    run(launcher+['--exp-name',SMOKE,'--max-steps','8','--log-every','1'],logs/'smoke.log')
    smoke=ROOT/'outputs'/SMOKE
    smoke_config=json.loads((smoke/"run_config.json").read_text())
    if smoke_config["distributed"]["global_batch_size"] != args.batch_size:
        raise RuntimeError("Preflight used the wrong batch size")
    expected_loss="gaussian_soft_ce_huber" if args.progress_loss else "hard_ce"
    if smoke_config["loss_type"] != expected_loss or bool(smoke_config.get("fp32_trainable_parameters",False)) != args.fp32_trainable_parameters:
        raise RuntimeError("Preflight used the wrong loss or precision mode")
    run([PYTHON,REPO/'scripts/evaluate_libero_fit.py','--checkpoint',smoke/'checkpoints/latest.pt',
         '--output',smoke/'fit','--max-frames','8'],logs/'smoke-evaluation.log')
    records=[json.loads(line) for line in (smoke/'metrics.jsonl').read_text().splitlines()]
    measured=[r for r in records if 'samples_per_second' in r]
    if len(measured)<2 or any(not math.isfinite(r['loss']) for r in measured if 'loss' in r):
        raise RuntimeError('Preflight metrics invalid')
    speed=sum(r['samples_per_second'] for r in measured[1:])/len(measured[1:])
    (logs/'preflight.json').write_text(json.dumps({'status':'passed','steps':8,
        'samples_per_second':speed,'estimated_train_seconds':18624/speed,
        'peak_allocated_gb':max(r.get('cuda_max_memory_allocated_gb',0) for r in measured)},indent=2)+'\n')
    # Preserve all smoke logs/metrics, discard its weights; formal training starts fresh.
    (smoke/'checkpoints/latest.pt').unlink()
    status('training',run=RUN,epochs=3,steps=steps,batch_size=args.batch_size,estimated_train_seconds=18624/speed)
    run(launcher+["--exp-name",RUN],logs/"train.log")
    formal=ROOT/'outputs'/RUN
    ends=[json.loads(line) for line in (formal/'metrics.jsonl').read_text().splitlines()
          if json.loads(line).get('event')=='epoch_end']
    if len(ends)!=3 or ends[-1]['global_step']!=steps:
        raise RuntimeError(f'Unexpected epoch coverage: {ends}')
    status('evaluating_training_fit',run=RUN)
    run([PYTHON,REPO/'scripts/evaluate_libero_fit.py','--checkpoint',formal/'checkpoints/latest.pt',
         '--output',formal/'fit'],logs/'fit.log')
    fit=json.loads((formal/'fit/metrics.json').read_text())
    if fit['frames']!=6208 or fit['demos']!=50:
        raise RuntimeError('Evaluation did not cover all training frames')
    status('complete',run=RUN,epochs=3,steps=steps,batch_size=args.batch_size,training_frame_exposures=18624,
           fit_mae=fit['mae'],fit_rmse=fit['rmse'],scope=fit['scope'])


if __name__=='__main__':
    try:
        main()
    except Exception:
        status('failed',error=traceback.format_exc())
        raise
