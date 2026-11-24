"""Continue the fixed FP32 VFE baseline to six epochs without overwriting it."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"outputs/vfe_bowl_recap_bs64_3ep_seed901_fp32amp"
NAME="vfe_bowl_recap_bs64_6ep_seed901_fp32amp"
OUT=ROOT/"outputs"/NAME
PREP=ROOT/"outputs/vfe_recap_bowl/preparation"
LOGS=PREP/"bs64_fp32amp_6ep"
PYTHON=ROOT/".runtime/envs/vfe-recap-5090/bin/python"

def status(stage,**extra):
    obj={"stage":stage,"run":NAME,"pid":os.getpid(),"time":time.strftime("%Y-%m-%dT%H:%M:%S%z"),**extra}
    for folder in [PREP,LOGS]:
        tmp=folder/"workflow-status.json.tmp"
        tmp.write_text(json.dumps(obj,indent=2)+"\n")
        tmp.replace(folder/"workflow-status.json")
    print(json.dumps(obj),flush=True)

def call(command,name):
    with (LOGS/name).open("w") as f:
        subprocess.run([str(x) for x in command],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                       env={**os.environ,"WANDB_MODE":"offline","HF_HUB_OFFLINE":"1",
                            "TOKENIZERS_PARALLELISM":"false","OMP_NUM_THREADS":"8","MKL_NUM_THREADS":"8"},check=True)

def main():
    LOGS.mkdir(parents=True,exist_ok=True)
    if OUT.exists():
        raise RuntimeError("Output exists; inspect instead of silently rerunning")
    source_config=json.loads((SOURCE/"run_config.json").read_text())
    assert source_config["fp32_trainable_parameters"]
    assert source_config["distributed"]["global_batch_size"]==64
    records=[json.loads(x) for x in (SOURCE/"metrics.jsonl").read_text().splitlines()]
    ends=[r for r in records if r.get("event")=="epoch_end"]
    assert [r["epoch"] for r in ends]==[1,2,3] and ends[-1]["global_step"]==291
    checkpoint=SOURCE/"checkpoints/latest.pt"
    digest=hashlib.sha256()
    with checkpoint.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):
            digest.update(chunk)
    provenance={"source_checkpoint":str(checkpoint),"source_sha256":digest.hexdigest(),
        "source_epochs":3,"source_step":291,"target_epochs":6,"target_step":582,
        "additional_epochs":3,"additional_frame_exposures":18624,"total_frame_exposures":37248,
        "parent_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "vfe_commit":subprocess.check_output(["git","-C","third_party/IC-VFE","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
    (LOGS/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    status("training",**provenance)
    call(["bash","third_party/IC-VFE/scripts/train_libero_bowl.sh","--exp-name",NAME,
          "--tasks-per-batch","64","--epochs","6","--resume",checkpoint,
          "--fp32-trainable-parameters"],"train.log")
    records=[json.loads(x) for x in (OUT/"metrics.jsonl").read_text().splitlines()]
    ends=[r for r in records if r.get("event")=="epoch_end"]
    if [r["epoch"] for r in ends]!=[4,5,6] or ends[-1]["global_step"]!=582:
        raise RuntimeError(f"Unexpected resumed coverage: {ends}")
    status("evaluating_training_fit",**provenance)
    call([PYTHON,"third_party/IC-VFE/scripts/evaluate_libero_fit.py","--checkpoint",OUT/"checkpoints/latest.pt",
          "--output",OUT/"fit"],"fit.log")
    fit=json.loads((OUT/"fit/metrics.json").read_text())
    assert fit["frames"]==6208 and fit["demos"]==50
    call([PYTHON,"scripts/render_vfe_demo_progress.py","--run-dir",OUT],"videos.log")
    status("complete",fit_mae=fit["mae"],fit_rmse=fit["rmse"],scope=fit["scope"],**provenance)

if __name__=="__main__":
    try:
        main()
    except Exception:
        LOGS.mkdir(parents=True,exist_ok=True)
        status("failed",error=traceback.format_exc())
        raise
