"""Fresh VFE training on 45 demos; evaluate five held-out demos after epoch three."""
from pathlib import Path
import json, math, os, shutil, subprocess, time, traceback

ROOT=Path(__file__).resolve().parents[1]
PYTHON=ROOT/".runtime/envs/vfe-recap-5090/bin/python"
REPO=ROOT/"third_party/IC-VFE"
NAME="vfe_bowl_holdout45_5_bs64_3ep_seed901"
SMOKE=NAME+"_smoke"
PREP=ROOT/"outputs/vfe_recap_bowl/preparation/holdout45_5"
PROCESSED=ROOT/"data/processed/libero_bowl_vfe_holdout45_5/value_targets/per_demo_relative_progress_v1"
PRESET="libero_bowl_holdout45_5_linear"
DATA_CONFIG=REPO/"configs/libero_bowl_holdout45_5.json"

def status(stage, **extra):
    obj={"stage":stage,"time":time.strftime("%Y-%m-%dT%H:%M:%S%z"),"pid":os.getpid(),"run":NAME,**extra}
    p=PREP/"status.json";tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n");tmp.replace(p)
    print(json.dumps(obj),flush=True)

def call(command, name):
    with (PREP/name).open("w") as stream:
        subprocess.run([str(x) for x in command],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,
                       env={**os.environ,"WANDB_MODE":"offline","HF_HUB_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false",
                            "OMP_NUM_THREADS":"8","MKL_NUM_THREADS":"8"})

def main():
    PREP.mkdir(parents=True,exist_ok=True)
    for name in [NAME,SMOKE]:
        if (ROOT/"outputs"/name).exists():raise RuntimeError("Output already exists: "+name)
    manifest=json.loads((REPO/"configs/libero_bowl_holdout45_5_manifest.json").read_text())
    summary=json.loads((PROCESSED/"summary.json").read_text())
    task=json.loads((PROCESSED/"tasks/task_000.json").read_text())
    assert len(task["train_demo_ids"])==45 and len(task["test_demo_ids"])==5
    assert set(task["train_demo_ids"]).isdisjoint(task["test_demo_ids"])
    assert task["test_demo_ids"]==manifest["test_demo_ids"]
    assert summary["num_query_frames"]==5584 and summary["num_test_frames"]==624
    total_steps=3*math.ceil(summary["num_query_frames"]/64)
    provenance={"parent_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                "vfe_commit":subprocess.check_output(["git","-C","third_party/IC-VFE","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                "split":manifest,"train_frames":5584,"test_frames":624,"expected_steps":total_steps,
                "initialization":"fresh pretrained SigLIP and Gemma; random adapters/head, seed 901; no VFE checkpoint"}
    (PREP/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    command=["bash",REPO/"scripts/train_libero_bowl.sh","--tasks-per-batch","64","--epochs","3",
             "--data-split-config",DATA_CONFIG,"--data-split-preset",PRESET,
             "--vfe-preset","recap_style_libero_2cam_progress_loss","--fp32-trainable-parameters"]
    status("preflight",test_demos=manifest["test_demo_ids"])
    call(command+["--exp-name",SMOKE,"--max-steps","8","--log-every","1"],"smoke.log")
    smoke=ROOT/"outputs"/SMOKE
    config=json.loads((smoke/"run_config.json").read_text())
    assert config["distributed"]["global_batch_size"]==64
    assert config["loss_type"]=="gaussian_soft_ce_huber" and config["fp32_trainable_parameters"]
    assert config["resume"] is None
    assert config["data_split_preset"]==PRESET
    assert not any(config.get(k) for k in ["warmstart_base_checkpoint","warmstart_visual_checkpoint","warmstart_progress_checkpoint"])
    # Only training frames in preflight; do not inspect test predictions yet.
    call([PYTHON,REPO/"scripts/evaluate_libero_fit.py","--checkpoint",smoke/"checkpoints/latest.pt",
          "--output",smoke/"fit","--split","train","--max-frames","8"],"smoke-evaluation.log")
    (smoke/"checkpoints/latest.pt").unlink()
    status("training",epochs=3,batch_size=64,train_demos=45,test_demos=5,train_frames=5584,steps=total_steps)
    call(command+["--exp-name",NAME],"train.log")
    run=ROOT/"outputs"/NAME
    config=json.loads((run/"run_config.json").read_text())
    assert config["resume"] is None and config["max_steps"]==0 and config["epochs"]==3
    records=[json.loads(x) for x in (run/"metrics.jsonl").read_text().splitlines()]
    ends=[r for r in records if r.get("event")=="epoch_end"]
    assert [r["epoch"] for r in ends]==[1,2,3] and ends[-1]["global_step"]==total_steps
    assert all(r["epoch_steps"]==88 for r in ends)
    status("evaluating_heldout",test_demos=manifest["test_demo_ids"],test_frames=624)
    call([PYTHON,REPO/"scripts/evaluate_libero_fit.py","--checkpoint",run/"checkpoints/latest.pt",
          "--output",run/"test","--split","test"],"test.log")
    result=json.loads((run/"test/metrics.json").read_text())
    assert result["evaluation_split"]=="test" and result["frames"]==624 and result["demos"]==5
    assert set(result["per_demo"])==set(manifest["test_demo_ids"])
    archive=ROOT/"doc/results/vfe_bowl_holdout45_5";archive.mkdir(parents=True,exist_ok=False)
    for name in ["metrics.json","predictions.csv"]:
        shutil.copy2(run/"test"/name,archive/name)
    shutil.copy2(run/"run_config.json",archive/"run_config.json")
    shutil.copy2(PREP/"provenance.json",archive/"provenance.json")
    shutil.copy2(REPO/"configs/libero_bowl_holdout45_5_manifest.json",archive/"split_manifest.json")
    (archive/"epoch_coverage.json").write_text(json.dumps(ends,indent=2)+"\n")
    plots=[]
    for demo in manifest["test_demo_ids"]:
        filename=demo+"_gt_prediction.png"
        shutil.copy2(run/"test"/filename,archive/filename)
        plots.append({"demo_id":demo,"path":"doc/results/vfe_bowl_holdout45_5/"+filename,**result["per_demo"][demo]})
    hub={"title":"VFE · 45条训练 / 5条留出测试","task":"放碗进抽屉",
         "train_demos":45,"test_demos":5,"train_frames":5584,"test_frames":624,"epochs":3,"batch_size":64,
         "seed":901,"split_seed":20261124,"mae":result["mae"],"rmse":result["rmse"],
         "macro_mae":sum(v["mae"] for v in result["per_demo"].values())/5,
         "scope":"本轮训练未见的5条同任务示范；不是机器人任务成功率。",
         "targets_note":"GT 为每条完整示范的 Linear Annotation：t/(L-1)，不是人工逐帧语义完成度。",
         "prior_exploration_note":"此前全50条的探索实验使用过这些示范；本轮从预训练权重重新初始化，未用这5条做训练、预检或模型选择。",
         "initialization":provenance["initialization"],"loss":"Gaussian soft CE + Huber","plots":plots}
    (archive/"vfe_evaluation.json").write_text(json.dumps(hub,ensure_ascii=False,indent=2)+"\n")
    text="# VFE：45条训练、5条留出测试\n\n"
    text+=f"固定最终第3个epoch；batch64；seed901。测试集 MAE={result['mae']:.6f}，RMSE={result['rmse']:.6f}。\n\n"
    text+=hub["scope"]+" "+hub["targets_note"]+" "+hub["prior_exploration_note"]+"\n\n"
    text+="| 测试示范 | 帧数 | MAE | RMSE |\n|---|---:|---:|---:|\n"
    for item in plots:text+=f"| {item['demo_id']} | {item['frames']} | {item['mae']:.6f} | {item['rmse']:.6f} |\n"
    (archive/"REPORT.md").write_text(text)
    status("complete",test_mae=result["mae"],test_rmse=result["rmse"],test_demos=manifest["test_demo_ids"],
           test_frames=624,train_frame_exposures=16752,steps=264,archive=str(archive))

if __name__=="__main__":
    try:main()
    except Exception:
        PREP.mkdir(parents=True,exist_ok=True)
        status("failed",error=traceback.format_exc())
        raise
