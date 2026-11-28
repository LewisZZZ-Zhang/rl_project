"""Archive a verified development run without treating it as a formal multi-seed result."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rl_project.evaluation_protocol import approved_evaluations


def summarize(run, output, experiment_id):
    """Preserve raw evidence and plot one seed's learning and update diagnostics."""
    result = json.loads((run / "result.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    bc = protocol.get('bc_initialization')
    audit = json.loads((run / "artifact_audit.json").read_text())
    assert result["complete"] and audit["passed"] and all(audit["checks"].values())
    assert result["steps"] == protocol["total_timesteps"]
    final = result["official50"]
    assert final["completed_episodes"] == 50
    assert sorted(e["initial_state_id"] for e in final["episodes"]) == list(range(50))
    checkpoints = []
    approved=approved_evaluations(run, protocol)
    for entry in approved:
        path = run/entry['summary']
        data = json.loads(path.read_text())
        if path.parent.name != "evaluation_official50":
            checkpoints.append(dict(steps=data["policy_steps"], success_rate=data["success_rate"],
                                    episodes=data["completed_episodes"], path=str(path.relative_to(run))))
    checkpoints.sort(key=lambda row: row["steps"])
    final_dev = [e for e in final["episodes"] if 30 <= e["initial_state_id"] < 40]
    final_dev_rate = sum(e["success"] for e in final_dev) / len(final_dev)
    summary = dict(experiment_id=experiment_id, task=protocol["task"], seed=protocol["seed"],
                   phase=protocol["phase"], steps=result["steps"],
                   official50_successes=final["successes"], official50_success_rate=result["success_rate"],
                   heldout10_success_rate=result["heldout_subset_success_rate"],
                   final_development10_success_rate=final_dev_rate, checkpoints=checkpoints,
                   failed_initial_states=[e["initial_state_id"] for e in final["episodes"] if not e["success"]],
                   elapsed_minutes=result["elapsed_seconds"] / 60, verified_videos=audit["verified_videos"],
                   output_directory=str(run), source_commit=protocol["git_commit"],
                   initialization=protocol['initialization'],
                   scope="One development seed; official50 includes training states; not F01/F02."
                         + (" Demonstration overlap with official states is unverified." if bc else ""))
    output.mkdir(parents=True, exist_ok=True)
    for name in ("result.json", "protocol.json", "artifact_audit.json"):
        shutil.copy2(run / name, output / name)
    if (run/'all_checkpoints_official50.json').exists():
        shutil.copy2(run/'all_checkpoints_official50.json',output/'all_checkpoints_official50.json')
    if bc:
        for name in ('bc_initialization.json', 'bc_metrics.jsonl'):
            shutil.copy2(run/name, output/name)
    shutil.copy2(run / "logs/progress.csv", output / "training.csv")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    interim=output/'final_summary.json'
    if interim.exists():
        earlier=json.loads(interim.read_text())
        earlier['all_checkpoint_curve_verified']=True
        earlier['full_curve_audit']='artifact_audit.json'
        interim.write_text(json.dumps(earlier,ensure_ascii=False,indent=2)+'\n')
    with (output / "training.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, key, title in ((axes[0, 0], "rollout/success_rate", "Success (single seed)"),
                           (axes[0, 1], "rollout/ep_len_mean", "Training episode length"),
                           (axes[1, 0], "train/approx_kl", "PPO approximate KL"),
                           (axes[1, 1], "train/clip_fraction", "PPO clip fraction")):
        valid = [row for row in rows if row.get(key)]
        ax.plot([float(row["time/total_timesteps"]) for row in valid],
                [float(row[key]) for row in valid], label="Training log")
        ax.set(title=title, xlabel="Environment transitions")
        ax.grid(alpha=0.25)
    axes[0, 0].plot([x["steps"] for x in checkpoints] + [result["steps"]],
                    [x["success_rate"] for x in checkpoints] + [result['success_rate']],
                    "o-", label="Official50 at every checkpoint")
    axes[0, 0].scatter([result["steps"]], [result["success_rate"]], marker="*", s=100,
                       label="Final official50")
    axes[0, 0].set_ylim(-0.03, 1.03)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{experiment_id}: {protocol['task']}, seed {protocol['seed']}, native-reward PPO")
    fig.savefig(output / "learning_diagnostics.png", dpi=170)
    plt.close(fig)
    lines = [f"# {experiment_id} · {protocol['task']} · 原生奖励多模态PPO开发结果", "",
             f"固定最终模型：**{final['successes']}/50 = {result['success_rate']:.0%}**；所有研究检查点均使用同样50个官方初态各一次。",
             f"单个开发seed {protocol['seed']}，{result['steps']:,}步，"
             f"总耗时{summary['elapsed_minutes']:.1f}分钟，不计入F01/F02五seed统计。", "",
             "## 配置与范围", "",
             (f"先BC初始化（{bc['epochs']} epoch，{bc['training_samples']}训练帧），再纯PPO；" if bc else "随机初始化；")
             + "冻结SigLIP视觉/语言＋state8，414×256融合，Actor/Critic各256×256。"
             "PPO两种损失更新融合器；标准PPO Critic/GAE，无辅助BC、VFE或手工塑形。",
             ("示范45/5划分独立于官方初态ID；40–49仅对RL训练留出，未证明对BC示范未见。"
              "额外示范成本见[BC记录](bc_initialization.json)。" if bc else ""),
             (f"复用已审计BC checkpoint，本run不重复BC梯度更新：`{bc['reused_from']}`。" if bc and bc.get('reused_from') else ""),
             f"PPO初始动作std：{protocol.get('initial_action_std',1.0)}；state normalizer冻结：{protocol.get('freeze_state_normalization',False)}。",
             f"PPO lr={protocol['ppo']['learning_rate']}，target_kl={protocol['ppo']['target_kl']}，最多{protocol['ppo']['n_epochs']}个epoch/rollout。",
             f"计算确定性开关：{protocol.get('deterministic_computation',False)}；同seed重跑仍须独立核验，不能当作多个统计seed。",
             "官方成功奖励1/0，首次成功即终止，400步超时；训练初态0–29，所有研究检查点评测官方0–49各一次。"
             "官方50包含训练初态，不能称为纯测试集。单任务恒定指令不证明语言理解。",
             f"执行设备：{protocol['gpu_name']}；正常Conda：`{protocol['conda_prefix']}`。",
             f"执行源码：`{protocol['git_commit']}`。", "",
             "[完整协议](protocol.json) · [逐回合最终结果](result.json) · "
             "[独立产物核验](artifact_audit.json) · [训练CSV](training.csv)", "",
             ("[所有检查点50回合补评索引](all_checkpoints_official50.json)：原protocol保留实际训练历史，旧10回合成绩已被此索引中的完整50回合评测替代。"
              if (run/'all_checkpoints_official50.json').exists() else ""), "",
             "## 学习过程", "", "| 步数 | 官方50回合成功率 |", "|---|---|",
             *[f"| {x['steps']:,} | {x['success_rate']:.0%} |" for x in checkpoints],
             f"| {result['steps']:,}（最终官方50） | {result['success_rate']:.0%} |", "",
             "![学习和更新诊断](learning_diagnostics.png)", "",
             "训练采样曲线为最近100回合滚动统计，不是独立评测；所有独立评测点均为官方50初态各一次。"
             "SB3日志中的更新诊断对应日志写出前已完成的更新，不冒充最终checkpoint重测值。", "",
             f"最终失败初态：`{summary['failed_initial_states']}`。", "",
             "## 视频与核验", "",
             f"核验{audit['verified_videos']}个视频帧数、trace哈希、成功终止和最终权重哈希。"
             "视频和权重留在outputs，不进入Git。", "",
             "| 选取规则 | 视频 |", "|---|---|"]
    paths_by_step={entry['steps']:str(Path(entry['summary']).parent/'state30.mp4') for entry in approved}
    candidates = [("固定初态30 · 初始", paths_by_step[0]),
                  ("固定初态30 · 训练50%", paths_by_step[result['steps']//2]),
                  ("固定初态30 · 最终", "evaluation_official50/state30.mp4")]
    failed = summary["failed_initial_states"]
    if failed:
        candidates.append(("按ID排序的首个最终失败", f"evaluation_official50/state{failed[0]}.mp4"))
    for label, relative in candidates:
        if (run / relative).exists():
            lines.append(f"| {label} | [播放](../../../outputs/{run.name}/{relative}) |")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    """Require explicit input, destination, and development identifier."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--id", required=True)
    args = parser.parse_args()
    summarize(args.run, args.output, args.id)


if __name__ == "__main__":
    main()
