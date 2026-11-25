"""Publish fixed completion-input probes without selecting a validation winner."""
import json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT/'outputs/completion_input_probes_v1';summary=json.loads((source/'summary.json').read_text());assert summary['complete']
    augmented=json.loads((ROOT/'outputs/completion_probe_augmented_v1/summary.json').read_text());assert augmented['complete']
    out=ROOT/'doc/results/completion_input_probes_v1';out.mkdir(parents=True,exist_ok=True)
    for name in ['summary.json','protocol.json','predictions.json']:shutil.copyfile(source/name,out/name)
    candidates=[('VFE hidden','frozen_vfe_hidden_linear',augmented),('Progress scalar','progress_scalar_linear',augmented),
                ('RL vision + state','rl_visual_state_linear',summary),('RL vision','rl_visual_only_linear',summary),('Robot state','robot_state_linear',summary)]
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),sharey=True)
    for axis,group,title in zip(axes,['endpoint','intermediate','combined'],['Endpoint (12)','Intermediate (24)','Combined (36)']):
        values=[s['evaluation'][group][key]['native_audit']['balanced_accuracy'] for _,key,s in candidates]
        axis.bar(np.arange(5),values,color=['#737f8c','#969fa9','#237a59','#4c95a5','#c68c43']);axis.axhline(.5,color='gray',ls='--',lw=1)
        axis.set_xticks(np.arange(5),[label for label,_,_ in candidates],rotation=35,ha='right');axis.set_ylim(0,1.05);axis.set_title(title);axis.grid(axis='y',alpha=.2)
        for i,value in enumerate(values):axis.text(i,value+.02,f'{value:.1%}',ha='center',fontsize=9)
    axes[0].set_ylabel('Balanced accuracy at fixed threshold 0.5')
    fig.suptitle('Frozen representation probes: same106 weak training labels, adaptive validation')
    fig.tight_layout();fig.savefig(out/'completion_input_comparison.png',dpi=160);plt.close(fig)
    lines=['# 完成度输入消融：冻结RL视觉与机械臂状态','',
        '主候选在训练前固定为RL视觉加8维state。其余输入用于诊断；没有按验证成绩重新选择主候选。所有头均使用同一106条明确训练弱标签（57正/49负），1000次更新、最大64微批、相同损失与优化器。','',
        '| 输入 | 终点准确率 | 终点平衡准确率 | 终点AUC | 终点误报/漏报 | 合并准确率 | 合并AUC |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for label,key,s in candidates:
        e=s['evaluation']['endpoint'][key]['native_audit'];c=s['evaluation']['combined'][key]['native_audit']
        lines.append(f"| {label} | {e['accuracy']:.1%} | {e['balanced_accuracy']:.1%} | {e['auc']:.3f} | {e['fp']} / {e['fn']} | {c['accuracy']:.1%} | {c['auc']:.3f} |")
    lines+=['','终点12观察来自12条轨迹/6初态；合并36观察仍来自同样12条轨迹/6初态，不是36条独立测试。验证已经适应性探索使用。', '',
        '视觉加状态与视觉单独的指标相同，状态单独在固定阈值下准确率更高。这不支持机械臂状态足以通用判断任务完成，也不能将单任务弱标签分类器称作通用语言条件奖励。', '',
        '主候选的明确弱标签子集AUC为1，但全体原生验证AUC为0.831；阈值0.5下仍有11个误报/4个漏报，尤其遮挡和未释放状态仍有歧义。不能宣称可靠成功判定或校准概率。', '',
        '另一方面，连续奖励使用的是分数排序而非0.5分类标签。下一步允许小预算、明确记录风险的PPO诊断来检验真实完成率；不修改阈值、不按验证挑候选，不把这一步视作已验证奖励。原VFE进度输出继续作为对照。', '',
        '这条诊断直接读冻结RL特征及raw8 state，与原RECAP/Gemma进度输出不同。视觉仍是既有原生224双相机SigLIP，离线/在线流程不变。训练侧没有原生成功或几何标签，只有固定视觉弱标签。', '',
        '训练只有CPU上的线性头；视觉、Gemma/VFE与策略均未更新。完整模型位于5090 outputs/completion_input_probes_v1。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    # Label-free reference for runtime parity: no native outcomes, weak labels, splits or initial-state IDs.
    predictions=json.loads((source/'predictions.json').read_text())
    reference=dict(checkpoint_sha256=summary['checkpoint_sha256'],primary_candidate='rl_visual_state_linear',
        predictions=[dict(clip_id=r['clip_id'],score=r['scores']['rl_visual_state_linear']) for r in predictions])
    (source/'inference_reference.json').write_text(json.dumps(reference,indent=2)+'\n')
    shutil.copyfile(source/'inference_reference.json',out/'inference_reference.json')
    print(json.dumps(dict(complete=True,head_sha256=summary['checkpoint_sha256'],training_seconds=summary['training_seconds'])))

if __name__=='__main__':main()
