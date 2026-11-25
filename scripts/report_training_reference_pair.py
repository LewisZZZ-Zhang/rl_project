"""Publish paired training reward after BC-KL regularization, keeping native outcomes separate."""
import json,shutil
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rl_project.frozen_bc_inputs import sha

ROOT=Path(__file__).resolve().parents[1]
KEY='training_reward_pair_reference_kl_v1'

def main():
    source=ROOT/'outputs'/KEY;out=ROOT/'doc/results'/KEY
    summary=json.loads((source/'summary.json').read_text());pairs=json.loads((source/'pairs.json').read_text())
    previous=json.loads((ROOT/'outputs/training_reward_pair_v1/pairs.json').read_text())
    assert summary['complete'] and len(pairs)==len(previous)==60 and summary['native_outcome_queries']==0
    prior={(p['initial_state_id'],p['repeat']):p for p in previous}
    assert all(p['bc_final_score']==prior[p['initial_state_id'],p['repeat']]['bc_final_score'] for p in pairs)
    for name in ['protocol.json','summary.json','pairs.json','episodes.json']:shutil.copyfile(source/name,out/name)
    videos=json.loads((source/'videos.json').read_text());assert len(videos['videos'])==60
    for row in videos['videos']:
        path=ROOT/row['path'];assert sha(path)==row['sha256']
        reader=imageio.get_reader(path);count=sum(1 for _ in reader);reader.close();assert count==row['frames']==251
        row['fully_decoded']=True
    (out/'videos.json').write_text(json.dumps(videos,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5));x=np.arange(30)
    for items,offset,label,color in [(previous,-.2,'No BC KL','#bf6c44'),(pairs,.2,'BC KL=0.1','#527e63')]:
        values=[np.mean([r['score_delta'] for r in items if r['initial_state_id']==i]) for i in x]
        axes[0].bar(x+offset,values,.4,label=label,color=color)
    axes[0].axhline(0,color='black',lw=.8);axes[0].set(xlabel='Training initial state (2 repeats)',ylabel='PPO minus BC endpoint score');axes[0].legend()
    axes[1].bar(range(3),[.787746957934,.638423080804,.883078913833],color=['#426783','#bf6c44','#527e63']);axes[1].set_xticks(range(3),['BC','PPO','PPO + KL'],rotation=25);axes[1].set(ylim=(0,1),ylabel='Frozen completion score',title='Same60 paired training episodes')
    axes[2].bar(range(2),[6.386353360962217,.1550055325457673],color=['#bf6c44','#527e63']);axes[2].set_xticks(range(2),['PPO','PPO + KL']);axes[2].set(ylabel='Mean Gaussian KL (nats)',title='Same BC-visited observations')
    fig.suptitle('Reduced drift and improved learned objective; native training success NOT measured');fig.tight_layout();fig.savefig(out/'training_reference_comparison.png',dpi=160);plt.close(fig)
    report=out/'REPORT.md';original=report.read_text().split('## 预注册原文',1)[-1].strip()
    rows=[]
    for key,label in [('all_training_states','全部训练初态0–29'),('reward_fit_states','奖励拟合0–23'),('reward_validation_states','奖励验证24–29')]:
        r=summary['results'][key];lo,hi=r['exploratory_state_bootstrap_interval95'];rows.append(f"| {label} | {r['episodes']} | {r['bc_final_score']:.4f} | {r['ppo_final_score']:.4f} | {r['mean_paired_delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    report.write_text('''# BC-KL策略的训练侧配对诊断：结果

**60对固定比较完成：训练侧C终点均值从BC0.7877提高到KL-PPO0.8831；同BC访问状态上的KL从无约束6.3864降到0.1550。没有测量训练侧原生成功率。**

| 固定策略 | 训练侧平均终点C | 对BC差值 | 对固定BC平均Gaussian KL |
|---|---:|---:|---:|
| 官方BC | 0.7877 | 0 | 0 |
| 无参考约束PPO | 0.6384 | −0.1493 | 6.3864 |
| 固定BC-KL=0.1 PPO | 0.8831 | +0.0953 | 0.1550 |

![训练目标和策略偏离](training_reference_comparison.png)

| 分组 | 轨迹对 | BC终点C | KL-PPO终点C | 配对差值 | 探索性区间 |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

30个初态中18个平均分差为正、12个为负。上述区间按初态聚合两重复后重采样10000次，seed901；不提供独立最终测试的总体置信保证，奖励验证仅6初态的区间跨零。全部初态配对初始C相同，因此C终点差等于整回合未折扣奖励和的差。

BC历史动作、8维state、完整模拟器state逐位复现；两轮诊断60条BC终点分数完全一致。候选初始图像/state相同，标准化采样噪声最大差1.31e-6；缓存评分差0，策略/奖励/RMS未变，原生成功查询0、梯度更新0。

KL定义为动作裁剪前Gaussian的KL(current||BC)，在相同BC访问状态上平均。相较原版本下降约97.6%，说明本轮约束确实限制了累计漂移；不能只凭一次seed901实验归因所有指标变化。两版本实际PPO更新为78和55，不是相同梯度预算。

与历史策略验证结果合看：KL-PPO的C从BC0.7341升到0.8062，但终点成功从70%降到50%。学习目标现在可以提高，评分与成功仍不一致；下一重点转向奖励模型在新策略访问分布上的错判，而非直接延长当前PPO预算。训练侧未查原生成功，不能由高C推导训练任务成功。

60条新候选视频均完整解码251帧并核验SHA，BC60条视频复用原归档，120条轨迹保存在outputs/training_reward_pair_reference_kl_v1/traces。全部数据保留，不按结果挑视频，也不将已显示C的本批轨迹伪装为盲标新样本。

## 下一轮：新策略分布上的完成度监督

冻结当前KL-PPO，使用新的reset/action seeds，在训练侧0–29各采两条250步随机策略轨迹。固定收集每条终点与两个均匀分层抽取的中间观察，共60条轨迹、180个候选观察；分层时间只用于采样，不作为完成度标签。

标注包保留原生224双相机图像及固定长度过去视觉上下文，随机打乱ID；不暴露策略分数、原生成功、时间进度、动作/状态数值或初态分组。先冻结完成/未完成/不确定视觉弱标签，再打开映射；不确定样本不强行标成负例。注明标注者已经见过前轮相同任务的材料，这不是独立的人类盲评。

继续使用初态0–23训练、24–29奖励验证；保留历史策略验证30–39不参与奖励标签训练。沿用旧106条明确训练样本，再加入新训练侧明确标签；冻结同一SigLIP/RL视觉流程，第一轮只改变监督覆盖，保持线性头、输入、正则化、1000次优化和阈值诊断方案。仍按固定方案报告旧/新两组验证，不能只挑更好的一组；原生判据仅在标签冻结后的验证审计读取，不作训练标签。

若新评分通过基础冻结/重放/输入一致性检查，再从同一个官方BC初始化做同20,480步、KL=0.1的固定PPO对照，保留所有结果和阶段视频。上述新数据尚未采集、新奖励头尚未训练，不把本计划当作已有结果。先完成数据采集/标注再按证据推进，不预设RL一定胜出。

## 预注册原文

'''+original+'\n')
    for path in [ROOT/'doc/results/official_bc_ppo_progress_comparison_v1/REPORT.md',ROOT/'doc/results/learned_completion_ppo_reference_kl_seed901_v1/REPORT.md',ROOT/'doc/COMPLETION_SUPERVISION.md']:
        s=path.read_text();marker='## BC-KL训练侧配对的后续结果';s=s.split(marker,1)[0].rstrip()
        path.write_text(s+'\n\n'+marker+'\n\n60对训练侧比较已完成：KL-PPO终点C=0.8831，BC=0.7877（差+0.0953）；相同BC访问状态上的KL=0.1550，原无约束为6.3864。原生成功未在训练侧查询。结合历史策略验证50%<BC70%，学习目标提升仍未转化为真实收益。下一步收集新种子的候选策略视觉材料，先冻结无评分/成功泄漏的弱标签，再扩充同一完成度头训练；保持同视觉和官方BC初始化。详见doc/results/training_reward_pair_reference_kl_v1/REPORT.md。\n')
    print(json.dumps(dict(complete=True,decoded_videos=60,training_score=.883078913833,mean_kl=.155005532546)))

if __name__=='__main__':main()
