"""Publish fixed training-state pairing and register the next reference-KL diagnostic."""
import json,shutil
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rl_project.frozen_bc_inputs import sha

ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT/'outputs/training_reward_pair_v1';out=ROOT/'doc/results/training_reward_pair_v1'
    summary=json.loads((source/'summary.json').read_text());pairs=json.loads((source/'pairs.json').read_text())
    assert summary['complete'] and len(pairs)==60 and summary['native_outcome_queries']==0
    for name in ['protocol.json','summary.json','pairs.json','episodes.json']:shutil.copyfile(source/name,out/name)
    videos=json.loads((source/'videos.json').read_text())
    assert len(videos['videos'])==60
    for row in videos['videos']:
        path=ROOT/row['path'];assert sha(path)==row['sha256']
        reader=imageio.get_reader(path);count=sum(1 for _ in reader);reader.close();assert count==row['frames']==251
        row['fully_decoded']=True
    (out/'videos.json').write_text(json.dumps(videos,indent=2)+'\n')
    delta=np.array([np.mean([p['score_delta'] for p in pairs if p['initial_state_id']==i]) for i in range(30)])
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].scatter([p['bc_final_score'] for p in pairs],[p['ppo_final_score'] for p in pairs],alpha=.65)
    axes[0].plot([0,1],[0,1],'k--',lw=1);axes[0].set(xlabel='BC endpoint completion score',ylabel='PPO endpoint completion score',xlim=(-.03,1.03),ylim=(-.03,1.03),title='60 paired episodes; shared action noise')
    axes[1].bar(range(30),delta,color=['#bf6c44' if d<0 else '#477c93' for d in delta]);axes[1].axhline(0,color='black',lw=.8)
    axes[1].set(xlabel='Training initial state (2 repetitions each)',ylabel='PPO minus BC completion score',title='23 of 30 initial states decline')
    fig.suptitle('Frozen learned reward; no native success queried; exploratory diagnostic')
    fig.tight_layout();fig.savefig(out/'paired_training_scores.png',dpi=160);plt.close(fig)
    report=out/'REPORT.md';old=report.read_text();marker='## 固定配对协议'
    protocol=old[old.index(marker):].split('## 本轮结果',1)[0]
    rows=[]
    for key,label in [('all_training_states','全部训练初态0–29'),('reward_fit_states','奖励拟合初态0–23'),('reward_validation_states','奖励验证初态24–29')]:
        r=summary['results'][key];rows.append(f"| {label} | {r['episodes']} | {r['bc_final_score']:.4f} | {r['ppo_final_score']:.4f} | {r['mean_paired_delta']:+.4f} | {r['initial_states_with_negative_delta']}/{r['initial_states']} |")
    text='''# 训练侧BC/PPO配对奖励诊断：结果

**PPO的学习目标在训练侧也下降：60对轨迹平均终点C从0.7877降至0.6384，差值−0.1493。**
这说明退化并非只发生在策略验证初态，尚不能证明唯一原因是策略漂移或奖励模型。

| 分组 | 轨迹对 | BC终点C | PPO终点C | 配对差值 | 差值为负的初态 |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

![配对分数与逐初态差值](paired_training_scores.png)

全部初态聚合两次重复后的探索性bootstrap区间为[−0.2329,−0.0688]；数据相关且属于自适应探索，不能当作独立最终测试的总体置信保证。初始C一致，因此上述终点差值也等于整回合未折扣奖励和的差值。

所有BC轨迹的动作、机器人状态和完整模拟器状态逐位复现历史记录；候选初始图像和状态一致，标准化采样噪声最大差1.31e-6，BC缓存终点评分误差为0。策略、奖励和归一化均冻结，原生成功查询0次，梯度更新0次。

候选在BC访问状态上的平均KL(current Gaussian || BC Gaussian)为6.3864 nats。这是相对固定初始BC的累计偏离；原target_kl=0.02约束每轮相对近期rollout策略的变化，两者不可直接等同。动作执行有裁剪，此KL定义在裁剪前分布。

60条新PPO视频均完整解码251帧并核验SHA；原60条BC视频复用已逐步核验的归档。所有状态与分数轨迹保存在outputs/training_reward_pair_v1/traces；本批不回流奖励标签训练。

下一步固定测试PPO损失加入0.1×KL(current||frozen BC)，奖励函数和其他主要条件不变。它是通用策略正则项，不是任务规则奖励；它也会约束可能有益的探索，必须以固定最终评估判断，不能预先宣称有效。

'''+protocol
    report.write_text(text)
    out=ROOT/'doc/results/learned_completion_ppo_reference_kl_seed901_v1';out.mkdir(exist_ok=True)
    for src,dest in [('reference_kl_preflight_v1/verification.json','mechanism_check.json'),('reference_kl_zero_smoke_v1/equivalence.json','zero_equivalence.json'),('reference_kl_zero_smoke_v1/training.json','zero_smoke.json'),('reference_kl_positive_smoke_v1/training.json','positive_smoke.json')]:shutil.copyfile(ROOT/'outputs'/src,out/dest)
    (out/'REPORT.md').write_text('''# 完成度奖励PPO + 固定BC参考KL：预注册

动机：无参考约束的完成度PPO在历史策略验证上成功率70%→40%，训练侧60对轨迹的C终点均值0.7877→0.6384，且对初始BC存在明显累计偏离。先检验通用行为保持约束，而不根据结果调整奖励规则。

最小化损失：L = L_PPO + 0.1 E_s[KL(πθ(·|s) || πBC(·|s))]。KL对裁剪前7维Gaussian求和，再对相同on-policy minibatch平均；BC来自45条官方示范的原始初始化，完全冻结。系数固定0.1，不做系数扫描或验证集选模。

环境奖励仍为r=C(next)−C(current)，gamma=1，保留负值和实际终点C；不把KL伪装成环境完成度奖励。冻结同一视觉+state完成度头、原生224双相机SigLIP、BC状态归一化，critic梯度仍与共享特征隔离。训练初态0–29、seed901、4env、250步、20,480交互、n_steps256、batch256、epochs10、lr3e-5、GAE0.95、target_kl0.02均保持。

KL只在原PPO的局部KL早停判定通过后加入实际优化步骤，同一次反传、梯度裁剪和优化器更新；不追加示范数据，不加载旧规则教师轨迹。实际更新次数可能变化，报告真实次数。

工程门槛均通过：加载参考不改变Python/NumPy/Torch CPU/CUDA随机流；相同策略KL=0，受控扰动后的纯KL梯度降低KL且参考不变；系数为0时，16步短运行的全部策略参数、优化器状态、回合奖励、归一化文件与原版PPO逐位一致；正系数短运行3次实际更新对应3次KL计算，参考与奖励模型无梯度且未改变。详见同目录JSON。

固定最终模型评估历史初态30–39全部10条，报告原生曾成功/终点成功及同一C头的BC配对分数；保存最终10条视频。10240步pre-update、初态30/31/32的3条中期视频只作展示，不选模型。本轮不宣称独立测试、跨任务泛化或RL已优于BC。

正式启动后只确认一次存活，随后sleep1800；睡眠结束再读取全部结果、分析和决定下一轮。所有模型、视频留outputs不入Git。
''')
    plan=ROOT/'doc/COMPLETION_SUPERVISION.md';content=plan.read_text();marker='## 固定BC参考KL：训练侧配对诊断之后'
    content=content.split(marker,1)[0].rstrip()
    plan.write_text(content+'\n\n'+marker+'\n\n60对训练侧轨迹已完成：BC终点C=0.7877、PPO=0.6384；23/30初态下降，未查询原生成功。候选相对BC的裁剪前Gaussian KL在BC访问状态上平均6.3864。证据见[训练侧配对报告](results/training_reward_pair_v1/REPORT.md)。\n\n下一轮固定加入0.1×KL(current||frozen official BC)，其他条件保持20,480步完成度PPO协议。零系数模型/优化器/奖励逐位等价检查和参考冻结/RNG检查通过，先记录协议再运行；不用任务规则奖励、不追加示范重放、不选最优checkpoint。详见[KL消融协议](results/learned_completion_ppo_reference_kl_seed901_v1/REPORT.md)。训练启动确认后sleep1800。\n')
    print(json.dumps(dict(complete=True,decoded_videos=60,next_protocol=str(out))))

if __name__=='__main__':main()
