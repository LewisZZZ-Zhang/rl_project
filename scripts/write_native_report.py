"""Write the completed native-platform report from archived audited tables."""
import csv
import json
from pathlib import Path
import statistics

from rl_project.paths import ROOT
from write_grasp_report import append_grasp_results
from write_bowl_report import append_bowl_results
from write_siglip_report import append_siglip_results
from write_gsde_report import append_gsde_results
from write_squashed_gsde_report import append_squashed_gsde_results
from write_siglip_resolution_report import append_siglip_resolution_results
from write_grasp_pose_report import append_grasp_pose_results
from write_curriculum_report import append_curriculum_results
from write_sparse_kl_report import append_sparse_kl_results
from write_bc_report import append_bc_results
from write_bc_lr_report import append_bc_lr_results
from write_aux_bc_report import append_aux_bc_results
from write_budget_report import append_budget_results


def append_kl_results(text):
    """Keep the frozen replication separate from its completed next iteration."""
    archive = ROOT / 'doc/results/kl_drawer/final'
    if not archive.exists():
        return text
    summary = json.loads((archive / 'audit/summary.json').read_text())
    comparison = json.loads((archive / 'comparison/comparison.json').read_text())
    assert [r['success_rate'] for r in summary['seeds']] == [.8, 1, 1]
    assert summary['stable_pass'] and all(r['steps'] == 1003520 for r in summary['seeds'])
    text = text.replace('# PPO 在机器人操作中的学习边界：5090 平台复现',
                        '# PPO 在机器人操作中的学习边界：5090 复现与自主迭代', 1)
    text = text.replace('## 摘要', '复现之后完成方法迭代 5 的三次训练，累计 **50 次研究训练、26,445,824 个训练转移**。以下第 1–9 节保留原始复现对照，第 12 节独立报告仅加入 KL 提前停止的新结果。新增原始录像 51 段（45 段新方法、6 段补充基线），另有六段新并排 demo；工程短测不计入研究次数。\n\n## 摘要', 1)
    text = text.replace('## 1. 研究问题与选择', '随后仅加入 `target_kl=0.02`，开抽屉三个最终模型的验证成功率达到 80%、100%、100%，平均 93.3% ± 11.5 个百分点；配对基线均为零。这次有控制的自主迭代在不更换视觉网络或奖励的条件下跨过了开抽屉边界，下一步将同一方法推进到放碗。\n\n## 1. 研究问题与选择', 1)
    text = text.replace('下一轮用仅改变 target_kl 的配对实验检验更新稳定性。',
                        '据此进行了第 12 节仅改变 target_kl 的配对实验。')
    start = text.index('新主结论是：')
    end = text.index('## 11. 代码与工具使用', start)
    text = text[:start] + '''原始四组在开抽屉上均未成功，随后方法迭代 5 在相同视觉架构和奖励下达到了跨 seed 稳定通过标准。这个结果说明更换或增加视觉模块并非本次跨越边界的必要条件，但不证明小型视觉网络在所有更难任务上都足够。

后续按“任务难度 × 方法配置”路线，将相同 KL 控制方法推进到放碗；任务、奖励和预算采用该任务已有 5090 基线，重新训练全部预定 seed。若再次遇到边界，再选择探索、奖励、SigLIP 及不同分辨率、记忆等候选。所有新结果独立追加，保留失败运行，不能回写成预先得到的结论。

''' + text[end:]
    section = '''## 12. AutoResearch 方法迭代 5：控制 PPO 更新幅度

### 12.1 事先冻结的干预

根据第 7 节的优化日志和冻结概率检查，预先将 target_kl 从 None 改为 0.02。开抽屉任务、8 维状态加两路 84×84 NatureCNN、塑形奖励、学习率和其他 PPO 参数、四环境、601–603 三个 seed、每次 1,003,520 步全部与 5090 控制组一致；策略和归一化均从零初始化。使用同一验证初态 30–39，未打开测试分区。独立三 seed 工程短测、模型重载及参数审计通过后，在干净提交 3f283f7 启动正式训练。

主指标固定为最后一次更新后的模型，不选最佳中间检查点。所有三个运行正常完成，实际保存模型的 PPO 参数、预算、输入、归一化计数及源码哈希均通过配对审计。[冻结配置](../configs/native-5090/kl-drawer/formal.json)和[实际模型审计](results/kl_drawer/final/paired_protocol.json)可供复核。

### 12.2 配对结果

| Seed | 基线最终成功率 | KL 控制最终成功率 | 差值（百分点） | 基线训练成功/回合 | KL 控制训练成功/回合 |
|---|---:|---:|---:|---:|---:|
'''
    for r in comparison['seeds']:
        a, b = r['control'], r['treatment']
        section += f"| {r['seed']} | {100*a['final_success_rate']:.0f}% | {100*b['final_success_rate']:.0f}% | +{r['difference_pp']:.0f} | {a['training_successes']:,}/{a['training_episodes']:,} | {b['training_successes']:,}/{b['training_episodes']:,} |\n"
    section += '''
平均提升 93.3 ± 11.5 个百分点（训练 seed 间样本标准差）。新方法平均 93.3%、最差 seed 80%，达到预定“平均至少 80%、每个 seed 至少 60%”的稳定通过标准。训练原生成功合计 39,690/46,532 回合；分母因成功提前终止而改变，因此不直接把成功次数倍率当作等量回合的成功概率提升。

seed 601 在预算最后一次更新前的验证为 90%，更新后的最终模型为 80%，主成绩采用后者。全部曲线与两个记录均保留。

![三 seed 最终能力与优化轨迹](results/kl_drawer/final/comparison/paired_curves.png)

| Seed | 基线末 100 次更新 KL 中位数 | KL 控制末 100 次更新 KL 中位数 | 基线最后动作 std | KL 控制最后动作 std | 实际优化器步数 |
|---|---:|---:|---:|---:|---:|
'''
    for r in comparison['seeds']:
        a, b = r['control'], r['treatment']
        section += f"| {r['seed']} | {a['median_last_100_approx_kl']:.4f} | {b['median_last_100_approx_kl']:.4f} | {a['last_logged_action_std']:.4f} | {b['last_logged_action_std']:.4f} | {b['optimizer_steps']['optimizer_steps']:,} |\n"
    section += '''
未提前停止的固定配置每次对应 39,200 个优化器步；新方法实际只执行约 19%–21%。SB3 的 KL 提前停止是软限制：在阈值 1.5 倍附近检查停止，不保证最终策略与旧策略的 KL 小于 0.02。该日志指标汇总小批量上的近似 KL，且两组贡献的小批量数量不同，不能把表中数值当作完全相同估计流程下的最终分布距离。

诊断图按完整 rollout 更新顺序对齐环境步数，纳入最后一条没有重复时间字段的日志；各次实际优化器步数由只记录次数的 post-step 钩子获得。原始 CSV 和计数保留在[优化证据](results/kl_drawer/final/comparison/optimizer_evidence.zip)。

### 12.3 解释与限制

该配对实验支持“当前 PPO 更新方式是重要瓶颈”：没有更换视觉网络、奖励或增加交互预算，最终能力显著改善。但干预同时减少每批数据的优化次数，并改变后续动作分布和探索轨迹，不能将作用分解为纯数值稳定性、纯正则化或纯探索收益。

三个 KL seed 的首次训练原生成功约发生在 751,516、165,928、183,444 个转移；对应基线约为 340,324、250,336、134,900。因此不是每个 seed 都更早探索成功，主要变化是偶然成功之后能否持续学习并形成最终确定性策略。只有三个训练 seed 和固定十个初态，不将本结果推广为 PPO、KL 阈值或视觉编码器的一般排名。

### 12.4 行为材料与下一步

预先选定的 seed 601、状态 30–32 最终回放为成功、失败、成功，分别 24、250、24 步；两个补充 seed 的三个固定回放均成功，分别为 18/19/18 与 21/19/19 步。补充 seed 的选材在中途结果出现后决定，覆盖全部其余 seed，不选最优片段替代总体成绩。早/中期确定性与采样片段均保存，采样片段为事后随机策略回放。

六段新 demo 包含三个 seed 各自的基线/KL 并排对照与早中晚对照，位于 `outputs/kl_drawer/formal/demo/`。原始素材、模型和日志两机备份共 591 文件、301,904,420 字节核验通过；其中工程与旧分析草稿单独保留，不进入研究成绩。[视频清单](results/kl_drawer/final/video_inventory.json)、[demo 索引](results/kl_drawer/final/demo_index.json)、[配对原始结果](results/kl_drawer/final/comparison/comparison.json)和[备份记录](results/kl_drawer/final/backup_verified.json)提供来源。

![seed 602 在固定验证状态 30 的最终行为](results/kl_drawer/final/stills/seed602/state_30_final.png)

开抽屉通过后，下一步保持此方法向放碗推进，先用已有 200,704 步档位，再按预定规则决定是否从零执行 1,003,520 步档位；与放碗自身的 5090 基线匹配比较。

'''
    return text.replace('## 参考资料', section + '## 参考资料', 1)


def main():
    """Keep primary scores tied to the complete native archive, never old results."""
    base = ROOT / 'doc/results/native_5090_rebaseline'
    data = json.loads((base / 'campaign_summary.json').read_text())
    assert data['training_runs'] == 47 and data['training_steps'] == 23435264 and data['video_count'] == 147
    records = data['seeds']
    def group(name):
        """Select the archived run records belonging to the named experimental stage."""
        return [x for x in records if x['stage'] == name]
    expected_rates = {
        'course_ab': [1, 1, 1, 1, 1, .8, .1, 0, 1, .9],
        'drawer_close_state': [1, 1, 1], 'microwave_state_short': [.5, 1, 1],
        'microwave_state_long': [1, 1, 1],
    }
    for name, values in expected_rates.items():
        assert [r['final_success_rate'] for r in group(name)] == values
    for name in ('drawer_open_state_short', 'drawer_open_state_long', 'drawer_open_state_shaped',
                 'drawer_open_visual_sparse', 'drawer_open_visual_shaped', 'bowl_state_pilot',
                 'bowl_visual_shaped_short', 'bowl_visual_shaped_long'):
        assert [r['final_success_rate'] for r in group(name)] == [0, 0, 0]
    def rates(name):
        """Format the selected stage final per-seed success percentages in their recorded order."""
        return ' / '.join(f"{100*x['final_success_rate']:.0f}%" for x in group(name))
    def mean_sd(name):
        """Format the selected stage across-seed mean and sample standard deviation in percentage points."""
        values = [100*x['final_success_rate'] for x in group(name)]
        return f'{statistics.mean(values):.1f} ± {statistics.stdev(values):.1f}'
    def fig(path, title):
        """Return Markdown for a figure under the native-platform replication results directory."""
        return f'\n![{title}](results/native_5090_rebaseline/{path})\n'
    text = '''# PPO 在机器人操作中的学习边界：5090 平台复现

## 文稿状态

2026-11-19，完整复现结果版。全部 **47 次独立训练、23,435,264 个训练环境转移**已完成，逐阶段审计、四组配对检查和录像流程通过。原始运行生成 **147 段视频**。本文的效果表和图只使用 galaxea-5090 的重新训练结果，旧工作站结果保存在 [历史报告](REPORT_4070_HISTORY.md)，不合并入当前统计。

这是既有研究方案的平台复现。原 87 维学习率对照的测试状态和旧成绩已被检查，因此不能把本轮称为首次使用未见测试集的确认性研究。组员名单、个人分工及课程提交信息仍待补充。

## 摘要

我们使用 PPO，在固定 LIBERO 操作任务上从零训练策略，研究任务难度、观测和训练奖励对学习表现的影响。课程主实验保留一个关抽屉环境、两种学习率和每组五个独立训练 seed：A=0.0003 的最终测试成功率为 100% ± 0，B=0.003 为 56% ± 47.2 个百分点。8 维机器人自身状态可在关抽屉和长预算关微波炉任务上达到三个 seed 全部成功，但开抽屉的状态、视觉、塑形奖励四组均未得到成功的最终确定性验证策略；视觉塑形训练中出现 51 个成功回合，仍未转化为最终验证能力。放碗在本次预算下也未学会。视觉组同时呈现逐渐增大的近似 KL、较高的裁剪比例及下降的动作标准差，提示探索与更新稳定性需要进一步受控检验。零成功不构成任务不可解或视觉无效的证明。

## 1. 研究问题与选择

PPO 适用于连续动作，能以明确的采样、优势估计和多轮更新流程研究策略学习。任务采用 LIBERO 的 Panda 操作场景，其成功谓词和关节/物体几何便于检查实际行为。课程主对照固定为关闭顶层抽屉；扩展研究按照关抽屉、关微波炉门、开抽屉、放碗的顺序增加动作链复杂度。这个顺序是研究安排，不是已被普遍证实的任务难度排名。

研究组织成“任务难度 × 方法配置”的矩阵。先沿任务轴寻找已有方案的边界，再在该任务上修改、替换或删减方法。当前四组是 8 维状态、状态加视觉，分别配原始稀疏奖励或塑形奖励；后续不限制为这四组。所有任务独立初始化策略，不做跨任务权重迁移。

[LIBERO 原论文](https://arxiv.org/abs/2306.03310)以机器人终身学习和知识迁移为目标。本项目借用其场景与初态，不执行原论文的跨任务基准协议，不能把这里的状态输入结果当作标准视觉 LIBERO 排名。

## 2. 环境、观测和动作

| 项目 | 固定设置 |
|---|---|
| 仿真 | LIBERO 固定提交 8f1084e；robosuite 1.4.0；MuJoCo 2.3.7 |
| 机器人与控制器 | Panda，OSC_POSE，20 Hz |
| 动作 | [-1,1] 内的 7 维：末端位姿增量 6 维、夹爪 1 维 |
| 回合 | 最多 250 个计分步；成功终止、超时截断 |
| 重置 | 官方初态；清零夹爪内部命令；5 步零动作稳定后计分 |
| 数据 | 初态 0–29 训练、30–39 验证、40–49 测试 |
| 输入 | 87 维特权状态，或 8 维机器人自身状态，或 8 维加两路 RGB |
| 标准化 | 状态 VecNormalize；评估冻结统计；奖励不标准化 |
| 初始化 | 策略从零训练，无示范动作、预训练策略或语言输入 |

令物理/控制器状态为 s，动力学为 P(s′|s,a)，策略观察 o=f(s)。8 维输入是末端世界坐标 3 维、旋转轴角 3 维、两指关节位置 2 维，没有物体位置或目标坐标。它通常不足以描述完整操作状态，因此更适合视作部分可观测控制问题；本实验策略没有记忆。87 维输入含 qpos/qvel、末端与抽屉区域位置、相对位置及夹爪内部累积命令，是特权信息基线。

视觉方案额外接收 agentview 与手腕相机各 84×84 RGB。图像在环境中为 uint8，策略预处理除以 255；只对 state 应用在线观测归一化。两路图像各由从零训练的 NatureCNN 编码为 128 维，与 8 维状态拼接为 264 维，再进入 actor/critic 各两个 64 单元 Tanh 隐层。视觉策略共 997,711 个参数，纯 8 维 MLP 为 9,999 个参数。这个比较改变了观测、编码网络容量及 CPU/CUDA 执行，不能解释成只增加维度的纯消融。

```text
8 维自身状态 ──────────────────────────┐
agentview RGB → NatureCNN → 128 维 ─────┼→ 264 维特征 → actor → 7 维高斯动作
手腕 RGB      → NatureCNN → 128 维 ─────┘             → critic → 状态价值
```

各任务沿用 LIBERO 原生成功谓词。关抽屉监测关闭阈值、微波炉监测关闭角度、开抽屉监测打开阈值；放碗使用上游 In 谓词，不额外要求松手或持续稳定若干帧。不同任务的进展指标分别为米、弧度或到区域中心的距离，不能跨任务直接比较数值大小。具体代码入口和控制器设置见 [METHODS](METHODS.md)。

### 2.1 重置协议

工程调试曾发现软重置保留夹爪累积命令，导致同一初态重复回放不同。v2 每回合清零该状态；原 85 维 v1 试验仅保留为诊断历史。本轮全部有效研究使用 v2。固定 seed 之外，还保存模型、归一化统计、源码及实际运行时指纹。

## 3. PPO 算法与固定设置

PPO 交替采集交互样本并对一批样本执行多轮小批量优化；本项目使用 [Schulman 等（2017）](https://arxiv.org/abs/1707.06347)的裁剪策略目标，由 Stable-Baselines3 2.4.1 实现。项目工作包括环境适配、评估、调度、奖励和证据审计，不宣称自行从零实现 PPO 优化器。

令 ρₜ(θ)=πθ(aₜ|oₜ)/πold(aₜ|oₜ)，策略目标为：

Lclip(θ)=E[min(ρₜÂₜ, clip(ρₜ,1−ε,1+ε)Âₜ)]。

实现最小化其负值并加入价值损失。裁剪目标本身不保证实际 KL 或所有概率比有硬上界。

| 参数 | 数值 |
|---|---|
| 学习率 | 8 维扩展均为 0.0003；87 维 A/B 为 0.0003 / 0.003 |
| 每次并行环境 / 每环境采样 | 4 / 256，共 1,024 个转移 |
| minibatch / 更新轮数 | 256 / 10 |
| γ / GAE λ | 0.99 / 0.95 |
| clip_range / 梯度范数上限 | 0.2 / 0.5 |
| vf_coef / ent_coef | 0.5 / 0 |
| target_kl / value clipping | None / None |
| actor / critic | 各两层 64 单元 Tanh |
| 最终模型选择 | 固定预算最后一次更新后的模型 |

```text
初始化策略、价值网络、优化器与状态归一化统计
重复直到达到固定训练预算：
    四个环境各采样 256 步，保存动作概率与价值估计
    对时间截断使用终点价值自举，成功终止不自举
    用 GAE 计算优势和价值回归目标
    重复最多 10 轮，每轮打乱样本并分成 256 样本的 minibatch：
        标准化优势，计算策略裁剪目标及价值误差
        反向传播、裁剪梯度范数、Adam 更新
    按预定间隔做固定初态的确定性评估
最后一次优化后再次评估，保存最终模型与配套归一化统计
```

周期评估可能位于对应 rollout 的更新之前；最终评估位于最后更新之后。同一步数存在多次评估时取最后一次，不取最高分。短预算 200,704 步，长预算 1,003,520 步，均由完整 rollout 构成。长预算独立从零训练，不是短预算续训。

## 4. 复现设计与统计边界

冻结清单为 [rebaseline.json](../configs/native-5090/rebaseline.json)，配置由旧方案显式派生并记录历史来源哈希；实际结果全部来自 5090。原先已看过的任务、seed 和预算全部执行，不根据新短预算成绩取消长预算或消融组。因此本轮复现的执行顺序可以为了资源利用而交错，不代表事后挑选有利任务。

课程 A/B 使用 seeds 101–105，每组五次训练。测试状态 40–49 已在历史研究中检查，本轮是固定方案的平台复现；没有基于新测试成绩重新选学习率。扩展研究每组使用三个 seed，仅评估验证状态 30–39，测试分区继续封存。每个训练 seed 的十回合先求均值，再计算跨 seed 的均值与样本标准差；误差带不是置信区间，十个初态也不是十次独立训练。

可行性与稳定性分开记录：任一预定验证检查点达到 80%，记录观察到可行策略；最终均值至少 80% 且每个 seed 至少 60%，记录稳定通过。两者均只适用于这些有限初态和预算，不证明理论可解性或真实机器人泛化。

## 5. 87 维学习率复现：课程主对照

### 5.1 验证预实验

| 学习率 | seed | 最终验证成功率 |
|---|---|---|
| 0.0003 | 0 / 1 | 100% / 100% |
| 0.001 | 0 | 100% |
| 0.003 | 0 | 80% |

四次均从零训练至 200,704 步。A/B 沿用历史固定方案，不利用本次预实验重新选择有利配置。单 seed 的排序不代表跨 seed 稳健排序。

### 5.2 五 seed 最终测试

| 配置 | seed 101 | 102 | 103 | 104 | 105 | 均值 ± 样本标准差 |
|---|---:|---:|---:|---:|---:|---:|
| A：0.0003 | 100% | 100% | 100% | 100% | 100% | 100% ± 0 |
| B：0.003 | 80% | 10% | 0% | 100% | 90% | 56% ± 47.2 个百分点 |

A 比 B 的平均成功率高 44 个百分点，B 的 seed 间变化较大，但 seed 104 仍然完全成功。不能把较大学习率描述为必然失败，也未宣称统计显著性。最终平均关闭剩余距离为 A：0；B：0.0536 ± 0.0621 米。

以下提供每组各三张图，覆盖训练与测试回报、成功率及终点关闭距离。原始稀疏回报与成功率在数值上相等，成功率图用于语义核验；训练随机策略和确定性测试的差异不能直接解释成过拟合。
'''
    for metric, title in [('reward', '训练与测试回报'), ('success_rate', '原生成功率'), ('closure_distance', '终点关闭距离')]:
        text += f'\n#### {title}\n'
        for name in ('A', 'B'):
            text += fig(f'course_ab/audit/{name}_{metric}.png', f'{name}：{title}')
    text += '''
### 5.3 固定最终模型回放

预定 seed 101 的验证状态 30、31、32：A 分别在 15、14、15 步成功；B 在状态 30 超时，在另外两个状态分别 27、25 步成功。这些视频用于解释具体行为，主分数仍使用完整固定测试集。
'''
    text += fig('stills/course_ab/A_seed101/state_30_final.png', 'A seed101，验证状态30最终帧')
    text += fig('stills/course_ab/B_seed101/state_30_final.png', 'B seed101，验证状态30最终帧')
    text += '''
## 6. 8 维状态任务阶梯

| 任务与预算 | 三个 seed 最终验证成功率 | 均值 ± 样本标准差（百分点） |
|---|---|---|
'''
    labels = [('drawer_close_state', '关抽屉，200,704 步'), ('microwave_state_short', '关微波炉，200,704 步'),
              ('microwave_state_long', '关微波炉，1,003,520 步'), ('drawer_open_state_short', '开抽屉，200,704 步'),
              ('drawer_open_state_long', '开抽屉，1,003,520 步'), ('bowl_state_pilot', '放碗初探，51,200 步')]
    for name, label in labels:
        text += f'| {label} | {rates(name)} | {mean_sd(name)} |\n'
    text += '''
关抽屉三个最终模型全部成功。固定第一个 seed 的回放为 14、15、14 步成功。微波炉短预算出现可行策略但 seed 501 最终只有 50%，未达到每个 seed 至少 60% 的稳定性要求；长预算三次均为 100%，固定第一个 seed 在三个验证状态上分别 26、23、22 步完成。

开抽屉短、长预算均没有成功的最终验证策略。长预算训练仅 seed 602 出现两次成功，其余为零。这个结果说明“偶然探索到成功”与“学成稳定策略”不同。放碗初探预算更短，零成功不能与百万步实验等量比较；其训练中记录到一次抓取，但未完成任务。
'''
    for name in ('microwave_state_short', 'microwave_state_long', 'drawer_open_state_long'):
        text += fig(f'{name}/audit/learning_curves.png', name + '：完整验证曲线')
    text += '''
## 7. 开抽屉的四组消融

四组固定 seeds 601–603、每个 seed 1,003,520 步、相同原生成功标准和最终验证状态。视觉版本增加双相机及编码网络；塑形版本只在训练奖励中使用任务几何，不把几何量直接输入策略。

### 7.1 训练奖励

稀疏组使用成功时 1、其余 0 的原生奖励。塑形组使用：

r′ = r_native + 0.99 Φ(s′) − Φ(s)。

开抽屉的势函数为 Φ = −0.35 tanh(d_handle / 0.18) −0.65 clip(gap / 0.14, 0, 1)，其中 d_handle 是末端到移动把手几何中心的距离，gap 是距原始打开阈值的距离。成功终止时下一势值设为 0，时间截断保留实际势值以配合价值自举。所有评估使用原生奖励。塑形提供额外任务知识，因此不是只增加数值密度的纯信息不变比较。

### 7.2 最终成功率与训练中成功

| 配置 | 最终验证：601 / 602 / 603 | 训练成功回合：601 / 602 / 603 |
|---|---|---|
'''
    for name, label in [('drawer_open_state_long', '8 维＋稀疏'), ('drawer_open_visual_sparse', '8 维＋视觉＋稀疏'),
                        ('drawer_open_state_shaped', '8 维＋塑形'), ('drawer_open_visual_shaped', '8 维＋视觉＋塑形')]:
        counts = ' / '.join(str(x['training_successes']) for x in group(name))
        text += f'| {label} | {rates(name)} | {counts} |\n'
    text += '''
全部组的最终验证均为零，配对的视觉主效应、奖励主效应及交互差均为 0 个百分点。这表示当前实验没有观察到最终能力收益，不能由此证明这些方法等价或无效。

视觉塑形组训练中共出现 51 个成功回合，视觉稀疏组为 7 个。三个塑形 seed 的首次训练成功分别约在 340,324、250,336、134,900 个聚合转移位置；这些是由各 worker 完整回合长度推算的 rollout 时间位置，不是精确墙钟顺序。训练策略带随机采样，最终验证使用确定性动作，二者不能混称同一成功率。
'''
    text += fig('comparisons/matrix/matrix.png', '四组全部最终模型：固定百万步预算')
    text += fig('comparisons/sparse_modality/comparison.png', '稀疏奖励下的状态与视觉配对曲线')
    text += fig('drawer_open_visual_shaped/audit/learning_curves.png', '视觉塑形组三个 seed 的完整曲线')
    text += '''
### 7.3 更新与探索诊断

下图覆盖全部四组和全部 seed，保留训练过程中的近似 KL、裁剪比例与平均动作标准差。各列 KL 轴均为对数刻度，但自动范围不同，应结合刻度读取。统计来自 SB3 日志，属于更新诊断，不是另一个任务成功指标。
'''
    text += fig('drawer_update_diagnostics.png', '全部开抽屉 seed 的 PPO 更新诊断')
    text += '\n| 组 | 最后 100 条更新日志的 KL 中位数：601 / 602 / 603 | 最后一条动作标准差：601 / 602 / 603 |\n|---|---|---|\n'
    for name, label in [('drawer_open_state_long', '状态稀疏'), ('drawer_open_state_shaped', '状态塑形'),
                        ('drawer_open_visual_sparse', '视觉稀疏'), ('drawer_open_visual_shaped', '视觉塑形')]:
        kl = ' / '.join(f"{x['median_last_100_approx_kl']:.4f}" for x in group(name))
        std = ' / '.join(f"{x['last_action_std']:.4f}" for x in group(name))
        text += f'| {label} | {kl} | {std} |\n'
    text += '''
视觉组中，更新幅度随训练增大，动作分布同时变窄。状态塑形组也缩小探索，但 KL 较低。因此不能只用“稀疏奖励”或“视觉头太小”解释所有失败；更新不稳定、表征学习、探索与部分可观测性仍然混在一起。

上述趋势是相关证据，不是机制证明。已对三个最终视觉塑形模型做冻结权重的概率重算检查：每个模型固定取得 256 个验证观察，比较 eval 模式下 batch=4 的动作 log probability 与 train 模式下不同 batch 的重算。实际优化 batch=256 的近似 KL 为约 8.5×10⁻⁶ 至 2.7×10⁻⁵，裁剪比例均为零。seed603 在 batch=64 时曾超过预先设置的 10⁻⁴ 数值检查门槛（约 2.9×10⁻⁴），关闭 TF32 后降至约 3.3×10⁻⁹；保留该失败检查记录，没有修改基线训练精度。这个有限检查不能证明整条训练管线正确，但观察到的概率差异远小于训练中的大 KL。下一轮用仅改变 target_kl 的配对实验检验更新稳定性。[SB3 2.4.1 的 PPO 实现](https://github.com/DLR-RM/stable-baselines3/blob/v2.4.1/stable_baselines3/ppo/ppo.py)支持基于近似 KL 提前结束当前轮优化，当前基线没有启用该选项。

## 8. 放碗的视觉塑形尝试

放碗势函数为 Φ = −0.35 tanh(d_eef,bowl / 0.18) −0.65 tanh(d_bowl,target / 0.30)，其余终止/截断处理与开抽屉相同。目标区域随抽屉移动；势函数不改变上游成功谓词。

| 预算 | 三个 seed 最终验证 | 完整训练回合中的成功 |
|---|---|---|
| 200,704 | 0% / 0% / 0% | 0 / 2,400 |
| 1,003,520 | 0% / 0% / 0% | 0 / 12,036 |

长预算三个最终模型的平均终点到目标区域中心距离约为 0.3903、0.3776、0.3502 米。距离日志有助于判断运动方向，但中心距离并非原生 In 谓词的完整定义，不能单独替代成功率。

本轮放碗按固定历史清单重跑，不表示已经成功跨过开抽屉边界。后续 AutoResearch 将先处理开抽屉上的失败，避免在当前基本操作尚不稳定时继续增加任务难度。
'''
    for name in ('bowl_visual_shaped_short', 'bowl_visual_shaped_long'):
        text += fig(f'{name}/audit/learning_curves.png', name + '：验证曲线与物理进展')
    text += '''
## 9. 视频、算力与复现证据

147 段原始视频保存在两台机器的 `outputs/native_5090_rebaseline/`。课程 A/B、8 维关抽屉及放碗初探保存固定最终回放；九个 native 阶段各有 15 段录像：预定第一个 seed、验证状态 30–32，最终确定性回放 3 段，加早期/中期的确定性与固定动作随机种子采样回放各 6 段。早/中期检查点及归一化统计在所有 seed 中保留。片段选择在成绩出来前固定，不能以某段视频代替全组评价。

视频用途覆盖任务成功/失败演示、四组消融、训练阶段对比和探索行为观察。采样回放只是训练后的随机策略演示，不是原训练轨迹录像；“主动探索”需结合奖励和策略机制讨论，不能仅因机械臂移动就声称存在目标导向探索。完整路径、文件大小与 SHA256 见 [视频清单](results/native_5090_rebaseline/video_inventory.json)。视频和模型不上传 Git。

训练主机使用 RTX 5090、Ryzen 9 9950X、约 60 GiB RAM；PyTorch 2.7.1+cu128、NVIDIA EGL。每个无视觉 MLP 在 CPU 上执行，视觉策略使用 CUDA。独立作业并发由早期串行调度提升至 6 个 seed；视觉结束、RAM 余量回升后，CPU 阶段提升至 9 个 seed。每次训练仍是四环境和相同 PPO 设置，调度变化不改变实验预算。

三视觉作业工程短测中约 82%–84% 训练时间用于采样，余下用于 PPO 更新；采样包含仿真、渲染、通信和推理，尚未分离各自占比。六个混合作业现场测得约 1,591 个训练步/秒；九个 CPU seed 的一次五秒采样约 77% CPU 忙碌。这些测量窗口和任务组成不同，不作单一显卡加速倍率声明。六视觉作业实际 PSS 约 43 GiB，RAM 会限制继续堆并发。

每次运行保存干净 Git 提交、冻结配置、依赖指纹、源码、训练/评估日志、模型与归一化哈希；所有 47 次预算和最终评估状态覆盖核验通过。[逐次运行表](results/native_5090_rebaseline/per_run.csv)、[完整汇总](results/native_5090_rebaseline/campaign_summary.json)、[冻结清单](../configs/native-5090/rebaseline.json)和[环境锁定文件](../requirements-native-5090-lock.txt)共同提供复现来源。主要实现由 940e4bb 冻结，后续 5b7f41e / 908a92e 调度升级不改动环境和训练算法源码。

## 10. 局限与下一轮 AutoResearch

本研究只有少量固定场景和初态，扩展组仅三个训练 seed；零样本标准差也不表示没有不确定性。87 维包含特权信息，8 维忽略物体状态，视觉对照增加了编码网络与计算路径。塑形奖励引入几何知识，因而不能将差异简单归因于输入维度或反馈密度。固定初态索引互斥不等于分布外泛化，模拟器成功不等于真实机器人可部署。

新主结论是：本协议下，简单的关抽屉和关微波炉可以从零学习；开抽屉与放碗仍是学习边界。当前四组没有得到成功的开抽屉最终策略，不能把更复杂模块的加入视为必然改进。

已完成冻结权重概率重算诊断；下一轮准备在开抽屉视觉塑形组比较基线 target_kl=None 与 target_kl=0.02，固定任务、seed、预算、奖励、学习率和视觉编码器。若控制更新后仍无改善，再依据探索标准差、训练成功和行为录像选择熵奖励、奖励结构或预训练视觉编码器（如 SigLIP）等候选。不同分辨率、冻结/训练编码器、记忆等也属于方法迭代，逐项记录，保留无效尝试。所有新成绩与本轮基线分开追加，不能回写成预先得到的结论。

## 11. 代码与工具使用

PPO 来自 Stable-Baselines3；环境来自 LIBERO、robosuite 和 MuJoCo。项目自行实现适配器、v2 重置、实验配置、奖励包装、审计、调度和报告。Codex 协助编写与运行这些工具及文稿；研究者应复核算法理解、结果解释，并按课程要求披露成员分工和工具使用。课程主对照保留一个环境、两种超参数、每组五 seed 和六张要求的图；多任务与视觉/奖励研究作为扩展结果。

复现入口为 `scripts/run_rebaseline_pool.py`；原始输出固定在 `outputs/native_5090_rebaseline/`，完整汇总由 `scripts/archive_native_replication.py` 生成。使用新的输出目录重跑，不能覆盖已有证据。

## 参考资料

- [Schulman 等：Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)。
- [Liu 等：LIBERO](https://arxiv.org/abs/2306.03310)。
- [Stable-Baselines3 2.4.1 PPO 文档](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)。
- [本项目方法、环境参数与控制器说明](METHODS.md)。
- [全部已冻结研究计划与执行记录](PROJECT_PLAN.md)。
'''
    text=append_grasp_pose_results(append_siglip_resolution_results(append_squashed_gsde_results(append_gsde_results(append_siglip_results(append_grasp_results(append_bowl_results(append_kl_results(text))))))))
    text=append_aux_bc_results(append_bc_lr_results(append_bc_results(append_sparse_kl_results(append_curriculum_results(text)))))
    text=append_budget_results(text)
    story=(ROOT/'doc/RESEARCH_STORY.md').read_text().strip()
    story='\n'.join('#'+line if line.startswith('#') else line for line in story.splitlines())
    text=text.replace('## 摘要',story+'\n\n## 摘要',1)
    (ROOT / 'doc/REPORT.md').write_text(text)
    print(ROOT / 'doc/REPORT.md')


if __name__ == '__main__':
    main()
