"""Add the completed KL bowl progression without changing earlier experiment scores."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def append_bowl_results(text):
    """Insert the audited historical short/long-bowl progression and update cumulative research counts."""
    base = ROOT / 'doc/results/kl_bowl'
    if not (base / 'long/audit/summary.json').exists():
        return text
    stages = {name: json.loads((base / name / 'audit/summary.json').read_text()) for name in ('short', 'long')}
    for name, data in stages.items():
        assert data['config']['steps'] == (200704 if name == 'short' else 1003520)
        assert [r['seed'] for r in data['seeds']] == [701, 702, 703]
        assert [r['success_rate'] for r in data['seeds']] == [0, 0, 0]
        assert not data['observed_feasible']
    behavior = json.loads((base / 'behavior_summary.json').read_text())
    text = text.replace('复现之后完成方法迭代 5 的三次训练，累计 **50 次研究训练、26,445,824 个训练转移**。',
                        '复现之后，方法 5 完成开抽屉三次、放碗六次训练，累计 **56 次研究训练、30,058,496 个训练转移**。')
    text = text.replace('以下第 1–9 节保留原始复现对照，第 12 节独立报告仅加入 KL 提前停止的新结果。',
                        '以下第 1–9 节保留原始复现对照，第 12 节报告开抽屉 KL 干预，第 13 节报告相同方法推进放碗的结果。')
    text = text.replace('下一步将同一方法推进到放碗。', '同一方法随后推进放碗，短、长预算均未成功。')
    start = text.index('后续按“任务难度 × 方法配置”路线，')
    end = text.index('## 11.', start)
    text = text[:start] + '''保持同一方法向放碗推进后，短、长预算均未成功。完整行为诊断提示接触与足够高度的持碗搬运之间仍有缺口，下一轮优先检验抓取/抬升反馈，见第 13 节。视觉编码器、不同分辨率、记忆及其他探索方法仍属于后续候选；每次改动独立冻结，保留失败结果。

''' + text[end:]
    text = text.replace('开抽屉通过后，下一步保持此方法向放碗推进，先用已有 200,704 步档位，再按预定规则决定是否从零执行 1,003,520 步档位；与放碗自身的 5090 基线匹配比较。',
                        '开抽屉通过后，按预定规则完成了放碗短档及从零初始化的长档，结果见下一节。')
    section = '''## 13. 方法 5 向右推进：放碗仍未成功

### 13.1 固定预算与配对结果

保持 target_kl=0.02、原有两路 84×84 NatureCNN 和 PPO 参数，只切换到既有放碗任务及其已冻结势函数。每个档位使用 seeds 701–703，从零初始化，与相同预算的 5090 视觉塑形基线比较。首档未观察到预定可行策略，协调器在全部短档训练、审计和录像结束后，按计划从零启动长档。六个运行均在干净提交 db6ccc9 启动并正常结束；验证始终使用原生奖励与状态 30–39。

| 每 seed 预算 | 基线最终验证 | KL 控制最终验证 | KL 控制训练原生成功/完整回合 |
|---|---|---|---|
'''
    for name, data in stages.items():
        section += f"| {data['config']['steps']:,} | 0% / 0% / 0% | 0% / 0% / 0% | {sum(r['training_successes'] for r in data['seeds']):,}/{sum(r['training_episodes'] for r in data['seeds']):,} |\n"
    section += '''
两个预算都没有达到任一预定验证检查点至少 80% 的可行性门槛。零差值和零样本标准差不表示所有可能训练 seed 下没有不确定性，只描述本次三 seed 结果。

![放碗短档配对曲线](results/kl_bowl/short/comparison/paired_curves.png)

![放碗长档配对曲线](results/kl_bowl/long/comparison/paired_curves.png)

| Seed | 基线长档终点目标距离（m） | KL 长档终点目标距离（m） | KL 末 100 次更新 KL 中位数 | KL 最后动作 std |
|---|---:|---:|---:|---:|
'''
    control = json.loads((ROOT / 'doc/results/native_5090_rebaseline/bowl_visual_shaped_long/audit/summary.json').read_text())
    comparison = json.loads((base / 'long/comparison/comparison.json').read_text())
    for old, new, row in zip(control['seeds'], stages['long']['seeds'], comparison['seeds']):
        assert old['seed'] == new['seed'] == row['seed']
        section += f"| {new['seed']} | {old['mean_goal_gap']:.4f} | {new['mean_goal_gap']:.4f} | {row['treatment']['median_last_100_approx_kl']:.4f} | {row['treatment']['last_logged_action_std']:.4f} |\n"
    section += '''
更新控制仍在工作，平均终点距离有所缩短，但未转化为原生成功。这说明开抽屉上的改进不能直接推广为更长操作链的解决方案；到区域中心的欧氏距离也不能替代 In 成功谓词。

### 13.2 事后行为诊断

对各组全部三个 seed、十个验证初态做只读诊断。确定性回放的成功与最终 goal_gap 逐项匹配原验证；长档另外保留固定动作随机种子的采样回放。这些是训练后诊断，不是原训练轨迹，也不是额外测试集成绩。

| 诊断 | 回合数 | 曾有双指接触 | 碗体抬升 >2 cm | 曾达到目标中心高度 | 同时双指接触且达到该高度 |
|---|---:|---:|---:|---:|---:|
'''
    labels = {'short_deterministic': '短档确定性', 'long_deterministic': '长档确定性', 'long_sampled': '长档采样'}
    for key, label in labels.items():
        item = behavior[key]
        section += f"| {label} | {len(item['episodes'])} | {item['ever_grasp']} | {item['lift_above_2cm']} | {item['ever_target_height']} | {item['contact_at_target_height']} |\n"
    section += '''
初态中碗体参考点与目标区域中心约有 19.2 cm 高差。双指接触是上游接触谓词，不等于安全夹持或力闭合；高度增加也可能由碰撞造成。目标中心高度是诊断参照，不是 In 谓词的完整必要或充分条件。即便出现持续接触，持碗抬升和后续放置仍未形成；不能把结果简化为“完全没看见碗”或“完全没有探索”。

全部逐步轨迹、动作和诊断汇总保留在 [短档证据](results/kl_bowl/short/diagnosis_deterministic.json)、[长档确定性](results/kl_bowl/long/diagnosis_deterministic.json)、[长档采样](results/kl_bowl/long/diagnosis_sampled.json)及各目录的带哈希轨迹 ZIP 中。[几何行为汇总](results/kl_bowl/behavior_summary.json)覆盖全部回合。

### 13.3 下一轮方法 6：抓取与抬升势函数

候选方案保持长档的视觉、target_kl=0.02、其他 PPO 参数、seed 和 1,003,520 步预算，只改变训练塑形势函数。定义 r=1−tanh(d_eef,bowl/0.18)，p=1−tanh(d_bowl,target/0.30)，g 为当前双指接触指示量，h=1−tanh(max(0,z_target+0.04−z_bowl)/0.20)。候选 Φ=0.20r+0.25g+0.25gh+0.30p−1，继续使用原生奖励 +0.99Φnext−Φcurrent。

抬升项以当前接触为门控，避免仅凭碰撞抛高就获得该项信用；4 cm 裕量是工程启发，不修改原生目标。该改动同时重新分配接近与放置的权重并加入接触/抬升先验，是一个完整奖励方案对照，不是已经分离出的“纯抓取效应”。成功终止仍令下一势为零，超时继续原来的 bootstrap 处理；几何与接触仅用于训练奖励，不进入 8 维机器人状态或额外策略输入。

这项假设需要独立工程验证与完整三 seed 训练，当前不宣称已经改善。若无效，再根据行为证据选择预训练视觉、探索或动作时序等下一候选。

### 13.4 保存材料

放碗新增 30 段预定原始回放和六段并排 demo，全部保留在 `outputs/kl_bowl/{short,long}/`。两档合计 559 文件、371,639,137 字节完成两机 SHA256 校验。连同之前实验，现有 228 段原始研究回放和 18 段并排 demo；工程短测单独保存，不计入上述总数。见 [短档备份](results/kl_bowl/short/backup_verified.json)、[长档备份](results/kl_bowl/long/backup_verified.json)和两个目录的 video_inventory / demo_index。

'''
    return text.replace('## 参考资料', section+'## 参考资料', 1)
