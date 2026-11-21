"""Append completed reward-intervention evidence; never substitute interim scores."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def append_grasp_results(text):
    """Append the completed grasp-and-clearance reward comparison and its behavior discussion."""
    base = ROOT / 'doc/results/grasp_clearance/final'
    if not (base / 'audit/summary.json').exists():
        return text
    summary_path = base / 'audit/summary.json'
    summary = json.loads(summary_path.read_text())
    comparison = json.loads((base / 'comparison/comparison.json').read_text())
    campaign = json.loads((base / 'campaign_status.json').read_text())
    backup = json.loads((base / 'backup_verified.json').read_text())
    behavior = json.loads((base / 'behavior_summary.json').read_text())
    control_path = ROOT / 'doc/results/kl_bowl/long/audit/summary.json'
    control = json.loads(control_path.read_text())
    config = summary['config']
    if (config['engineering_smoke'] or config['experiment'] != 'bowl_grasp_clearance_target_kl_v1'
            or config['steps'] != 1003520 or config['seeds'] != [701,702,703]
            or campaign['phase'] != 'complete' or not backup['verified_sha256']
            or backup['raw_videos'] != 15 or backup['demos'] != 4
            or comparison['treatment_summary_sha256'] != hashlib.sha256(summary_path.read_bytes()).hexdigest()
            or comparison['control_summary_sha256'] != hashlib.sha256(control_path.read_bytes()).hexdigest()
            or [r['treatment']['final_success_rate'] for r in comparison['seeds']] != [r['success_rate'] for r in summary['seeds']]):
        raise ValueError('Report requires complete matched reward evidence and verified media')
    rates = [row['success_rate'] for row in summary['seeds']]
    text = text.replace('累计 **56 次研究训练、30,058,496 个训练转移**。',
                        '加入方法 6 三次奖励对照后，累计 **59 次研究训练、33,069,056 个训练转移**。')
    text = text.replace('第 13 节报告相同方法推进放碗的结果。',
                        '第 13 节报告相同方法推进放碗的结果，第 14 节报告抓取/抬升奖励对照。')
    text = text.replace('这项假设需要独立工程验证与完整三 seed 训练，当前不宣称已经改善。若无效，再根据行为证据选择预训练视觉、探索或动作时序等下一候选。',
                        '该方案随后完成独立工程检查与完整三 seed 训练，最终结果见第 14 节。')
    text = text.replace('下一轮优先检验抓取/抬升反馈，见第 13 节。',
                        '随后完成抓取/抬升反馈的配对实验，见第 14 节。')
    text = text.replace('连同之前实验，现有 228 段原始研究回放和 18 段并排 demo；',
                        '截至方法 5 完成，累计 228 段原始研究回放和 18 段并排 demo；')
    section = '''## 14. 方法 6：抓取与抬升奖励方案对照

### 14.1 冻结方案和最终成绩

对照为第 13 节完成的 KL 放碗长档。只替换第 13.3 节定义的完整训练势函数，保持两路 84×84 NatureCNN、8 维机器人自身状态、所有 PPO 参数（含 target_kl=0.02）、四环境、seeds 701–703 和每 seed 1,003,520 步预算。各组从零初始化，原生验证初态仍为 30–39。新增接触与几何信息仅用于奖励。三次正式训练从干净提交 f452782 启动；此前三次工程短测不计入成绩。

| Seed | 原 reach/place 奖励最终成功率 | 新 grasp/clearance 奖励最终成功率 | 新方案训练原生成功 / 完整回合 |
|---|---:|---:|---:|
'''
    for old,new in zip(control['seeds'],summary['seeds']):
        if old['seed'] != new['seed']:
            raise ValueError('Unpaired report seeds')
        section += f"| {new['seed']} | {old['success_rate']:.0%} | {new['success_rate']:.0%} | {new['training_successes']:,}/{new['training_episodes']:,} |\n"
    section += (f"\n新方案最终均值为 **{100*summary['mean_success_rate']:.1f}% ± {100*summary['sample_std_success_rate']:.1f} 个百分点**，"
                f"相对对照的三 seed 平均差为 {comparison['mean_difference_pp']:.1f} 个百分点。"
                "误差为跨训练 seed 的样本标准差，不是置信区间。主成绩取固定预算结束后的最终模型，不能由中间峰值替代。\n\n")
    if summary['stable_pass']:
        section += '最终组满足预定稳定标准（均值至少 80%，最差 seed 至少 60%）。这支持在当前固定场景和预算下继续向更难任务推进，不证明分布外或真实机器人泛化。\n\n'
    elif summary['observed_feasible']:
        section += '至少一个预定验证检查点达到 80%，但最终组未满足预定跨 seed 稳定标准。该可行性证据与最终能力必须分开报告。\n\n'
    else:
        section += '全部预定验证检查点均未达到 80% 的可行性门槛，最终组未满足稳定标准。该奖励方案尚未跨过当前任务边界；零成功或零样本标准差不代表所有可能 seed 下不存在不确定性。\n\n'
    section += '''![奖励方案配对验证和 PPO 更新曲线](results/grasp_clearance/final/comparison/paired_curves.png)

本次干预同时调整接近/放置权重，并加入接触与门控抬升项。因此结果属于完整奖励方案的效果，不能单独归因于某个奖励项，也不能据此断言视觉表征已经足够或不足。

### 14.2 固定回放中的接触与搬运

两个方案各覆盖全部三个 seed、十个验证初态。确定性诊断逐项匹配最终验证；采样回放另用固定动作 RNG。下面的高度是碗体参考点相对目标中心的高度，不替代原生 In 谓词；接触谓词不等于安全夹持。

| 方案与动作方式 | 回合数 | 原生成功 | 曾双指接触 | 抬升 >2 cm | 曾达目标中心高度 | 同时接触并达该高度 |
|---|---:|---:|---:|---:|---:|---:|
'''
    for key,label in [('control_deterministic','原奖励 / 确定性'),('treatment_deterministic','新奖励 / 确定性'),
                      ('control_sampled','原奖励 / 采样'),('treatment_sampled','新奖励 / 采样')]:
        row = behavior[key]['totals']
        section += f"| {label} | " + ' | '.join(str(row[k]) for k in ('episodes','success','ever_grasp','lift_above_2cm','ever_target_height','contact_at_target_height')) + ' |\n'
    section += '''
这些是最终权重的事后回放，不是原训练轨迹；接触、高度与距离的改变只用于定位瓶颈，不能替代成功率。逐 seed 计数、最长连续接触、完整轨迹哈希见[行为比较](results/grasp_clearance/final/behavior_summary.json)。

### 14.3 视频与备份

预定 seed 701、初态 30–32 的 15 段原始录像覆盖最终确定性、早/中期确定性与采样动作；四段 demo 覆盖奖励对照、训练阶段与两阶段动作采样对比。早/中期固定为 100,352 和 501,760 步。所有 seed 的模型及归一化统计均保留，视频不作为全组成绩替代。

'''
    section += (f"本组 {backup['files']:,} 文件、{backup['bytes']:,} 字节完成两机 SHA256 校验。"
                "研究累计 243 段原始回放、22 段并排 demo，全部存于忽略目录 outputs；Git 仅保留小型审计与索引。"
                "见[备份核验](results/grasp_clearance/final/backup_verified.json)、[录像索引](results/grasp_clearance/final/video_inventory.json)及[demo 索引](results/grasp_clearance/final/demo_index.json)。\n\n")
    section += """### 14.4 下一步：检验预训练视觉表示

本次新奖励没有提高原生成功，确定性接触回合从 17/30 降为 12/30、抬升 >2 cm 从 28/30 降为 21/30。末期动作标准差仍约 0.90–0.94、近似 KL 中位数约 0.028–0.030，因而没有证据把当前失败简单归为此前的大 KL 和动作分布塌缩。奖励、视觉定位和时序控制仍可能共同限制学习。

下一候选回到方法 5 的 reach/place 奖励，以冻结的预训练视觉编码器替换从零学习的 NatureCNN。优先工程检查 [SigLIP base/16 224](https://huggingface.co/google/siglip-base-patch16-224)；[官方实现文档](https://huggingface.co/docs/transformers/model_doc/siglip)提供独立视觉编码器接口。先固定现有相机图像，再明确记录模型预处理、特征读出和可训练参数；不是增加物体真值或改变成功标准。

这是尚未得到正式成绩的视觉表示方案，不是已经验证的改进，也不能仅靠该对照把预训练、网络结构和冻结方式的影响全部分离。先测实际吞吐和保存/重载一致性，再冻结训练预算、模型 revision 与文件哈希；其他分辨率和编码器训练方式可作为后续独立迭代。

"""
    return text.replace('## 参考资料',section+'## 参考资料',1)
