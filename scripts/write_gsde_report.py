"""Append the complete gSDE experiment without replacing final scores by peaks."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def append_gsde_results(text):
    """Validate final gSDE evidence and append the exploration comparison, diagnostics, and cost ledger."""
    base = ROOT/'doc/results/gsde/final'
    summary_path = base/'audit/summary.json'
    if not summary_path.exists():
        return text
    summary = json.loads(summary_path.read_text())
    comparison = json.loads((base/'comparison/comparison.json').read_text())
    campaign = json.loads((base/'campaign_status.json').read_text())
    backup = json.loads((base/'backup_verified.json').read_text())
    behavior = json.loads((base/'behavior_summary.json').read_text())
    actions = json.loads((base/'action_continuity.json').read_text())
    control_path = ROOT/'doc/results/kl_bowl/long/audit/summary.json'
    control = json.loads(control_path.read_text())
    config = summary['config']
    if (config != json.loads((ROOT/'configs/native-5090/gsde/formal.json').read_text())
            or config['engineering_smoke'] or config['experiment'] != 'bowl_gsde_target_kl_v1'
            or config['steps'] != 1003520 or config['seeds'] != [701,702,703]
            or campaign['phase'] != 'complete' or campaign['active_pid'] is not None
            or len(campaign['completed']) != 5 or any(r['exit_code'] for r in campaign['completed'])
            or not backup['verified_sha256'] or backup['raw_videos'] != 15 or backup['demos'] != 4
            or campaign['summary_sha256'] != hashlib.sha256(summary_path.read_bytes()).hexdigest()
            or comparison['treatment_summary_sha256'] != hashlib.sha256(summary_path.read_bytes()).hexdigest()
            or comparison['control_summary_sha256'] != hashlib.sha256(control_path.read_bytes()).hexdigest()
            or [r['seed'] for r in summary['seeds']] != config['seeds']
            or [r['seed'] for r in comparison['seeds']] != config['seeds']
            or [r['treatment']['final_success_rate'] for r in comparison['seeds']]
               != [r['success_rate'] for r in summary['seeds']]
            or any(r['steps'] != config['steps'] or r['actual_model_steps'] != config['steps'] for r in summary['seeds'])):
        raise ValueError('gSDE report requires the complete frozen final evidence and verified backup')
    for name,group in [('control',control),('treatment',summary)]:
        expected = {str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in group['seeds']}
        for mode in ('deterministic','sampled'):
            key = f'{name}_{mode}'
            if (behavior[key]['model_sha256'] != expected or actions[key]['model_sha256'] != expected
                    or behavior[key]['totals']['episodes'] != 30 or len(actions[key]['episodes']) != 30):
                raise ValueError('Behavior or action evidence differs from final model coverage')
    text = text.replace('累计 **62 次研究训练、36,079,616 个训练转移**。',
                        '再加入方法 8 三次探索对照后，累计 **65 次研究训练、39,090,176 个训练转移**。')
    text = text.replace('全部研究现有 258 段原始回放和 26 段并排 demo；',
                        '全部研究现有 273 段原始回放和 30 段并排 demo；')
    text = text.replace('研究累计 258 段原始回放与 26 段 demo。',
                        '截至方法 7 完成累计 258 段原始回放与 26 段 demo。')
    text = text.replace('第 15 节报告冻结 SigLIP 视觉对照。',
                        '第 15 节报告冻结 SigLIP 视觉对照，第 16 节报告 gSDE 探索对照。')
    text = text.replace('当前只是下一工程候选，尚无方法 8 正式成绩。',
                        '该候选随后通过真实环境工程检查并完成正式三 seed 对照，见第 16 节。')
    spec = config['exploration']
    section = '''## 16. 方法 8：状态相关与时间相关的探索方案

### 16.1 冻结干预与工程依据

对照为方法 5 已完成的 CNN 放碗长档，两组沿用相同双路 84×84 NatureCNN、8 维自身状态、reach/place v1 奖励、target_kl=0.02、四环境与每 seed 1,003,520 步。正式 seed 为 701–703；未叠加方法 6 的奖励或方法 7 的 SigLIP。PPO 仍独立初始化，不使用示范动作。

'''
    section += (f"本组采用 `use_sde=True`、`sde_sample_freq={spec['sde_sample_freq']}`、"
                f"`log_std_init={spec['log_std_init']}`，并固定 full_std=True、use_expln=False、squash_output=False。"
                f"可训练参数为 {spec['parameter_count']:,}；新增参数来自 64×7 的噪声权重矩阵，"
                "actor/critic 与视觉网络结构不变。噪声每八个控制步刷新，状态特征仍逐步参与动作计算，因此不是 action repeat。"
                f"正式组从干净提交 `{campaign['project_commit'][:7]}` 启动。\n\n")
    section += '''训练图像工程诊断中，直接沿用 log_std_init=0 会使实际动作 std 约为 3.90，越界约 79.7%；-2 降至约 0.53。选定 -1.4 后约 0.96、越界 29.5%，接近原高斯 1.00 / 32.0%。这些诊断只用训练初态，未依据验证成功筛选；实际三工程 seed 初始 std 约 0.956/1.113/1.043。完整状态分布并不等方差，因此这是探索分布、时间相关性与初始化尺度的整体方案对照，不是孤立某一个因素的纯消融。

原型通过噪声刷新、冻结 log-prob 重算与保存重载检查；三个真实 LIBERO 工程 seed 各 2,048 步，全覆盖重复重载轨迹一致。工程短测不计入研究总数。[原型证据](results/gsde/preflight/pipeline_scale_matched.json)、[真实环境检查](results/gsde/libero_preflight/verification.json)保留细节。

### 16.2 固定预算最终结果

| Seed | 独立高斯最终成功率 | gSDE 最终成功率 | gSDE 训练原生成功 / 完整回合 |
|---|---:|---:|---:|
'''
    for old,new in zip(control['seeds'],summary['seeds']):
        if old['seed'] != new['seed']:
            raise ValueError('Unpaired exploration report seeds')
        section += (f"| {new['seed']} | {old['success_rate']:.0%} | {new['success_rate']:.0%} | "
                    f"{new['training_successes']:,}/{new['training_episodes']:,} |\n")
    section += (f"\n最终均值为 **{100*summary['mean_success_rate']:.1f}% ± {100*summary['sample_std_success_rate']:.1f} 个百分点**，"
                f"配对平均差为 {comparison['mean_difference_pp']:.1f} 个百分点。误差是跨训练 seed 的样本标准差，不是置信区间。"
                f"全组训练原生成功为 **{sum(r['training_successes'] for r in summary['seeds']):,} / "
                f"{sum(r['training_episodes'] for r in summary['seeds']):,} 个完整回合**。最终模型是主成绩，中间峰值与采样回放不能替代。\n\n")
    if summary['stable_pass']:
        section += '最终组满足预定稳定标准：均值至少 80%，最差 seed 至少 60%。这支持推进下一任务，不证明固定初态以外或真实机器人上的泛化。\n\n'
    elif summary['observed_feasible']:
        section += '至少一个预定验证检查点达到 80%，但最终组尚未满足跨 seed 稳定标准。下一轮应先分析学习与保持能力之间的缺口，不能用峰值宣称任务已解决。\n\n'
    else:
        section += '没有预定验证检查点达到 80% 的可行性门槛，最终组未稳定通过。这一探索方案尚未跨越放碗边界，不构成所有时间相关探索方法无效的证明。\n\n'
    section += '''![独立高斯与 gSDE 的配对验证和优化曲线](results/gsde/final/comparison/paired_curves.png)

### 16.3 实际动作噪声与优化

gSDE 的 SB3 train/std 描述噪声权重矩阵，不能直接当作动作标准差。下表和图中的 gSDE 动作 std 来自四个当前训练观察上的解析边缘分布；记录于 rollout 开始及最终时刻。原独立高斯 std 与状态无关。两者没有相同状态分布的保证，不据此声称完全等幅探索；图中近似 KL 也不是训练后重新计算的最终策略 KL。

| Seed | 原高斯末次动作 std | gSDE 最终观察的边缘 std 均值 | gSDE 预期越界比例 | gSDE 末 100 次更新 KL 中位数 |
|---|---:|---:|---:|---:|
'''
    for row in comparison['seeds']:
        old,new = row['control'],row['treatment']
        section += (f"| {row['seed']} | {old['last_logged_action_std']:.3f} | "
                    f"{new['last_observed_marginal_action_std']:.3f} | "
                    f"{new['last_observed_expected_outside_bounds_fraction']:.1%} | "
                    f"{new['median_last_100_approx_kl']:.5f} |\n")
    section += '''
原始 action_noise.csv、优化器步数及进度快照都保留在审计包和比较包中。解析噪声诊断不采样动作、不更新归一化；工程检查确认它不改变 RNG、权重或固定噪声下的动作。

### 16.4 全 seed 行为与固定视频

| 方案与方式 | 回合数 | 原生成功 | 曾双指接触 | 抬升 >2 cm | 曾达目标中心高度 | 同时接触并达该高度 |
|---|---:|---:|---:|---:|---:|---:|
'''
    labels = [('control_deterministic','高斯 / 确定性'),('treatment_deterministic','gSDE / 确定性'),
              ('control_sampled','高斯 / 采样'),('treatment_sampled','gSDE / 采样')]
    for key,label in labels:
        row = behavior[key]['totals']
        section += f'| {label} | ' + ' | '.join(str(row[k]) for k in
            ('episodes','success','ever_grasp','lift_above_2cm','ever_target_height','contact_at_target_height')) + ' |\n'
    section += '''
采样回放显式在每回合第零步及以后每八步刷新噪声，并固定动作 RNG。它们是最终模型的事后诊断，不是原训练轨迹；接触不等于安全夹持，目标中心高度不替代原生 In 谓词。

| 方案与方式 | 最长接触步数均值 | 臂命令相邻变化 | 夹爪命令变号比例 |
|---|---:|---:|---:|
'''
    for key,label in labels:
        row = actions[key]['mean_over_episodes']
        section += (f"| {label} | {row['max_contact_streak_steps']:.2f} | "
                    f"{row['mean_arm_action_delta_l1_per_axis']:.3f} | {row['gripper_sign_flip_fraction']:.1%} |\n")
    section += '''
动作指标按回合平均，包含无接触回合；变化量为裁剪后归一化命令的相邻差，不是物理加加速度。不同方案进入不同物理状态，因此这些是行为描述，不是独立时间相关性效应的因果估计。完整来源见[行为诊断](results/gsde/final/behavior_summary.json)和[动作诊断](results/gsde/final/action_continuity.json)。

预定 seed 701、初态 30–32 的 15 段原始录像包括最终确定性，以及 100,352/501,760 步的确定性和采样动作；另有四段配对、阶段与动作方式 demo。全部 seed 的模型与归一化均保留。

'''
    section += (f"本组 {backup['files']:,} 文件、{backup['bytes']:,} 字节完成两机 SHA256 校验。"
                "研究累计 273 段原始录像和 30 段 demo，模型与视频存于 outputs，不上传 Git。"
                "[备份核验](results/gsde/final/backup_verified.json)、[视频索引](results/gsde/final/video_inventory.json)"
                "和[demo 索引](results/gsde/final/demo_index.json)提供来源。\n\n")
    return text.replace('## 参考资料',section+'## 参考资料',1)
