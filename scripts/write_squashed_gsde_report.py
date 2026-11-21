"""Publish the tanh action-map comparison only after complete final evidence exists."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load_final_evidence():
    """Validate final tanh-versus-clipped gSDE results and diagnostic coverage, or return None before the final summary exists."""
    base = ROOT/'doc/results/squashed_gsde/final'
    path = base/'audit/summary.json'
    if not path.exists():
        return None
    def read(name):
        """Decode a JSON artifact relative to this experiment archive directory."""
        return json.loads((base/name).read_text())
    summary = read('audit/summary.json')
    config = summary['config']
    campaign = read('campaign_status.json')
    comparison = read('comparison/comparison.json')
    backup = read('backup_verified.json')
    behavior,actions = read('behavior_summary.json'),read('action_continuity.json')
    control_path = ROOT/'doc/results/gsde/final/audit/summary.json'
    control = json.loads(control_path.read_text())
    if (config != json.loads((ROOT/'configs/native-5090/squashed-gsde/formal.json').read_text())
            or config['engineering_smoke'] or config['experiment']!='bowl_squashed_gsde_target_kl_v1'
            or config['steps']!=1003520 or config['seeds']!=[701,702,703]
            or campaign['phase']!='complete' or campaign['active_pid'] is not None
            or len(campaign['completed'])!=5 or any(r['exit_code'] for r in campaign['completed'])
            or not backup['verified_sha256'] or backup['raw_videos']!=15 or backup['demos']!=4
            or campaign['summary_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()
            or comparison['treatment_summary_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()
            or comparison['control_summary_sha256']!=hashlib.sha256(control_path.read_bytes()).hexdigest()
            or [r['seed'] for r in summary['seeds']]!=config['seeds']
            or [r['seed'] for r in comparison['seeds']]!=config['seeds']
            or [r['treatment']['final_success_rate'] for r in comparison['seeds']]
               !=[r['success_rate'] for r in summary['seeds']]
            or any(r['steps']!=1003520 or r['actual_model_steps']!=1003520 for r in summary['seeds'])):
        raise ValueError('Tanh report requires complete final matched evidence and verified backups')
    for name,group in [('control',control),('treatment',summary)]:
        hashes = {str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in group['seeds']}
        for mode in ('deterministic','sampled'):
            key = f'{name}_{mode}'
            if (behavior[key]['model_sha256']!=hashes or actions[key]['model_sha256']!=hashes
                    or behavior[key]['totals']['episodes']!=30 or len(actions[key]['episodes'])!=30):
                raise ValueError('Behavior evidence must cover all final models and states')
    ranges = {}
    with zipfile.ZipFile(base/'comparison/optimizer_evidence.zip') as archive:
        hashes = json.loads(archive.read('sha256.json'))
        for name,digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:
                raise ValueError('Optimizer evidence archive changed')
        for seed in config['seeds']:
            rows = list(csv.DictReader(io.StringIO(archive.read(f'treatment/seed{seed}/action_noise.csv').decode())))
            if [int(r['step']) for r in rows]!=list(range(0,1003521,1024)):
                raise ValueError('Missing transformed-action diagnostic coverage')
            ranges[seed] = {key:max(float(r[key]) for r in rows) for key in (
                'expected_saturation_fraction','expected_inverse_clamp_fraction','quadrature_128_256_max_abs_difference')}
    return dict(base=base,summary=summary,control=control,campaign=campaign,comparison=comparison,
                backup=backup,behavior=behavior,actions=actions,diagnostic_maxima=ranges)


def conclusion(summary):
    """Describe final tanh-policy stability separately from intermediate feasibility or failure."""
    if summary['stable_pass']:
        return 'tanh 组满足最终跨 seed 稳定标准，支持继续推进任务难度。'
    if summary['observed_feasible']:
        return 'tanh 组出现预定可行检查点，但最终组尚未稳定通过。'
    return 'tanh 组没有预定检查点达到可行性门槛，放碗边界仍未突破。'


def append_squashed_gsde_results(text):
    """Update report accounting and insert the completed action-mapping comparison with behavior and numerical diagnostics."""
    data = load_final_evidence()
    if data is None:
        return text
    summary,control,comparison = data['summary'],data['control'],data['comparison']
    behavior,actions,backup = data['behavior'],data['actions'],data['backup']
    text = text.replace('再加入方法 8 三次探索对照后，累计 **65 次研究训练、39,090,176 个训练转移**。',
                        '随后方法 8、9 各完成三次探索与动作映射对照，累计 **68 次研究训练、42,100,736 个训练转移**。')
    text = text.replace('全部研究现有 273 段原始回放和 30 段并排 demo；',
                        '全部研究现有 288 段原始回放和 34 段并排 demo；')
    text = text.replace('第 16 节报告 gSDE 探索对照。',
                        '第 16 节报告 gSDE 探索对照，第 17 节报告 tanh 动作映射对照。')
    text = text.replace('研究累计 273 段原始录像和 30 段 demo，',
                        '截至方法 8 累计 273 段原始录像和 30 段 demo，')
    section = '''## 17. 方法 9：硬裁剪 gSDE 与 tanh 动作映射

### 17.1 配对干预与工程依据

直接对照为方法 8 已完成的 gSDE 放碗组。PPO 显式参数只改变 `policy_kwargs.squash_output=False→True`，保留双路 84×84 CNN、8 维自身状态、原 reach/place v1 奖励、target_kl=0.02、log_std_init=-1.4 与每八步噪声刷新。正式 seed 701–703 均从零训练，各 1,003,520 步、四环境、998,152 个可训练参数；不使用示范或续训。

固定初始网络与 32 个训练观察的工程样本中，执行动作饱和率由约 33.18% 降至 0%，经验动作 std 从约 0.721 变为 0.632。两者潜在高斯 std 相同，但执行动作分布不同。因此这是动作映射、幅度与密度的整体干预，不是隔离硬裁剪的纯消融。

合成超时夹具验证概率重算、PPO 的环境动作映射、噪声刷新、更新与重载。真实 LIBERO 三工程 seed 各 2,048 步，两次确定性与两次固定 RNG 采样的全覆盖轨迹一致。工程短测不计入正式研究；[原型](results/squashed_gsde/preflight/pipeline.json)与[真实环境检查](results/squashed_gsde/libero_preflight/verification.json)保留独立证据。

'''
    section += f"正式组由干净提交 `{data['campaign']['project_commit'][:7]}` 启动，全部预定阶段完成。\n\n"
    section += '''### 17.2 固定预算最终结果

| Seed | 硬裁剪 gSDE 最终成功率 | tanh gSDE 最终成功率 | tanh 训练成功 / 完整回合 |
|---|---:|---:|---:|
'''
    for old,new in zip(control['seeds'],summary['seeds']):
        if old['seed']!=new['seed']:
            raise ValueError('Unpaired action mapping report seeds')
        section += (f"| {new['seed']} | {old['success_rate']:.0%} | {new['success_rate']:.0%} | "
                    f"{new['training_successes']:,}/{new['training_episodes']:,} |\n")
    section += (f"\n最终均值 **{100*summary['mean_success_rate']:.1f}% ± {100*summary['sample_std_success_rate']:.1f} 个百分点**；"
                f"配对平均差 {comparison['mean_difference_pp']:.1f} 个百分点。误差为跨训练 seed 的样本标准差。"
                f"训练原生成功合计 **{sum(r['training_successes'] for r in summary['seeds']):,}/"
                f"{sum(r['training_episodes'] for r in summary['seeds']):,} 个完整回合**。\n\n")
    section += conclusion(summary)+' 最终模型是主成绩，中途峰值与采样回放不能替代固定预算结果。\n\n'
    section += '''![硬裁剪与 tanh 的配对学习和优化曲线](results/squashed_gsde/final/comparison/paired_curves.png)

### 17.3 潜在分布、执行动作与数值边界

图中两组 std 均为当前训练观察上的潜在高斯边缘 std；SB3 train/std 仍仅表示噪声权重。tanh 后动作 std 另用确定性 Gauss-Hermite 积分计算，不与对照潜在 std 当作同一动作量比较。两组访问的物理状态也不同。

| Seed | 对照潜在 std | tanh 潜在 std | tanh 有界动作 std | tanh 预期饱和比例 | 末 100 次更新近似 KL 中位数 |
|---|---:|---:|---:|---:|---:|
'''
    for row in comparison['seeds']:
        old,new = row['control'],row['treatment']
        section += (f"| {row['seed']} | {old['last_observed_latent_action_std']:.3f} | "
                    f"{new['last_observed_latent_action_std']:.3f} | {new['last_observed_marginal_std_mean']:.3f} | "
                    f"{new['last_observed_expected_saturation_fraction']:.1%} | {new['median_last_100_approx_kl']:.5f} |\n")
    section += '''
上表分布指标为最终四个当前训练观察的均值，不是整个训练的平均。饱和定义为 |动作|≥0.999999。理想 tanh 不越界，但 FP32 会在极端输入时失去可逆性，SB3 的逆变换还会截断；数值有限不能单独证明尾部似然准确。

| Seed | 所有记录中最大预期饱和比例 | 最大逆变换截断尾概率 | 128/256 点积分最大差 |
|---|---:|---:|---:|
'''
    for seed,row in data['diagnostic_maxima'].items():
        section += (f"| {seed} | {row['expected_saturation_fraction']:.1%} | "
                    f"{row['expected_inverse_clamp_fraction']:.3%} | {row['quadrature_128_256_max_abs_difference']:.3g} |\n")
    worst = max(data['diagnostic_maxima'],key=lambda seed:data['diagnostic_maxima'][seed]['expected_inverse_clamp_fraction'])
    tail = data['diagnostic_maxima'][worst]['expected_inverse_clamp_fraction']
    if tail>=.01:
        section += (f"\n**数值限制：seed {worst} 的记录中，逆变换截断尾概率最高为 {tail:.1%}。** "
                    "该估计来自当时四个训练观察，说明存在不可忽略的尾部截断风险；"
                    "不能把本次运行当成对理想、精确可逆 tanh 分布的充分检验。\n")
    section += '''
这些概率来自潜在高斯分布，未直接计数全部执行动作的数值舍入；两个积分阶数相近也不是严格误差上界。诊断记录不改变 RNG、归一化或模型。原始动作分布日志与优化器证据全部保留，近似 KL 不是训练后重新计算的最终策略 KL。

### 17.4 行为、动作与回放

| 方案与方式 | 回合数 | 原生成功 | 曾双指接触 | 抬升 >2 cm | 曾达目标中心高度 | 同时接触并达该高度 |
|---|---:|---:|---:|---:|---:|---:|
'''
    labels = [('control_deterministic','硬裁剪 / 确定性'),('treatment_deterministic','tanh / 确定性'),
              ('control_sampled','硬裁剪 / 采样'),('treatment_sampled','tanh / 采样')]
    for key,label in labels:
        row = behavior[key]['totals']
        section += f'| {label} | '+' | '.join(str(row[k]) for k in
            ('episodes','success','ever_grasp','lift_above_2cm','ever_target_height','contact_at_target_height'))+' |\n'
    section += '''
| 方案与方式 | 最长接触步数均值 | 臂命令相邻变化 | 夹爪命令变号比例 | 执行动作饱和比例 |
|---|---:|---:|---:|---:|
'''
    for key,label in labels:
        row = actions[key]['mean_over_episodes']
        section += (f"| {label} | {row['max_contact_streak_steps']:.2f} | {row['mean_arm_action_delta_l1_per_axis']:.3f} | "
                    f"{row['gripper_sign_flip_fraction']:.1%} | {row['action_saturation_fraction']:.1%} |\n")
    section += '''
动作统计基于实际发送的归一化命令，按回合平均并包含无接触回合；相邻差不是物理加加速度。采样诊断固定每回合 RNG、每八步刷新噪声，属于事后回放，不是原训练轨迹。双指接触不保证稳定抓取，参考目标高度不替代原生 In 谓词。

全部三 seed 的最终模型与归一化保留。固定 seed 701、初态 30–32 录像覆盖最终确定性，以及 100,352/501,760 步的确定性与采样表现，共 15 段原始视频和四段对比 demo。

'''
    section += (f"本组 **{backup['files']:,} 文件、{backup['bytes']:,} 字节**完成两机 SHA256 核验。"
                "研究累计 288 段原始回放、34 段 demo；模型与视频存于忽略的 outputs。"
                "[行为诊断](results/squashed_gsde/final/behavior_summary.json)、"
                "[动作诊断](results/squashed_gsde/final/action_continuity.json)、"
                "[备份核验](results/squashed_gsde/final/backup_verified.json)与"
                "[demo 索引](results/squashed_gsde/final/demo_index.json)保留来源。\n\n")
    return text.replace('## 参考资料',section+'## 参考资料',1)
