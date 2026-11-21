"""Append the frozen visual comparison only after its complete final archive exists."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def append_siglip_results(text):
    """Append the completed frozen-SigLIP comparison, behavior summaries, and next-step context."""
    base = ROOT / 'doc/results/siglip/final'
    summary_path = base / 'audit/summary.json'
    if not summary_path.exists():
        return text
    summary = json.loads(summary_path.read_text())
    comparison = json.loads((base / 'comparison/comparison.json').read_text())
    campaign = json.loads((base / 'campaign_status.json').read_text())
    backup = json.loads((base / 'backup_verified.json').read_text())
    behavior = json.loads((base / 'behavior_summary.json').read_text())
    control_path = ROOT / 'doc/results/kl_bowl/long/audit/summary.json'
    control = json.loads(control_path.read_text())
    config = summary['config']
    frozen_config = json.loads((ROOT / 'configs/native-5090/siglip/formal.json').read_text())
    if (config != frozen_config or config['engineering_smoke']
            or config['experiment'] != 'bowl_frozen_siglip_target_kl_v1'
            or config['steps'] != 1003520 or config['seeds'] != [701, 702, 703]
            or campaign['phase'] != 'complete' or campaign['active_pid'] is not None
            or len(campaign['completed']) != 5
            or any(row['exit_code'] for row in campaign['completed'])
            or not backup['verified_sha256'] or backup['raw_videos'] != 15 or backup['demos'] != 4
            or campaign['summary_sha256'] != hashlib.sha256(summary_path.read_bytes()).hexdigest()
            or comparison['treatment_summary_sha256'] != hashlib.sha256(summary_path.read_bytes()).hexdigest()
            or comparison['control_summary_sha256'] != hashlib.sha256(control_path.read_bytes()).hexdigest()
            or [r['seed'] for r in summary['seeds']] != config['seeds']
            or [r['seed'] for r in comparison['seeds']] != config['seeds']
            or [r['treatment']['final_success_rate'] for r in comparison['seeds']]
               != [r['success_rate'] for r in summary['seeds']]
            or any(r['steps'] != config['steps'] or r['actual_model_steps'] != config['steps']
                   for r in summary['seeds'])):
        raise ValueError('SigLIP report requires the complete frozen comparison and verified archive')
    for label, group in [('control', control), ('treatment', summary)]:
        expected = {str(r['seed']): r['checkpoint_sha256']['final_model.zip'] for r in group['seeds']}
        for mode in ('deterministic', 'sampled'):
            record = behavior[f'{label}_{mode}']
            if record['model_sha256'] != expected or record['totals']['episodes'] != 30:
                raise ValueError('Behavior evidence differs from final models or required coverage')

    text = text.replace('累计 **59 次研究训练、33,069,056 个训练转移**。',
                        '再加入方法 7 三次视觉对照后，累计 **62 次研究训练、36,079,616 个训练转移**。')
    text = text.replace('加入方法 6 三次奖励对照后，再加入方法 7 三次视觉对照后，',
                        '随后方法 6 完成三次奖励对照、方法 7 完成三次视觉对照，')
    text = text.replace('新增原始录像 51 段（45 段新方法、6 段补充基线），另有六段新并排 demo；',
                        '全部研究现有 258 段原始回放和 26 段并排 demo；')
    text = text.replace('第 14 节报告抓取/抬升奖励对照。',
                        '第 14 节报告抓取/抬升奖励对照，第 15 节报告冻结 SigLIP 视觉对照。')
    text = text.replace('研究累计 243 段原始回放、22 段并排 demo，',
                        '截至方法 6 完成累计 243 段原始回放、22 段并排 demo，')
    text = text.replace('这是尚未得到正式成绩的视觉表示方案，不是已经验证的改进，也不能仅靠该对照把预训练、网络结构和冻结方式的影响全部分离。先测实际吞吐和保存/重载一致性，再冻结训练预算、模型 revision 与文件哈希；其他分辨率和编码器训练方式可作为后续独立迭代。',
                        '该视觉方案随后通过工程检查并完成正式三 seed 对照，见第 15 节。该对照同时涉及预训练、网络结构、特征读出和冻结方式，不能分离这些因素的独立影响；其他分辨率和编码器训练方式仍可作为后续独立迭代。')
    text = text.replace('| 初始化 | 策略从零训练，无示范动作、预训练策略或语言输入 |',
                        '| 初始化 | 各任务独立初始化 PPO；第 15 节使用冻结预训练视觉编码器，其余视觉从零训练；无示范动作或语言输入 |')
    text = text.replace('我们使用 PPO，在固定 LIBERO 操作任务上从零训练策略，研究任务难度、观测和训练奖励对学习表现的影响。',
                        '我们使用 PPO，在固定 LIBERO 操作任务上研究任务难度、观测和训练奖励对学习表现的影响。各任务独立初始化 PPO；方法 7 采用冻结预训练视觉编码器，其余视觉组从零训练。')
    spec = config['visual_representation']
    section = '''## 15. 方法 7：冻结 SigLIP 视觉表示对照

### 15.1 配对协议与输入输出

对照为第 13 节已完成的 KL 放碗长档。两组都使用 reach/place v1 奖励、target_kl=0.02、机器人自身 8 维状态、两路 84×84 RGB、每 seed 四环境和 1,003,520 步。三个 seed 为 701–703，最终原生验证仍覆盖 30–39。方法 6 的抓取/抬升奖励不进入本组。

视觉干预将从零学习的两路 NatureCNN 替换为共享的冻结 SigLIP base/16。原始 84×84 图像按官方处理到 224×224，上采样不增加原始信息；编码采用 BF16、固定八图像批次，不足补零。196 个 patch token 的 768 维特征池化为 2×2 空间网格，每相机 3,072 维，再经独立可训练线性投影与 ReLU 到 128 维。两相机与状态拼接为 264 维，actor/critic 保留各两层 64 单元 Tanh，输出 7 维高斯动作与状态价值。

冻结编码器放在 PPO 初始化与优化之外，新观察只编码一次，缓存特征供多轮 PPO 更新复用；超时终止观察也执行相同转换。PPO 为 FP32。机器人自身状态按原协议归一化，物体几何仅用于训练奖励。投影与 actor/critic 从零学习，没有 LIBERO 示范动作或行为克隆。

'''
    section += (f"编码器固定 revision `{spec['revision']}`，加载的视觉模块共 {spec['frozen_parameter_count']:,} 个冻结参数，"
                f"PPO 共 {spec['trainable_policy_parameter_count']:,} 个可训练参数。"
                "冻结参数计数包含官方未用于本次 patch 读出的池化头。"
                f"正式运行提交为 `{campaign['project_commit'][:7]}`。"
                "这是完整视觉表示方案的比较，不能将结果单独归因于预训练或模型大小。\n\n")
    section += '''### 15.2 固定预算最终结果

| Seed | 从零 NatureCNN 最终成功率 | 冻结 SigLIP 最终成功率 | SigLIP 训练原生成功 / 完整回合 |
|---|---:|---:|---:|
'''
    for old, new in zip(control['seeds'], summary['seeds']):
        if old['seed'] != new['seed']:
            raise ValueError('Unpaired visual report seeds')
        section += (f"| {new['seed']} | {old['success_rate']:.0%} | {new['success_rate']:.0%} | "
                    f"{new['training_successes']:,}/{new['training_episodes']:,} |\n")
    section += (f"\n最终成功率均值为 **{100*summary['mean_success_rate']:.1f}% ± "
                f"{100*summary['sample_std_success_rate']:.1f} 个百分点**；"
                f"相对配对 CNN 对照的平均差为 {comparison['mean_difference_pp']:.1f} 个百分点。"
                "误差为三个独立训练 seed 的样本标准差，不是置信区间。主成绩固定取最终模型，不能用中间峰值替代。\n\n")
    section += (f"三 seed 训练原生成功合计 **{sum(r['training_successes'] for r in summary['seeds']):,} / "
                f"{sum(r['training_episodes'] for r in summary['seeds']):,} 个完整回合**。\n\n")
    if summary['stable_pass']:
        section += '本组达到预定稳定标准：最终均值至少 80%，最差 seed 至少 60%。这支持将当前方案推进到下一任务；结果仅适用于当前场景、初态及预算，不证明分布外或真实机器人泛化。\n\n'
    elif summary['observed_feasible']:
        section += '至少一个预定验证检查点达到 80%，但最终组未达到跨 seed 稳定标准。下一轮应先定位不稳定原因，不能按峰值宣布任务已经解决。\n\n'
    else:
        section += '没有预定验证检查点达到 80% 的可行性门槛，最终组也未达到稳定标准。本候选没有跨过放碗边界；这不能推导出所有预训练视觉表示均无效。\n\n'
    for row in comparison['seeds']:
        trial = row['treatment']
        if trial['training_successes']:
            section += (f"Seed {row['seed']} 在第 {trial['first_native_success_step']:,} 个环境转移首次出现训练原生成功，"
                        f"全程共 {trial['training_successes']} 次。偶发训练命中没有转化为最终验证能力；"
                        "原训练过程没有逐回合录像，不能将最终权重的事后采样回放冒充该成功回合的视频。\n\n")
    section += '''![冻结视觉与从零 CNN 的配对曲线](results/siglip/final/comparison/paired_curves.png)

### 15.3 全 seed 行为诊断

两个方案各覆盖三 seed、十个验证初态。确定性回放匹配最终原生评估；采样回放使用固定动作 RNG。双指接触不等于持续安全夹持，目标中心高度不替代原生 In 成功谓词。

| 方案与动作方式 | 回合数 | 原生成功 | 曾双指接触 | 抬升 >2 cm | 曾达目标中心高度 | 同时接触并达该高度 |
|---|---:|---:|---:|---:|---:|---:|
'''
    for key, label in [('control_deterministic', 'CNN / 确定性'),
                       ('treatment_deterministic', 'SigLIP / 确定性'),
                       ('control_sampled', 'CNN / 采样'), ('treatment_sampled', 'SigLIP / 采样')]:
        row = behavior[key]['totals']
        section += f'| {label} | ' + ' | '.join(str(row[k]) for k in
            ('episodes', 'success', 'ever_grasp', 'lift_above_2cm', 'ever_target_height', 'contact_at_target_height')) + ' |\n'
    section += '''
这些是最终模型的事后回放，不是原训练轨迹。行为指标用于解释接触、抬升和搬运的缺口，不能代替任务成功。逐 seed 计数、持续接触与轨迹来源见[行为汇总](results/siglip/final/behavior_summary.json)。

### 15.4 复现、视频与后续迭代

固定 seed 701、初态 30–32 的 15 段原始录像覆盖最终确定性、100,352 步早期与 501,760 步中期的确定性和采样动作。另有四段对照、阶段与动作方式 demo。全部 seed 的模型和归一化统计都保留，不用预选视频代替全组验证。

'''
    section += (f"本组 {backup['files']:,} 文件、{backup['bytes']:,} 字节完成两机 SHA256 核对；"
                "研究累计 258 段原始回放与 26 段 demo。视频与模型保存在 outputs，不上传 Git。"
                "[备份核验](results/siglip/final/backup_verified.json)、[录像索引](results/siglip/final/video_inventory.json)"
                "和[demo 索引](results/siglip/final/demo_index.json)保留来源。\n\n")
    section += '''PPO checkpoint 不包含外置视觉编码器。复现必须同时准备[固定资产 manifest](results/siglip/preflight/assets.json)中的模型与预处理文件，以及[隔离依赖锁定](../requirements-siglip-5090-lock.txt)。资产已在两机核对哈希；不得静默改用模型仓库最新 revision。

本轮只检验 84×84 原图、224 预处理、BF16 冻结编码和 2×2 读出的组合。分辨率、空间读出、微调、记忆、探索及动作时序都仍是可独立记录的后续候选。下一步根据最终成功和行为证据选择；更多参数或更高 GPU 利用率本身不是研究改进。

'''
    actions = json.loads((base / 'action_continuity.json').read_text())
    for name in ('control', 'treatment'):
        for mode in ('deterministic', 'sampled'):
            if actions[f'{name}_{mode}']['model_sha256'] != behavior[f'{name}_{mode}']['model_sha256']:
                raise ValueError('Action diagnostics use different final models')
    section += '''### 15.5 后续候选：探索动作的时间连续性

对相同最终模型的全部固定回放补充动作诊断。下表按回合先求指标，再对 30 回合平均；无接触回合也计入最长接触均值。动作变化是前六维归一化、裁剪后命令的相邻步平均绝对差，不是物理加加速度；夹爪变号不包含任一端恰好为零的相邻对。

| 方案与方式 | 最长双指接触步数均值 | 臂命令相邻变化 | 夹爪命令变号比例 |
|---|---:|---:|---:|
'''
    for key,label in [('control_deterministic','CNN / 确定性'),('control_sampled','CNN / 采样'),
                      ('treatment_deterministic','SigLIP / 确定性'),('treatment_sampled','SigLIP / 采样')]:
        row = actions[key]['mean_over_episodes']
        section += (f"| {label} | {row['max_contact_streak_steps']:.2f} | "
                    f"{row['mean_arm_action_delta_l1_per_axis']:.3f} | {row['gripper_sign_flip_fraction']:.1%} |\n")
    section += '''
采样后的命令变化更大是预期现象，两种回放也会进入不同物理状态，因此这不是探索噪声导致失败的因果证明。确定性回放同样失败，视觉定位、反馈和时序仍可能共同限制学习。完整模型与轨迹哈希见[动作诊断](results/siglip/final/action_continuity.json)。

下一候选回到方法 5 的 CNN 与原 reach/place 奖励，优先工程检查 gSDE 探索。[原论文](https://arxiv.org/abs/2005.05719)通过状态相关噪声和周期性重采样研究连续动作探索；[SB3 2.4.1 PPO 文档](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)提供对应配置。它改变的是探索分布及时间相关性，不是把已有动作简单重复多次。

正式运行前须核对初始实际动作方差、裁剪饱和、噪声刷新频率、冻结 log-prob 重算及保存重载。gSDE 的 log_std 是潜在特征到动作的矩阵，不能把其元素均值当作与原高斯动作 std 等价的指标。若初始化尺度也改变，应披露为完整探索方案对照。采样回放须显式实现固定 RNG 和噪声刷新；最终确定性原生验证标准保持不变。当前只是下一工程候选，尚无方法 8 正式成绩。

'''
    return text.replace('## 参考资料', section + '## 参考资料', 1)
