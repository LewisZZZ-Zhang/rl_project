"""Append native camera resolution results only after the complete archive exists."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load_final_evidence():
    """Validate archived camera-resolution outcomes, controls, behavior, and timing, or return None before the final summary exists."""
    base = ROOT/'doc/results/siglip_resolution/final'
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
    control_path = ROOT/'doc/results/siglip/final/audit/summary.json'
    control = json.loads(control_path.read_text())
    if (config != json.loads((ROOT/'configs/native-5090/siglip-resolution/formal.json').read_text())
            or config['engineering_smoke'] or config['experiment']!='bowl_native224_siglip_target_kl_v1'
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
        raise ValueError('Native resolution report requires complete final matched evidence and verified backups')
    for name,group in [('control',control),('treatment',summary)]:
        hashes = {str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in group['seeds']}
        for mode in ('deterministic','sampled'):
            key = f'{name}_{mode}'
            if (behavior[key]['model_sha256']!=hashes or actions[key]['model_sha256']!=hashes
                    or behavior[key]['totals']['episodes']!=30 or len(actions[key]['episodes'])!=30):
                raise ValueError('Behavior evidence must cover all final models and states')
    expected = {(seed,state) for seed in config['seeds'] for state in config['eval_state_ids']}
    for name,group in [('control',control),('treatment',summary)]:
        if [r['seed'] for r in group['seeds']] != config['seeds']:
            raise ValueError('Control seeds differ')
        for mode in ('deterministic','sampled'):
            key = f'{name}_{mode}'
            for record in (behavior[key],actions[key]):
                seen = [(r['seed'],r['initial_state_id']) for r in record['episodes']]
                if set(seen)!=expected or len(seen)!=len(expected):
                    raise ValueError('Missing or duplicate diagnostic states')
            if behavior[key]['action_mode']!=mode:
                raise ValueError('Mislabeled action mode')
            if actions[key]['summary_sha256']!=behavior[key]['source_sha256']['summary.json']:
                raise ValueError('Action and behavior summaries differ')
        for row in group['seeds']:
            successes = sum(r['success'] for r in behavior[f'{name}_deterministic']['episodes'] if r['seed']==row['seed'])
            if successes/len(config['eval_state_ids'])!=row['success_rate']:
                raise ValueError('Final deterministic diagnosis disagrees with primary score')
    if config['ppo_parameters']!=control['config']['ppo_parameters']:
        raise ValueError('Resolution comparison must keep PPO parameters')
    timing = {}
    with zipfile.ZipFile(base/'comparison/optimizer_evidence.zip') as archive:
        hashes = json.loads(archive.read('sha256.json'))
        for name,digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:
                raise ValueError('Optimizer evidence archive changed')
        for seed in config['seeds']:
            timing[seed] = {}
            for group in ('control','treatment'):
                name=f'{group}/seed{seed}/progress.csv'
                if name not in hashes:
                    raise ValueError('Unverified timing source')
                rows=list(csv.DictReader(io.StringIO(archive.read(name).decode())))
                timed=[r for r in rows if r.get('time/total_timesteps') and r.get('time/time_elapsed')]
                last=timed[-1]
                steps,seconds=int(last['time/total_timesteps']),float(last['time/time_elapsed'])
                if steps!=config['steps'] or seconds<=0:
                    raise ValueError('Incomplete final timing coverage')
                timing[seed][group]=dict(steps=steps,seconds=seconds,fps=steps/seconds)
    return dict(base=base,summary=summary,control=control,campaign=campaign,comparison=comparison,
                backup=backup,behavior=behavior,actions=actions,timing=timing)


def conclusion(summary):
    """Describe final resolution-study stability separately from intermediate feasibility or failure."""
    if summary['stable_pass']:
        return '原生 224 SigLIP 达到最终跨 seed 稳定标准，支持继续推进任务难度。'
    if summary['observed_feasible']:
        return '原生 224 SigLIP 出现预定可行检查点，但最终组尚未稳定通过。'
    return '原生 224 SigLIP 未跨过放碗边界；当前结果不支持仅提高相机分辨率就能解决任务。'


def append_siglip_resolution_results(text):
    """Update report accounting and insert the completed native-resolution comparison and available motion diagnostics."""
    data = load_final_evidence()
    if data is None:
        return text
    summary,control,comparison = data['summary'],data['control'],data['comparison']
    backup,behavior,actions = data['backup'],data['behavior'],data['actions']
    text = text.replace('累计 **68 次研究训练、42,100,736 个训练转移**。',
                        '再加入方法 10 三次原生分辨率对照，累计 **71 次研究训练、45,111,296 个训练转移**。')
    text = text.replace('全部研究现有 288 段原始回放和 34 段并排 demo；',
                        '全部研究现有 303 段原始回放和 38 段并排 demo；')
    text = text.replace('第 17 节报告 tanh 动作映射对照。',
                        '第 17 节报告 tanh 动作映射对照，第 18 节报告 SigLIP 原生相机分辨率对照。')
    text = text.replace('方法 7 采用冻结预训练视觉编码器，其余视觉组从零训练。',
                        '方法 7、10 采用冻结预训练视觉编码器，其余视觉组从零训练。')
    text = text.replace('第 15 节使用冻结预训练视觉编码器，其余视觉从零训练',
                        '第 15、18 节使用冻结预训练视觉编码器，其余视觉从零训练')
    section = '''## 18. 方法 10：SigLIP 原生相机分辨率对照

### 18.1 控制变量与工程依据

直接对照方法 7 已完成的冻结 SigLIP 三 seed。原组从 MuJoCo 获取双路 84×84 图像，再按官方处理放大到 224×224；新组直接渲染双路 224×224。编码器实际输入尺寸在两组中相同，均为 224×224。摄像机视角、机器人自身 8 维状态、reach/place v1 奖励、target_kl=0.02、PPO 显式参数与预算保持一致。

两组共享同一模型 revision 和冻结权重，均为 BF16、固定八图像编码批次，196 个 patch 经 2×2 空间池化后每相机 3,072 维，再独立投影到 128 维。两相机与状态组成 264 维策略输入；actor/critic 各两层 64 单元，输出 7 维动作与状态价值。92,884,224 个视觉参数冻结，829,455 个 PPO 参数从零学习；不引入示范、行为克隆或续训。

32 个配对训练观察点上，两个渲染版本的模拟状态、八维状态及原生信息一致；固定动作后的奖励和终止信息也一致。原生高分辨率改变视觉采样，不改变物理几何。固定批次特征编码、超时终止观察、概率重算与保存重载均通过工程核验。真实 LIBERO 三工程 seed 各 2,048 步的两次确定性和两次固定 RNG 采样轨迹一致，冻结权重未变。工程结果仅用于排除接线错误，不计入研究成绩。

| 原生 84×84（对照） | 原生 224×224（新组） |
|---|---|
| <img src="results/siglip_resolution/preflight/agentview_native_84.png" alt="相同物理状态的 84 图像" width="224"> | <img src="results/siglip_resolution/preflight/agentview_native_224.png" alt="相同物理状态的 224 图像" width="224"> |

上图是工程配对观察，不是成功案例；统一显示尺寸，左图放大不增加原始细节。像素细节变化不能替代任务能力验证；编码器容量和读出方式未变。两个分辨率仍可能分别限制定位精度，单个场景也不能说明所有视觉任务的结论。

### 18.2 固定预算最终成绩

'''
    section += (f"正式组从干净提交 `{data['campaign']['project_commit'][:7]}` 启动，"
                "seed 701–703 各运行 1,003,520 步、四环境，最终验证覆盖初态 30–39。\n\n")
    section += '''| Seed | 84 原图 → 224 成功率 | 原生 224 成功率 | 原生 224 训练成功 / 完整回合 |
|---|---:|---:|---:|
'''
    for old,new in zip(control['seeds'],summary['seeds']):
        section += (f"| {new['seed']} | {old['success_rate']:.0%} | {new['success_rate']:.0%} | "
                    f"{new['training_successes']:,}/{new['training_episodes']:,} |\n")
    section += (f"\n最终均值 **{100*summary['mean_success_rate']:.1f}% ± {100*summary['sample_std_success_rate']:.1f} 个百分点**；"
                f"与配对对照的平均差为 {comparison['mean_difference_pp']:.1f} 个百分点。误差为三个训练 seed 的样本标准差，非置信区间。\n\n")
    section += conclusion(summary)+' 最终模型是主成绩，采样命中和中途峰值不能替代。\n\n'
    for row in comparison['seeds']:
        trial=row['treatment']
        if trial['training_successes']:
            section += (f"Seed {row['seed']} 首次训练原生成功出现在第 {trial['first_native_success_step']:,} 个转移，"
                        f"全程共 {trial['training_successes']} 次；未形成最终验证能力。"
                        "原训练未逐回合录像，事后模型回放不能冒充该次成功轨迹。\n\n")
    section += '''![SigLIP 原生相机分辨率的配对曲线](results/siglip_resolution/final/comparison/paired_curves.png)

| Seed | 对照末 100 次更新 KL 中位数 | 原生 224 KL 中位数 | 对照末次动作 std | 原生 224 末次动作 std |
|---|---:|---:|---:|---:|
'''
    for row in comparison['seeds']:
        old,new = row['control'],row['treatment']
        section += (f"| {row['seed']} | {old['median_last_100_approx_kl']:.5f} | {new['median_last_100_approx_kl']:.5f} | "
                    f"{old['last_logged_action_std']:.3f} | {new['last_logged_action_std']:.3f} |\n")
    section += '''
这些是训练日志诊断；target_kl 为提前停止条件，不能保证每次更新的 KL 小于 0.02。动作 std 为裁剪前高斯参数，不是执行动作的实际标准差。访问的状态不同，不能单独用价值损失或 KL 的跨组差异证明更好的感知。

| Seed | 对照累计日志分钟 | 原生 224 累计日志分钟 | 对照转移/秒 | 原生 224 转移/秒 |
|---|---:|---:|---:|---:|
'''
    for seed,row in data['timing'].items():
        old,new=row['control'],row['treatment']
        section += (f"| {seed} | {old['seconds']/60:.1f} | {new['seconds']/60:.1f} | "
                    f"{old['fps']:.1f} | {new['fps']:.1f} |\n")
    section += '''
计时取各 seed 最后一个带有完整预算步数的训练日志行，包含采样和期间验证，不等于整个 campaign 的墙钟时间，也不包含后续独立诊断、录像和备份。两组均三个 seed 并行、每 seed 四环境；组间是顺序运行，未做随机化微基准，不能将速度差全归因于分辨率。编码器两组都处理 224×224 图像，原生像素数增加不会等比例增加编码器计算量。

### 18.3 最终模型的行为与动作

全部 seed × 十个验证初态，分别进行确定性与固定 RNG 的采样回放。以下为事后诊断，不能冒充原训练中偶发成功的录像。

| 方案与方式 | 回合数 | 原生成功 | 曾双指接触 | 抬升 >2 cm | 曾达目标中心高度 | 同时接触并达该高度 |
|---|---:|---:|---:|---:|---:|---:|
'''
    labels = [('control_deterministic','84 / 确定性'),('treatment_deterministic','224 / 确定性'),
              ('control_sampled','84 / 采样'),('treatment_sampled','224 / 采样')]
    for key,label in labels:
        row=behavior[key]['totals']
        section += f'| {label} | '+' | '.join(str(row[k]) for k in
            ('episodes','success','ever_grasp','lift_above_2cm','ever_target_height','contact_at_target_height'))+' |\n'
    section += '''
| 方案与方式 | 最长双指接触步数均值 | 臂命令相邻变化 | 夹爪命令变号比例 | 执行动作饱和比例 |
|---|---:|---:|---:|---:|
'''
    for key,label in labels:
        row=actions[key]['mean_over_episodes']
        section += (f"| {label} | {row['max_contact_streak_steps']:.2f} | {row['mean_arm_action_delta_l1_per_axis']:.3f} | "
                    f"{row['gripper_sign_flip_fraction']:.1%} | {row['action_saturation_fraction']:.1%} |\n")
    section += '''
按回合平均，保留无接触回合；命令相邻差不是物理加加速度。双指接触不保证持续夹持，目标中心高度不替代原生 In 谓词。任务初态抽屉已打开，当前难点是抓取、搬运和放置。

### 18.4 视频、备份与解释范围

保留三个 seed 的全部最终模型与归一化，以及 100,352 和 501,760 步的中间模型。固定 seed 701、初态 30–32 的 15 段原始回放与四段 demo 展示阶段、动作方式和分辨率对照；视频选例不替代全 seed 成绩。展示视频的渲染尺寸与策略实际输入尺寸分开记录。

'''
    section += (f"本组 {backup['files']:,} 文件、{backup['bytes']:,} 字节完成两机 SHA256 核验。"
                "研究累计 303 段原始视频和 38 段 demo；视频与模型保存在忽略的 outputs，不上传 Git。"
                "[备份核验](results/siglip_resolution/final/backup_verified.json)、"
                "[行为汇总](results/siglip_resolution/final/behavior_summary.json)、"
                "[动作汇总](results/siglip_resolution/final/action_continuity.json)与"
                "[demo 索引](results/siglip_resolution/final/demo_index.json)保留来源。\n\n")
    section += '''复现仍需方法 7 的外置冻结编码器和预处理资产，PPO checkpoint 本身不包含这些权重。后续按任务成功与接触/抬升证据选择迭代：分辨率对照不能排除空间读出、奖励、记忆或探索的限制。任何新方案另列条件、固定预算并保留失败结果，不用事后挑选的成功片段替代验证。

'''
    neutral_path=ROOT/'doc/results/bowl_drawer_motion/zero_command/summary.json'
    if neutral_path.exists():
        neutral=json.loads(neutral_path.read_text())
        verified=json.loads(neutral_path.with_name('backup_verified.json').read_text())
        episodes=neutral['episodes']
        if (not neutral['engineering_only'] or not neutral['repeat_exact'] or not verified['verified_sha256']
                or len(episodes)!=20 or {(r['repeat'],r['initial_state_id']) for r in episodes}
                   !={(repeat,state) for repeat in range(2) for state in range(30,40)}):
            raise ValueError('Incomplete zero-command engineering evidence')
        motion=max(abs(r['final_minus_initial_qpos']) for r in episodes)
        drift=max(r['max_eef_displacement_m'] for r in episodes)
        section += '''### 18.5 事后检查：抽屉为何移动

原生目标区随抽屉移动。归档轨迹中，方法 7 和方法 10 的确定性回放分别有 25/30、23/30 回合在结束时向关闭方向移动超过 5 cm；末期达到 LIBERO Close 阈值的分别为 10/30、9/30。这项位移使用 step 1 作为基准，因为旧轨迹的 reset 记录没有关节位置。它是事后行为统计，不增加新的任务成功条件。

正式训练结束后，用相同验证初态 30–39、原环境重置及 250 步预算，运行两个独立环境实例，全部七维动作设为零。重复轨迹逐字节一致；这不是新的策略训练，工程录像不计入研究视频总数。

'''
        section += (f"两次重复覆盖十个唯一初态，末期抽屉相对 reset 的最大绝对位移为 {motion:.6g} m；"
                    f"末端全程最大漂移为 {1000*drift:.2f} mm。"
                    "零命令仍经过主动控制器，不等于零力矩、移除机器人或固定世界位姿。"
                    "在这些初态与条件下，观察不到与策略回放同量级的抽屉关闭运动；"
                    "尚不能据此确定具体碰撞机制或证明维持开放就能成功，夹持和抬升仍有独立缺口。\n\n"
                    "[完整零命令工程证据](results/bowl_drawer_motion/zero_command/summary.json)、"
                    "[两机备份核验](results/bowl_drawer_motion/zero_command/backup_verified.json)和"
                    "[既有策略抽屉运动汇总](results/bowl_drawer_motion/summary.csv)保留来源。\n\n")
    return text.replace('## 参考资料',section+'## 参考资料',1)
