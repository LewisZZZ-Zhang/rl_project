"""Append edge-grasp pose reward results only after the complete archive exists."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load_final_evidence():
    """Validate archived grasp-pose outcomes, controls, behavior, and timing, or return None before the final summary exists."""
    base = ROOT/'doc/results/grasp_pose/final'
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
    control_path = ROOT/'doc/results/grasp_clearance/final/audit/summary.json'
    control = json.loads(control_path.read_text())
    if (config != json.loads((ROOT/'configs/native-5090/grasp-pose/formal.json').read_text())
            or config['engineering_smoke'] or config['experiment']!='bowl_edge_grasp_pose_target_kl_v1'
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
        raise ValueError('Edge-grasp pose report requires complete final matched evidence and verified backups')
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
        raise ValueError('Reward comparison must keep PPO parameters')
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


def geometry_evidence():
    """Validate repeated training-state grasp-geometry trials and return per-variant outcome counts."""
    base=ROOT/'doc/results/bowl_grasp_geometry/transfer'
    summaries=json.loads((base/'summaries.json').read_text())
    backup=json.loads((base/'backup_verified.json').read_text())
    data=summaries['.'];protocol=data['protocol'];episodes=data['episodes']
    if (not protocol['engineering_only'] or protocol['learned_policy'] or protocol['training_steps']!=0
            or protocol['initial_state_split']!='train' or protocol['initial_state_ids']!=list(range(30))
            or not data['all_repeats_exact'] or len(episodes)!=120
            or {(r['label'],r['initial_state_id'],r['repeat']) for r in episodes}
               !={(label,state,repeat) for label in ('center','edge') for state in range(30) for repeat in (0,1)}
            or backup['archive_sha256']!=hashlib.sha256((base/'evidence.zip').read_bytes()).hexdigest()):
        raise ValueError('Incomplete scripted geometry evidence')
    with zipfile.ZipFile(base/'evidence.zip') as archive:
        hashes=json.loads(archive.read('sha256.json'))
        for name,digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:
                raise ValueError('Geometry evidence changed')
        if json.loads(archive.read('summary.json'))!=data:
            raise ValueError('Geometry summary differs from archived source')
        for label in ('center','edge'):
            for state in range(30):
                first=f'{label}_state{state}_repeat0_trajectory.json'
                second=f'{label}_state{state}_repeat1_trajectory.json'
                if archive.read(first)!=archive.read(second):
                    raise ValueError('Geometry repeat mismatch')
    counts={}
    for label in ('center','edge'):
        rows=[r for r in episodes if r['label']==label and r['repeat']==0]
        counts[label]=dict(episodes=len(rows),held=sum(r['continuous_hold'] for r in rows),
            added_held=sum(r['continuous_hold'] for r in rows if r['initial_state_id']>=4),
            task_success=sum(r['success'] for r in rows))
    return counts


def conclusion(summary):
    """Describe final grasp-pose stability separately from intermediate feasibility or failure."""
    if summary['stable_pass']:
        return '碗边抓取位姿奖励达到最终跨 seed 稳定标准，支持继续推进任务难度。'
    if summary['observed_feasible']:
        return '碗边抓取位姿奖励出现预定可行检查点，但最终组尚未稳定通过。'
    return '碗边抓取位姿奖励未跨过放碗边界；可执行的脚本抓取没有自动转化为 PPO 放置能力。'


def append_grasp_pose_results(text):
    """Update report accounting and insert the validated grasp-pose results with their engineering context."""
    data=load_final_evidence()
    if data is None:return text
    summary,control,comparison=data['summary'],data['control'],data['comparison']
    backup,behavior,actions=data['backup'],data['behavior'],data['actions']
    scope=backup.get('storage_scope')
    if scope not in ('single_host','two_hosts'):
        raise ValueError('Explicit storage scope required for new grasp-pose results')
    storage_note=('5090 服务器内 SHA256 完整性校验；未建立独立第二份副本'
                  if scope=='single_host' else '两机 SHA256 校验')
    geometry=geometry_evidence()
    text=text.replace('累计 **71 次研究训练、45,111,296 个训练转移**。',
                      '再加入方法 11 三次抓取位姿奖励对照，累计 **74 次研究训练、48,121,856 个训练转移**。')
    text=text.replace('全部研究现有 303 段原始回放和 38 段并排 demo；',
                      '全部研究现有 318 段原始回放和 42 段并排 demo；')
    text=text.replace('第 18 节报告 SigLIP 原生相机分辨率对照。',
                      '第 18 节报告 SigLIP 原生相机分辨率对照，第 19 节报告抓取位姿奖励对照。')
    section='''## 19. 方法 11：碗边抓取位姿奖励

### 19.1 工程依据与研究假设

此前六种放碗方案的最终策略在确定性回放中长期向下发送命令，故不能只用随机探索噪声解释失败。精确动作重放发现手掌可能被柜体阻挡；固定脚本改变朝向后，中央闭合仍可空抓。奖励使用的 bowl body_xpos 是接近碗底的物体坐标原点，并非质心、碗沿或理想夹取点。旧文中的“碗体中心”均指这个物体参考点，旧实现和分数未改动。

脚本先在四个训练初态探索朝向和位置，再固定中央与正 x 碗边两个位置，在全部 30 个训练初态上比较。动作由仿真位置生成，两个独立环境重复；没有验证集参数选择，也没有放置阶段。持续保持定义为最后 50 步始终双指接触且碗参考点高于初始位置 10 cm。

| 固定脚本位置 | 唯一训练初态 | 持续夹持抬升 | 其中新增 26 初态 | 完整任务成功 |
|---|---:|---:|---:|---:|
'''
    for key,label in [('center','中央'),('edge','正 x 碗边')]:
        row=geometry[key]
        section+=f"| {label} | {row['episodes']} | {row['held']} | {row['added_held']}/26 | {row['task_success']} |\n"
    section+='''
两次重复不当作 60 个独立初态。脚本证据只支持该抓取位置可执行，不代表 PPO 已学会，更不代表完成放置。初态 28 的失败及全部轨迹保留于[训练初态扩展证据](results/bowl_grasp_geometry/transfer/summaries.json)。

### 19.2 冻结干预与最终原生成功

直接对照方法 6，仅替换其权重 0.20 的接近项。新抓取目标为碗坐标原点加世界坐标偏移 (0.04, 0, 0.015) m；接近得分乘以朝向对齐度 a=(1+max cos θ)/2。目标为向下姿态 diag(1,−1,−1)，允许两指对称的 π 旋转。该规范姿态与工程脚本初态相对朝向最大相差 4.58°，不能声称两者动作完全相同。

Φ = 0.20 × [1−tanh(d_pose/0.18)] × a + 0.25 × g + 0.25 × g × h + 0.30 × place − 1。

接触 g、目标净空 h、放置 place 与方法 6 完全相同；奖励仍为 native + 0.99 Φ(next) − Φ(current)，成功终止和超时处理不变。两路 84×84 NatureCNN、8 维自身状态、997,711 个可训练参数、PPO、KL=0.02、四环境、三 seed 各 1,003,520 步均保持一致。物体几何仅用于训练奖励，策略输入不增加物体真值，也不使用脚本动作模仿学习。

| Seed | 方法 6 原点接近 | 方法 11 抓取位姿 | 新组训练成功 / 完整回合 | 新组最终目标距离 / m |
|---|---:|---:|---:|---:|
'''
    for old,new in zip(control['seeds'],summary['seeds']):
        if old['seed']!=new['seed']:raise ValueError('Unpaired reward seeds')
        section+=(f"| {new['seed']} | {old['success_rate']:.0%} | {new['success_rate']:.0%} | "
                  f"{new['training_successes']:,}/{new['training_episodes']:,} | {new['mean_goal_gap']:.4f} |\n")
    section+=(f"\n最终均值 **{100*summary['mean_success_rate']:.1f}% ± {100*summary['sample_std_success_rate']:.1f} 个百分点**，"
              f"配对 seed 平均差 {comparison['mean_difference_pp']:.1f} 个百分点。误差为三个训练 seed 的样本标准差。"
              +conclusion(summary)+' 固定预算最终模型为主成绩，偶发训练命中和中途峰值另行保留。\n\n')
    section+='''![抓取位姿奖励配对学习与优化曲线](results/grasp_pose/final/comparison/paired_curves.png)

该干预同时改变接近位置与朝向引导，不能单独归因于其中一项。世界坐标偏移针对当前布局，未证明不同物体朝向、场景或真实机器人的泛化。最终验证使用未改变的原生 In 谓词，工程抓取条件不替代任务成功。

### 19.3 最终模型行为与动作连续性

以下覆盖两个方案的全部三 seed、十个验证初态。确定性回放匹配主成绩；固定 RNG 采样作为独立诊断。高度使用碗坐标原点，接触不保证安全持握。

| 方案与方式 | 回合 | 原生成功 | 曾双指接触 | 抬升 >2 cm | 达目标参考高度 | 同时接触并达高度 |
|---|---:|---:|---:|---:|---:|---:|
'''
    labels=[('control_deterministic','原点 / 确定性'),('treatment_deterministic','位姿 / 确定性'),
            ('control_sampled','原点 / 采样'),('treatment_sampled','位姿 / 采样')]
    for key,label in labels:
        row=behavior[key]['totals']
        section+=f'| {label} | '+' | '.join(str(row[k]) for k in
            ('episodes','success','ever_grasp','lift_above_2cm','ever_target_height','contact_at_target_height'))+' |\n'
    section+='''
| 方案与方式 | 最长双指接触步数均值 | 臂命令相邻变化 | 夹爪变号比例 | 命令饱和比例 |
|---|---:|---:|---:|---:|
'''
    for key,label in labels:
        row=actions[key]['mean_over_episodes']
        section+=(f"| {label} | {row['max_contact_streak_steps']:.2f} | {row['mean_arm_action_delta_l1_per_axis']:.3f} | "
                  f"{row['gripper_sign_flip_fraction']:.1%} | {row['action_saturation_fraction']:.1%} |\n")
    section+='''
以上按回合平均，保留没有接触的回合。命令变化不是末端加速度，事后采样回放不是原训练成功回合的录像。机制判断须结合阶段视频与完整轨迹，不能由单个聚合统计确定。

### 19.4 预算、视频与完整性

正式运行从干净提交 51d9f5f 启动，三次工程短测另列。保留全部 seed 的最终模型及归一化，以及 100,352/501,760 步中间模型。固定 seed 701、初态 30–32 的 15 段原始视频与四段 demo 用于奖励方案对照、早中末期表现及确定性/采样探索比较；选例不替代跨 seed 统计。

| Seed | 方法 6 累计日志分钟 | 方法 11 累计日志分钟 | 方法 6 转移/秒 | 方法 11 转移/秒 |
|---|---:|---:|---:|---:|
'''
    for seed,times in data['timing'].items():
        a,b=times['control'],times['treatment']
        section+=f"| {seed} | {a['seconds']/60:.1f} | {b['seconds']/60:.1f} | {a['fps']:.1f} | {b['fps']:.1f} |\n"
    section+=(f"\n本组 {backup['files']:,} 文件、{backup['bytes']:,} 字节完成{storage_note}。"
              '累计 318 段原始研究回放和 42 段 demo；抓取脚本与 PPO 短测视频单独保存，不计入正式数量。'
              '计时来自完整预算日志行，包含期间评估，不包含后续独立诊断与备份；顺序运行不等于随机化吞吐基准。\n\n'
              '[备份核验](results/grasp_pose/final/backup_verified.json)、'
              '[视频索引](results/grasp_pose/final/video_inventory.json)、'
              '[demo 索引](results/grasp_pose/final/demo_index.json)、'
              '[行为比较](results/grasp_pose/final/behavior_summary.json)与'
              '[动作统计](results/grasp_pose/final/action_continuity.json)保留证据来源。'
              '后续按原生成功、夹持、抬升与放置阶段证据选择迭代，保留所有负结果。\n\n')
    section += full_placement_engineering_section()
    return text.replace('## 参考资料',section+'## 参考资料',1)


def full_placement_engineering_section():
    """Validate scripted-placement diagnostics and format their engineering-only report section."""
    base=ROOT/'doc/results/bowl_grasp_geometry/full_placement'
    if not (base/'summary.json').exists():
        return ''
    data=json.loads((base/'summary.json').read_text())
    verification=json.loads((base/'verification.json').read_text())
    protocol=data['protocol']
    if (not protocol['engineering_only'] or protocol['learned_policy'] or protocol['training_steps']!=0
            or protocol['initial_state_split']!='train' or protocol['initial_state_ids']!=[0,1,2,3]
            or protocol['project_dirty'] or protocol['horizon']!=250
            or not data['all_repeats_exact'] or len(data['episodes'])!=8
            or verification['archive_sha256']!=hashlib.sha256((base/'evidence.zip').read_bytes()).hexdigest()
            or verification['storage_scope']!='single_host' or verification['independent_second_copy']):
        raise ValueError('Incomplete full-placement engineering evidence')
    with zipfile.ZipFile(base/'evidence.zip') as archive:
        hashes=json.loads(archive.read('sha256.json'))
        for name,digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:
                raise ValueError('Full-placement evidence changed')
        if json.loads(archive.read('summary.json'))!=data:
            raise ValueError('Full-placement summary differs from archived source')
        for state in range(4):
            if archive.read(f'state{state}_repeat0_trajectory.json')!=archive.read(f'state{state}_repeat1_trajectory.json'):
                raise ValueError('Full-placement independent repeat differs')
    rows=[r for r in data['episodes'] if r['repeat']==0]
    if [r['initial_state_id'] for r in rows]!=[0,1,2,3]:
        raise ValueError('Full-placement training state coverage differs')
    text='''### 19.5 完整脚本放置诊断：可达性与学习能力分开

方法 11 结束后，从干净提交 e52efb2d 运行固定脚本，仅使用此前四个发现训练初态 0–3。抓取前 100 步与原碗边探针逐项一致，之后提高抬升目标，再搬运、下降和尝试释放；总时限仍为 250 步，原生 In 成功终止不变。脚本使用物体真值，不属于 PPO 或正式验证成绩。

| 训练初态 | 原生成功 | 终止步 | 终止阶段 | 终止时双指接触 |
|---|---:|---:|---|---:|
'''
    for r in rows:
        text+=f"| {r['initial_state_id']} | {int(r['success'])} | {r['steps']} | {r['terminal_phase']} | {int(r['grasp_at_terminal'])} |\n"
    text+='''
四个初态全部触发原生成功，两个独立环境的完整轨迹逐字节一致；重复不当作八个独立初态。所有成功均发生在释放阶段之前，三个回合终止时仍有双指接触，因此没有验证稳定释放。结果说明这四个训练初态上存在可执行的任务路径，不能证明 PPO 已学会、全部训练初态可行或验证泛化。

四段工程视频为 218/219/219/221 帧，保存在服务器 outputs/bowl_grasp_geometry/full_placement_v1，不计入正式回放总数。20 文件、3,057,335 字节完成服务器内完整性核验，没有独立第二份副本。完整来源见[脚本结果](results/bowl_grasp_geometry/full_placement/summary.json)及[核验记录](results/bowl_grasp_geometry/full_placement/verification.json)。下一候选为课程初始化或示范预训练配对研究，仍须从原始验证初态报告最终能力；目前未启动新的正式方法。

'''
    extension=ROOT/'doc/results/bowl_grasp_geometry/full_placement_transfer'
    if (extension/'summary.json').exists():
        extended=json.loads((extension/'summary.json').read_text())
        checked=json.loads((extension/'verification.json').read_text())
        expected={(state,repeat) for state in range(30) for repeat in (0,1)}
        if (not extended['all_repeats_exact'] or len(extended['episodes'])!=60
                or {(r['initial_state_id'],r['repeat']) for r in extended['episodes']}!=expected
                or extended['protocol']['initial_state_ids']!=list(range(30))
                or extended['protocol']['initial_state_split']!='train'
                or checked['archive_sha256']!=hashlib.sha256((extension/'evidence.zip').read_bytes()).hexdigest()
                or not checked['discovery_trajectories_unchanged'] or checked['storage_scope']!='single_host'):
            raise ValueError('Incomplete fixed-controller training-state extension')
        with zipfile.ZipFile(extension/'evidence.zip') as archive:
            for name,digest in json.loads(archive.read('sha256.json')).items():
                if hashlib.sha256(archive.read(name)).hexdigest()!=digest:
                    raise ValueError('Extension archive content changed')
            if json.loads(archive.read('summary.json'))!=extended:
                raise ValueError('Extension summary differs from archive')
            for state in range(30):
                if archive.read(f'state{state}_repeat0_trajectory.json')!=archive.read(f'state{state}_repeat1_trajectory.json'):
                    raise ValueError('Extension repeat differs')
        unique=[r for r in extended['episodes'] if r['repeat']==0]
        successes=sum(r['success'] for r in unique)
        text+=(f"固定控制器随后扩展到全部训练初态：原生成功 **{successes}/30**，其中原四初态 "
               f"{sum(r['success'] for r in unique if r['initial_state_id']<4)}/4、新增初态 "
               f"{sum(r['success'] for r in unique if r['initial_state_id']>=4)}/26。60 条独立重复轨迹完全一致，"
               '原四初态的完整轨迹及全部初态抓取前 100 步与既有证据一致。唯一失败初态 28 没有双指抓取；'
               '26 次成功在释放前，三次在释放阶段，仍未检查成功后的稳定性。五段工程录像及全部失败保留，'
               '73 文件、17,929,399 字节在 5090 内校验。见[扩展证据](results/bowl_grasp_geometry/full_placement_transfer/summary.json)。'
               '下一轮优先检验课程初始化，最终评估仍从原始验证初态开始，不使用教师前缀。\n\n')
    return text
