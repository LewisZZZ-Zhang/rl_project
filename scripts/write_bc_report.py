"""Append formal BC/PPO results only from a complete, hash-checked archive."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FORMAL_COMMIT = '6c1ea645eaa8cd73b11d73f45f8f79b2be626fc7'


def sha(path):
    """Return the SHA256 hexadecimal digest of the artifact bytes at path."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    """Raise ValueError with the supplied message when the evidence condition is false."""
    if not condition:
        raise ValueError(reason)


def load_final_evidence(base=None):
    """Validate the complete BC/PPO archive, paired results, and optional post-hoc illustration, or return None if absent."""
    base = Path(base) if base is not None else ROOT/'doc/results/bc_initialization/final'
    if not base.exists(): return None
    hashes = json.loads((base/'archive_sha256.json').read_text())
    require(set(hashes) == {str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}-{'archive_sha256.json'},
            'Incomplete BC archive hash coverage')
    for name,digest in hashes.items():
        require(sha(base/name) == digest,'Changed BC archive: '+name)
    def read(name):
        """Decode a JSON artifact relative to the selected BC/PPO archive directory."""
        return json.loads((base/name).read_text())
    summary = read('audit/summary.json'); cfg = summary['config']; campaign = read('campaign_status.json')
    backup = read('backup_verified.json'); primary = read('comparison/comparison.json'); triple = read('bc_comparison/comparison.json')
    config_path = ROOT/'configs/native-5090/bc-initialization/formal.json'
    require(cfg == json.loads(config_path.read_text()) and not cfg['engineering_smoke'] and cfg['seeds'] == [701,702,703]
            and cfg['steps'] == 1003520 and cfg['horizon'] == 250 and cfg['bc_initialization']['gradient_steps'] == 10000
            and campaign['phase'] == 'complete' and campaign['active_pid'] is None
            and len(campaign['completed']) == 8 and all(r['exit_code'] == 0 for r in campaign['completed'])
            and campaign['project_commit'] == FORMAL_COMMIT and campaign['config_sha256'] == sha(config_path)
            and campaign['summary_sha256'] == sha(base/'audit/summary.json')
            and backup['verified_sha256'] and backup['storage_scope'] == 'single_host' and not backup['independent_second_copy']
            and backup['research_training_runs'] == 3 and backup['steps_per_seed'] == cfg['steps']
            and backup['raw_videos'] == 21 and backup['demos'] == 6
            and backup['supervised_initialization_phases'] == 3 and backup['supervised_updates_per_seed'] == 10000
            and backup['shared_demonstration_transitions'] == 6369 and backup['teacher_collection_physical_steps'] == 13238
            and [r['seed'] for r in summary['seeds']] == cfg['seeds'], 'Incomplete frozen BC formal evidence')
    for comparison in (primary,triple):
        require(comparison['treatment_summary_sha256'] == sha(base/'audit/summary.json')
                and comparison['control_summary_sha256'] == sha((ROOT/cfg['control_runs']).parent/'audit/summary.json')
                and [r['seed'] for r in comparison['seeds']] == cfg['seeds'], 'Unpaired BC comparison')
    diagnostics = {name:read(f'{name}.json') for name in ('bc_deterministic','bc_sampled','diagnosis_deterministic','diagnosis_sampled')}
    expected = {(s,i) for s in cfg['seeds'] for i in cfg['eval_state_ids']}
    for name,data in diagnostics.items():
        kind = 'bc' if name.startswith('bc_') else 'ppo'; mode = name.split('_',1)[1]
        models = {str(r['seed']):(r['bc_initialization']['bc_model_sha256'] if kind == 'bc' else r['checkpoint_sha256']['final_model.zip']) for r in summary['seeds']}
        require(data['config'] == cfg and data['action_mode'] == mode and data['model_sha256'] == models
                and len(data['episodes']) == 30 and {(r['seed'],r['initial_state_id']) for r in data['episodes']} == expected,
                'Missing BC/PPO diagnostic coverage')
    with zipfile.ZipFile(base/'audit/evidence.zip') as archive:
        digests = json.loads(archive.read('sha256.json'))
        require(set(archive.namelist()) == set(digests)|{'sha256.json'},'Audit hash coverage differs')
        for name,digest in digests.items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest,'Changed audit member')
        for row,pair,three in zip(summary['seeds'],primary['seeds'],triple['seeds']):
            seed = row['seed']; manifest = json.loads(archive.read(f'seed{seed}/manifest.json'))
            require(not manifest['project_dirty'] and manifest['project_commit'] == FORMAL_COMMIT
                    and manifest['config'] == cfg and row['steps'] == cfg['steps'] == row['actual_model_steps'], 'Wrong training source/budget')
            values = list(csv.DictReader(io.StringIO(archive.read(f'seed{seed}/validation.csv').decode())))
            last = max(int(r['evaluation']) for r in values); final = [r for r in values if int(r['evaluation']) == last]
            bc = list(csv.DictReader((base/f'seed{seed}/bc_validation.csv').open()))
            for group,step in ((final,cfg['steps']),(bc,0)):
                require(len(group) == 10 and {int(r['initial_state_id']) for r in group} == set(cfg['eval_state_ids'])
                        and all(int(r['step']) == step and float(r['return']) == float(r['success']) for r in group), 'Missing fixed-checkpoint native score')
            bc_score,ppo_score = (statistics.mean(float(r['success']) for r in g) for g in (bc,final))
            require(bc_score == three['bc_only'] == row['bc_initialization']['bc_success_rate']
                    and ppo_score == three['bc_then_ppo'] == row['success_rate'] == pair['treatment']['final_success_rate']
                    and three['from_scratch_ppo'] == pair['control']['final_success_rate']
                    and three['ppo_after_bc_difference_pp'] == 100*(ppo_score-bc_score)
                    and three['initialized_vs_scratch_difference_pp'] == 100*(ppo_score-three['from_scratch_ppo']), 'Inconsistent paired outcome')
            for name,group in [('bc_deterministic',bc),('diagnosis_deterministic',final)]:
                expected_scores = {int(r['initial_state_id']):float(r['success']) for r in group}
                require(all(r['success'] == expected_scores[r['initial_state_id']] for r in diagnostics[name]['episodes'] if r['seed'] == seed), 'Primary/reload discrepancy')
    scores = [r['success_rate'] for r in summary['seeds']]
    require(summary['mean_success_rate'] == statistics.mean(scores)
            and summary['sample_std_success_rate'] == statistics.stdev(scores)
            and summary['stable_pass'] == (statistics.mean(scores) >= .8 and min(scores) >= .6), 'Wrong final stability decision')
    for aggregate,field in [('mean_bc_only_success_rate','bc_only'),('mean_bc_then_ppo_success_rate','bc_then_ppo'),
                            ('mean_ppo_after_bc_difference_pp','ppo_after_bc_difference_pp'),('mean_initialized_vs_scratch_difference_pp','initialized_vs_scratch_difference_pp')]:
        require(triple[aggregate] == statistics.mean(r[field] for r in triple['seeds']),'Wrong paired aggregate')
    illustration=None
    extra=ROOT/'doc/results/bc_initialization/illustration/verification.json'
    if extra.exists():
        illustration=json.loads(extra.read_text())
        require(illustration['passed'] and illustration['post_hoc'] and illustration['new_simulator_steps']==0
                and illustration['new_raw_videos']==0 and illustration['supplemental_demos']==1
                and illustration['formal_comparison_sha256']==sha(base/'bc_comparison/comparison.json')
                and sha(Path(illustration['video']))==illustration['video_sha256']
                and sha(extra.parent/'source.py')==illustration['source_sha256'], 'Invalid supplemental illustration')
        for name,digest in illustration['source_videos_sha256'].items():
            require(sha(Path(name))==digest,'Illustration raw video changed')
    return dict(summary=summary,primary=primary,triple=triple,diagnostics=diagnostics,backup=backup,illustration=illustration)


def append_bc_results(text):
    """Update research accounting and insert the complete BC/PPO contribution study with separately labeled extra illustration."""
    evidence = load_final_evidence()
    if evidence is None: return text
    summary = evidence['summary']; triple = evidence['triple']
    old = '累计 **80 次研究训练、54,142,976 个 PPO 训练转移**。'
    require(old in text,'Missing previous research ledger')
    text = text.replace(old,'再加入方法 14 三次示范初始化后的 PPO 训练，累计 **83 次研究训练、57,153,536 个 PPO 训练转移**。三个监督初始化阶段另计，共 30,000 次 BC 梯度更新。',1)
    old = '全部研究现有 348 段原始回放和 51 段并排 demo；'
    require(old in text,'Missing previous video ledger')
    text = text.replace(old,'全部研究现有 369 段原始回放和 57 段并排 demo；',1)
    section = '''## 22. 方法 14：示范初始化能否跨过放碗边界，PPO 随后贡献了什么

### 22.1 失败证据、假设与直接对照

放碗的方法 11 从原始起点训练未能成功，方法 12 的教师前缀课程也未迁移成完整能力。教师在训练初态上成功 29/30，提供了一条可执行路径，因此本轮检验：先用这条路径初始化策略，再从原始起点接续 PPO，能否跨过当前边界。

直接对照方法 11。保持八维自身状态、双 84×84 CNN、七维动作、抓取位姿塑形、PPO 参数和每 seed 1,003,520 个在线转移。701–703 各先进行固定 10,000 次监督更新，然后保存 BC-only 模型及其归一化和原始初态验证，再开始 PPO。没有教师前缀重置，也没有在 PPO 阶段继续加入 BC 损失或示范回放。

BC-only 和 BC＋PPO 是三个相同初始化的前后快照，不是六次独立拟合。示范来自训练初态 0–29，其中失败初态 28 的数据保留但未用于成功轨迹拟合；该初态仍参加 PPO 抽样。验证初态 30–39 不参与示范拟合，重复用于本研究的探索性比较；未据此声明全新测试集泛化。

### 22.2 固定最终模型与初始化成绩

下表 BC-only 使用首次 PPO 训练环境重置前独立保存的模型、归一化和评估 CSV。学习曲线的 step 0 则已经历四个训练环境的首次重置，状态归一化已有更新；它不替代独立 BC-only 成绩。

| Seed | 从零 PPO：方法 11 | BC-only | BC＋完整 PPO：方法 14 | 接续 PPO 的变化 | 原生训练成功/回合 |
|---|---:|---:|---:|---:|---:|
'''
    for row,three in zip(summary['seeds'],triple['seeds']):
        section += (f"| {row['seed']} | {three['from_scratch_ppo']:.0%} | {three['bc_only']:.0%} | {three['bc_then_ppo']:.0%} | "
                    f"{three['ppo_after_bc_difference_pp']:+.1f} pp | {row['training_successes']:,}/{row['training_episodes']:,} |\n")
    section += (f"\nBC-only 平均成功率为 **{triple['mean_bc_only_success_rate']:.1%}**；BC＋PPO 固定最终模型平均为 "
                f"**{triple['mean_bc_then_ppo_success_rate']:.1%}**，跨 seed 样本标准差为 {100*summary['sample_std_success_rate']:.1f} 个百分点。"
                f"接续 PPO 相对 BC-only 的平均变化为 **{triple['mean_ppo_after_bc_difference_pp']:+.1f} 个百分点**；"
                f"初始化方案相对从零 PPO 为 **{triple['mean_initialized_vs_scratch_difference_pp']:+.1f} 个百分点**。\n\n")
    if summary['stable_pass']:
        section += '方法 14 达到预定稳定门槛。可以把该方案推进下一任务，并用消融检查示范和其他组件的必要性；仍须结合上表单独判断 PPO 是否比模仿初始化更好。\n\n'
    elif triple['mean_ppo_after_bc_difference_pp'] < 0:
        section += '最终方案没有达到稳定门槛，而且接续 PPO 的平均成绩低于 BC-only。下一轮应优先检验能力保持，例如固定同一初始化后单独比较更保守的 PPO 更新。此结果不能唯一归因于更新幅度；探索分布与归一化等变化仍需独立证据。\n\n'
    elif triple['mean_bc_then_ppo_success_rate'] > triple['mean_bc_only_success_rate']:
        section += '接续 PPO 的平均成绩提高，但完整方案尚未跨 seed 稳定通过。下一步应定位改善发生在哪个行为阶段，并分别检验预算或优化稳定性，不把单个有利 seed 当作稳定成功。\n\n'
    else:
        section += '本轮未证明接续 PPO 带来平均成功率提升，也未达到稳定门槛。后续先分析闭环失败阶段，再选择示范覆盖、历史信息或动作序列中的一个因素做对照。不能仅凭低成功率认定视觉编码器不足。\n\n'
    section += '''![独立 BC-only 与最终 PPO 的三方比较](results/bc_initialization/publication/bc_contribution.png)

![同 PPO 预算下的初始化对照曲线](results/bc_initialization/final/comparison/paired_curves.png)

### 22.3 单列额外数据、先验与计算成本

29 条成功教师轨迹包含 6,369 个动作前观察，三个 seed 共享这份数据，不能按三个独立数据集计算。冻结采集验证实际执行 13,238 个教师物理步；此前教师设计和探索另见工程记录。每 seed 10,000 次、batch 256 的监督更新与 PPO 转移分开统计；额外评估和录像交互也不计入 PPO 训练。

教师使用仿真真值产生动作，策略只接收自身状态和相机。监督阶段更新共享视觉特征、actor 和动作标准差，标准差范围固定为 0.1–1；独立 critic 头保持随机初始化。状态归一化由所选示范估计，接续 PPO 时继续在线更新。因此这是一个完整的示范初始化干预，不能把效果只归于视觉权重。BC 使用独立优化器，PPO 的优化器与训练计数从零开始；实际保存模型和归一化均经过审计。

### 22.4 行为回放和证据保存

'''
    for name,label in [('bc_deterministic','BC-only 确定性'),('bc_sampled','BC-only 固定 RNG 采样'),
                       ('diagnosis_deterministic','PPO 最终确定性'),('diagnosis_sampled','PPO 最终固定 RNG 采样')]:
        rows = evidence['diagnostics'][name]['episodes']
        section += (f"{label}覆盖全部三个 seed × 十个原始验证初态：成功 {sum(r['success'] for r in rows)}/30，"
                    f"曾满足双指接触 {sum(r['ever_grasp_contact'] for r in rows)}/30，抬升超过 2 cm {sum(r['max_bowl_lift']>.02 for r in rows)}/30。\n\n")
    section += ('双指接触不等于稳定抓持，原生任务成功也不额外要求稳定释放。确定性回放逐回合核对原始评估。'
                '固定 seed701、初态 30–32 保存 21 段原始视频；六段 demo 包含初始化对照、BC 前后对照、训练进度以及 BC、早期和中期 PPO 的确定性/随机探索对比。\n\n'
                '模型与录像留在 5090 的 outputs/bc_initialization/formal；Git 保存审计、配对表、轨迹及视频索引。'
                '完整性校验为单服务器 SHA256 检查，没有独立第二副本。\n')
    if evidence['illustration'] is not None:
        extra=evidence['illustration']
        text=text.replace('全部研究现有 369 段原始回放和 57 段并排 demo；',
            '全部研究现有 369 段原始回放和 57 段预定并排 demo，另有一段事后选例说明视频；',1)
        section += (f"\n另用已有原始录像制作一段事后选例说明视频：seed{extra['seed']}、初态 {extra['initial_state_id']}，"
                    '并排展示从零 PPO 失败、BC-only 成功、接续 PPO 后失败。选择规则为预定第一 seed 原始录像中满足该条件的最小初态编号；'
                    '不新增模拟器交互，不改变主成绩，也不替代六段预定 demo。'
                    '文件位于 outputs/bc_initialization/illustration_v1，来源和哈希见 results/bc_initialization/illustration/verification.json。\n')
    marker = '## 参考资料'
    return text.replace(marker,section+'\n'+marker,1) if marker in text else text+'\n'+section
