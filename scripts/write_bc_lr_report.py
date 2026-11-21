"""Report method 15 only after a complete, consistent frozen final archive exists."""
import csv
import io
import json
from pathlib import Path
import statistics
import zipfile
from write_bc_report import sha,require

ROOT=Path(__file__).resolve().parents[1]
FORMAL_COMMIT='a212f4a3db5b3cc7223179b92a463ab7b9bcf790'


def validate_groups(groups,seeds,states,steps):
    """Validate paired seed scores, shared-initialization costs, and reported differences at the fixed PPO budget."""
    require([r['seed'] for r in groups]==seeds,'Missing paired seeds')
    for row in groups:
        require(row['new_supervised_updates']==0 and row['inherited_supervised_updates']==10000
                and row['ppo_transitions_per_rate']==steps,'Shared initialization cost differs')
        for k in ('bc_only','bc_ppo_lr_3e4','bc_ppo_lr_3e5'):
            require(0<=row[k]<=1,'Invalid success rate')
        require(row['lower_lr_vs_original_lr_difference_pp']==100*(row['bc_ppo_lr_3e5']-row['bc_ppo_lr_3e4'])
                and row['lower_lr_vs_bc_difference_pp']==100*(row['bc_ppo_lr_3e5']-row['bc_only'])
                and row['original_lr_vs_bc_difference_pp']==100*(row['bc_ppo_lr_3e4']-row['bc_only']),'Incorrect contribution difference')


def conclusion(summary,triple):
    """Describe final stability and improvement relative to the shared BC initialization as separate findings."""
    if summary['stable_pass']:
        return '完整方案达到预定稳定门槛，可以推进下一任务，同时检查新增组件的必要性。是否优于模仿初始化仍以上表配对差值单独判断。'
    if triple['mean_lower_lr_vs_bc_difference_pp']<0:
        return '降低学习率后，最终平均成绩仍低于同一份 BC 初始化，且未达到稳定门槛；仅靠这次学习率改动不足以解决能力保持问题。下一轮结合策略漂移、动作分布和归一化诊断，选择一个独立因素继续对照。'
    if triple['mean_lower_lr_vs_bc_difference_pp']>0:
        return '低学习率 PPO 的平均成绩超过 BC-only，但尚未跨 seed 稳定通过。接下来定位改进与失败发生在哪个行为阶段，再单独检验预算或优化稳定性。'
    return '本轮未证明低学习率 PPO 相对 BC-only 带来平均成功率提升，也未达到稳定门槛。接下来依据行为诊断选择下一项干预；均值相同不代表各初态或各 seed 的行为相同。'


def load_final_evidence(base=None):
    """Validate the complete shared-BC learning-rate archive and its paired controls, or return None if absent."""
    base=Path(base) if base is not None else ROOT/'doc/results/bc_learning_rate/final'
    if not base.exists():return None
    hashes=json.loads((base/'archive_sha256.json').read_text())
    require(set(hashes)=={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete method15 archive coverage')
    for name,digest in hashes.items():require(sha(base/name)==digest,'Changed method15 archive member: '+name)
    def read(name):
        """Decode a JSON artifact relative to the selected learning-rate archive directory."""
        return json.loads((base/name).read_text())
    summary=read('audit/summary.json');cfg=summary['config'];campaign=read('campaign_status.json');backup=read('backup_verified.json')
    triple=read('lr_comparison/comparison.json');primary=read('comparison/comparison.json')
    config=ROOT/'configs/native-5090/bc-learning-rate/formal.json';control=ROOT/'doc/results/bc_initialization/final'
    old_summary=json.loads((control/'audit/summary.json').read_text())
    require(cfg==json.loads(config.read_text()) and not cfg['engineering_smoke'] and cfg['seeds']==[701,702,703]
            and cfg['steps']==1003520 and cfg['learning_rate']==3e-5 and cfg['horizon']==250
            and campaign['phase']=='complete' and campaign['active_pid'] is None and len(campaign['completed'])==6
            and all(r['exit_code']==0 for r in campaign['completed']) and campaign['project_commit']==FORMAL_COMMIT
            and campaign['config_sha256']==sha(config) and campaign['summary_sha256']==sha(base/'audit/summary.json')
            and backup['verified_sha256'] and backup['storage_scope']=='single_host' and not backup['independent_second_copy']
            and backup['research_training_runs']==3 and backup['steps_per_seed']==cfg['steps'] and backup['raw_videos']==15 and backup['demos']==6
            and backup['new_supervised_updates']==backup['new_supervised_initialization_phases']==0
            and backup['shared_historical_initialization_phases']==3 and backup['shared_historical_supervised_updates']==30000
            and backup['shared_demonstration_transitions']==6369 and backup['shared_historical_teacher_collection_physical_steps']==13238
            and backup['control_archive_manifest_sha256']==sha(control/'archive_sha256.json'),'Incomplete frozen method15 evidence')
    for comparison in (primary,triple):
        require(comparison['treatment_summary_sha256']==sha(base/'audit/summary.json')
                and comparison['control_summary_sha256']==sha(control/'audit/summary.json')
                and [r['seed'] for r in comparison['seeds']]==cfg['seeds'],'Unpaired comparison provenance')
    validate_groups(triple['seeds'],cfg['seeds'],cfg['eval_state_ids'],cfg['steps'])
    require(triple['new_supervised_updates']==0 and not triple['engineering_only']
            and triple['shared_historical_supervised_updates']==30000 and triple['shared_demonstration_transitions']==6369
            and triple['shared_historical_teacher_collection_physical_steps']==13238
            and triple['dataset_summary_sha256']==cfg['bc_initialization']['dataset_summary_sha256'],'Incorrect shared costs')
    diagnostics={name:read(f'{name}.json') for name in ('bc_deterministic_reference','bc_sampled_reference','diagnosis_deterministic','diagnosis_sampled')}
    expected={(s,i) for s in cfg['seeds'] for i in cfg['eval_state_ids']}
    for name,data in diagnostics.items():
        bc=name.startswith('bc_');mode=name.split('_')[1]
        models={str(r['seed']):r['bc_initialization']['bc_model_sha256'] if bc else r['checkpoint_sha256']['final_model.zip'] for r in summary['seeds']}
        require(data['config']==(old_summary['config'] if bc else cfg) and data['action_mode']==mode and data['model_sha256']==models
                and len(data['episodes'])==30 and {(r['seed'],r['initial_state_id']) for r in data['episodes']}==expected,'Incomplete diagnostic coverage')
    paired_rows=list(csv.DictReader((base/'lr_comparison/paired.csv').open()))
    require(len(paired_rows)==30 and {(int(r['seed']),int(r['initial_state_id'])) for r in paired_rows}==expected,'Missing paired validation state')
    with zipfile.ZipFile(base/'audit/evidence.zip') as archive:
        digests=json.loads(archive.read('sha256.json'))
        require(set(archive.namelist())==set(digests)|{'sha256.json'},'Incomplete evidence hash coverage')
        import hashlib
        for name,digest in digests.items():require(hashlib.sha256(archive.read(name)).hexdigest()==digest,'Changed audit member')
        for row,pair,three in zip(summary['seeds'],primary['seeds'],triple['seeds']):
            seed=row['seed'];manifest=json.loads(archive.read(f'seed{seed}/manifest.json'));reuse=row['bc_reuse']
            require(manifest['config']==cfg and not manifest['project_dirty'] and manifest['project_commit']==FORMAL_COMMIT
                    and row['steps']==row['actual_model_steps']==cfg['steps'] and reuse['verified']
                    and reuse['new_supervised_updates']==0 and reuse['initial_ppo_evaluation_matches_control']
                    and reuse['learning_rate']==3e-5 and three['initial_policy_tensor_sha256']==cfg['bc_reuse']['seeds'][str(seed)]['policy_tensor_sha256'],
                    'Training or initialization differs')
            values=list(csv.DictReader(io.StringIO(archive.read(f'seed{seed}/validation.csv').decode())))
            last=max(int(r['evaluation']) for r in values);final=[r for r in values if int(r['evaluation'])==last]
            bc=list(csv.DictReader((base/f'seed{seed}/bc_validation.csv').open()))
            for group,step in ((final,cfg['steps']),(bc,0)):
                require(len(group)==10 and {int(r['initial_state_id']) for r in group}==set(cfg['eval_state_ids'])
                        and all(int(r['step'])==step and float(r['success']) in (0,1) and float(r['return'])==float(r['success']) for r in group),'Invalid original-state final score')
            b,l=(statistics.mean(float(r['success']) for r in group) for group in (bc,final))
            old=next(r for r in old_summary['seeds'] if r['seed']==seed)
            with zipfile.ZipFile(control/'audit/evidence.zip') as previous:
                old_values=list(csv.DictReader(io.StringIO(previous.read(f'seed{seed}/validation.csv').decode())))
            old_last=max(int(r['evaluation']) for r in old_values)
            high=[r for r in old_values if int(r['evaluation'])==old_last]
            require(len(high)==10 and {int(r['initial_state_id']) for r in high}==set(cfg['eval_state_ids'])
                    and all(int(r['step'])==cfg['steps'] for r in high),'Missing original learning-rate final validation')
            require(b==three['bc_only']==row['bc_initialization']['bc_success_rate']==old['bc_initialization']['bc_success_rate']
                    and l==three['bc_ppo_lr_3e5']==row['success_rate']==pair['treatment']['final_success_rate']
                    and old['success_rate']==three['bc_ppo_lr_3e4']==pair['control']['final_success_rate'],'Inconsistent three-condition outcome')
            for key,group,name in [('bc_only',bc,'bc_deterministic_reference'),('bc_ppo_lr_3e5',final,'diagnosis_deterministic')]:
                scores={int(r['initial_state_id']):float(r['success']) for r in group}
                require(all(r['success']==scores[r['initial_state_id']] for r in diagnostics[name]['episodes'] if r['seed']==seed)
                        and all(float(r[key])==scores[int(r['initial_state_id'])] for r in paired_rows if int(r['seed'])==seed),'Primary/replay/CSV mismatch')
            high_scores={int(r['initial_state_id']):float(r['success']) for r in high}
            require(all(float(r['bc_ppo_lr_3e4'])==high_scores[int(r['initial_state_id'])] for r in paired_rows if int(r['seed'])==seed),'Original learning-rate paired CSV differs')
    scores=[r['success_rate'] for r in summary['seeds']]
    require(summary['mean_success_rate']==statistics.mean(scores) and summary['sample_std_success_rate']==statistics.stdev(scores)
            and summary['stable_pass']==(statistics.mean(scores)>=.8 and min(scores)>=.6),'Wrong stability decision')
    for aggregate,field in [('mean_bc_only_success_rate','bc_only'),('mean_original_lr_success_rate','bc_ppo_lr_3e4'),
                            ('mean_lower_lr_success_rate','bc_ppo_lr_3e5'),('mean_lower_lr_vs_original_lr_difference_pp','lower_lr_vs_original_lr_difference_pp'),
                            ('mean_lower_lr_vs_bc_difference_pp','lower_lr_vs_bc_difference_pp')]:
        require(triple[aggregate]==statistics.mean(r[field] for r in triple['seeds']),'Wrong paired aggregate')
    return dict(summary=summary,triple=triple,primary=primary,diagnostics=diagnostics,backup=backup)



def diagnostic_sections(evidence):
    """Validate available drift and training-state action-noise evidence and format supplementary report sections."""
    noise=ROOT/'doc/results/bc_action_noise/training_sensitivity_v1'
    drift=ROOT/'doc/results/bc_learning_rate/formal_drift'
    if not noise.exists() or not drift.exists():return ''
    for folder in (noise,drift):
        hashes=json.loads((folder/'archive_sha256.json').read_text())
        require(set(hashes)=={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete diagnostic archive')
        for name,digest in hashes.items():require(sha(folder/name)==digest,'Changed diagnostic archive: '+name)
        require(json.loads((folder/'verification.json').read_text())['passed'],'Unverified diagnostic')
    n=json.loads((noise/'summary.json').read_text());d=json.loads((drift/'summary.json').read_text());c=json.loads((drift/'comparison.json').read_text())
    require(n['training_only'] and n['engineering_only'] and n['episodes']==360 and n['gradient_updates']==n['ppo_training_transitions']==0
            and d['stage_summary_sha256']==sha(ROOT/'doc/results/bc_learning_rate/final/audit/summary.json')
            and c['treatment_summary_sha256']==sha(drift/'summary.json')
            and c['control_summary_sha256']==sha(ROOT/'doc/results/bc_initialization/formal_drift/summary.json')
            and c['independent_torch_kl_verified'] and d['gradient_updates']==d['simulator_steps']==0,'Unmatched auxiliary diagnostic')
    pairs=list(csv.DictReader((noise/'paired_training_states.csv').open()))
    require(len(pairs)==90 and {(int(r['seed']),int(r['initial_state_id'])) for r in pairs}=={(s,i) for s in (701,702,703) for i in range(30)},'Missing noise pairs')
    for group in n['conditions']:
        require(group['successes']==sum(int(r[group['condition']]) for r in pairs)
                and group['episodes']==90,'Wrong paired noise score')
    text='\n### 23.5 降低学习率减少了漂移，但没有解决完整动作链\n\n'
    text+='在相同 6,369 个训练示范观察上，交叉使用 BC/最终模型与 BC/最终归一化。下表是 BC 到候选策略的原始七维 Gaussian KL 均值，发生在动作裁剪之前；它不是 PPO 每个 minibatch 的近似 KL，也不是任务成功率。\n\n'
    text+='| Seed | 原学习率：只换模型 | 低学习率：只换模型 | 低学习率：只换归一化 |\n|---|---:|---:|---:|\n'
    for row in c['seeds']:
        a=row['conditions']['final_model_bc_norm'];b=row['conditions']['bc_model_final_norm']
        text+=f"| {row['seed']} | {a['control']['kl_bc_to_candidate_mean']:.2f} | {a['treatment']['kl_bc_to_candidate_mean']:.2f} | {b['treatment']['kl_bc_to_candidate_mean']:.3f} |\n"
    text+='\n低学习率大幅减小了这批观察上的累计模型偏移，也保留了更多接触和抬升行为，但完整成功仍为零。归一化单独替换的影响较小，不等于已经排除其闭环作用；四种条件并非可相加的因果分解，共享特征、actor、critic 与探索仍未独立区分。KL 与示范动作误差已用独立计算核对。\n\n'
    text+='### 23.6 训练初态上的动作噪声诊断\n\n固定三份 BC 初始化，在训练初态 0–29 比较确定性和三个噪声尺度；每个初态使用相同噪声 RNG。只临时改变 log_std，均值网络、归一化和保存检查点保持不变，不新增梯度。\n\n'
    text+='| 执行方式 | seed701 成功/30 | seed702 成功/30 | seed703 成功/30 | 总成功/90 |\n|---|---:|---:|---:|---:|\n'
    labels={'deterministic':'确定性均值','sampled_scale1':'原噪声（std 约 0.1）','sampled_scale03':'0.3 倍噪声（约 0.03）','sampled_scale01':'0.1 倍噪声（约 0.01）'}
    for group in n['conditions']:
        counts=[sum(int(r[group['condition']]) for r in pairs if int(r['seed'])==seed) for seed in (701,702,703)]
        text+=f"| {labels[group['condition']]} | {counts[0]} | {counts[1]} | {counts[2]} | {group['successes']} |\n"
    text+=f"\n这些是训练初态的辅助诊断，不替代正式验证分数。360 个回合共 {n['environment_action_steps']:,} 个环境动作步，单列成本。减噪改善采样执行，但确定性在已拟合初态上仍仅成功 41/87，因此初始化本身也不稳定；一个固定噪声 RNG 不能证明噪声尺度的一般排名，更不能证明后续 PPO 会改善。\n\n"
    text+='### 23.7 下一项干预：在线训练中继续约束示范动作\n\n下一轮拟直接对照方法 15，保持相同初始化、原始起点、学习率、初始动作噪声、奖励和 PPO 预算，在 PPO 更新中加入固定权重的 BC 损失。依据是累计动作偏移仍存在，而只降低学习率不足以完成放置。动作噪声变化保留为独立候选，避免同时改动多个因素。\n\n新增监督计算必须单列，并预定继续纯 BC 的对照：从同一初始化出发，匹配本轮实际使用的监督 minibatch 数，使用同一训练示范、批大小和学习率；该组不做 PPO 交互，归一化保持初始 BC 统计。它与原始 BC-only、PPO-only 和 PPO＋BC 一起报告，以区分额外模仿训练与在线强化学习的贡献。当前只确定下一项研究问题，尚无该方法的成绩。\n'
    return text


def append_bc_lr_results(text):
    """Update research accounting and insert the verified shared-BC learning-rate study and available diagnostics."""
    evidence=load_final_evidence()
    if evidence is None:return text
    s=evidence['summary'];t=evidence['triple']
    old='累计 **83 次研究训练、57,153,536 个 PPO 训练转移**。'
    require(old in text,'Missing previous training ledger')
    text=text.replace(old,'再加入方法 15 三次共享 BC 初始化的低学习率 PPO 训练，累计 **86 次研究训练、60,164,096 个 PPO 训练转移**。',1)
    old='全部研究现有 369 段原始回放和 57 段预定并排 demo'
    require(old in text,'Missing previous video ledger')
    text=text.replace(old,'全部研究现有 384 段原始回放和 63 段预定并排 demo',1)
    section="""## 23. 方法 15：降低 PPO 学习率能否保留相同的模仿初始化能力

### 23.1 从上一轮失败得到的假设

方法 14 的 BC-only 有部分能力，但接续原 PPO 后最终成功率为零。离线训练示范上的策略分布检查显示，累计策略变化大于单独替换归一化的影响；这只提供优化干预的依据，不能识别共享特征、actor、critic 或探索的独立因果作用。

本轮直接对照方法 14：每个 seed 复用完全相同的 BC 模型和归一化，不新增监督更新。只把 PPO 学习率从 3e-4 改为 3e-5；原始起点、八维自身状态、双 84×84 CNN、七维动作、抓取位姿塑形、target_kl=0.02、四环境、250 步回合与其余 PPO 参数保持一致。三个 seed 各完成 1,003,520 个 PPO 转移，采用固定最终模型、原始验证初态 30–39。重复使用的验证集只支持探索性比较，不作为全新测试泛化证据。

重载初始化后，BC 文件逐字节相同，初始策略张量、归一化、空 PPO 优化器和首次评估均核对。加载模型会恢复旧 Adam 参数组，因此实现同时设置学习率调度与实际优化器学习率，并检查每一次梯度更新。

### 23.2 两个不同的问题：优于原 PPO，还是优于 BC-only

| Seed | 共享 BC-only | BC＋PPO lr=3e-4 | BC＋PPO lr=3e-5 | 低学习率相对原学习率 | 低学习率相对 BC-only | 新组原生训练成功/回合 |
|---|---:|---:|---:|---:|---:|---:|
"""
    for row,three in zip(s['seeds'],t['seeds']):
        section+=(f"| {row['seed']} | {three['bc_only']:.0%} | {three['bc_ppo_lr_3e4']:.0%} | {three['bc_ppo_lr_3e5']:.0%} | "
                  f"{three['lower_lr_vs_original_lr_difference_pp']:+.1f} pp | {three['lower_lr_vs_bc_difference_pp']:+.1f} pp | "
                  f"{row['training_successes']:,}/{row['training_episodes']:,} |\n")
    section+=(f"\n低学习率组最终平均成功率为 **{t['mean_lower_lr_success_rate']:.1%}**，跨 seed 样本标准差为 {100*s['sample_std_success_rate']:.1f} 个百分点。"
              f"相对原学习率平均变化 **{t['mean_lower_lr_vs_original_lr_difference_pp']:+.1f} 个百分点**；"
              f"相对共享 BC-only 平均变化 **{t['mean_lower_lr_vs_bc_difference_pp']:+.1f} 个百分点**。\n\n"+conclusion(s,t)+'\n\n')
    section+="""![相同初始化下的学习率与模仿基线对照](results/bc_learning_rate/publication/rate_contribution.png)

![同预算下两种 PPO 学习率的配对曲线](results/bc_learning_rate/final/comparison/paired_curves.png)

### 23.3 成本和机制的解释范围

本轮新增三个 PPO 研究运行、零个 BC 拟合阶段、零次新监督更新。6,369 个共享示范转移、三个初始化的 30,000 次监督更新以及 13,238 个教师采集物理步来自此前方法 14，属于共享历史成本。它们不重复计为新增工作，也不能省略。工程检查、评估和录像交互与正式 PPO 训练分开统计。

虽然每组 PPO 交互预算相同，降低学习率会改变实际 KL、提前停止、优化器更新次数及后续探索，因此计算成本和墙钟时间可能不同。此实验检验的是固定初始化下的学习率干预，不将结果进一步归为单一数值机制。

### 23.4 行为材料与下一项决策

"""
    for name,label in [('bc_deterministic_reference','共享 BC-only 确定性（复用原诊断）'),('bc_sampled_reference','共享 BC-only 固定 RNG 采样（复用原诊断）'),('diagnosis_deterministic','低学习率 PPO 最终确定性'),('diagnosis_sampled','低学习率 PPO 最终固定 RNG 采样')]:
        rows=evidence['diagnostics'][name]['episodes']
        section+=(f"{label}：全部三个 seed × 十个原始验证初态，成功 {sum(r['success'] for r in rows)}/30，"
                  f"曾满足双指接触 {sum(r['ever_grasp_contact'] for r in rows)}/30，抬升超过 2 cm {sum(r['max_bowl_lift']>.02 for r in rows)}/30。\n\n")
    section+=('双指接触不等于稳定抓持，原生成功也不额外要求稳定释放。新组确定性回放逐回合核对正式评估；'
              '新增 15 条原始视频和六个预定 demo，固定 seed701、原始视频初态 30–32、demo 初态 30。'
              'demo 包含两种学习率最终与早期比较、BC 对最终模型、完整训练进度、早期与中期确定性/随机动作。'
              '既有 BC 和原学习率视频只作为复用来源，不重复计数。\n\n'
              '模型和视频保存在 5090 的 outputs/bc_learning_rate/formal，Git 保存结果、轨迹和来源索引。'
              '完整性核验为同机 SHA256 校验，没有独立第二副本。是否继续推进难度，由固定最终模型的多 seed 稳定性决定。\n')
    section+=diagnostic_sections(evidence)
    marker='## 参考资料'
    return text.replace(marker,section+'\n'+marker,1) if marker in text else text+'\n'+section
