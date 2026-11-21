"""Report the curriculum only after complete original-state evaluation is archived."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
FORMAL_COMMIT='73f69020394aced061b406afdd4485652620c088'


def curriculum_distribution(archive,seed,config,accounting):
    """Count completed and partial learner episodes without counting teacher actions."""
    groups={}
    prefix_totals={str(p):dict(episodes=0,successes=0,policy_steps=0) for p in (200,160,100,40,0)}
    per_worker=config['steps']//config['envs']
    for worker in range(config['envs']):
        path=f'seed{seed}/train_{worker}.curriculum.jsonl'
        records=[json.loads(line) for line in archive.read(path).decode().splitlines()]
        active=None;teacher=0;last_steps=0
        for row in records:
            if row['learner_steps']<last_steps or row['learner_steps']>per_worker:
                raise ValueError('Curriculum learner counter is not monotone or exceeds budget')
            last_steps=row['learner_steps']
            if row['kind']=='reset':
                if active is not None:raise ValueError('Reset without a completed prior episode')
                active=row
                stage,prefix=row['curriculum_stage'],row['curriculum_prefix_steps']
                key=(stage,prefix)
                if key not in groups:
                    groups[key]=dict(stage=stage,prefix_steps=prefix,resets=0,completed_episodes=0,
                        successes=0,completed_policy_steps=0,partial_policy_steps=0,teacher_steps=0)
                groups[key]['resets']+=1;groups[key]['teacher_steps']+=prefix;teacher+=prefix
            elif row['kind']=='episode_end':
                if active is None:raise ValueError('End without a curriculum reset')
                length=row['learner_steps']-active['learner_steps']
                if length!=row['policy_episode_steps']:raise ValueError('Curriculum episode length mismatch')
                key=(active['curriculum_stage'],active['curriculum_prefix_steps']);g=groups[key]
                g['completed_episodes']+=1;g['successes']+=int(row['is_success']);g['completed_policy_steps']+=length
                p=prefix_totals[str(active['curriculum_prefix_steps'])]
                p['episodes']+=1;p['successes']+=int(row['is_success']);p['policy_steps']+=length
                active=None
            elif row['kind']=='close':
                if active is not None:
                    groups[(active['curriculum_stage'],active['curriculum_prefix_steps'])]['partial_policy_steps']+=row['learner_steps']-active['learner_steps']
                if row['learner_steps']!=per_worker:raise ValueError('Incomplete worker at close')
            else:raise ValueError('Unknown curriculum ledger event')
            if row['teacher_steps']!=teacher:raise ValueError('Teacher work changed outside reset')
        if records[-1]['kind']!='close':raise ValueError('Curriculum ledger is not closed')
        final=records[-1]
        if any(final[key]!=value for key,value in accounting['workers'][worker].items()
               if key in ('learner_steps','teacher_steps','teacher_seconds','resets','physical_action_steps')):
            raise ValueError('Archived curriculum totals differ from worker ledger')
    if prefix_totals!=accounting['groups']:raise ValueError('Published per-prefix counts differ from ledger')
    result=[groups[key] for key in sorted(groups)]
    if (sum(r['completed_policy_steps']+r['partial_policy_steps'] for r in result)!=config['steps']
            or sum(r['teacher_steps'] for r in result)!=accounting['teacher_steps']):
        raise ValueError('Teacher and learner work are not fully reconciled')
    return result


def load_final_evidence(base=None):
    """Validate original-state curriculum results and teacher-cost accounting, or return None before the final summary exists."""
    base=Path(base) if base is not None else ROOT/'doc/results/curriculum/final'
    summary_path=base/'audit/summary.json'
    if not summary_path.exists():return None
    def read(name):
        """Decode a JSON artifact relative to the selected curriculum archive directory."""
        return json.loads((base/name).read_text())
    summary=read('audit/summary.json');config=summary['config'];campaign=read('campaign_status.json')
    comparison=read('comparison/comparison.json');backup=read('backup_verified.json')
    behavior=read('behavior_summary.json');actions=read('action_continuity.json')
    control_path=ROOT/'doc/results/grasp_pose/final/audit/summary.json'
    control=json.loads(control_path.read_text())
    config_path=ROOT/'configs/native-5090/curriculum/formal.json'
    if (config!=json.loads(config_path.read_text()) or config['engineering_smoke']
            or config['experiment']!='bowl_prefix_curriculum_target_kl_v1'
            or config['steps']!=1003520 or config['seeds']!=[701,702,703]
            or config['ppo_parameters']!=control['config']['ppo_parameters']
            or config['reward_source_sha256']!=control['config']['reward_source_sha256']
            or campaign['phase']!='complete' or campaign['active_pid'] is not None
            or campaign['project_commit']!=FORMAL_COMMIT
            or campaign['config_sha256']!=hashlib.sha256(config_path.read_bytes()).hexdigest()
            or len(campaign['completed'])!=5 or any(r['exit_code'] for r in campaign['completed'])
            or not backup['verified_sha256'] or backup['storage_scope']!='single_host' or backup['independent_second_copy']
            or backup['raw_videos']!=15 or backup['demos']!=4
            or campaign['summary_sha256']!=hashlib.sha256(summary_path.read_bytes()).hexdigest()
            or comparison['treatment_summary_sha256']!=hashlib.sha256(summary_path.read_bytes()).hexdigest()
            or comparison['control_summary_sha256']!=hashlib.sha256(control_path.read_bytes()).hexdigest()
            or [r['seed'] for r in summary['seeds']]!=config['seeds']
            or [r['seed'] for r in comparison['seeds']]!=config['seeds']
            or [r['treatment']['final_success_rate'] for r in comparison['seeds']]!=[r['success_rate'] for r in summary['seeds']]
            or any(r['actual_model_steps']!=config['steps'] or r['steps']!=config['steps'] for r in summary['seeds'])):
        raise ValueError('Curriculum report requires complete matched fixed-budget evidence')
    expected={(seed,state) for seed in config['seeds'] for state in config['eval_state_ids']}
    for name,group in [('control',control),('treatment',summary)]:
        hashes={str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in group['seeds']}
        for mode in ('deterministic','sampled'):
            key=f'{name}_{mode}'
            for record in (behavior[key],actions[key]):
                seen=[(r['seed'],r['initial_state_id']) for r in record['episodes']]
                if record['model_sha256']!=hashes or set(seen)!=expected or len(seen)!=len(expected):
                    raise ValueError('Incomplete or mismatched original-state diagnostic')
            if behavior[key]['action_mode']!=mode or actions[key]['summary_sha256']!=behavior[key]['source_sha256']['summary.json']:
                raise ValueError('Behavior/action provenance differs')
        for r in group['seeds']:
            successes=sum(row['success'] for row in behavior[f'{name}_deterministic']['episodes'] if row['seed']==r['seed'])
            if successes/len(config['eval_state_ids'])!=r['success_rate']:
                raise ValueError('Primary original-state score differs from diagnosis')
    distribution={}
    with zipfile.ZipFile(base/'audit/evidence.zip') as archive:
        hashes=json.loads(archive.read('sha256.json'))
        for name,digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:raise ValueError('Curriculum audit archive changed')
        for r in summary['seeds']:
            seed=r['seed'];manifest=json.loads(archive.read(f'seed{seed}/manifest.json'))
            if (manifest['project_commit']!=FORMAL_COMMIT or manifest['project_dirty'] or manifest['config']!=config
                    or manifest['training_initialization']!=config['curriculum']):
                raise ValueError('Curriculum manifest differs from frozen formal start')
            accounting=r['training_initialization']
            if not accounting['verified'] or accounting['policy_steps']!=config['steps']:
                raise ValueError('Missing learner/teacher accounting')
            if (accounting['original_start_episodes']+accounting['assisted_start_episodes']!=r['training_episodes']
                    or accounting['original_start_successes']+accounting['assisted_start_successes']!=r['training_successes']):
                raise ValueError('Mixed training counts do not reconcile')
            distribution[seed]=curriculum_distribution(archive,seed,config,accounting)
    timing={}
    with zipfile.ZipFile(base/'comparison/optimizer_evidence.zip') as archive:
        hashes=json.loads(archive.read('sha256.json'))
        for name,digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:raise ValueError('Optimizer evidence changed')
        for seed in config['seeds']:
            timing[seed]={}
            for name in ('control','treatment'):
                path=f'{name}/seed{seed}/progress.csv'
                if path not in hashes:raise ValueError('Missing verified timing source')
                rows=list(csv.DictReader(io.StringIO(archive.read(path).decode())))
                last=[r for r in rows if r.get('time/total_timesteps') and r.get('time/time_elapsed')][-1]
                if int(last['time/total_timesteps'])!=config['steps'] or float(last['time/time_elapsed'])<=0:
                    raise ValueError('Timing does not cover full budget')
                timing[seed][name]=float(last['time/time_elapsed'])
    return dict(base=base,summary=summary,control=control,campaign=campaign,comparison=comparison,
                backup=backup,behavior=behavior,actions=actions,timing=timing,distribution=distribution)


def conclusion(summary):
    """Describe final original-state stability separately from intermediate curriculum feasibility or failure."""
    if summary['stable_pass']:return '课程初始化达到原始初态上的最终跨 seed 稳定标准，支持继续推进任务难度。'
    if summary['observed_feasible']:return '课程初始化出现原始初态上的预定可行检查点，但最终组尚未稳定通过。'
    return '课程初始化未突破原始初态的放碗边界；辅助起点成功没有转化为预定的完整任务能力。'


def append_curriculum_results(text):
    """Update report accounting and insert completed curriculum results, initial-state coverage, and extra teacher costs."""
    data=load_final_evidence()
    if data is None:return text
    summary,control=data['summary'],data['control']
    text=text.replace('累计 **74 次研究训练、48,121,856 个训练转移**。',
                      '再加入方法 12 三次课程初始化训练，累计 **77 次研究训练、51,132,416 个 PPO 训练转移**。')
    text=text.replace('全部研究现有 318 段原始回放和 42 段并排 demo；',
                      '全部研究现有 333 段原始回放和 46 段并排 demo；')
    section='''## 20. 方法 12：从辅助起点逐步回到完整任务

### 20.1 干预、主指标与额外成本

直接对照方法 11，仅改变训练初始化。每个 worker 按 learner 转移进度划分五个等预算阶段，在下次 reset 时使用 200/160/100/40/0 步固定脚本前缀。前四段每次重置有 20% 概率使用原始起点，最后一段全部原始起点。20% 是回合起点抽样概率，不是 PPO 转移占比；阶段切换只在回合边界发生。所有 30 个训练初态均保留，包括脚本未能抓住碗的初态 28。

教师前缀使用物体真值，仅在训练 reset 中执行，不进入 PPO rollout、Monitor 原生回报或归一化观察计数。物理时限仍为 250 步，包含前缀；策略接手后才建立初始势函数。策略仍为 8 维自身状态+双路 84×84 NatureCNN，997,711 个可训练参数，七维动作；奖励、PPO 与每 seed 1,003,520 个 learner 转移均不变。课程引入了额外教师信息和仿真开销，不能称为相同总环境交互成本。

主成绩始终使用固定预算最终模型，从原始验证初态 30–39 开始，不执行教师前缀。辅助起点上的成功只作训练诊断，不能替代完整任务能力。300 项真实环境核验、三个 PPO 工程短测、模型重载和独立重复回放在正式启动前通过，来源见[工程归档](results/curriculum/libero_preflight/verification.json)。

### 20.2 原始初态上的最终结果

| Seed | 方法 11 最终成功 | 方法 12 最终成功 | 原始起点训练成功/回合 | 辅助起点训练成功/回合 |
|---|---:|---:|---:|---:|
'''
    for old,new in zip(control['seeds'],summary['seeds']):
        if old['seed']!=new['seed']:raise ValueError('Unpaired curriculum seed')
        a=new['training_initialization']
        section+=(f"| {new['seed']} | {old['success_rate']:.0%} | {new['success_rate']:.0%} | "
                  f"{a['original_start_successes']:,}/{a['original_start_episodes']:,} | {a['assisted_start_successes']:,}/{a['assisted_start_episodes']:,} |\n")
    section+=(f"\n最终均值 **{100*summary['mean_success_rate']:.1f}% ± {100*summary['sample_std_success_rate']:.1f} 个百分点**，"
              f"与方法 11 配对平均差 {data['comparison']['mean_difference_pp']:.1f} 个百分点。"
              +conclusion(summary)+' 样本标准差按三个训练 seed 计算；预定检查点与最终模型分开报告。\n\n'
              '![课程初始化配对学习曲线](results/curriculum/final/comparison/paired_curves.png)\n\n')
    section+='''### 20.3 实际起点分布与预算核对

下表汇总三个 seed。PPO 转移包含结束时未完成回合，完成回合数与成功数不包含未完成回合。阶段按每个回合 reset 时确定；教师步数是额外执行的脚本动作，不含普通重置内部的仿真工作。原始起点的长回合可能占据比其抽样概率更大的转移比例。

| 阶段 | 前缀步数 | 重置次数 | 完成回合 | 训练成功 | PPO 转移 | 额外教师步数 |
|---|---:|---:|---:|---:|---:|---:|
'''
    combined={}
    for rows in data['distribution'].values():
        for row in rows:
            key=(row['stage'],row['prefix_steps'])
            if key not in combined:combined[key]={k:0 for k in ('resets','completed_episodes','successes','completed_policy_steps','partial_policy_steps','teacher_steps')}
            for k in combined[key]:combined[key][k]+=row[k]
    for (stage,prefix),r in sorted(combined.items()):
        section+=(f"| {stage+1} | {prefix} | {r['resets']:,} | {r['completed_episodes']:,} | {r['successes']:,} | "
                  f"{r['completed_policy_steps']+r['partial_policy_steps']:,} | {r['teacher_steps']:,} |\n")
    section+='\n各 seed 的辅助起点训练成功/完成回合如下；这是各阶段训练期间的累计表现，不是最终模型在辅助起点上的重新评估。\n\n'
    section+='| Seed | 前缀 200 | 前缀 160 | 前缀 100 | 前缀 40 |\n|---|---:|---:|---:|---:|\n'
    for seed,rows in data['distribution'].items():
        cells=[]
        for prefix in (200,160,100,40):
            chosen=[r for r in rows if r['prefix_steps']==prefix]
            successes=sum(r['successes'] for r in chosen)
            episodes=sum(r['completed_episodes'] for r in chosen)
            cells.append(f'{successes:,}/{episodes:,}')
        section+=f'| {seed} | '+' | '.join(cells)+' |\n'
    first=[r for (stage,prefix),r in combined.items() if stage==0]
    first_steps=sum(r['completed_policy_steps']+r['partial_policy_steps'] for r in first)
    original=combined[(0,0)]
    original_steps=original['completed_policy_steps']+original['partial_policy_steps']
    section+=(f'\n第一阶段原始起点占 {original_steps:,}/{first_steps:,} 个 PPO 转移（{100*original_steps/first_steps:.1f}%），'
              '远高于按 reset 计的 20% 抽样概率。课程仍按预定步数推进，不以阶段成功率调整。'
              '这提示实际数据分配和阶段间迁移值得后续受控比较；本轮未单独识别学习不足、遗忘与起点分布变化的作用。\n')
    section+='''
| Seed | PPO 转移 | 额外教师动作步数 | 方法 11 累计日志分钟 | 方法 12 累计日志分钟 |
|---|---:|---:|---:|---:|
'''
    for row in summary['seeds']:
        a=row['training_initialization'];timing=data['timing'][row['seed']]
        section+=f"| {row['seed']} | {row['steps']:,} | {a['teacher_steps']:,} | {timing['control']/60:.1f} | {timing['treatment']/60:.1f} |\n"
    extra=sum(r['training_initialization']['teacher_steps'] for r in summary['seeds'])
    section+=(f"\n三个 seed 总计 3,010,560 个 PPO 转移，另有 **{extra:,} 个教师动作步数**。"
              '日志时间包含期间评估与教师重置，不含后续诊断和视频；worker 教师耗时之和不是墙钟时间。'
              '本组改变了训练起点、剩余回合时限和额外信息，结果不能只归因于某一种探索机制。\n\n')
    section+='''### 20.4 最终模型行为与视频

诊断仍从原始验证初态开始。所有 seed 和状态均保留；接触、抬升不等同于稳定放置。

| 方案与动作 | 回合 | 原生成功 | 曾双指接触 | 抬升 >2 cm | 达目标参考高度 |
|---|---:|---:|---:|---:|---:|
'''
    for key,label in [('control_deterministic','方法 11 / 确定性'),('treatment_deterministic','课程 / 确定性'),
                      ('control_sampled','方法 11 / 采样'),('treatment_sampled','课程 / 采样')]:
        row=data['behavior'][key]['totals'];section+=f'| {label} | '+' | '.join(str(row[k]) for k in ('episodes','success','ever_grasp','lift_above_2cm','ever_target_height'))+' |\n'
    backup=data['backup']
    section+=(f"\n正式训练从干净提交 {FORMAL_COMMIT[:8]} 启动。{backup['files']:,} 文件、{backup['bytes']:,} 字节"
              '完成 5090 服务器内 SHA256 核验，没有独立第二份副本。'
              '固定 seed 701、初态 30–32 的 15 段原始视频和四段 demo，覆盖早/中/最终、直接对照及确定性/采样行为；'
              '全部回放使用原始起点，不能将其误标为实际训练回合录像。累计正式研究 333 段原始回放、46 段 demo。\n\n'
              '[最终证据](results/curriculum/final/audit/summary.json)、[配对结果](results/curriculum/final/comparison/comparison.json)、'
              '[视频索引](results/curriculum/final/video_inventory.json)、[demo 索引](results/curriculum/final/demo_index.json)。\n\n')
    return text.replace('## 参考资料',section+'## 参考资料',1)
