"""Publish doubled-budget findings only from complete, cross-checked formal evidence."""
import csv
import io
import json
import statistics
import zipfile
from pathlib import Path
from write_aux_bc_report import sha,read,require,final_rows,load_final_evidence as load_parent

ROOT=Path(__file__).resolve().parents[1]
KEYS=('bc_only','short_ppo_bc','long_ppo_bc','short_matched_bc','long_matched_bc')
LABELS=('共享BC','短预算PPO＋BC','长预算PPO＋BC','短预算匹配纯BC','长预算匹配纯BC')


def verify_archive(base):
    hashes=read(base/'archive_sha256.json')
    require(set(hashes)=={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete budget archive')
    for name,value in hashes.items():require(sha(base/name)==value,'Changed budget archive member: '+name)


def load_final_evidence():
    base=ROOT/'doc/results/aux_bc_budget/final'
    if not base.exists():return None
    verify_archive(base)
    parent=load_parent();require(parent is not None,'Missing completed short-budget comparison')
    parent_base=ROOT/'doc/results/aux_bc/final'
    s=read(base/'audit/summary.json');cfg=s['config'];c=read(base/'comparison/summary.json')
    backup=read(base/'backup_verified.json');campaign=read(base/'campaign_status.json')
    prefix=read(base/'prefix_checks/verification.json');continued=read(base/'continued_bc/audit/summary.json')
    config_path=ROOT/'configs/native-5090/auxiliary-bc-budget/formal.json'
    require(cfg==read(config_path) and cfg['seeds']==[701,702,703] and cfg['steps']==2007040
        and cfg['budget_extension']['prefix_steps']==1003520 and not cfg['engineering_smoke']
        and cfg['auxiliary_bc']['coefficient']==.1 and cfg['learning_rate']==3e-5
        and campaign['project_commit']=='97d03a2851b1d5530e7f6b6349503ce73034fbd5'
        and campaign['config_sha256']==sha(config_path),'Wrong formal budget protocol')
    for status,count in [(campaign,12),(read(base/'stage_status.json'),10)]:
        require(status['phase']=='complete' and status['active_pid'] is None and len(status['completed'])==count
            and all(r['exit_code']==0 for r in status['completed']),'Incomplete budget campaign')
    require(campaign['summary_sha256']==sha(base/'audit/summary.json')
        and campaign['comparison_sha256']==sha(base/'comparison/summary.json')
        and campaign['continued_bc_summary_sha256']==sha(base/'continued_bc/audit/summary.json')
        and campaign['prefix_verification_sha256']==sha(base/'prefix_checks/verification.json'), 'Unbound budget campaign evidence')
    require(backup['verified_sha256'] and backup['storage_scope']=='single_host' and not backup['independent_second_copy']
        and backup['research_training_runs']==3 and backup['steps_per_seed']==2007040
        and backup['ppo_transitions']==6021120 and backup['repeated_prefix_transitions']==backup['extension_transitions']==3010560
        and backup['new_initialization_updates']==backup['new_supervised_initialization_phases']==0
        and backup['matched_pure_bc_phases']==3 and backup['matched_pure_bc_ppo_transitions']==0
        and backup['raw_videos']==27 and backup['demos']==8 and backup['reused_raw_videos']==3,'Wrong budget or video accounting')
    require(c['verified'] and not c['engineering_only'] and c['config']==cfg and set(c['conditions'])==set(KEYS)
        and [r['seed'] for r in s['seeds']]==[r['seed'] for r in c['costs']]==[r['seed'] for r in c['prefixes']]==cfg['seeds'],'Missing five-condition evidence')
    require(prefix['passed'] and not prefix['engineering_only'] and prefix['ppo_transitions_added']==prefix['gradient_updates_added']==0
        and prefix['stage_summary_sha256']==sha(base/'audit/summary.json')
        and [r['seed'] for r in prefix['seeds']]==cfg['seeds'],'Missing independent prefix evidence')
    pairs=[];models={k:{} for k in ('bc','ppo','continued')};costs=[]
    for row in s['seeds']:
        seed=row['seed'];folder=base/'ppo'/f'seed{seed}';pure=base/'continued_bc'/f'seed{seed}'
        old=parent_base/'ppo'/f'seed{seed}';old_pure=parent_base/'continued_bc'/f'seed{seed}'
        previous=next(r for r in parent['summary']['seeds'] if r['seed']==seed)
        manifest=read(folder/'manifest.json');a=read(folder/'auxiliary_accounting.json');b=read(pure/'continuation_accounting.json')
        p=next(r for r in prefix['seeds'] if r['seed']==seed);cost=next(r for r in c['costs'] if r['seed']==seed)
        require(next(r for r in c['prefixes'] if r['seed']==seed)==row['budget_prefix'],'Comparison prefix differs from run audit')
        require(not manifest['project_dirty'] and manifest['project_commit']==campaign['project_commit'] and manifest['config']==cfg
            and row['steps']==row['actual_model_steps']==cfg['steps'] and row['parameter_count']==997711
            and row['auxiliary_bc']['verified'] and row['bc_reuse']['verified'] and row['budget_prefix']['verified'], 'Unfrozen or incomplete budget run')
        require(a['joint_optimizer_steps']==a['auxiliary_minibatches']==b['continuation_optimizer_steps']==cost['joint_optimizer_steps']==cost['matched_pure_bc_optimizer_steps']
            and a['sample_exposures']==b['sample_exposures']==cost['auxiliary_sample_exposures']==256*a['joint_optimizer_steps']
            and a['indices_sha256']==b['indices_sha256']==cost['matched_indices_sha256']
            and a['coefficient']==b['coefficient']==.1 and b['ppo_transitions']==a['new_initialization_updates']==b['new_initialization_updates']==0
            and a['ppo_transitions']==cost['new_ppo_transitions']==cost['long_ppo_steps']==cfg['steps']
            and cost['short_ppo_steps']==cost['repeated_prefix_transitions']==cost['extension_transitions']==1003520
            and b['independent_critic_heads_unchanged'] and b['frozen_norm_count']==6369.0001,'Unmatched full-budget supervision or compute')
        require(p['prefix_steps']==1003520 and p['maximum_parameter_difference']==0 and p['optimizer_state_exact']
            and p['observation_and_return_normalization_exact'] and p['auxiliary_batch_log_exact']
            and p['independent_final_evaluation_rows_matched']==10
            and p['parent_model_sha256']==previous['checkpoint_sha256']['final_model.zip']
            and p['parent_normalization_sha256']==previous['checkpoint_sha256']['final_vecnormalize.pkl']
            and all(p[k]==v for k,v in row['budget_prefix'].items()), 'Prefix differs from completed short budget')
        with zipfile.ZipFile(base/'audit/evidence.zip') as z:
            capture=json.loads(z.read(f'seed{seed}/post_update_prefix/capture.json'))
        require(capture['model_sha256']==p['prefix_model_sha256'] and capture['normalization_sha256']==p['prefix_normalization_sha256']
            and capture['rng_unchanged'] and capture['demonstration_rng_unchanged'] and capture['extra_simulator_steps']==0,'Prefix capture changed training')
        logs=(folder/'auxiliary_batches.jsonl').read_bytes().splitlines(keepends=True)
        old_logs=(old/'auxiliary_batches.jsonl').read_bytes().splitlines(keepends=True)
        require(logs[:len(old_logs)]==old_logs and len(logs)==a['joint_optimizer_steps'],'Budget prefix supervision differs')
        mapping={'bc_only':(folder/'bc_validation.csv',0),'short_ppo_bc':(old/'validation.csv',1003520),
            'long_ppo_bc':(folder/'validation.csv',2007040),'short_matched_bc':(old_pure/'validation.csv',0),
            'long_matched_bc':(pure/'validation.csv',0)}
        groups={k:final_rows(path,steps) for k,(path,steps) in mapping.items()}
        for key,values in groups.items():
            item=next(r for r in c['conditions'][key]['seeds'] if r['seed']==seed)
            require(item['episodes']==10 and item['successes']==sum(float(r['success']) for r in values)
                and item['success_rate']==statistics.mean(float(r['success']) for r in values),'Budget score differs from CSV')
        replay_path=base/'prefix_checks'/f'seed{seed}_validation.csv'
        require(sha(replay_path)==p['validation_sha256'],'Changed independent prefix replay')
        replay=list(csv.DictReader(replay_path.open()))
        require(len(replay)==10,'Incomplete prefix replay')
        for x,y in zip(replay,groups['short_ppo_bc']):
            for key in ('episode','return','success','goal_gap','initial_state_id'):
                require(abs(float(x[key])-float(y[key]))<=1e-7,'Prefix replay differs from parent final evaluation')
        for i,state in enumerate(range(30,40)):
            pairs.append(dict(seed=seed,initial_state_id=state,**{k:int(float(v[i]['success'])) for k,v in groups.items()}))
        require(row['bc_initialization']['bc_model_sha256']==previous['bc_initialization']['bc_model_sha256'],'Different shared initializer')
        models['bc'][str(seed)]=row['bc_initialization']['bc_model_sha256'];models['ppo'][str(seed)]=row['checkpoint_sha256']['final_model.zip'];models['continued'][str(seed)]=b['model_sha256'];costs.append(cost)
    require(pairs==c['paired_original_validation_states'],'Missing paired seed/state comparison')
    for key,group in c['conditions'].items():
        require([r['seed'] for r in group['seeds']]==cfg['seeds'] and group['mean_success_rate']==statistics.mean(r['success_rate'] for r in group['seeds']),'Wrong five-condition mean')
    for key,value in c['differences'].items():
        left,right=key.split('_minus_');expected=[dict(seed=x['seed'],difference_pp=100*(x['success_rate']-y['success_rate'])) for x,y in zip(c['conditions'][left]['seeds'],c['conditions'][right]['seeds'])]
        require(value['seeds']==expected and value['mean_difference_pp']==statistics.mean(r['difference_pp'] for r in expected),'Wrong budget difference')
    rates=[r['success_rate'] for r in s['seeds']]
    require(s['mean_success_rate']==statistics.mean(rates) and s['sample_std_success_rate']==statistics.stdev(rates)
        and s['stable_pass']==(statistics.mean(rates)>=.8 and min(rates)>=.6)
        and backup['joint_optimizer_steps']==backup['auxiliary_bc_minibatches']==backup['matched_pure_bc_optimizer_steps']==sum(r['joint_optimizer_steps'] for r in costs),'Wrong final stability or cost')
    diagnostics={}
    for kind in ('bc','ppo','continued'):
        for mode in ('deterministic','sampled'):
            name=f'{kind}_{mode}'+('_historical_reference' if kind=='bc' else '')
            data=read(base/(name+'.json'))
            require(data['model_sha256']==models[kind] and data['action_mode']==mode and len(data['episodes'])==30
                and {(r['seed'],r['initial_state_id']) for r in data['episodes']}=={(s,i) for s in cfg['seeds'] for i in range(30,40)},'Wrong budget diagnostic coverage')
            diagnostics[name]=data
    drift=read(base/'drift_comparison.json')
    require(drift['independent_torch_kl_verified'] and drift['gradient_updates']==drift['simulator_steps']==0
        and drift['control_summary_sha256']==sha(parent_base/'drift_summary.json')
        and drift['treatment_summary_sha256']==sha(base/'drift_summary.json')
        and read(base/'drift_summary.json')['stage_summary_sha256']==sha(base/'audit/summary.json'),'Wrong budget drift source')
    return dict(summary=s,comparison=c,backup=backup,prefix=prefix,continued=continued,diagnostics=diagnostics,drift=drift,parent=parent)


def conclusion(evidence):
    s=evidence['summary'];c=evidence['comparison'];delta=c['differences']['long_ppo_bc_minus_short_ppo_bc']['mean_difference_pp']
    text=('长预算达到预定稳定门槛。' if s['stable_pass'] else '长预算仍未达到预定稳定门槛。')
    if delta>0:text+=f'相同方法增加预算后，平均最终成功率提高{delta:.1f}个百分点；这是资源投入的收益，不是模型结构改进。'
    elif delta<0:text+=f'平均最终成功率下降{abs(delta):.1f}个百分点，当前结果不支持仅增加预算就能改善表现。'
    else:text+='长短预算平均最终成功率相同，尚未观察到增加预算的平均收益。'
    matched=c['differences']['long_ppo_bc_minus_long_matched_bc']['mean_difference_pp']
    text+=f'相对完整示范曝光匹配的长纯BC，差值为{matched:+.1f}个百分点；归一化也有差异，不能隔离解释为PPO损失的作用。'
    return text


def render_section(evidence):
    s=evidence['summary'];c=evidence['comparison'];cfg=s['config']
    text='## 25. 方法17：保持学习方法，增加预算能否跨过边界\n\n### 25.1 从持续改善的曲线提出预算假设\n\n方法16的训练成功频率仍在上升，固定最终验证平均53.3%，最差种子30%，尚未稳定通过。因此本轮只将PPO预算由1,003,520增至2,007,040步；沿用同一BC初始化、8维状态＋双84视觉、学习率3e-5、KL限制、奖励、动作探索和0.1×BC损失。绝对评估间隔不变，不同时改视觉、奖励或示范集。\n\n### 25.2 原预算前缀是否真正相同\n\n从原始BC检查点重新训练，在原预算最后一次更新后保存独立快照；保存操作不运行环境，也不消耗训练或示范随机数。三个种子的参数、Adam、归一化、训练前缀和示范日志精确复现方法16；额外的30回合独立回放核对其更新后最终分数。定期更新前评估与这个更新后快照分开。完整重复前缀计入新增计算，不能当作免费恢复。\n\n### 25.3 五组最终比较\n\n| Seed | 共享BC | 短PPO＋BC | 长PPO＋BC | 短匹配纯BC | 长匹配纯BC |\n|---|---:|---:|---:|---:|---:|\n'
    for seed in cfg['seeds']:
        values=[next(r['success_rate'] for r in c['conditions'][k]['seeds'] if r['seed']==seed) for k in KEYS]
        text+='| '+str(seed)+' | '+' | '.join(f'{v:.0%}' for v in values)+' |\n'
    text+='| 平均 | '+' | '.join(f"{c['conditions'][k]['mean_success_rate']:.1%}" for k in KEYS)+' |\n\n'+conclusion(evidence)+'\n\n'
    text+='固定最终模型、全部三个种子、原始验证初态30–39；平均≥80%且最差种子≥60%才算稳定通过。验证集反复用于迭代，只支持探索性比较。两个纯BC对照分别匹配对应预算的全部实际示范批次与采样序列，保持初始归一化，不做PPO交互。\n\n![长短预算与匹配监督五组比较](results/aux_bc_budget/publication/five_conditions.png)\n\n![长预算完整训练曲线](results/aux_bc_budget/final/audit/learning_curves.png)\n\n### 25.4 额外交互和监督计算\n\n| Seed | 新增PPO转移 | 其中重复前缀 | 长组联合步 | 长组BC曝光 | 长纯BC步 |\n|---|---:|---:|---:|---:|---:|\n'
    for r in c['costs']:
        text+=f"| {r['seed']} | {r['new_ppo_transitions']:,} | {r['repeated_prefix_transitions']:,} | {r['joint_optimizer_steps']:,} | {r['auxiliary_sample_exposures']:,} | {r['matched_pure_bc_optimizer_steps']:,} |\n"
    text+='\n本轮新增三个PPO研究运行，共6,021,120个转移，包含3,010,560个重复前缀；另有三个匹配纯BC续训阶段。没有新增初始化拟合或示范；联合辅助监督与纯BC监督分别记账。工程两次尝试共24,576个PPO转移，独立评估和视频交互另计。\n\n### 25.5 行为和示范漂移\n\n| 条件／执行 | 原生成功/30 | 双指接触/30 | 抬升超过2cm/30 |\n|---|---:|---:|---:|\n'
    conditions=[('共享BC','bc',evidence),('短PPO＋BC','ppo',evidence['parent']),
        ('长PPO＋BC','ppo',evidence),('短匹配纯BC','continued',evidence['parent']),('长匹配纯BC','continued',evidence)]
    for label,kind,source in conditions:
        for mode in ('deterministic','sampled'):
            name=f'{kind}_{mode}'+('_historical_reference' if kind=='bc' else '')
            rows=source['diagnostics'][name]['episodes'];suffix='／采样' if mode=='sampled' else '／确定性'
            text+=f"| {label}{suffix} | {sum(r['success'] for r in rows)} | {sum(r['ever_grasp_contact'] for r in rows)} | {sum(r['max_bowl_lift']>.02 for r in rows)} |\n"
    text+='\n接触并不等于稳定夹持；采样回放是固定RNG行为诊断，不能仅因机器人移动就宣称主动探索。\n\n| Seed | 短组模型＋归一化KL | 长组模型＋归一化KL | 短组示范MSE | 长组示范MSE |\n|---|---:|---:|---:|---:|\n'
    for r in evidence['drift']['seeds']:
        values=r['conditions']['final_model_final_norm'];a,b=values['control'],values['treatment']
        text+=f"| {r['seed']} | {a['kl_bc_to_candidate_mean']:.4f} | {b['kl_bc_to_candidate_mean']:.4f} | {a['teacher_action_mse']:.6f} | {b['teacher_action_mse']:.6f} |\n"
    text+='\nKL与MSE在相同训练示范观察上测量，不是PPO更新早停KL，也不替代原始起点成功率。\n\n### 25.6 视频与复现范围\n\n新增27段原始视频、8个预定demo，固定首种子701和初态30–32，demo固定初态30。覆盖长短预算、匹配监督、学习进度及确定性／采样回放；3条历史来源只复用、不重复计数。模型与视频留在5090的outputs/aux_bc_budget；归档为同机SHA完整性核验，没有独立第二副本。下一轮依据完整成功率、训练趋势与失败阶段选择干预，不根据最佳种子或单段视频决定。\n'
    return text


def append_budget_results(text):
    evidence=load_final_evidence()
    if evidence is None:return text
    old='累计 **89 次研究训练、63,174,656 个 PPO 训练转移**。';require(old in text,'Missing method16 training ledger')
    text=text.replace(old,'再加入方法17三个长预算运行，累计 **92 次研究训练、69,195,776 个 PPO 训练转移**。',1)
    old='全部研究现有 405 段原始回放和 70 段预定并排 demo';require(old in text,'Missing method16 video ledger')
    text=text.replace(old,'全部研究现有 432 段原始回放和 78 段预定并排 demo',1)
    text=text.replace('目前没有该长预算方案的结果。','长预算对照的完整结果见第25节。')
    section=render_section(evidence);marker='## 参考资料'
    return text.replace(marker,section+'\n'+marker,1) if marker in text else text+'\n'+section
