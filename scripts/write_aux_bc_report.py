"""Render method16 only from complete, hash-verified four-condition evidence."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

ROOT=Path(__file__).resolve().parents[1]
KEYS=('bc_only','ppo_only','ppo_plus_bc','matched_bc_continuation')
LABELS={'bc_only':'共享BC初始化','ppo_only':'方法15：PPO','ppo_plus_bc':'方法16：PPO＋0.1BC','matched_bc_continuation':'匹配纯BC续训'}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def require(ok,message):
    if not ok:raise ValueError(message)


def final_rows(path,steps):
    rows=list(csv.DictReader(path.open()));last=max(int(r['evaluation']) for r in rows)
    final=[r for r in rows if int(r['evaluation'])==last]
    require([int(r['initial_state_id']) for r in final]==list(range(30,40))
        and all(int(r['step'])==steps and float(r['success']) in (0.,1.) and float(r['return'])==float(r['success']) for r in final),
        'Missing original-state native final evaluation')
    return final


def load_final_evidence(base=None):
    base=Path(base) if base is not None else ROOT/'doc/results/aux_bc/final'
    if not base.exists():return None
    hashes=read(base/'archive_sha256.json')
    require(set(hashes)=={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete method16 archive hash coverage')
    for name,digest in hashes.items():require(sha(base/name)==digest,'Changed method16 archive member: '+name)
    summary=read(base/'audit/summary.json');cfg=summary['config'];campaign=read(base/'campaign_status.json');backup=read(base/'backup_verified.json')
    comparison=read(base/'comparison/summary.json');continued=read(base/'continued_bc/audit/summary.json')
    config_path=ROOT/'configs/native-5090/auxiliary-bc/formal.json';parent=ROOT/'doc/results/bc_learning_rate/final'
    for name,digest in read(parent/'archive_sha256.json').items():require(sha(parent/name)==digest,'Changed method15 reference archive')
    previous=read(parent/'audit/summary.json')
    require(cfg==read(config_path) and not cfg['engineering_smoke'] and cfg['seeds']==[701,702,703]
        and cfg['steps']==1003520 and cfg['auxiliary_bc']['coefficient']==.1
        and cfg['learning_rate']==3e-5 and campaign['project_commit']=='9010353b08b8bc59868507cfddaf7ef608a20000'
        and campaign['config_sha256']==sha(config_path) and campaign['summary_sha256']==sha(base/'audit/summary.json')
        and campaign['comparison_sha256']==sha(base/'comparison/summary.json')
        and campaign['continued_bc_summary_sha256']==sha(base/'continued_bc/audit/summary.json'), 'Unmatched formal protocol or provenance')
    for status,count in [(campaign,11),(read(base/'stage_status.json'),8)]:
        require(status['phase']=='complete' and status['active_pid'] is None and len(status['completed'])==count
            and all(r['exit_code']==0 for r in status['completed']), 'Incomplete formal campaign')
    require(backup['verified_sha256'] and backup['storage_scope']=='single_host' and not backup['independent_second_copy']
        and backup['research_training_runs']==3 and backup['ppo_transitions']==3010560
        and backup['new_initialization_updates']==backup['new_supervised_initialization_phases']==0
        and backup['shared_historical_initialization_updates']==30000 and backup['shared_demonstration_transitions']==6369
        and backup['matched_pure_bc_phases']==3 and backup['matched_pure_bc_ppo_transitions']==0
        and backup['raw_videos']==21 and backup['demos']==7 and backup['reused_raw_videos']==3, 'Wrong computation or video accounting')
    require(comparison['verified'] and not comparison['engineering_only'] and comparison['config']==cfg
        and set(comparison['conditions'])==set(KEYS) and len(comparison['costs'])==3, 'Incomplete four-condition comparison')
    costs=[];paired=[];models={k:{} for k in ('bc','ppo','continued')}
    for row in summary['seeds']:
        seed=row['seed'];folder=base/'ppo'/f'seed{seed}';pure=base/'continued_bc'/f'seed{seed}'
        manifest=read(folder/'manifest.json');aux=read(folder/'auxiliary_accounting.json');sup=read(pure/'continuation_accounting.json')
        require(not manifest['project_dirty'] and manifest['project_commit']==campaign['project_commit'] and manifest['config']==cfg
            and row['steps']==row['actual_model_steps']==cfg['steps'] and row['parameter_count']==997711
            and row['auxiliary_bc']['verified'] and row['bc_reuse']['verified']
            and row['bc_reuse']['new_supervised_updates']==0, 'Unfrozen or incomplete training row')
        cost=next(x for x in comparison['costs'] if x['seed']==seed);old=next(x for x in previous['seeds'] if x['seed']==seed)
        require(aux['joint_optimizer_steps']==aux['auxiliary_minibatches']==sup['continuation_optimizer_steps']==cost['joint_optimizer_steps']==cost['matched_pure_bc_optimizer_steps']
            and aux['sample_exposures']==sup['sample_exposures']==cost['auxiliary_sample_exposures']==256*aux['joint_optimizer_steps']
            and aux['indices_sha256']==sup['indices_sha256']==cost['matched_indices_sha256']
            and aux['new_initialization_updates']==sup['new_initialization_updates']==0 and sup['ppo_transitions']==0
            and aux['ppo_transitions']==cfg['steps'] and aux['coefficient']==sup['coefficient']==.1
            and sup['independent_critic_heads_unchanged'] and sup['frozen_norm_count']==6369.0001,
            'Unmatched auxiliary computation or pure BC control')
        require(old['bc_initialization']['bc_model_sha256']==row['bc_initialization']['bc_model_sha256']
            ==cfg['bc_reuse']['seeds'][str(seed)]['files_sha256']['bc_model.zip'], 'Different BC initializer')
        groups={'bc_only':final_rows(folder/'bc_validation.csv',0)}
        # Method15 final native evaluations are stored in its immutable evidence ZIP.
        with zipfile.ZipFile(parent/'audit/evidence.zip') as z:
            import io
            values=list(csv.DictReader(io.StringIO(z.read(f'seed{seed}/validation.csv').decode())))
        last=max(int(v['evaluation']) for v in values);groups['ppo_only']=[v for v in values if int(v['evaluation'])==last]
        require([int(v['initial_state_id']) for v in groups['ppo_only']]==list(range(30,40))
            and all(int(v['step'])==cfg['steps'] and float(v['return'])==float(v['success']) for v in groups['ppo_only']), 'Missing method15 final scores')
        groups['ppo_plus_bc']=final_rows(folder/'validation.csv',cfg['steps'])
        groups['matched_bc_continuation']=final_rows(pure/'validation.csv',0)
        for kind,values in groups.items():
            score=statistics.mean(float(v['success']) for v in values)
            stored=next(x for x in comparison['conditions'][kind]['seeds'] if x['seed']==seed)
            require(stored['success_rate']==score and stored['episodes']==10 and stored['successes']==sum(float(v['success']) for v in values), 'Comparison differs from native CSV')
        for index,state in enumerate(range(30,40)):
            paired.append(dict(seed=seed,initial_state_id=state,**{k:int(float(v[index]['success'])) for k,v in groups.items()}))
        costs.append(cost);models['bc'][str(seed)]=row['bc_initialization']['bc_model_sha256'];models['ppo'][str(seed)]=row['checkpoint_sha256']['final_model.zip'];models['continued'][str(seed)]=sup['model_sha256']
    require([r['seed'] for r in summary['seeds']]==cfg['seeds'] and paired==comparison['paired_original_validation_states'], 'Missing paired seed/state coverage')
    for key,values in comparison['conditions'].items():
        require([x['seed'] for x in values['seeds']]==cfg['seeds']
            and values['mean_success_rate']==statistics.mean(x['success_rate'] for x in values['seeds']), 'Wrong condition mean')
    for key,values in comparison['differences'].items():
        left,right=key.split('_minus_');a=comparison['conditions'][left];b=comparison['conditions'][right]
        expected=[dict(seed=x['seed'],difference_pp=100*(x['success_rate']-y['success_rate'])) for x,y in zip(a['seeds'],b['seeds'])]
        require(values['seeds']==expected and values['mean_difference_pp']==statistics.mean(x['difference_pp'] for x in expected),'Wrong paired difference')
    scores=[r['success_rate'] for r in summary['seeds']]
    require(summary['mean_success_rate']==statistics.mean(scores) and summary['sample_std_success_rate']==statistics.stdev(scores)
        and summary['stable_pass']==(statistics.mean(scores)>=.8 and min(scores)>=.6)
        and backup['joint_optimizer_steps']==backup['auxiliary_bc_minibatches']==backup['matched_pure_bc_optimizer_steps']==sum(c['joint_optimizer_steps'] for c in costs), 'Wrong aggregate decision or update count')
    diagnostics={}
    for kind in ('bc','ppo','continued'):
        for mode in ('deterministic','sampled'):
            name=f'{kind}_{mode}'+('_historical_reference' if kind=='bc' else '')
            data=read(base/f'{name}.json');episodes=data['episodes']
            require(data['model_sha256']==models[kind] and data['action_mode']==mode and len(episodes)==30
                and {(x['seed'],x['initial_state_id']) for x in episodes}=={(s,i) for s in cfg['seeds'] for i in range(30,40)}, 'Missing diagnostic coverage')
            diagnostics[name]=data
    drift=read(base/'drift_comparison.json');drift_summary=read(base/'drift_summary.json')
    require(drift['independent_torch_kl_verified'] and drift['gradient_updates']==drift['simulator_steps']==0
        and drift['treatment_summary_sha256']==sha(base/'drift_summary.json')
        and drift_summary['stage_summary_sha256']==sha(base/'audit/summary.json'), 'Wrong offline drift provenance')
    progress_root=ROOT/'doc/results/aux_bc/learning_progress'
    for name,digest in read(progress_root/'archive_sha256.json').items():require(sha(progress_root/name)==digest,'Changed learning-progress evidence')
    progress=read(progress_root/'summary.json')
    require(progress['source_summary_sha256']==sha(base/'audit/summary.json') and progress['ppo_transitions_added']==progress['gradient_updates_added']==0,
        'Learning-progress analysis refers to another group')
    with zipfile.ZipFile(base/'audit/evidence.zip') as z:
        import io
        for row in progress['seeds']:
            seed=row['seed'];totals=[[0,0] for _ in range(4)]
            for worker in range(4):
                text=z.read(f'seed{seed}/train_{worker}.monitor.csv').decode()
                values=csv.DictReader(line for line in text.splitlines() if not line.startswith('#'));length=0
                for v in values:
                    length+=int(v['l']);index=(length*4-1)//(cfg['steps']//4)
                    require(0<=index<4,'Invalid archived episode end')
                    totals[index][0]+=1;totals[index][1]+=v['is_success']=='True'
            require(totals==[[q['episodes'],q['successes']] for q in row['native_training_quarters']], 'Quarter trend differs from archived native logs')
    return dict(summary=summary,comparison=comparison,continued=continued,backup=backup,diagnostics=diagnostics,drift=drift,learning_progress=progress)


def conclusion(evidence):
    s=evidence['summary'];c=evidence['comparison'];d=c['differences']
    result=('联合训练达到预定稳定门槛，可以推进任务难度并继续验证组件必要性。' if s['stable_pass'] else
        '联合训练尚未达到预定稳定门槛，放碗仍是当前方法的边界。')
    delta=d['ppo_plus_bc_minus_matched_bc_continuation']['mean_difference_pp']
    if delta>0:result+='在相同示范曝光下，联合训练的平均成功率高于纯BC续训；这是整个在线训练流程的比较，尚不能归因为PPO损失的单独作用。'
    elif delta<0:result+='在相同示范曝光下，联合训练的平均成功率低于纯BC续训，当前证据不支持PPO带来额外收益。'
    else:result+='联合训练与匹配纯BC续训均值相同；这不代表逐种子或逐初态行为相同，也未证明PPO提供额外收益。'
    return result


def render_section(evidence):
    s=evidence['summary'];c=evidence['comparison'];cfg=s['config']
    text='## 24. 方法16：训练中持续约束示范动作能否减少遗忘\n\n### 24.1 从“降低学习率仍失败”到新的可检验假设\n\n方法15减少了策略漂移并保留更多抓取、抬升行为，但完整放置仍未成功。因此直接在方法15上加入固定0.1权重的示范负对数似然（NLL），其余设置保持相同。沿用同一BC初始化、初始动作std、学习率3e-5、原始任务起点、8维状态＋双84视觉、grasp-pose奖励及target_kl=0.02；没有同时更换视觉或缩小探索噪声。\n\n每个实际PPO优化步，在原有KL停止判断之后独立采样256个既有训练示范，再优化PPO损失＋0.1×BC损失。它们是一个联合优化步。示范读取当前状态归一化统计，但不更新统计；数据仍为原来29条成功轨迹的6369个转移，不增加物体真值输入或新示范。NLL同时更新共享视觉特征、actor与动作方差，因此不能把效果只解释为保留动作均值。\n\n### 24.2 四组对照：额外监督是否足以解释改善\n\n纯BC续训从同一初始化出发，按对应联合训练实际使用的监督批次数、采样顺序、批大小、系数及学习率继续拟合；没有PPO环境交互，归一化保持原始BC统计。它与联合组的差异包括在线归一化，因而比较的是完整在线训练流程，不是仅有PPO损失的因果消融。\n\n| Seed | 共享BC初始化 | 方法15：PPO | 方法16：PPO＋BC | 匹配纯BC续训 |\n|---|---:|---:|---:|---:|\n'
    for seed in cfg['seeds']:
        values=[next(r['success_rate'] for r in c['conditions'][k]['seeds'] if r['seed']==seed) for k in KEYS]
        text+='| '+str(seed)+' | '+' | '.join(f'{v:.0%}' for v in values)+' |\n'
    text+='| 平均 | '+' | '.join(f"{c['conditions'][k]['mean_success_rate']:.1%}" for k in KEYS)+' |\n\n'
    text+=conclusion(evidence)+'\n\n'
    for name,label in [('ppo_plus_bc_minus_ppo_only','联合训练相对方法15'),('ppo_plus_bc_minus_bc_only','联合训练相对原始BC'),('ppo_plus_bc_minus_matched_bc_continuation','联合训练相对匹配纯BC续训')]:
        text+=f"{label}：平均 {c['differences'][name]['mean_difference_pp']:+.1f} 个百分点。\n\n"
    text+='固定最终预算、全部种子、原始验证初态30–39。反复使用的验证集仅支持探索性研究，不作全新测试泛化声明；采样回放不替代确定性主成绩。\n\n'
    text+='![共享初始化下的四组最终比较](results/aux_bc/publication/four_conditions.png)\n\n![方法16完整训练曲线](results/aux_bc/final/audit/learning_curves.png)\n\n'
    text+='### 24.3 联合优化和额外监督计算分别记账\n\n'
    text+='| Seed | PPO转移 | 实际联合优化步 | 辅助BC样本曝光 | 纯BC续训步 | 纯BC的PPO转移 |\n|---|---:|---:|---:|---:|---:|\n'
    for r in c['costs']:
        text+=f"| {r['seed']} | {r['ppo_plus_bc_steps']:,} | {r['joint_optimizer_steps']:,} | {r['auxiliary_sample_exposures']:,} | {r['matched_pure_bc_optimizer_steps']:,} | 0 |\n"
    text+='\n新增三个PPO研究运行和三个匹配纯BC续训阶段，没有新增初始化拟合。历史6369个示范转移、三个初始化共30000次监督更新及13238个教师采集物理步继续保留。辅助BC批次与纯BC续训均增加计算；同PPO交互预算不等于同计算量，联合步也不重复算成两个优化器步。工程复现、验证及视频交互另计。\n\n'
    text+='### 24.4 行为变化和示范上的漂移\n\n| 组别／执行 | 原生成功/30 | 双指接触/30 | 抬升超过2cm/30 |\n|---|---:|---:|---:|\n'
    for name,data in evidence['diagnostics'].items():
        label=('共享BC' if name.startswith('bc_') else '匹配纯BC续训' if name.startswith('continued_') else 'PPO＋BC')
        label+='／采样' if '_sampled' in name else '／确定性';rows=data['episodes']
        text+=f"| {label} | {sum(r['success'] for r in rows)} | {sum(r['ever_grasp_contact'] for r in rows)} | {sum(r['max_bowl_lift']>.02 for r in rows)} |\n"
    text+='\n双指接触不等于稳定抓持；采样动作只是一种固定RNG诊断，不能仅凭机械臂运动宣称主动探索。\n\n'
    text+='| Seed | 方法15：模型＋归一化KL | 方法16：模型＋归一化KL | 方法15：示范动作MSE | 方法16：示范动作MSE |\n|---|---:|---:|---:|---:|\n'
    for row in evidence['drift']['seeds']:
        values=row['conditions']['final_model_final_norm'];a,b=values['control'],values['treatment']
        text+=f"| {row['seed']} | {a['kl_bc_to_candidate_mean']:.4f} | {b['kl_bc_to_candidate_mean']:.4f} | {a['teacher_action_mse']:.6f} | {b['teacher_action_mse']:.6f} |\n"
    text+='\n这里的KL是固定训练示范上、环境裁剪前的七维高斯分布变化，不是PPO早停用的近似KL，也不等于闭环成功概率。训练示范上的拟合与原始起点的实际任务成功分别判断。\n\n'
    text+='### 24.5 固定视频与复现范围\n\n新增21段原始视频和7个预定demo，固定首个种子701与初态30–32；demo固定初态30，覆盖四组最终比较、匹配监督对照、训练进度和确定性／采样探索。3条既有来源视频不重复计数。模型和视频保存在5090的outputs/aux_bc，Git保存结果和来源索引；归档为同机SHA校验，没有独立第二副本。\n'
    text+='\n### 24.6 下一项决策：先检验是否仍受训练预算限制\n\n三个种子的原生训练成功率都随交互四分位持续上升；完整回合按结束时的累计交互位置分组。\n\n| Seed | 第一季度 | 第二季度 | 第三季度 | 第四季度 |\n|---|---:|---:|---:|---:|\n'
    for row in evidence['learning_progress']['seeds']:
        text+='| '+str(row['seed'])+' | '+' | '.join(f"{q['successes']}/{q['episodes']}（{q['success_rate']:.1%}）" for q in row['native_training_quarters'])+' |\n'
    text+='\n训练初态与验证初态不同，以上趋势不是泛化分数。最终原始验证也比半预算点有所提高，但跨种子仍不稳定。下一轮优先只增加训练预算到2,007,040步，保持方法16的初始化、模型、奖励、探索和BC系数，继续配置同示范曝光的纯BC对照。先做工程前缀一致性检查，再冻结三个完整预算种子。增加预算属于训练资源对照，不冒充新模型；目前没有该长预算方案的结果。\n'
    return text


def append_aux_bc_results(text):
    evidence=load_final_evidence()
    if evidence is None:return text
    old='累计 **86 次研究训练、60,164,096 个 PPO 训练转移**。'
    require(old in text,'Missing previous PPO ledger')
    text=text.replace(old,'再加入方法16三个联合训练运行，累计 **89 次研究训练、63,174,656 个 PPO 训练转移**。',1)
    old='全部研究现有 384 段原始回放和 63 段预定并排 demo';require(old in text,'Missing previous video ledger')
    text=text.replace(old,'全部研究现有 405 段原始回放和 70 段预定并排 demo',1)
    text=text.replace('当前只确定下一项研究问题，尚无该方法的成绩。','这一干预及其匹配纯BC续训对照的完整结果见第24节。')
    section=render_section(evidence);marker='## 参考资料'
    return text.replace(marker,section+'\n'+marker,1) if marker in text else text+'\n'+section
