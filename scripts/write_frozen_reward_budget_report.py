"""Report the frozen-vision sparse-reward budget comparison from complete evidence."""
import argparse
import csv
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from audit_frozen_bc_stage import final_rows
from rl_project.frozen_reward_budget_gate import required_archive_files

def load_evidence(base,engineering=False):
    """Validate complete long-budget evidence, exact prefix and the bound short-budget parent."""
    hashes=read(base/'archive_sha256.json')
    require(set(hashes)=={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete results archive')
    for name,digest in hashes.items():require(sha(base/name)==digest,'Changed archived evidence: '+name)
    proof=read(base/'verification.json');cfg=proof['config']
    require(proof['passed'] and proof['engineering_only']==engineering==cfg['engineering_smoke'],'Wrong result scope')
    require(set(hashes)==required_archive_files(cfg['seeds']),'Incomplete required results payload')
    require(cfg==read(ROOT/'configs/native-5090/frozen-siglip-reward-budget'/('smoke.json' if engineering else 'formal.json')),'Wrong archived configuration')
    require(cfg['seeds']==([997,998,999] if engineering else [701,702,703]) and cfg['steps']==(4096 if engineering else 4014080),'Incomplete planned seeds/budget')
    require(proof['ppo_transitions']==3*cfg['steps'] and proof['new_bc_initialization_updates']==0 and proof['inherited_bc_initialization_updates']==30000
        and proof['independent_replay_episodes']==360 and proof['exact_replay_pairs']==180 and proof['probability_checked_models']==9,
        'Incomplete learning/replay accounting')
    require(proof['raw_videos']==18+6*(len(cfg['retained_steps'])+1) and proof['demos']==8+len(cfg['retained_steps']),'Incomplete videos')
    summary=read(base/'training_audit.json');require(summary['config']==cfg and [r['seed'] for r in summary['seeds']]==cfg['seeds'],'Wrong primary summary')
    records=read(base/'diagnostics.json')['episodes']
    expected={(seed,kind,mode,sid) for seed in cfg['seeds'] for kind in KINDS for mode in ('deterministic','sampled') for sid in range(30,40)}
    require(len(records)==180 and {(r['seed'],r['kind'],r['mode'],r['initial_state_id']) for r in records}==expected,'Repeated or missing evaluation samples')
    require(proof['exact_prefix_verified'] and proof['prefix_steps']==cfg['budget_extension']['prefix_steps']
        and proof['repeated_prefix_transitions']==3*proof['prefix_steps'] and proof['independent_prefix_replay_episodes']==30,'Missing original-budget prefix')
    prefix_proof=read(base/'prefix_replay_verification.json')
    require(prefix_proof['passed'] and prefix_proof['engineering_only']==engineering
        and proof['prefix_replay_verification_sha256']==sha(base/'prefix_replay_verification.json'),'Wrong boundary replay provenance')
    groups={k:[] for k in KINDS};pairs=[];curves={};costs=[];prefix_scores={}
    for seed in cfg['seeds']:
        run=base/'ppo'/f'seed{seed}';pure=base/'pure_bc'/f'seed{seed}';manifest=read(run/'manifest.json')
        require(manifest['config']==cfg and not manifest['project_dirty'] and manifest['seed']==seed,'Unfrozen model provenance')
        row=next(r for r in proof['seeds'] if r['seed']==seed);audit=next(r for r in summary['seeds'] if r['seed']==seed)
        for key in audit:require(row[key]==audit[key],'Independent archive audit differs')
        boundary=next(r for r in proof['prefixes'] if r['seed']==seed)
        replayed=next(r for r in prefix_proof['seeds'] if r['seed']==seed)
        require(all(replayed[k]==v for k,v in boundary.items()) and boundary['independent_final_evaluation_rows_matched']==10
            and boundary['policy_parameters_exact'] and boundary['optimizer_state_exact']
            and boundary['observation_and_return_normalization_exact'] and boundary['auxiliary_batch_log_exact'],'Unverified prefix identity')
        prefix_csv=base/'prefix'/f'seed{seed}'/'independent_validation.csv'
        require(sha(prefix_csv)==boundary['validation_sha256'],'Boundary validation changed')
        prefix_scores[str(seed)]=statistics.mean(float(r['success']) for r in final_rows(prefix_csv,0))
        a=read(run/'auxiliary_accounting.json');b=read(pure/'continuation_accounting.json');bc=read(run/'bc_initialization.json')
        require(a['auxiliary_minibatches']==a['joint_optimizer_steps']==b['continuation_optimizer_steps']==row['matched_bc_optimizer_steps']
            and a['indices_sha256']==b['indices_sha256'] and a['sample_exposures']==b['sample_exposures']==256*a['auxiliary_minibatches']
            and b['ppo_transitions']==0 and a['ppo_transitions']==cfg['steps'] and a['new_initialization_updates']==0 and a['inherited_initialization_updates']==10000,
            'Unmatched supervised exposure or learning budget')
        require(b['independent_critic_heads_unchanged'] and b['frozen_norm_count']==6369.0001,'Wrong pure BC control')
        mapping={'bc':(run/'bc_validation.csv',0),'ppo':(run/'validation.csv',cfg['steps']),'pure_bc':(pure/'validation.csv',0)}
        final={k:final_rows(path,step) for k,(path,step) in mapping.items()}
        for kind,rows in final.items():
            rates=[float(r['success']) for r in rows];rate=statistics.mean(rates)
            expected_rate=row[{'bc':'bc_success_rate','ppo':'success_rate','pure_bc':'matched_bc_success_rate'}[kind]]
            require(rate==expected_rate,'Score differs from actual CSV')
            groups[kind].append(dict(seed=seed,success_rate=rate,episodes=10,successes=sum(rates)))
            for r in rows:
                d=next(x for x in records if x['seed']==seed and x['kind']==kind and x['mode']=='deterministic' and x['initial_state_id']==int(r['initial_state_id']))
                require(float(d['success'])==float(r['success']) and abs(d['final_goal_gap']-float(r['goal_gap']))<=1e-7,'Replay and primary validation differ')
        for sid in range(30,40):
            pairs.append(dict(seed=seed,initial_state_id=sid,**{k:int(float(next(r for r in rows if int(r['initial_state_id'])==sid)['success'])) for k,rows in final.items()}))
        with (run/'validation.csv').open() as f:raw=list(csv.DictReader(f))
        evaluations={}
        for r in raw:evaluations.setdefault(int(r['evaluation']),[]).append(r)
        by_step={}
        for evaluation,rows in sorted(evaluations.items()):
            require(len(rows)==10 and [int(r['initial_state_id']) for r in rows]==list(range(30,40))
                and len({int(r['step']) for r in rows})==1,'Incomplete learning-curve evaluation')
            by_step[int(rows[0]['step'])]=rows
        curves[str(seed)]=[dict(step=step,success_rate=statistics.mean(float(r['success']) for r in rows),
            timing='final post-update' if step==cfg['steps'] else 'scheduled pre-update') for step,rows in sorted(by_step.items())]
        enc=read(run/'encoder_checks.json')
        require(enc['weights_and_buffers_unchanged'] and enc['no_encoder_gradients'] and enc['no_encoder_optimizer_parameters'],'Encoder not frozen')
        costs.append(dict(seed=seed,ppo_transitions=cfg['steps'],bc_initialization_updates=0,bc_initialization_seconds=0,inherited_bc_initialization_updates=10000,
            auxiliary_batches=a['auxiliary_minibatches'],auxiliary_sample_exposures=a['sample_exposures'],matched_bc_updates=b['continuation_optimizer_steps'],
            encoder_calls=enc['encoding_calls'],encoded_images=enc['encoded_images'],training_seconds=enc['training_seconds']))
    require(sum(r['auxiliary_batches'] for r in costs)==proof['auxiliary_batches']==proof['matched_pure_bc_updates'],'Total cost differs')
    rates=[r['success_rate'] for r in groups['ppo']]
    require(proof['mean_success_rate']==statistics.mean(rates) and proof['sample_std_success_rate']==statistics.stdev(rates)
        and proof['stable_pass']==(statistics.mean(rates)>=.8 and min(rates)>=.6),'Wrong aggregate or stability claim')
    from write_frozen_reward_report import load_evidence as load_parent
    parent_path=ROOT/cfg['budget_extension']['parent_archive']
    parent=load_parent(parent_path,engineering);old=parent['proof']['config']
    require(cfg['reward_mode']=='sparse' and cfg['reward']=='libero_native_sparse_success'
        and old['reward']==cfg['reward'] and old['reward_mode']==cfg['reward_mode'],'Wrong sparse-budget contrast')
    require(cfg['parent_config_sha256']==sha(ROOT/cfg['parent_config']) and read(ROOT/cfg['parent_config'])==old,'Wrong direct parent protocol')
    for key in ('task','seeds','envs','horizon','learning_rate','target_kl','grasp_pose','eval_state_ids',
        'visual_input_contract','ppo_parameters','auxiliary_bc','bc_initialization'):
        require(cfg[key]==old[key],'Additional parent intervention: '+key)
    require(cfg['steps']==2*old['steps'] and proof['prefix_steps']==old['steps']
        and proof['source_parent_archive_sha256']==parent['archive_sha256']==cfg['budget_extension']['parent_archive_sha256'],
        'Wrong budget factor or parent archive')
    for seed in cfg['seeds']:
        original=final_rows(parent_path/'ppo'/f'seed{seed}'/'validation.csv',old['steps'])
        repeated=final_rows(base/'prefix'/f'seed{seed}'/'independent_validation.csv',0)
        require(len(original)==len(repeated)==10,'Missing boundary outcomes')
        for x,y in zip(original,repeated):
            require(all(abs(float(x[k])-float(y[k]))<=1e-7 for k in ('episode','initial_state_id','return','success','goal_gap')),'Original final score not reproduced')
        reuse=read(base/'ppo'/f'seed{seed}'/'initialization_reuse.json');expected=cfg['bc_reuse']['seeds'][str(seed)]
        previous=next(r for r in parent['proof']['seeds'] if r['seed']==seed)
        require(reuse['new_supervised_updates']==0 and reuse['inherited_supervised_updates']==10000
            and reuse['copied_files_sha256']==expected['files_sha256'],'Wrong initializer reuse')
        for name in ('bc_model.zip','bc_vecnormalize.pkl','bc_optimizer.pt'):
            require(expected['files_sha256'][name]==previous['checkpoint_sha256'][name],'Parent initializer bytes differ')
    for key,oldkey in [('short_ppo','ppo'),('short_pure_bc','pure_bc')]:groups[key]=parent['groups'][oldkey]
    for row in pairs:
        previous=next(r for r in parent['paired_states'] if r['seed']==row['seed'] and r['initial_state_id']==row['initial_state_id'])
        require(row['bc']==previous['bc'],'Shared initialization evaluation differs')
        row.update(short_ppo=previous['ppo'],short_pure_bc=previous['pure_bc'])
    return dict(proof=proof,groups=groups,paired_states=pairs,curves=curves,costs=costs,diagnostics=records,
        archive_sha256=sha(base/'archive_sha256.json'),engineering_only=engineering,
        parent_archive=str(parent_path.relative_to(ROOT)),parent_archive_sha256=parent['archive_sha256'],
        parent_curves=parent['curves'],parent_costs=parent['costs'],prefix_scores=prefix_scores)


KINDS=('bc','ppo','pure_bc')
LABELS={'bc':'Shared BC','ppo':'Long PPO + BC','pure_bc':'Long matched BC',
    'short_ppo':'Short PPO + BC','short_pure_bc':'Short matched BC'}


def render(evidence,output):
    """Render five final-policy groups, timing-aware learning curves and complete cost accounting."""
    proof=evidence['proof'];cfg=proof['config'];groups=evidence['groups'];engineering=evidence['engineering_only']
    order=['bc','short_ppo','ppo','short_pure_bc','pure_bc']
    means={k:statistics.mean(r['success_rate'] for r in groups[k]) for k in order}
    output.mkdir(parents=True,exist_ok=False)
    title='工程验证输出（不纳入研究结果）' if engineering else '方法20：保持冻结视觉和稀疏奖励，增加训练预算是否有效'
    text=f'# {title}\n\n'
    text+='直接对照方法19：复用逐字节相同的BC策略与初始归一化，保持原生成功奖励，只把PPO交互预算加倍。双相机原生224、冻结SigLIP、8维状态、示范、PPO设置和0.1系数持续BC约束不变。训练、离线示范、评估和视频的策略输入流程一致。\n\n'
    if engineering:text+='以下用于验证归档与报告程序，短预算工程种子不与正式结果混合，也不用于调参。\n\n'
    text+='| Seed | '+' | '.join(LABELS[k] for k in order)+' |\n|---|'+'---:|'*len(order)+'\n'
    for seed in cfg['seeds']:
        text+='| '+str(seed)+' | '+' | '.join(f"{100*next(r['success_rate'] for r in groups[k] if r['seed']==seed):.0f}%" for k in order)+' |\n'
    text+='| 平均 | '+' | '.join(f'{100*means[k]:.1f}%' for k in order)+' |\n\n'
    text+=f"全部三个种子各完成{cfg['steps']:,}步，以最后一次更新后的模型在原始验证初态30–39上的原生成功率为主。稳定门槛平均≥80%、最差≥60%，本轮{'达到' if proof['stable_pass'] else '未达到'}。测试初态40–49未使用。\n\n"
    text+=f"增加预算后，相对相同初始化的短预算PPO＋BC，均值变化{100*(means['ppo']-means['short_ppo']):+.1f}个百分点；相对共享BC变化{100*(means['ppo']-means['bc']):+.1f}个百分点。仅三个种子、十个反复使用的验证初态，不把均值差直接当作统计显著性或跨任务泛化结论。这是额外资源的对照，不是模型结构改进；也不能据此推断稀疏奖励优于塑形。\n\n"
    text+=f"长预算PPO＋BC相对其监督曝光匹配纯BC变化{100*(means['ppo']-means['pure_bc']):+.1f}个百分点。纯BC固定初始归一化，在线PPO更新归一化，该比较不能孤立归因于PPO损失。长预算增加在线交互和实际优化／监督计算；纯BC分别匹配两档的全部实际示范批次与顺序，不只匹配延长部分。\n\n"
    text+=f"原预算{proof['prefix_steps']:,}步更新后快照的参数、Adam、归一化与完整训练前缀精确复现；30回合独立验证复现原最终成绩。新增训练中包含{proof['repeated_prefix_transitions']:,}个重跑前缀转移，全部计入成本。该快照不在训练中额外评估，也不替换固定长预算最终分数。\n\n"
    text+='| 策略 | 模式 | 成功 / 30 | 曾双指接触 / 30 | 抬升超过2cm / 30 |\n|---|---|---:|---:|---:|\n'
    for kind in KINDS:
        for mode in ('deterministic','sampled'):
            rows=[r for r in evidence['diagnostics'] if r['kind']==kind and r['mode']==mode]
            text+=f"| {LABELS[kind]} | {mode} | {sum(r['success'] for r in rows)} | {sum(r['ever_grasp_contact'] for r in rows)} | {sum(r['max_bowl_lift']>.02 for r in rows)} |\n"
    text+='\n接触不等于稳定夹持，抬升不等于完整成功。采样模式只是固定RNG行为诊断；180对重复回放验证一致性，不增加独立评价样本。\n\n'
    parent_batches=sum(r['auxiliary_batches'] for r in evidence['parent_costs'])
    text+=f"成本：新增{proof['ppo_transitions']:,}个PPO训练转移、新增BC初始化拟合0次；共享初始化的历史30,000次监督更新继续单列。本轮辅助BC与匹配纯BC各{proof['auxiliary_batches']:,}批、各{256*proof['auxiliary_batches']:,}次示范曝光；短预算对照各{parent_batches:,}批。编码器推理和训练耗时见comparison.json，不把工程、评估、重渲染或视频动作计作PPO训练步。\n\n"
    text+=f"视频：新增{proof['raw_videos']}段原始录像与{proof['demos']}个预定demo，另引用两条历史短预算录像，不重复计为新增原始素材。固定首种子与初态30–32，demo固定30；包含预算对照、初始化／在线学习、匹配监督、训练进度和动作模式。展示画面缩放不改变原生224策略输入。媒体仅存5090，单机哈希核验，未进行人工画面审阅。\n\n"
    text+='![Same initialization and reward, budget comparison](final_comparison.png)\n\n![Paired learning curves](learning_curves.png)\n'
    (output/'section.md').write_text(text)
    fig,ax=plt.subplots(figsize=(10,4.8));xs=list(range(len(order)))
    ax.bar(xs,[100*means[k] for k in order],color=['#71889b','#b98249','#3d877b','#b98249','#3d877b'],alpha=.7)
    for i,k in enumerate(order):ax.scatter([i-.12,i,i+.12],[100*r['success_rate'] for r in groups[k]],color='black',s=22,zorder=3)
    ax.set_xticks(xs,[LABELS[k] for k in order],rotation=18,ha='right');ax.set_ylim(0,105);ax.set_ylabel('Final native success (%)')
    ax.set_title('Engineering validation only' if engineering else 'Same BC initialization; fixed-budget final; all seeds');fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(output/f'final_comparison.{suffix}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
    for ax,seed in zip(axes,cfg['seeds']):
        for key,label,style in [('parent_curves','Short budget','--'),('curves','Double budget','-')]:
            rows=evidence[key][str(seed)];ax.plot([r['step'] for r in rows],[100*r['success_rate'] for r in rows],style,marker='.',label=label)
        ax.scatter([proof['prefix_steps']],[100*evidence['prefix_scores'][str(seed)]],marker='D',facecolors='none',edgecolors='#8a3d72',label='Prefix post-update',zorder=4)
        ax.set_ylim(0,105);ax.set_title(f'Seed {seed}');ax.set_xlabel('PPO transitions');ax.legend(fontsize=8)
    axes[0].set_ylabel('Native validation success (%)');fig.suptitle('Scheduled pre-update evaluations; final points post-update');fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(output/f'learning_curves.{suffix}',dpi=180)
    plt.close(fig)
    (output/'comparison.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (output/'verification.json').write_text(json.dumps(dict(passed=True,engineering_only=engineering,
        archive_sha256=evidence['archive_sha256'],parent_archive_sha256=evidence['parent_archive_sha256'],
        source_sha256=sha(Path(__file__)),parent_loader_source_sha256=sha(ROOT/'scripts/write_frozen_reward_report.py'),archive_schema_source_sha256=sha(ROOT/'src/rl_project/frozen_reward_budget_gate.py'),
        artifacts={p.name:sha(p) for p in output.iterdir() if p.is_file()},human_visual_review=False),indent=2)+'\n')


def main():
    """Load only complete engineering or formal evidence and create a new report directory."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--engineering-validation',action='store_true');args=ap.parse_args()
    evidence=load_evidence(args.archive,args.engineering_validation);render(evidence,args.output)
    print(json.dumps(dict(passed=True,engineering_only=args.engineering_validation,mean_success_rate=evidence['proof']['mean_success_rate'])))


if __name__=='__main__':main()
