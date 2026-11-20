"""Render frozen-vision comparisons from complete archived evidence only."""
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

KINDS=('bc','ppo','pure_bc')
LABELS={'bc':'SigLIP BC','ppo':'SigLIP PPO + BC','pure_bc':'SigLIP matched BC',
        'cnn_bc':'CNN BC','cnn_ppo':'CNN PPO + BC','cnn_pure_bc':'CNN matched BC'}


def load_evidence(base,engineering=False):
    hashes=read(base/'archive_sha256.json')
    require(set(hashes)=={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete results archive')
    for name,digest in hashes.items():require(sha(base/name)==digest,'Changed archived evidence: '+name)
    proof=read(base/'verification.json');cfg=proof['config']
    require(proof['passed'] and proof['engineering_only']==engineering==cfg['engineering_smoke'],'Wrong result scope')
    require(cfg==read(ROOT/'configs/native-5090/frozen-siglip-bc'/('smoke.json' if engineering else 'formal.json')),'Wrong archived configuration')
    require(cfg['seeds']==([997,998,999] if engineering else [701,702,703]) and cfg['steps']==(2048 if engineering else 2007040),'Incomplete planned seeds/budget')
    require(proof['ppo_transitions']==3*cfg['steps'] and proof['new_bc_initialization_updates']==30000
        and proof['independent_replay_episodes']==360 and proof['exact_replay_pairs']==180 and proof['probability_checked_models']==9,
        'Incomplete learning/replay accounting')
    require(proof['raw_videos']==18+6*len(cfg['retained_steps']) and proof['demos']==5+len(cfg['retained_steps']),'Incomplete videos')
    summary=read(base/'training_audit.json');require(summary['config']==cfg and [r['seed'] for r in summary['seeds']]==cfg['seeds'],'Wrong primary summary')
    records=read(base/'diagnostics.json')['episodes']
    expected={(seed,kind,mode,sid) for seed in cfg['seeds'] for kind in KINDS for mode in ('deterministic','sampled') for sid in range(30,40)}
    require(len(records)==180 and {(r['seed'],r['kind'],r['mode'],r['initial_state_id']) for r in records}==expected,'Repeated or missing evaluation samples')
    groups={k:[] for k in KINDS};pairs=[];curves={};costs=[]
    for seed in cfg['seeds']:
        run=base/'ppo'/f'seed{seed}';pure=base/'pure_bc'/f'seed{seed}';manifest=read(run/'manifest.json')
        require(manifest['config']==cfg and not manifest['project_dirty'] and manifest['seed']==seed,'Unfrozen model provenance')
        row=next(r for r in proof['seeds'] if r['seed']==seed);audit=next(r for r in summary['seeds'] if r['seed']==seed)
        for key in audit:require(row[key]==audit[key],'Independent archive audit differs')
        a=read(run/'auxiliary_accounting.json');b=read(pure/'continuation_accounting.json');bc=read(run/'bc_initialization.json')
        require(a['auxiliary_minibatches']==a['joint_optimizer_steps']==b['continuation_optimizer_steps']==row['matched_bc_optimizer_steps']
            and a['indices_sha256']==b['indices_sha256'] and a['sample_exposures']==b['sample_exposures']==256*a['auxiliary_minibatches']
            and b['ppo_transitions']==0 and a['ppo_transitions']==cfg['steps'] and a['new_initialization_updates']==10000,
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
        costs.append(dict(seed=seed,ppo_transitions=cfg['steps'],bc_initialization_updates=10000,bc_initialization_seconds=bc['seconds'],
            auxiliary_batches=a['auxiliary_minibatches'],auxiliary_sample_exposures=a['sample_exposures'],matched_bc_updates=b['continuation_optimizer_steps'],
            encoder_calls=enc['encoding_calls'],encoded_images=enc['encoded_images'],training_seconds=enc['training_seconds']))
    require(sum(r['auxiliary_batches'] for r in costs)==proof['auxiliary_batches']==proof['matched_pure_bc_updates'],'Total cost differs')
    rates=[r['success_rate'] for r in groups['ppo']]
    require(proof['mean_success_rate']==statistics.mean(rates) and proof['sample_std_success_rate']==statistics.stdev(rates)
        and proof['stable_pass']==(statistics.mean(rates)>=.8 and min(rates)>=.6),'Wrong aggregate or stability claim')
    parent=None
    if not engineering:
        from write_budget_report import load_final_evidence
        parent=load_final_evidence();require(parent is not None,'Missing verified CNN baseline')
        old=parent['summary']['config']
        for key in ('task','seeds','steps','envs','horizon','learning_rate','target_kl','reward','grasp_pose','eval_state_ids'):
            require(cfg[key]==old[key],'Uncontrolled parent protocol change: '+key)
        require(sha(ROOT/'doc/results/aux_bc_budget/final/audit/summary.json')==cfg['control_summary_sha256'],'Wrong parent evidence')
        for key,oldkey in [('cnn_bc','bc_only'),('cnn_ppo','long_ppo_bc'),('cnn_pure_bc','long_matched_bc')]:
            groups[key]=parent['comparison']['conditions'][oldkey]['seeds']
        for row in pairs:
            oldrow=next(r for r in parent['comparison']['paired_original_validation_states'] if r['seed']==row['seed'] and r['initial_state_id']==row['initial_state_id'])
            row.update(cnn_bc=oldrow['bc_only'],cnn_ppo=oldrow['long_ppo_bc'],cnn_pure_bc=oldrow['long_matched_bc'])
    return dict(proof=proof,groups=groups,paired_states=pairs,curves=curves,costs=costs,diagnostics=records,
        archive_sha256=sha(base/'archive_sha256.json'),engineering_only=engineering)


def render(evidence,output):
    proof=evidence['proof'];cfg=proof['config'];groups=evidence['groups'];engineering=evidence['engineering_only']
    order=list(KINDS) if engineering else ['cnn_bc','cnn_ppo','cnn_pure_bc',*KINDS]
    means={k:statistics.mean(r['success_rate'] for r in groups[k]) for k in order}
    output.mkdir(parents=True,exist_ok=False)
    title='工程验证输出（不纳入研究结果）' if engineering else '方法18：冻结预训练视觉是否改善放碗学习'
    text=f'# {title}\n\n'
    text+='上一轮CNN＋持续BC约束在长预算下仍有种子差异。本轮替换视觉方案：双相机原生224×224，经冻结SigLIP编码后训练投影、状态融合、策略和价值网络，并重新进行下游BC初始化。任务、奖励、示范动作、学习率、KL限制和辅助BC系数保持原计划。\n\n'
    if engineering:text+='以下仅用于验证归档与报告程序，工程种子和短预算不能与正式实验比较，也不用于调参。\n\n'
    text+='这是视觉方案的整体替换，同时改变编码器、预训练来源、冻结方式、分辨率与下游初始化，不能隔离解释为分辨率或冻结本身的收益。示范重渲染、缓存、在线采样及评估共用同一视觉输入协议。\n\n'
    text+='| Seed | '+' | '.join(LABELS[k] for k in order)+' |\n|---|'+'---:|'*len(order)+'\n'
    for seed in cfg['seeds']:
        text+='| '+str(seed)+' | '+' | '.join(f"{100*next(r['success_rate'] for r in groups[k] if r['seed']==seed):.0f}%" for k in order)+' |\n'
    text+='| 平均 | '+' | '.join(f'{100*means[k]:.1f}%' for k in order)+' |\n\n'
    text+=f"每种子固定最终预算{cfg['steps']:,}步，原始验证初态30–39；全部三个种子保留。稳定门槛为平均至少80%、最差至少60%，本轮{'达到' if proof['stable_pass'] else '未达到'}。测试初态40–49未使用。\n\n"
    text+=f"新视觉PPO＋BC相对其BC初始化变化{100*(means['ppo']-means['bc']):+.1f}个百分点，相对监督曝光匹配纯BC变化{100*(means['ppo']-means['pure_bc']):+.1f}个百分点。在线PPO会更新状态归一化，纯BC保持初始归一化；该对比不能单独识别PPO损失的因果作用。\n\n"
    if not engineering:text+=f"相对方法17的CNN＋PPO＋BC，最终均值变化{100*(means['ppo']-means['cnn_ppo']):+.1f}个百分点。仅三个训练种子、每种子十个固定验证初态；不将均值变化直接当成统计显著性或跨任务泛化证据。\n\n"
    text+='| 策略 | 动作模式 | 成功 / 30 | 曾双指接触 / 30 | 抬升超过2cm / 30 |\n|---|---|---:|---:|---:|\n'
    for kind in KINDS:
        for mode in ('deterministic','sampled'):
            rows=[r for r in evidence['diagnostics'] if r['kind']==kind and r['mode']==mode]
            text+=f"| {LABELS[kind]} | {mode} | {sum(r['success'] for r in rows)} | {sum(r['ever_grasp_contact'] for r in rows)} | {sum(r['max_bowl_lift']>.02 for r in rows)} |\n"
    text+='\n双指接触不等于稳定夹持。采样模式是固定随机种子的行为诊断，确定性最终验证是主要分数。360回合回放中的180对重复仅验证轨迹一致性，不扩大统计样本。\n\n'
    text+=f"成本：新增{proof['ppo_transitions']:,}个PPO训练转移、30,000次下游BC初始化更新、{proof['auxiliary_batches']:,}个辅助BC批次，以及同量匹配纯BC更新；每个辅助批次256个示范样本。编码器推理次数、图像数、耗时和逐种子成本见comparison.json。重渲染与特征准备成本另列于视觉准备记录。\n\n"
    text+=f"视频：{proof['raw_videos']}段原始回放、{proof['demos']}个预定对比demo，固定首个种子和初态30–32，展示成功与失败，不按结果挑选。展示视频的分辨率不改变策略原生224输入。文件留在5090，单机核验，无独立第二副本；未进行人工画面审阅。\n\n"
    text+='![Fixed-budget comparison](final_comparison.png)\n\n![Validation learning curves](learning_curves.png)\n'
    (output/'section.md').write_text(text)
    fig,ax=plt.subplots(figsize=(10,4.8));xs=list(range(len(order)));ax.bar(xs,[100*means[k] for k in order],color=['#6c879e' if k.startswith('cnn') else '#448866' for k in order],alpha=.7)
    for i,k in enumerate(order):ax.scatter([i-.12,i,i+.12],[100*r['success_rate'] for r in groups[k]],color='black',s=22,zorder=3)
    ax.set_xticks(xs,[LABELS[k] for k in order],rotation=18,ha='right');ax.set_ylim(0,105);ax.set_ylabel('Final native success (%)');ax.set_title('Engineering validation only' if engineering else 'All three seeds; fixed-budget final');fig.tight_layout()
    fig.savefig(output/'final_comparison.png',dpi=180);fig.savefig(output/'final_comparison.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5))
    for seed,rows in evidence['curves'].items():
        ax.plot([r['step'] for r in rows],[100*r['success_rate'] for r in rows],marker='.',label=f'Seed {seed}')
    ax.set_ylim(0,105);ax.set_xlabel('PPO transitions per seed');ax.set_ylabel('Native validation success (%)');ax.legend();ax.set_title('Scheduled pre-update evaluations; final point post-update');fig.tight_layout()
    fig.savefig(output/'learning_curves.png',dpi=180);fig.savefig(output/'learning_curves.pdf');plt.close(fig)
    (output/'comparison.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (output/'verification.json').write_text(json.dumps(dict(passed=True,engineering_only=engineering,archive_sha256=evidence['archive_sha256'],
        source_sha256=sha(Path(__file__)),artifacts={p.name:sha(p) for p in output.iterdir() if p.is_file()},human_visual_review=False),indent=2)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--engineering-validation',action='store_true');args=ap.parse_args()
    evidence=load_evidence(args.archive,args.engineering_validation);render(evidence,args.output)
    print(json.dumps(dict(passed=True,engineering_only=args.engineering_validation,mean_success_rate=evidence['proof']['mean_success_rate'])))


if __name__=='__main__':main()
