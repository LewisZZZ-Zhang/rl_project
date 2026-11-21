"""Summarize failure stages from complete archived replays without new simulation."""
import argparse
import json
import math
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rl_project.frozen_bc_inputs import read,sha,require
from write_frozen_reward_budget_report import load_evidence,LABELS,KINDS
from diagnose_frozen_reward_failures import STAGES,summarize
from rl_project.paths import ROOT


def main():
    """Summarize fixed M20 final-policy traces using the unchanged contact/lift definitions."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--engineering-validation',action='store_true');args=ap.parse_args()
    evidence=load_evidence(args.archive,args.engineering_validation);episodes=[]
    with zipfile.ZipFile(args.archive/'trajectories.zip') as z:
        for r in evidence['diagnostics']:
            name=f"seed{r['seed']}/{r['kind']}_{r['mode']}_state{r['initial_state_id']}_repeat0.json"
            episodes.append(summarize(json.loads(z.read(name)),r))
    require(len(episodes)==180 and len({(r['seed'],r['kind'],r['mode'],r['initial_state_id']) for r in episodes})==180,'Duplicate or missing diagnostic episodes')
    groups=[]
    for mode in ('deterministic','sampled'):
        for kind in KINDS:
            rows=[r for r in episodes if r['kind']==kind and r['mode']==mode];require(len(rows)==30,'Missing condition')
            counts={stage:sum(r['stage']==stage for r in rows) for stage in STAGES};require(sum(counts.values())==30,'Nonexclusive failure stages')
            groups.append(dict(kind=kind,mode=mode,episodes=30,stages=counts,
                ever_contact=sum(r['ever_grasp_contact'] for r in rows),lift_above_2cm=sum(r['max_bowl_lift']>.02 for r in rows),
                failed_with_contact_loss=sum((not r['success']) and bool(r['contact_losses']) for r in rows)))
    args.output.mkdir(parents=True,exist_ok=False)
    result=dict(engineering_only=args.engineering_validation,groups=groups,episodes=episodes,
        archive_sha256=evidence['archive_sha256'],definitions=dict(lift_threshold_m=.02,contact='upstream two-finger contact predicate',
            counts='repeat0 only; 30 unique seed/state pairs per condition; repeat1 excluded'),
        limitations=['Contact is not proof of secure grasp. Contact loss is not proof of intentional release.',
            'Lift without native success is a behavioral stage, not a causal explanation.',
            'Goal distance is to a region center and does not replace the native task predicate.'],
        simulator_steps=0,gradient_updates=0,source_sha256=sha(Path(__file__)),
        dependencies_sha256={name:sha(ROOT/name) for name in ['scripts/diagnose_frozen_reward_failures.py',
            'scripts/write_frozen_reward_budget_report.py','scripts/write_frozen_reward_report.py','scripts/write_frozen_bc_report.py',
            'scripts/write_budget_report.py','scripts/write_aux_bc_report.py','src/rl_project/frozen_reward_budget_gate.py']})
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    text='# 失败阶段诊断'+('：仅工程验证' if args.engineering_validation else '')+'\n\n'
    text+='从已归档的固定模型回放计算，不新增环境动作或梯度更新。每组30个唯一seed／初态组合，重复回放仅用于一致性检查。\n\n'
    text+='| 策略 | 模式 | 成功 | 无接触且未抬起 | 接触但未抬起 | 抬起但未成功 |\n|---|---|---:|---:|---:|---:|\n'
    for group in groups:text+='| '+LABELS[group['kind']]+' | '+group['mode']+' | '+' | '.join(str(group['stages'][s]) for s in STAGES)+' |\n'
    text+='\n“抬起”沿用超过2cm的定义；接触不等于稳定夹持，接触丢失不等于主动释放。上述阶段用于提出下一轮假设，不能单独证明奖励、视觉或探索的因果问题。目标距离也不等同于LIBERO原生成功判据。\n\n![Failure stages](failure_stages.png)\n'
    (args.output/'README.md').write_text(text)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True);colors=['#458565','#a2adb8','#e2aa56','#c66b67'];names=['Success','No contact, no lift','Contact, no lift','Lift, no success']
    for ax,mode in zip(axes,('deterministic','sampled')):
        bottom=[0,0,0]
        for stage,color,label in zip(STAGES,colors,names):
            values=[next(r for r in groups if r['kind']==kind and r['mode']==mode)['stages'][stage] for kind in KINDS]
            ax.bar(range(3),values,bottom=bottom,color=color,label=label);bottom=[a+b for a,b in zip(bottom,values)]
        ax.set_xticks(range(3),['Initial BC','PPO + BC','Matched BC']);ax.set_ylim(0,30);ax.set_title(mode);ax.set_ylabel('Unique episodes')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Engineering validation only' if args.engineering_validation else 'Fixed final policies: contact, lift, and native success');fig.tight_layout(rect=(0,.1,1,.94))
    fig.savefig(args.output/'failure_stages.png',dpi=180);fig.savefig(args.output/'failure_stages.pdf');plt.close(fig)
    (args.output/'verification.json').write_text(json.dumps(dict(passed=True,engineering_only=args.engineering_validation,
        archive_sha256=evidence['archive_sha256'],source_sha256=sha(Path(__file__)),simulator_steps=0,gradient_updates=0,
        artifacts={p.name:sha(p) for p in args.output.iterdir() if p.is_file()},dependencies_sha256=result['dependencies_sha256'],human_visual_review=False),indent=2)+'\n')
    print(json.dumps(dict(passed=True,groups=groups)))


if __name__=='__main__':main()
