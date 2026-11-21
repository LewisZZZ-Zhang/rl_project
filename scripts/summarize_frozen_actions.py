"""Describe saved command continuity across completed frozen-vision studies, without new rollouts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from diagnose_frozen_reward_failures import summarize

KINDS=('bc','ppo','pure_bc')
MODES=('deterministic','sampled')
METRICS=('arm_delta_l1_per_axis','translation_delta_l1_per_axis','rotation_delta_l1_per_axis',
         'arm_boundary_fraction','gripper_boundary_fraction','gripper_sign_flip_fraction','max_contact_streak_steps')


def trace_metrics(trace,record):
    """Measure normalized applied commands, excluding repeated replays from sample counts."""
    stage=summarize(trace,record);rows=trace['trajectory'];n=len(rows)
    require(n>=2 and [r['step'] for r in rows]==list(range(1,n+1)),'Incomplete ordered trajectory')
    actions=[r['action'] for r in rows]
    require(all(len(a)==7 and all(math.isfinite(v) and abs(v)<=1 for v in a) for a in actions),'Expected seven clipped finite commands')
    require(sum(bool(r['grasp_contact']) for r in rows)==record['grasp_contact_steps'],'Contact count differs')
    longest=streak=0
    for row in rows:
        streak=streak+1 if row['grasp_contact'] else 0;longest=max(longest,streak)
    def change(start,stop):
        """Average consecutive command differences within a fixed set of axes."""
        return statistics.mean(sum(abs(b[k]-a[k]) for k in range(start,stop))/(stop-start) for a,b in zip(actions,actions[1:]))
    return dict(seed=record['seed'],kind=record['kind'],mode=record['mode'],initial_state_id=record['initial_state_id'],
        success=stage['success'],stage=stage['stage'],steps=n,arm_delta_l1_per_axis=change(0,6),
        translation_delta_l1_per_axis=change(0,3),rotation_delta_l1_per_axis=change(3,6),
        arm_boundary_fraction=sum(abs(v)>=.999999 for a in actions for v in a[:6])/(6*n),
        gripper_boundary_fraction=sum(abs(a[6])>=.999999 for a in actions)/n,
        gripper_sign_flip_fraction=sum(a[6]*b[6]<0 for a,b in zip(actions,actions[1:]))/(n-1),
        max_contact_streak_steps=longest)


def aggregate(rows):
    """Keep equal episode weights and expose success counts and episode lengths."""
    return dict(episodes=len(rows),successes=sum(r['success'] for r in rows),mean_steps=statistics.mean(r['steps'] for r in rows),
        mean={k:statistics.mean(r[k] for r in rows) for k in METRICS},median={k:statistics.median(r[k] for r in rows) for k in METRICS})


def build(study,engineering=False):
    """Validate the complete archive and its bound direct parent before reading all 180 pairs."""
    if study=='frozen_reward':
        from write_frozen_reward_report import load_evidence
    else:
        require(study=='frozen_reward_budget','Unsupported study')
        from write_frozen_reward_budget_report import load_evidence
    archive=ROOT/'doc/results'/study/('engineering_final_v1' if engineering else 'final')
    evidence=load_evidence(archive,engineering);parent=ROOT/evidence['parent_archive']
    key=lambda r:(r['seed'],r['kind'],r['mode'],r['initial_state_id'])
    old_records=read(parent/'diagnostics.json')['episodes'];old={key(r):r for r in old_records}
    require(len(old)==len(old_records)==180,'Incomplete parent diagnostics')
    pairs=[]
    with zipfile.ZipFile(parent/'trajectories.zip') as before_zip,zipfile.ZipFile(archive/'trajectories.zip') as after_zip:
        for record in evidence['diagnostics']:
            identity=key(record);require(identity in old,'Missing paired initial state');seed,kind,mode,sid=identity
            name=f'seed{seed}/{kind}_{mode}_state{sid}_repeat0.json';a=before_zip.read(name);b=after_zip.read(name)
            before=json.loads(a);after=json.loads(b);require(before['initial']==after['initial'],'Initial state diagnostics differ')
            if kind=='bc':require(before==after,'Shared BC trajectory changed')
            pairs.append(dict(seed=seed,kind=kind,mode=mode,initial_state_id=sid,
                before=trace_metrics(before,old[identity]),after=trace_metrics(after,record),
                before_trace_sha256=hashlib.sha256(a).hexdigest(),after_trace_sha256=hashlib.sha256(b).hexdigest()))
    require(len(pairs)==len({key(r) for r in pairs})==180,'Incomplete episode pairs')
    groups=[]
    for mode in MODES:
        for kind in KINDS:
            selected=[r for r in pairs if r['kind']==kind and r['mode']==mode];require(len(selected)==30,'Incomplete condition')
            groups.append(dict(kind=kind,mode=mode,**{side:aggregate([r[side] for r in selected]) for side in ('before','after')},
                by_seed=[dict(seed=seed,**{side:aggregate([r[side] for r in selected if r['seed']==seed]) for side in ('before','after')})
                         for seed in evidence['proof']['config']['seeds']]))
    dependencies=['scripts/summarize_frozen_actions.py','scripts/diagnose_frozen_reward_failures.py','scripts/write_frozen_reward_report.py',
                  'scripts/write_frozen_bc_report.py']
    if study=='frozen_reward_budget':dependencies+=['scripts/write_frozen_reward_budget_report.py','scripts/write_budget_report.py',
                                                  'scripts/write_aux_bc_report.py','src/rl_project/frozen_reward_budget_gate.py']
    return dict(study=study,engineering_only=engineering,archive=str(archive.relative_to(ROOT)),archive_sha256=evidence['archive_sha256'],
        parent_archive=evidence['parent_archive'],parent_archive_sha256=evidence['parent_archive_sha256'],pairs=pairs,groups=groups,
        unique_episode_pairs=180,shared_bc_exact_pairs=60,simulator_steps=0,gradient_updates=0,
        definitions=dict(boundary_threshold=.999999,arm_axes=6,gripper_axis=6,averaging='Equal weight per repeat0 episode; both means and medians retained',
            sign_flips='Consecutive gripper commands whose product is negative; pairs containing zero do not count'),
        limitations=['Saved actions are clipped commands; boundary occupancy cannot recover pre-clipping Gaussian tail probabilities.',
            'Normalized command differences are not physical jerk; translation and rotation use different controller scales.',
            'Gripper boundary commands can be intentional full opening/closing; sign changes can be necessary task phases.',
            'Episodes terminate on success or timeout; duration and traversed states differ, so these are descriptive associations.',
            'Thirty seed/state pairs share three training policies; repeat1 is excluded and validation states were reused.',
            'Contact is not secure grasp. These metrics alone do not identify reward, observation, exploration or optimizer causes.'],
        dependencies_sha256={name:sha(ROOT/name) for name in dependencies})


def render(result,output):
    """Write paired numeric evidence and a compact, explicitly descriptive report."""
    output.mkdir(parents=True,exist_ok=False);(output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    title='控制命令连续性诊断'+('（仅工程验证）' if result['engineering_only'] else '')
    text=f'# {title}\n\n对照为`{result["parent_archive"]}`，新组为`{result["archive"]}`。全部固定最终模型，三种策略×两种模式×30个seed／初态，共180对；共享BC的60对完整轨迹一致。0新增仿真、0梯度更新。\n\n'
    text+='| 策略 | 模式 | 组 | 成功/30 | 平均回合步数 | 六维动作平均变化 | 机械臂边界比例 | 夹爪边界比例 | 夹爪符号翻转比例 |\n|---|---|---|---:|---:|---:|---:|---:|---:|\n'
    for group in result['groups']:
        for side,label in [('before','对照'),('after','新组')]:
            row=group[side];m=row['mean']
            text+=f'| {group["kind"]} | {group["mode"]} | {label} | {row["successes"]} | {row["mean_steps"]:.1f} | {m["arm_delta_l1_per_axis"]:.4f} | {m["arm_boundary_fraction"]:.1%} | {m["gripper_boundary_fraction"]:.1%} | {m["gripper_sign_flip_fraction"]:.1%} |\n'
    text+='\n各指标先在每回合内计算，再对30个回合等权平均；逐seed结果、中位数、平移／旋转分项及接触连续时长均保存在summary.json。回合长短与到达状态不同，不把表中差异单独解释为学习机制。\n\n保存的是裁剪后的命令，边界比例不等于高斯采样越界概率。归一化动作变化不是物理jerk；六维包含不同控制尺度。夹爪全开／全关和必要的阶段切换都可能是正常行为，不能把非零边界比例或符号翻转当作错误。接触也不等于稳定夹持。该事后诊断不用于改变正在运行的固定预算或挑选中途检查点。\n'
    (output/'README.md').write_text(text)
    proof=dict(passed=True,engineering_only=result['engineering_only'],archive_sha256=result['archive_sha256'],
        parent_archive_sha256=result['parent_archive_sha256'],unique_episode_pairs=180,simulator_steps=0,gradient_updates=0,
        dependencies_sha256=result['dependencies_sha256'],artifacts={p.name:sha(p) for p in output.iterdir() if p.is_file()})
    (output/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')


def main():
    """Analyze one complete study and its direct parent without loading or modifying policies."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',choices=['frozen_reward','frozen_reward_budget'],required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--engineering-validation',action='store_true');args=parser.parse_args()
    result=build(args.study,args.engineering_validation);render(result,args.output)
    print(json.dumps(dict(passed=True,study=args.study,engineering_only=args.engineering_validation,unique_episode_pairs=180,simulator_steps=0,gradient_updates=0)))


if __name__=='__main__':main()
