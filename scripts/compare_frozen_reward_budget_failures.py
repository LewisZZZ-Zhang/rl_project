"""Compare paired final-policy failure stages across M19/M20 archived replays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read, sha, require
from diagnose_frozen_reward_failures import STAGES, summarize
from write_frozen_reward_budget_report import KINDS, load_evidence

MODES = ('deterministic', 'sampled')
STAGE_LABELS = ('Success', 'No contact, no lift', 'Contact, no lift', 'Lift, no success')


def build(archive, engineering=False):
    """Pair every fixed final replay against the bound short-budget archive."""
    evidence = load_evidence(archive, engineering)
    parent = ROOT / evidence['parent_archive']
    old_records = read(parent / 'diagnostics.json')['episodes']
    key = lambda r: (r['seed'], r['kind'], r['mode'], r['initial_state_id'])
    previous = {key(r): r for r in old_records}
    require(len(previous) == len(old_records) == 180, 'Incomplete parent diagnostics')
    pairs = []
    with zipfile.ZipFile(parent / 'trajectories.zip') as old_zip, zipfile.ZipFile(archive / 'trajectories.zip') as new_zip:
        for record in evidence['diagnostics']:
            identity = key(record)
            require(identity in previous, 'Unpaired final-policy episode')
            seed, kind, mode, state_id = identity
            name = f'seed{seed}/{kind}_{mode}_state{state_id}_repeat0.json'
            old_bytes, new_bytes = old_zip.read(name), new_zip.read(name)
            old_trace, new_trace = json.loads(old_bytes), json.loads(new_bytes)
            require(old_trace['initial'] == new_trace['initial'], 'Paired initial physical diagnostics differ')
            before = summarize(old_trace, previous[identity])
            after = summarize(new_trace, record)
            if kind == 'bc':
                require(old_trace == new_trace, 'Shared BC trajectory differs across budgets')
            if mode == 'deterministic':
                primary = next(r for r in evidence['paired_states']
                               if r['seed'] == seed and r['initial_state_id'] == state_id)
                old_key = {'bc': 'bc', 'ppo': 'short_ppo', 'pure_bc': 'short_pure_bc'}[kind]
                require(before['success'] == bool(primary[old_key])
                        and after['success'] == bool(primary[kind]), 'Failure pair differs from primary score')
            pairs.append(dict(seed=seed, kind=kind, mode=mode, initial_state_id=state_id,
                              short=before, long=after,
                              short_trace_sha256=hashlib.sha256(old_bytes).hexdigest(),
                              long_trace_sha256=hashlib.sha256(new_bytes).hexdigest()))
    require(len(pairs) == len({key(r) for r in pairs}) == 180, 'Incomplete failure pairing')
    groups = []
    for mode in MODES:
        for kind in KINDS:
            rows = [r for r in pairs if r['kind'] == kind and r['mode'] == mode]
            require(len(rows) == 30, 'Incomplete condition')
            matrix = [[sum(r['short']['stage'] == before and r['long']['stage'] == after for r in rows)
                       for after in STAGES] for before in STAGES]
            counts = {label: sum(bool(r['short']['success']) == old and bool(r['long']['success']) == new for r in rows)
                      for label, old, new in [('both_success', True, True), ('short_only_success', True, False),
                                              ('long_only_success', False, True), ('neither_success', False, False)]}
            require(sum(map(sum, matrix)) == sum(counts.values()) == 30, 'Nonexclusive outcome counts')
            short_success = sum(r['short']['success'] for r in rows)
            long_success = sum(r['long']['success'] for r in rows)
            require(long_success - short_success == counts['long_only_success'] - counts['short_only_success'],
                    'Paired outcomes do not recover success difference')
            groups.append(dict(kind=kind, mode=mode, episodes=30, stage_matrix=matrix,
                               short_successes=short_success, long_successes=long_success,
                               success_delta=long_success-short_success, **counts))
    return dict(engineering_only=engineering, archive_sha256=evidence['archive_sha256'],
                parent_archive=evidence['parent_archive'], parent_archive_sha256=evidence['parent_archive_sha256'],
                stage_order=list(STAGES), groups=groups, pairs=pairs,
                shared_bc_exact_trajectory_pairs=60, unique_episode_pairs=180,
                simulator_steps=0, gradient_updates=0,
                definitions=dict(matrix_rows='M19 short-budget final policy', matrix_columns='M20 double-budget final policy',
                                 lift_threshold_m=.02, repetitions='repeat0 only; repeat1 excluded from counts'),
                limitations=[
                    'The same seed/state is paired; the 30 pairs are not 30 independently trained policies.',
                    'Stages describe behavior, not an ordinal score or proof of a causal mechanism.',
                    'Contact is not secure grasp; contact loss is not proof of intentional release.',
                    'Only planned interaction budget changes; this also increases auxiliary supervision and online normalization updates.',
                    'Actual auxiliary BC update counts can differ across budget conditions.',
                    'Validation states are reused; no reserved test states are evaluated.'],
                dependencies_sha256={str(p.relative_to(ROOT)): sha(p) for p in [
                    Path(__file__).resolve(), ROOT/'scripts/diagnose_frozen_reward_failures.py',
                    ROOT/'scripts/write_frozen_reward_budget_report.py', ROOT/'scripts/write_frozen_reward_report.py', ROOT/'scripts/write_frozen_bc_report.py',
                    ROOT/'scripts/write_budget_report.py', ROOT/'scripts/write_aux_bc_report.py', ROOT/'src/rl_project/frozen_reward_budget_gate.py']})


def render(result, output):
    """Export all paired outcomes and a descriptive stage transition matrix."""
    output.mkdir(parents=True, exist_ok=False)
    (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    fields = ['seed', 'kind', 'mode', 'initial_state_id', 'short_stage', 'long_stage',
              'short_success', 'long_success', 'short_trace_sha256', 'long_trace_sha256']
    with (output/'paired_states.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in result['pairs']:
            writer.writerow({**{k: r[k] for k in fields if k in r},
                             'short_stage': r['short']['stage'], 'long_stage': r['long']['stage'],
                             'short_success': int(r['short']['success']), 'long_success': int(r['long']['success'])})
    title = '加倍预算：逐初态失败阶段对照' + ('（仅工程验证）' if result['engineering_only'] else '')
    text = f'# {title}\n\n从完整归档读取两组固定最终模型的回放，0新增模拟动作、0梯度更新。每种策略／动作模式30个seed与初态配对，共180对；每条只计repeat0，重复录像不增加样本量。共享BC的60对完整轨迹逐字段一致。\n\n'
    text += '| 策略 | 模式 | 两组均成功 | 仅短预算成功 | 仅长预算成功 | 两组均失败 | 长−短预算成功数 |\n|---|---|---:|---:|---:|---:|---:|\n'
    for g in result['groups']:
        text += f"| {g['kind']} | {g['mode']} | {g['both_success']} | {g['short_only_success']} | {g['long_only_success']} | {g['neither_success']} | {g['success_delta']:+d} |\n"
    text += '\n![Paired final-policy failure stages](paired_failure_stages.png)\n\n图的行是方法19短预算策略，列是方法20加倍预算策略；两轴都是同一组四类行为。阶段没有严格优劣顺序，不能把任意跨格变化解释为进步。只有原生成功才算任务完成。超过2cm用于描述抬升，接触不等于稳定夹持，接触丢失不等于主动释放。\n\n'
    text += '配对表保留全部seed／初态，不挑选有利录像。30对共享三个训练seed，不是30个独立训练样本；验证初态已反复使用，没有使用保留测试集。这里保持模型和奖励不变，只增加交互预算，但辅助BC监督与在线归一化更新也随之增加；不能将差异单独归因于PPO交互。原预算更新后边界须精确复现短预算最终模型，长预算纯BC控制按全程监督批次重新匹配。上述诊断用于提出后续受控实验假设，不能单独证明奖励、视觉或探索是失败原因。\n'
    (output/'README.md').write_text(text)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    for ax, mode in zip(axes, MODES):
        matrix = next(g['stage_matrix'] for g in result['groups'] if g['kind'] == 'ppo' and g['mode'] == mode)
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=30)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(matrix[i][j]), ha='center', va='center', color='white' if matrix[i][j]>15 else 'black')
        ax.set_xticks(range(4), STAGE_LABELS, rotation=28, ha='right')
        ax.set_yticks(range(4), STAGE_LABELS)
        ax.set_xlabel('M20 double budget'); ax.set_ylabel('M19 short budget'); ax.set_title(mode+'; PPO + BC')
    fig.suptitle('Engineering evidence only' if result['engineering_only'] else 'Same initial state: final policy behavior across budgets')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(output/f'paired_failure_stages.{suffix}', dpi=180)
    plt.close(fig)
    (output/'verification.json').write_text(json.dumps(dict(passed=True, engineering_only=result['engineering_only'],
        archive_sha256=result['archive_sha256'], parent_archive_sha256=result['parent_archive_sha256'],
        unique_episode_pairs=180, shared_bc_exact_trajectory_pairs=60, simulator_steps=0, gradient_updates=0,
        dependencies_sha256=result['dependencies_sha256'], human_visual_review=False,
        artifacts={p.name: sha(p) for p in output.iterdir() if p.is_file()}), indent=2)+'\n')


def main():
    """Analyze complete archives without new simulation or policy updates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engineering-validation', action='store_true')
    args = parser.parse_args()
    result = build(args.archive, args.engineering_validation)
    render(result, args.output)
    print(json.dumps(dict(passed=True, engineering_only=args.engineering_validation,
                          unique_episode_pairs=180, groups=result['groups'])))


if __name__ == '__main__':
    main()
