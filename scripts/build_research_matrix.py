"""Plot final 5090 task/method results, retaining untested and pending cells."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
BASE = 'doc/results/native_5090_rebaseline/'
TASKS = ['Close drawer', 'Close microwave', 'Open drawer', 'Place bowl']
LABELS = [
    '1  State / sparse', '2  State + CNN / sparse',
    '3  State / shaping', '4  State + CNN / shaping',
    '5  CNN + shaping + KL limit (from 4)',
    '6  Grasp/lift shaping (from 5)', '7  Frozen SigLIP, camera 84 (from 5)',
    '8  gSDE exploration (from 5)', '9  tanh gSDE actions (from 8)',
    '10  SigLIP, camera 224 (from 7)', '11  Grasp-pose shaping (from 6)',
    '12  Prefix curriculum (from 11)', '13  Sparse + KL (from 5)',
    '14  BC init + PPO (from 11)',
    '15  Same BC, PPO lr 3e-5 (from 14)',
    '16  Same BC, PPO + BC loss (from 15)',
    '17  Same method, doubled budget (from 16)',
    '18  Frozen SigLIP + new BC + PPO/BC (from 17)',
    '19  Same BC, sparse reward (from 18)',
    '20  Same sparse method, double budget (from 19)',
]
# One prespecified budget per cell: long-budget results where both short and long exist.
SOURCES = {
    (0,0): BASE+'drawer_close_state/audit', (0,1): BASE+'microwave_state_long/audit',
    (0,2): BASE+'drawer_open_state_long/audit', (0,3): BASE+'bowl_state_pilot/audit',
    (1,2): BASE+'drawer_open_visual_sparse/audit', (2,2): BASE+'drawer_open_state_shaped/audit',
    (3,2): BASE+'drawer_open_visual_shaped/audit', (3,3): BASE+'bowl_visual_shaped_long/audit',
    (4,2): 'doc/results/kl_drawer/final/audit', (4,3): 'doc/results/kl_bowl/long/audit',
    (5,3): 'doc/results/grasp_clearance/final/audit', (6,3): 'doc/results/siglip/final/audit',
    (7,3): 'doc/results/gsde/final/audit', (8,3): 'doc/results/squashed_gsde/final/audit',
    (9,3): 'doc/results/siglip_resolution/final/audit', (10,3): 'doc/results/grasp_pose/final/audit',
}
PENDING = {(11,3): 'doc/results/curriculum/final/audit',
           (12,2): 'doc/results/sparse_kl_drawer/final/audit',
           (13,3): 'doc/results/bc_initialization/final/audit',
           (14,3): 'doc/results/bc_learning_rate/final/audit',
           (15,3): 'doc/results/aux_bc/final/audit',
           (16,3): 'doc/results/aux_bc_budget/final/audit'}


def sha(path):
    """Return the SHA256 hexadecimal digest of the file bytes at path."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cell(relative):
    """Load one ROOT-relative result and validate all three fixed-budget final-validation scores."""
    directory = ROOT / relative
    path = directory / 'summary.json'
    data = json.loads(path.read_text())
    sources = {str(path.relative_to(ROOT)): sha(path)}
    if 'config' in data:
        config = data['config']
        rows = data['seeds']
        if config.get('engineering_smoke') or data.get('test_evaluated'):
            raise ValueError('Only final exploratory validation results are eligible')
        if [int(x['seed']) for x in rows] != config['seeds']:
            raise ValueError('Missing or reordered training seeds')
        budget = config['steps']
        if any(x['steps'] != budget or x['actual_model_steps'] != budget for x in rows):
            raise ValueError('Incomplete final model')
        reported_mean = data['mean_success_rate']
    else:
        table = directory / 'final_per_seed.csv'
        rows = list(csv.DictReader(table.open()))
        sources[str(table.relative_to(ROOT))] = sha(table)
        budget = data['steps_per_seed']
        if any(int(x['steps']) != budget for x in rows):
            raise ValueError('Pilot budgets differ')
        reported_mean = (data['final_success_mean'] if 'final_success_mean' in data
                         else data['final_across_seeds']['success_rate']['mean'])
    seeds = [int(x['seed']) for x in rows]
    scores = [float(x['success_rate']) for x in rows]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(not 0 <= x <= 1 for x in scores):
        raise ValueError('Require all three final-model scores')
    mean = statistics.mean(scores)
    if not math.isclose(mean, reported_mean, abs_tol=1e-12):
        raise ValueError('Source mean disagrees with per-seed scores')
    return dict(status='complete', source_sha256=sources, seeds=seeds,
                control_config=data.get('config',{}).get('control_config'),
                reward=data.get('config',{}).get('reward','original_sparse'),
                success_rates=scores, mean_success_rate=mean, steps_per_seed=budget,
                stable_pass=mean >= .8 and min(scores) >= .6)


def load_frozen_cell():
    """Return the verified M18 matrix cell, or an explicit no-final-result cell."""
    from write_frozen_bc_slide import load_final_evidence
    evidence=load_final_evidence()
    if evidence is None:return dict(status='no_final_result')
    proof=evidence['proof'];cfg=proof['config'];scores=[r['success_rate'] for r in proof['seeds']]
    base=ROOT/'doc/results/frozen_bc/final'
    return dict(status='complete',source_sha256={str((base/n).relative_to(ROOT)):sha(base/n) for n in ('verification.json','archive_sha256.json')},
        seeds=cfg['seeds'],control_config=cfg['control_config'],reward=cfg['reward'],success_rates=scores,
        mean_success_rate=statistics.mean(scores),steps_per_seed=cfg['steps'],stable_pass=proof['stable_pass'])


def load_frozen_reward_cell():
    """Return the verified M19 cell with its direct M18 parent, or an explicit no-final-result cell."""
    from write_frozen_reward_slide import load_final_evidence
    evidence=load_final_evidence()
    if evidence is None:return dict(status='no_final_result')
    proof=evidence['proof'];cfg=proof['config'];scores=[r['success_rate'] for r in proof['seeds']]
    base=ROOT/'doc/results/frozen_reward/final'
    return dict(status='complete',source_sha256={str((base/n).relative_to(ROOT)):sha(base/n) for n in ('verification.json','archive_sha256.json')},
        seeds=cfg['seeds'],control_config=cfg['parent_config'],reward=cfg['reward'],success_rates=scores,
        mean_success_rate=statistics.mean(scores),steps_per_seed=cfg['steps'],stable_pass=proof['stable_pass'])


def load_frozen_reward_budget_cell():
    """Return the verified M20 final cell, otherwise retain an explicitly pending score."""
    from write_frozen_reward_budget_slide import load_final_evidence
    evidence=load_final_evidence()
    if evidence is None:return dict(status='no_final_result')
    proof=evidence['proof'];cfg=proof['config'];scores=[r['success_rate'] for r in proof['seeds']]
    base=ROOT/'doc/results/frozen_reward_budget/final'
    return dict(status='complete',source_sha256={str((base/n).relative_to(ROOT)):sha(base/n) for n in ('verification.json','archive_sha256.json')},
        seeds=cfg['seeds'],control_config=cfg['parent_config'],reward=cfg['reward'],success_rates=scores,
        mean_success_rate=statistics.mean(scores),steps_per_seed=cfg['steps'],stable_pass=proof['stable_pass'])


def collect():
    """Collect every task/method cell, validating completed evidence and each direct control relationship."""
    cells = []
    for row in range(len(LABELS)):
        for col in range(len(TASKS)):
            key = (row,col)
            if key in SOURCES:
                item = load_cell(SOURCES[key])
            elif key==(17,3):
                item=load_frozen_cell()
            elif key==(18,3):
                item=load_frozen_reward_cell()
            elif key==(19,3):
                item=load_frozen_reward_budget_cell()
            elif key in PENDING:
                item = (load_cell(PENDING[key]) if (ROOT/PENDING[key]/'summary.json').exists()
                        else dict(status='no_final_result'))
            else:
                item = dict(status='untested')
            parents = {5:'kl-bowl/long',6:'kl-bowl/long',7:'kl-bowl/long',8:'gsde/formal',
                       9:'siglip/formal',10:'grasp-clearance/formal',11:'grasp-pose/formal',12:'kl-drawer/formal',13:'grasp-pose/formal',14:'bc-initialization/formal',15:'bc-learning-rate/formal',16:'auxiliary-bc/formal',17:'auxiliary-bc-budget/formal',18:'frozen-siglip-bc/formal',19:'frozen-siglip-reward/formal'}
            if item['status']=='complete' and row in parents:
                if item['control_config'] != 'configs/native-5090/'+parents[row]+'.json':
                    raise ValueError('Method parent differs from the actual frozen control')
            cells.append(dict(row=row, column=col, method=LABELS[row], task=TASKS[col], **item))
    return dict(scope='5090 robot-state/vision progression; original-start final validation only',
                excluded='4070 results, 87D course A/B, engineering teachers, unselected shorter pilot repeats, intermediate checkpoints',
                caveats=['Task order is the research schedule, not a universal difficulty ranking.',
                         'Each task and seed trains independently; shaping is task-specific.',
                         'Rows are alternatives with their parent listed, not cumulative module additions.',
                         'Budget is shown per seed; 51,200-step bowl pilot is not matched to million-step arms.',
                         'Same validation states were used repeatedly; this is exploratory, not a fresh held-out test.',
                         'Pending cells have no reported final score; untested cells are not failures.',
                         'BC initialization adds training-only demonstration data and supervised updates beyond the displayed PPO budget.',
                         'Method 15 reuses the exact method 14 BC initialization; there are zero additional supervised updates.',
                         'Method 16 adds BC to each actual PPO update and a sample-matched pure BC control; these supervised costs are separate from PPO interactions.',
                         'Method 17 doubles method 16 interaction budget with exact prefixes and new full-exposure-matched BC controls; this is added compute, not an architecture change.',
                         'Method 18 replaces the visual representation, uses native224 consistently, and adds new downstream BC initialization; it does not isolate resolution or freezing effects.',
                         'Method 19 reuses the exact method18 initializer and removes shaping only; zero new BC fitting, with separately matched supervision costs.',
                         'Method 20 doubles method19 budget with exact post-update prefixes; all repeated interactions and full matched-supervision costs are counted.'],
                cells=cells)


def main():
    """Parse the output directory, render the research matrix, and save its figures and evidence metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'doc/results/research_matrix')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    data = collect()
    args.output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16,11))
    fig.subplots_adjust(left=.32, right=.98, top=.88, bottom=.18)
    ax.set_xlim(0,4); ax.set_ylim(len(LABELS),0)
    checked = []
    for item in data['cells']:
        row,col = item['row'],item['column']; status=item['status']
        if status == 'complete':
            color = '#d8efdf' if item['stable_pass'] else '#f5dddd'
            scores = '/'.join(f'{x*100:g}' for x in item['success_rates'])
            label = f"{item['mean_success_rate']*100:.1f}%  [{scores}]\n{item['steps_per_seed']:,} steps/seed"
        elif status == 'no_final_result':
            color,label = '#fff0c2','No final result'
        else:
            color,label = '#f0f2f4','Untested'
        rect = Rectangle((col,row),1,1,facecolor=color,edgecolor='white',linewidth=2)
        ax.add_patch(rect)
        text = ax.text(col+.5,row+.5,label,ha='center',va='center',fontsize=9)
        checked.append((text,rect))
    ax.set_xticks([x+.5 for x in range(4)],TASKS,fontsize=11)
    ax.xaxis.tick_top();ax.tick_params(axis='both',length=0,pad=10)
    ax.set_yticks([x+.5 for x in range(len(LABELS))],LABELS,fontsize=10)
    for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('Task difficulty x method configuration: final 5090 results',fontsize=17,y=.97)
    fig.text(.32,.92,'Original-start success: mean [three training seeds]; each cell shows its actual budget.',fontsize=10)
    fig.text(.02,.13,'Green: stable-pass threshold met. Red: tested below that threshold. Gray: untested. Amber: no final result.',fontsize=10)
    fig.text(.02,.10,'All rows use 8D robot state; CNN / SigLIP rows also use two cameras. Shaping differs by task; policies train independently.',fontsize=10)
    fig.text(.02,.07,'Within-row pilot repeats use the longer budget; rows 16/17 and 19/20 compare budgets. The 51,200-step pilot is unmatched.',fontsize=10)
    fig.text(.02,.04,'Task order follows the study plan. Validation states were reused. 87D course A/B and engineering teacher results are excluded.',fontsize=10)
    fig.text(.02,.015,'Methods 14-20 use demonstrations. Rows 16-20 add matched-BC costs; row 18 fits a new initializer, rows 19-20 reuse it.',fontsize=10)
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    for text,rect in checked:
        box=text.get_window_extent(renderer); bounds=rect.get_window_extent(renderer)
        if not (bounds.x0<=box.x0 and bounds.x1>=box.x1 and bounds.y0<=box.y0 and bounds.y1>=box.y1):
            raise ValueError('Cell label exceeds its bounds')
    for item in [*ax.get_yticklabels(),*ax.get_xticklabels(),*fig.texts]:
        box=item.get_window_extent(renderer);bounds=fig.bbox
        if not (bounds.x0<=box.x0<=box.x1<=bounds.x1 and bounds.y0<=box.y0<=box.y1<=bounds.y1):
            raise ValueError('Matrix label exceeds figure bounds')
    fig.savefig(args.output/'matrix.png',dpi=180)
    fig.savefig(args.output/'matrix.pdf')
    plt.close(fig)
    data['render_check']={'cell_labels_inside_bounds':len(checked),'human_visual_review':False}
    (args.output/'matrix.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({'cells':len(data['cells']),'completed_cells':sum(x['status']=='complete' for x in data['cells']),
                      'output':str(args.output),'layout_checked':len(checked)}))


if __name__ == '__main__':
    main()
