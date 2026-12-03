"""Create legible paper panels from the imported five-seed records, without new evaluations."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
                     'axes.labelsize': 9, 'legend.fontsize': 8, 'pdf.fonttype': 42})


def data(condition):
    """Read the imported source record for one completed condition."""
    return json.loads((ROOT / 'doc/final_report/evidence/eightclip/figures' / condition / 'data.json').read_text())


def series(ax, points, label, color, scale=1., markers=False):
    """Plot actual endpoint-aligned means and untruncated sample-standard-deviation bands."""
    x = np.array([r['steps'] / 1000 for r in points])
    y = np.array([r['mean'] * scale for r in points])
    sd = np.array([r['std'] * scale for r in points])
    assert all(r['n'] == 5 for r in points)
    ax.plot(x, y, color=color, lw=1.5, label=label, marker='o' if markers else None,
            markersize=4, linestyle='--' if markers else '-')
    ax.fill_between(x, y - sd, y + sd, color=color, alpha=.18, linewidth=0)


def panels(conditions, stem):
    """Put two conditions side by side with three separately identifiable metric panels each."""
    runs = [data(c) for c in conditions]
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 6.8), sharex='col', layout='constrained')
    for col, run in enumerate(runs):
        for row, key in enumerate(['return', 'approx_kl', 'clip_fraction']):
            ax = axes[row, col]
            if key == 'return':
                series(ax, run['curves']['training_return'], 'Training (IDs 0–29)', '#196b95')
                series(ax, run['curves']['evaluation_return'], 'Evaluation (IDs 0–49)', '#c35b25', markers=True)
                heldout = []
                for step in sorted({r['steps'] for r in run['evaluation']}):
                    values = [r['heldout_return'] for r in run['evaluation'] if r['steps'] == step]
                    assert len(values) == 5
                    heldout.append(dict(steps=step, n=5, mean=float(np.mean(values)), std=float(np.std(values, ddof=1))))
                series(ax, heldout, 'Held-out test (IDs 30–49)', '#487b3d', markers=True)
                ax.lines[-1].set_linestyle(':')
                ax.lines[-1].set_marker('s')
                ax.legend(loc='upper left', fontsize=7)

                ax.set_ylabel('Mean episode return')
            else:
                series(ax, run['curves'][key], '', '#196b95', scale=100 if key == 'clip_fraction' else 1)
                ax.set_ylabel('Approximate KL' if key == 'approx_kl' else 'Clip fraction (%)')
            ax.grid(alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlim(0, run['endpoint'] / 1000)
            ax.set_title(f"({chr(97 + row * 2 + col)}) {run['id']}, ε={run['clip']}" + (' — reward' if row == 0 else ''))
        axes[2, col].set_xlabel('Environment steps (thousands)')
    # Comparable scales for the same task and metric. For C's cross-task panel,
    # the step budgets remain visibly different and are not normalized away.
    if conditions[0].split('-')[1] == conditions[1].split('-')[1]:
        for row in range(3):
            limits = [ax.get_ylim() for ax in axes[row]]
            low = min(v[0] for v in limits); high = max(v[1] for v in limits)
            for ax in axes[row]: ax.set_ylim(low, high)
    for ext in ['pdf', 'png']:
        fig.savefig(ROOT / 'outputs/submission_figures' / f'{stem}.{ext}', dpi=180, metadata={'CreationDate': None} if ext == 'pdf' else None)
    plt.close(fig)


def main():
    """Generate all 48 required panels and the descriptive final-performance comparison."""
    (ROOT / 'outputs/submission_figures').mkdir(parents=True,exist_ok=True)
    panels(['A-open', 'B-open'], 'open_ab')
    panels(['A-close', 'B-close'], 'close_ab')
    panels(['C-close', 'C-open'], 'extension_c')
    panels(['Z-close', 'Z-open'], 'extension_z')
    panels(['D-close', 'D-open'], 'extension_d')
    panels(['G-close', 'G-open'], 'extension_g')
    panels(['F-close', 'F-open'], 'extension_f')
    panels(['E-close', 'E-open'], 'extension_e')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.1), sharey=True, layout='constrained')
    for ax, task in zip(axes, ['close', 'open']):
        for i, group in enumerate(['Z','G','F','A','B','C','E','D']):
            run = data(f'{group}-{task}')
            vals = np.array([r['success_rate'] * 100 for r in run['evaluation'] if r['steps'] == run['endpoint']])
            ax.scatter(np.full(5, i) + np.linspace(-.10, .10, 5), vals, s=17, color='#2673a6', alpha=.6)
            ax.errorbar(i, vals.mean(), yerr=vals.std(ddof=1), fmt='D', markersize=5, color='#b64d24', capsize=5, lw=1.4)
        ax.set(xticks=list(range(8)), xticklabels=['Z\n0.01','G\n0.025','F\n0.05','A\n0.1','B\n0.2','C\n0.3','E\n0.5','D\n1.0'], xlabel='PPO clip range', title=task.capitalize() + ' drawer')
        ax.grid(axis='y', alpha=.2);ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Official success rate (%)')
    for ext in ['pdf', 'png']:
        fig.savefig(ROOT / 'outputs/submission_figures' / f'final_success.{ext}', dpi=180, metadata={'CreationDate': None} if ext == 'pdf' else None)
    plt.close(fig)
    print('Generated 48 metric panels and final success comparison; no training or evaluation executed.')


if __name__ == '__main__':
    main()
