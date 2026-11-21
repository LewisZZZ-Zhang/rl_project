"""Plot all seeds and means for identical BC initialization and two PPO rates."""
import json
from pathlib import Path
import statistics
from write_bc_lr_report import load_final_evidence,sha
ROOT=Path(__file__).resolve().parents[1]


def draw(evidence,folder):
    """Save the shared-BC and two-learning-rate figure with every paired seed, returning condition means in percent."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=evidence['triple']['seeds'];keys=['bc_only','bc_ppo_lr_3e4','bc_ppo_lr_3e5']
    means=[100*statistics.mean(r[k] for r in rows) for k in keys]
    fig,ax=plt.subplots(figsize=(9,5.6));fig.subplots_adjust(bottom=.29,top=.80,left=.10,right=.97)
    ax.bar(range(3),means,width=.55,color=['#a8cbbb','#d9b4a9','#aac4df'],edgecolor='#405563',zorder=2)
    for index,row in enumerate(rows):
        x=[group+(index-1)*.11 for group in range(3)];y=[100*row[k] for k in keys]
        ax.plot(x,y,linewidth=.8,alpha=.35,color=['#126b77','#bd6a2d','#77508c'][index],zorder=3)
        ax.scatter(x,y,s=48,label=f"Seed {row['seed']}",zorder=4,color=['#126b77','#bd6a2d','#77508c'][index],clip_on=False)
    for group,mean in enumerate(means):ax.text(group,max(100*r[keys[group]] for r in rows)+5,f'Mean {mean:.1f}%',ha='center',fontsize=10)
    ax.set_ylim(-4,112);ax.set_yticks(range(0,101,20));ax.set_ylabel('Original-start validation success (%)')
    ax.set_xticks(range(3),['Same BC only\nHistorical initialization','BC + PPO lr=3e-4\n1,003,520 PPO transitions','BC + PPO lr=3e-5\n1,003,520 PPO transitions'])
    ax.grid(axis='y',alpha=.2,zorder=0);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=3);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Method 15: can a lower PPO rate retain the same BC capability?',fontsize=14)
    fig.text(.1,.15,'Bars: three-seed means. Dots and connecting lines: paired seeds, ten original states each.',fontsize=9)
    fig.text(.1,.105,'Each seed starts from exactly the same saved BC policy and normalization in both PPO arms.',fontsize=9)
    fig.text(.1,.06,'Zero additional BC fits. Shared historical demonstrations and supervised training remain costs.',fontsize=9)
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/'rate_contribution.png',dpi=180);fig.savefig(folder/'rate_contribution.pdf');plt.close(fig)
    return means


def main():
    """Load complete formal learning-rate evidence and save the figure and comparison-source metadata."""
    evidence=load_final_evidence()
    if evidence is None:raise ValueError('Require complete formal method15 archive')
    folder=ROOT/'doc/results/bc_learning_rate/publication';means=draw(evidence,folder)
    (folder/'rate_contribution.json').write_text(json.dumps(dict(seeds=evidence['triple']['seeds'],means_percent=means,
        comparison_sha256=sha(ROOT/'doc/results/bc_learning_rate/final/lr_comparison/comparison.json'),
        note='Paired shared initialization; exploratory validation, zero new BC fitting.'),indent=2)+'\n')
    print(json.dumps(dict(means_percent=means,output=str(folder))))


if __name__=='__main__':main()
