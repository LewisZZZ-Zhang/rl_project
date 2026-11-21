"""Plot separate BC-only and post-PPO outcomes from audited formal evidence."""
import json
from pathlib import Path
import statistics
from write_bc_report import load_final_evidence,sha

ROOT=Path(__file__).resolve().parents[1]


def main():
    """Plot all formal from-scratch PPO, BC-only, and BC-then-PPO seed outcomes and save contribution metadata."""
    evidence=load_final_evidence()
    if evidence is None:raise ValueError('Require complete formal BC archive')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=evidence['triple']['seeds'];keys=['from_scratch_ppo','bc_only','bc_then_ppo']
    means=[100*statistics.mean(r[k] for r in rows) for k in keys]
    fig,ax=plt.subplots(figsize=(9,5.6));fig.subplots_adjust(bottom=.29,top=.86,left=.10,right=.97)
    ax.bar(range(3),means,width=.55,color=['#c8d0d9','#a8cbbb','#d9b4a9'],edgecolor='#405563',zorder=2)
    for index,row in enumerate(rows):
        x=[group+(index-1)*.11 for group in range(3)];y=[100*row[k] for k in keys]
        ax.scatter(x,y,s=48,label=f"Seed {row['seed']}",zorder=4,color=['#126b77','#bd6a2d','#77508c'][index],clip_on=False)
        ax.annotate(f'{y[1]:.0f}%',(x[1],y[1]),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
    for group in (0,2):ax.text(group,5,'All seeds: 0%',ha='center',fontsize=10)
    ax.set_ylim(-4,100);ax.set_yticks(range(0,101,20));ax.set_ylabel('Original-start validation success (%)')
    ax.set_xticks(range(3),['From-scratch PPO\n1,003,520 PPO transitions','BC only\n10,000 supervised updates','BC + PPO\nBC plus 1,003,520 PPO transitions'])
    ax.grid(axis='y',alpha=.2,zorder=0);ax.legend(loc='upper right');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Method 14: supervised initialization versus subsequent PPO',fontsize=14)
    fig.text(.1,.15,'Bars: mean of three seeds. Dots: all individual seeds, ten original validation states each.',fontsize=9)
    fig.text(.1,.105,'BC-only and BC+PPO reuse the same fitted initialization; they are paired snapshots.',fontsize=9)
    fig.text(.1,.06,'BC adds 6,369 shared training demonstrations and supervised updates; costs are not equal.',fontsize=9)
    folder=ROOT/'doc/results/bc_initialization/publication';folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/'bc_contribution.png',dpi=180);fig.savefig(folder/'bc_contribution.pdf');plt.close(fig)
    (folder/'bc_contribution.json').write_text(json.dumps(dict(seeds=rows,means_percent=means,
        comparison_sha256=sha(ROOT/'doc/results/bc_initialization/final/bc_comparison/comparison.json'),
        note='Descriptive exploratory comparison, not independent BC fitting groups or fresh test performance.'),indent=2)+'\n')
    print(json.dumps(dict(means_percent=means,output=str(folder))))


if __name__=='__main__':main()
