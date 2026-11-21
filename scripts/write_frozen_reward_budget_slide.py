"""Add the doubled-budget slide only after complete formal M20 evidence exists."""
import statistics
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import require
from write_frozen_reward_budget_report import load_evidence


def load_final_evidence():
    """Validate the full formal archive, returning None only when its directory is absent."""
    base=ROOT/'doc/results/frozen_reward_budget/final'
    return load_evidence(base,False) if base.exists() else None


def append_frozen_reward_budget_slide(template,evidence=None,engineering_fixture=False):
    """Insert fixed-final short/long-budget results; engineering data require an explicit fixture."""
    if evidence is None:evidence=load_final_evidence()
    if evidence is None:return template
    require(evidence['engineering_only']==engineering_fixture,'Engineering evidence cannot enter the formal deck')
    proof=evidence['proof'];cfg=proof['config'];groups=evidence['groups']
    keys=('bc','short_ppo','ppo','short_pure_bc','pure_bc')
    means={k:statistics.mean(r['success_rate'] for r in groups[k]) for k in keys}
    rows=''
    for seed in cfg['seeds']:
        rows+='<tr><td>'+str(seed)+'</td>'+''.join(f"<td>{next(r['success_rate'] for r in groups[k] if r['seed']==seed):.0%}</td>" for k in keys)+'</tr>'
    rows+='<tr><th>平均</th>'+''.join(f'<th>{means[k]:.1%}</th>' for k in keys)+'</tr>'
    title='工程布局验证：不是正式结果' if engineering_fixture else '方法20：相同方法，增加训练预算'
    decision=('达到预定稳定门槛，下一步推进任务并检验必要组件。' if proof['stable_pass'] else '仍未达到预定稳定门槛，先核对失败阶段，再选择一项干预。')
    slide=f'''<section id="s26"><span class="kicker">SAME METHOD · DOUBLE INTERACTION BUDGET</span><h2>{title}</h2>
<p>共享BC初始化、冻结SigLIP原生224双相机、原生成功奖励与0.1×BC约束；每seed {proof['prefix_steps']:,} → {cfg['steps']:,}步。</p>
<table><tr><th>Seed</th><th>共享BC</th><th>短PPO＋BC</th><th>长PPO＋BC</th><th>短匹配纯BC</th><th>长匹配纯BC</th></tr>{rows}</table>
<p>加倍预算相对短PPO＋BC：<strong>{100*(means['ppo']-means['short_ppo']):+.1f} pp</strong>；相对长匹配纯BC：<strong>{100*(means['ppo']-means['pure_bc']):+.1f} pp</strong>。</p>
<p class="caption">原预算更新后边界精确复现；重跑前缀也计成本。长纯BC匹配全程监督。预算增加也增加监督和归一化更新，不能归因于单独一种计算。</p>
<details><summary>讲稿 · 45 秒</summary>{decision} 采用全部三个seed的固定最终模型，不挑中途最高分。稳定门槛平均80%、最差60%。验证初态30–39反复使用，测试集继续保留；工程布局数据不进入正式成绩。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>26 / 27</span></footer></section>\n\n'''
    ledger='98 次 PPO 研究训练 · 81,238,016 PPO 转移 · 504 段原始回放'
    require(ledger in template,'Missing complete method19 ledger')
    if not engineering_fixture:
        require(proof['ppo_transitions']==12042240 and proof['new_bc_initialization_updates']==0
            and proof['raw_videos']==48 and proof['demos']==12 and proof['repeated_prefix_transitions']==6021120,'Wrong method20 cost ledger')
        template=template.replace(ledger,'101 次 PPO 研究训练 · 93,280,256 PPO 转移 · 552 段原始回放',1)
    template=template.replace('<span>26 / 26</span>','<span>27 / 27</span>').replace(' / 26</span>',' / 27</span>')
    before,separator,after=template.partition('<section id="s26">');require(bool(separator),'Expected method19 conclusion slide')
    previous='仍未达到预定稳定门槛，下一步固定稀疏方案检验加倍预算。'
    require(previous in after,'Missing method19 conclusion')
    after=after.replace(previous,'工程布局验证，不修改正式研究结论。' if engineering_fixture else decision,1)
    return before+slide+'<section id="s27">'+after
