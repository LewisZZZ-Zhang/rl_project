"""Add the reward-ablation slide only after complete formal results exist."""
import statistics
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import require
from write_frozen_reward_report import load_evidence


def load_final_evidence():
    """Validate the complete formal M19 archive, returning None only when its directory is absent."""
    base=ROOT/'doc/results/frozen_reward/final'
    return load_evidence(base,False) if base.exists() else None


def append_frozen_reward_slide(template,evidence=None,engineering_fixture=False):
    """Insert the shared-BC reward comparison, permitting engineering evidence only in an explicitly marked fixture."""
    if evidence is None:evidence=load_final_evidence()
    if evidence is None:return template
    require(evidence['engineering_only']==engineering_fixture,'Engineering evidence cannot enter the formal deck')
    proof=evidence['proof'];cfg=proof['config'];groups=evidence['groups']
    keys=('bc','shaped_ppo','ppo','shaped_pure_bc','pure_bc')
    means={k:statistics.mean(r['success_rate'] for r in groups[k]) for k in keys}
    rows=''
    for seed in cfg['seeds']:
        rows+='<tr><td>'+str(seed)+'</td>'+''.join(f"<td>{next(r['success_rate'] for r in groups[k] if r['seed']==seed):.0%}</td>" for k in keys)+'</tr>'
    rows+='<tr><th>平均</th>'+''.join(f'<th>{means[k]:.1%}</th>' for k in keys)+'</tr>'
    title='工程布局验证：不是正式结果' if engineering_fixture else '方法19：已有BC能力后，删除奖励塑形'
    decision=('达到预定稳定门槛，下一步推进任务并检验必要组件。' if proof['stable_pass'] else '仍未达到预定稳定门槛，下一步固定稀疏方案检验加倍预算。')
    slide=f'''<section id="s25"><span class="kicker">SAME BC INITIALIZATION · REWARD ABLATION</span><h2>{title}</h2>
<p>同一BC策略与归一化、冻结SigLIP、原生224双相机和0.1×BC约束；只删除人工塑形。每seed {cfg['steps']:,}步。</p>
<table><tr><th>Seed</th><th>共享BC</th><th>塑形PPO＋BC</th><th>稀疏PPO＋BC</th><th>塑形纯BC</th><th>稀疏纯BC</th></tr>{rows}</table>
<p>删除塑形相对原PPO＋BC：<strong>{100*(means['ppo']-means['shaped_ppo']):+.1f} pp</strong>；相对本轮匹配纯BC：<strong>{100*(means['ppo']-means['pure_bc']):+.1f} pp</strong>。</p>
<p class="caption">两种奖励分别匹配实际监督曝光，交互预算相同不等于优化次数相同。纯BC固定归一化，在线PPO更新归一化。全部最终模型；三个seed；验证初态30–39。</p>
<details><summary>讲稿 · 45 秒</summary>{decision} 删除的是整套塑形，不区分具体奖励项作用。新增初始化拟合为0。重复使用验证初态，仅支持探索性比较；工程布局数据不纳入正式成绩。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>25 / 26</span></footer></section>\n\n'''
    ledger='95 次 PPO 研究训练 · 75,216,896 PPO 转移 · 468 段原始回放'
    require(ledger in template,'Missing complete method18 ledger')
    if not engineering_fixture:
        require(proof['ppo_transitions']==6021120 and proof['new_bc_initialization_updates']==0 and proof['raw_videos']==36,'Wrong method19 cost ledger')
        template=template.replace(ledger,'98 次 PPO 研究训练 · 81,238,016 PPO 转移 · 504 段原始回放',1)
    template=template.replace('<span>25 / 25</span>','<span>26 / 26</span>').replace(' / 25</span>',' / 26</span>')
    before,separator,after=template.partition('<section id="s25">');require(bool(separator),'Expected method18 conclusion slide')
    previous='仍未达到预定稳定门槛，继续依据失败阶段选择下一项改动。'
    require(previous in after,'Missing method18 conclusion')
    after=after.replace(previous,'工程布局验证，不修改正式研究结论。' if engineering_fixture else decision,1)
    return before+slide+'<section id="s26">'+after
