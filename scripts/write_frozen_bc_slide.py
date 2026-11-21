"""Add frozen-vision findings only when the complete formal archive is available."""
import html
import statistics
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import require
from write_frozen_bc_report import load_evidence


def load_final_evidence():
    """Validate the complete formal M18 archive, returning None only when its directory is absent."""
    base=ROOT/'doc/results/frozen_bc/final'
    return load_evidence(base,False) if base.exists() else None


def append_frozen_bc_slide(template,evidence=None,engineering_fixture=False):
    """Insert M18 results or an explicitly isolated engineering fixture, keeping engineering scores out of the formal ledger."""
    if evidence is None:evidence=load_final_evidence()
    if evidence is None:return template
    require(evidence['engineering_only']==engineering_fixture,'Engineering evidence cannot enter the formal deck')
    proof=evidence['proof'];cfg=proof['config'];groups=evidence['groups'];keys=('bc','ppo','pure_bc')
    means={k:statistics.mean(r['success_rate'] for r in groups[k]) for k in keys};rows=''
    for seed in cfg['seeds']:
        rows+='<tr><td>'+str(seed)+'</td>'+''.join(f"<td>{next(r['success_rate'] for r in groups[k] if r['seed']==seed):.0%}</td>" for k in keys)+'</tr>'
    rows+='<tr><th>平均</th>'+''.join(f'<th>{means[k]:.1%}</th>' for k in keys)+'</tr>'
    title='工程布局验证：不是正式结果' if engineering_fixture else '方法18：冻结预训练视觉能否改善学习'
    kicker='ENGINEERING LAYOUT FIXTURE' if engineering_fixture else 'FROZEN PRETRAINED VISION + NEW BC INITIALIZATION'
    decision=('达到预定稳定门槛，下一步推进任务并检验必要组件。' if proof['stable_pass'] else '仍未达到预定稳定门槛，继续依据失败阶段选择下一项改动。')
    baseline='工程数据仅验证布局，不与正式结果比较。' if engineering_fixture else f"方法17 CNN＋PPO＋BC均值{statistics.mean(r['success_rate'] for r in groups['cnn_ppo']):.1%}；本轮是视觉方案整体替换，含新的下游初始化。"
    slide=f'''<section id="s24"><span class="kicker">{kicker}</span><h2>{title}</h2>
<p>原生224双相机＋冻结SigLIP；保持任务、奖励、示范动作和PPO＋BC设置。每种子{cfg['steps']:,}步，重新做10,000次下游BC更新。</p>
<table><tr><th>Seed</th><th>新BC初始化</th><th>PPO＋BC最终</th><th>匹配纯BC</th></tr>{rows}</table>
<p>相对本轮BC初始化：<strong>{100*(means['ppo']-means['bc']):+.1f} pp</strong>；相对匹配纯BC：<strong>{100*(means['ppo']-means['pure_bc']):+.1f} pp</strong>。</p>
<p class="caption">{html.escape(baseline)} 训练与rollout使用相同原始分辨率及预处理。纯BC与在线PPO的归一化不同，不能孤立归因于PPO损失。</p>
<details><summary>讲稿 · 45 秒</summary>{html.escape(decision)} 编码器在BC与PPO阶段均冻结。监督更新、编码器推理与重渲染成本单列；不使用中途最佳检查点替代固定最终结果。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>24 / 25</span></footer></section>\n\n'''
    old_ledger='92 次 PPO 研究训练 · 6,919 万 PPO 步 · 432 段原始回放'
    require(old_ledger in template,'Missing complete method17 slide ledger')
    if not engineering_fixture:
        require(proof['ppo_transitions']==6021120 and proof['raw_videos']==36,'Wrong formal cost ledger')
        template=template.replace(old_ledger,'95 次 PPO 研究训练 · 75,216,896 PPO 转移 · 468 段原始回放',1)
    template=template.replace('<span>24 / 24</span>','<span>25 / 25</span>').replace(' / 24</span>',' / 25</span>')
    before,separator,after=template.partition('<section id="s24">');require(bool(separator),'Expected method17 conclusion slide')
    old='延长相同方法的训练预算后仍未稳定完成放碗；下一项改动由完整对照和失败阶段决定。'
    require(old in after,'Missing method17 conclusion')
    after=after.replace(old,('工程布局验证，不修改正式研究结论。' if engineering_fixture else decision),1)
    return before+slide+'<section id="s25">'+after
