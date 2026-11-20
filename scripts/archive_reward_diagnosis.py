"""Independently verify and publish the complete frozen-action reward diagnosis."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from rl_project.paths import ROOT


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


def main():
    source=ROOT/'outputs/frozen_vision_preparation/reward_v1';target=ROOT/'doc/results/reward_diagnosis/v1'
    s=read(source/'summary.json');status=read(source/'status.json');base=ROOT/'doc/results/aux_bc_budget/final'
    if status['phase']!='complete' or status['summary_sha256']!=sha(source/'summary.json'):raise ValueError('Incomplete diagnosis')
    if sha(base/'archive_sha256.json')!=s['protocol']['archive_sha256']:raise ValueError('Formal source changed')
    for name,h in s['protocol']['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Diagnostic dependency changed')
    expected={(m,seed,i) for m in ('deterministic','sampled') for seed in (701,702,703) for i in range(30,40)}
    if {(r['mode'],r['seed'],r['initial_state_id']) for r in s['episodes']}!=expected or len(s['episodes'])!=60:raise ValueError('Incomplete trajectory set')
    files={};total=0;max_error=0.;traces={}
    with zipfile.ZipFile(base/'diagnostic_trajectories.zip') as z:
        for item in s['episodes']:
            stem=f"{item['mode']}_seed{item['seed']}_state{item['initial_state_id']}";path=source/(stem+'.json');d=read(path)
            raw=z.read(f"ppo_{item['mode']}/seed{item['seed']}_state{item['initial_state_id']}_trajectory.json")
            if sha(path)!=item['trace_sha256'] or hashlib.sha256(raw).hexdigest()!=item['source_trace_sha256']:raise ValueError('Trace hash mismatch')
            reference=json.loads(raw);rows=d['trajectory'];previous=d['initial'];shaped=native=0.
            if len(rows)!=len(reference['trajectory']) or len(rows)!=item['steps']:raise ValueError('Trace length mismatch')
            for i,(r,old) in enumerate(zip(rows,reference['trajectory'])):
                if any(r[k]!=old[k] for k in old if k!='action'):raise ValueError('Changed archived physical result')
                if r['terminated']!=bool(r['is_success']) or r['truncated']!=(i==249 and not r['terminated']):raise ValueError('Terminal semantics changed')
                current={k:0. for k in previous} if r['terminated'] else r['potential_components']
                differences={k:.99*current[k]-previous[k] for k in previous}
                reward=float(r['terminated'])+sum(differences.values())
                if current!=r['effective_components'] or differences!=r['shaping_components'] or abs(reward-r['shaped_reward'])>1e-12:raise ValueError('Reward reconstruction failed')
                shaped+=.99**i*r['shaped_reward'];native+=.99**i*float(r['terminated']);previous=current
            endpoint=.99**len(rows)*sum(previous.values());err=shaped-native+sum(d['initial'].values())-endpoint
            if abs(err)>1e-10 or abs(shaped-item['discounted_shaped'])>1e-12 or abs(native-item['discounted_native'])>1e-12:raise ValueError('Discounted accounting failed')
            max_error=max(max_error,abs(err));total+=len(rows);files[path.name]=dict(bytes=path.stat().st_size,sha256=sha(path));traces[stem]=d
    if total!=s['physical_action_steps'] or total!=12319 or s['ppo_transitions']!=s['gradient_updates'] or s['ppo_transitions']!=0:raise ValueError('Wrong cost accounting')
    target.mkdir(parents=True,exist_ok=False)
    for name in ('summary.json','protocol.json','status.json'):shutil.copy2(source/name,target/name)
    with zipfile.ZipFile(target/'trajectories.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(source/name,name)
    selected=[('deterministic_seed701_state30','No acquisition: seed701/state30'),
              ('deterministic_seed702_state38','Lift without completion: seed702/state38'),
              ('deterministic_seed701_state31','Successful placement: seed701/state31')]
    fig,axes=plt.subplots(3,2,figsize=(13,9));fig.subplots_adjust(hspace=.48,wspace=.25,bottom=.12,top=.92)
    for (stem,title),(left,right) in zip(selected,axes):
        d=traces[stem];rows=d['trajectory'];x=np.arange(len(rows)+1)
        for key in ('pose','grasp','grasp_clearance','place'):
            left.plot(x,[d['initial'][key]]+[r['potential_components'][key] for r in rows],label=key)
        left.set_title(title,fontsize=10);left.set_ylim(-.01,.32);left.set_ylabel('Weighted potential component')
        right.plot(x[1:],[r['shaped_reward'] for r in rows],label='shaped reward',linewidth=.8)
        right.plot(x[1:],[r['native_reward'] for r in rows],label='native success',linewidth=.8)
        right.set_ylabel('Immediate reward');right.set_title('Actual terminal handling included',fontsize=10)
        for ax in (left,right):ax.set_xlabel('Action step');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,ncol=2);axes[0,1].legend(fontsize=7)
    fig.suptitle('Reward diagnosis: complete trace audit, post-hoc illustrative examples')
    fig.text(.07,.05,'Examples selected after observing outcomes; not a method comparison. All 60 audited traces are retained.',fontsize=9)
    fig.text(.07,.025,'Timeout value bootstrap is omitted here. Finite shaped return alone is not evidence of reward hacking.',fontsize=9)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for text in fig.texts:
        b=text.get_window_extent(renderer)
        if not (fig.bbox.x0<=b.x0<=b.x1<=fig.bbox.x1 and fig.bbox.y0<=b.y0<=b.y1<=fig.bbox.y1):raise ValueError('Figure text clipped')
    fig.savefig(target/'reward_traces.png',dpi=160);fig.savefig(target/'reward_traces.pdf');plt.close(fig)
    report="""# 方法17的奖励诊断：先区分实现与学习信号

复放归档的三个种子×十初态×确定性/采样，共60条原动作轨迹。没有重新预测动作、训练或新增正式成功率；12,319个诊断物理动作单列。全部原始物理观测、终止与结果精确复现。实际wrapper奖励与逐分量独立计算一致，折扣势函数恒等式最大残差小于1.3e-15，未发现这批轨迹上的奖励实现错误。

| 执行方式 | 原有成功 | 失败且未抬升超过2cm | 抬升后未完成 | 出现不超过3步接触片段的回合 |
|---|---:|---:|---:|---:|
| 确定性 | 20/30 | 6 | 4 | 7 |
| 采样 | 14/30 | 3 | 13 | 9 |

确定性失败中的六次未抬升回合从未满足双指接触；四次抬升后失败的最长连续接触为144、18、21、177步。确定性短接触片段全部出现在最终成功回合，故不能把所有失败归为接触信号抖动。采样失败中有七回合包含短接触片段，接触丢失共26次；这描述执行不稳定，不证明它由奖励引起。

一个事后说明例：seed702/初态38未成功，但连续接触144步、最高抬升约29.5cm，最终原始势函数约-0.0811；seed701/初态31成功前最后状态的原始势函数约-0.0813。两者接近说明几何势函数不能完整表示原生放置条件；成功时实际计算使用终止势函数0，且另有原生奖励1，不能说代码把两者当作同样成功。该比较跨初态且是事后选例，不是因果消融。

![奖励分量与实际逐步奖励](reward_traces.png)

每步使用r'=r_native+0.99*Phi_next-Phi_current，真终止Phi_next=0；超时保留实际势函数并由PPO处理价值bootstrap。固定动作轨迹满足G_shaped=G_native-Phi_initial+gamma^T*Phi_endpoint。负势函数下停留不动也可能出现正的局部塑形奖励；单看这个符号或有限回合累计值，不能宣称策略在刷分。这里没有复算训练时的价值预测、优势或梯度，所以不能从恒等式断言学习信号最优。

本次结论：没有发现已复放轨迹上的公式/终止实现错误；奖励存在几何代理与真实完成条件的差距，但是否为主要瓶颈仍未确定。先完成用户指定的冻结SigLIP及一致视觉数据分支，保持奖励不变以形成可解释对照；随后可根据该分支的失败阶段独立检验奖励。所有证据仅支持探索性诊断，不能证明原生目标的全局最优解、PPO收敛或独立测试集泛化。
"""
    (target/'README.md').write_text(report)
    result=dict(passed=True,source_summary_sha256=sha(source/'summary.json'),archive_script_sha256=sha(Path(__file__)),
        trajectories=60,physical_action_steps=total,ppo_transitions=0,gradient_updates=0,
        maximum_telescoping_residual=max_error,files=files,storage_scope='single_host',independent_second_copy=False,
        human_visual_review=False,verified_at=time.time())
    (target/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    (target/'archive_sha256.json').write_text(json.dumps({str(p.relative_to(target)):sha(p) for p in target.rglob('*') if p.is_file()},indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'}))


if __name__=='__main__':main()
