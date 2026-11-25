"""Report fixed supervision expansion and register its same-budget PPO reward replacement."""
import json,shutil,zipfile,io
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha

def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def main():
    source=ROOT/'outputs/completion_candidate_head_v1';out=ROOT/'doc/results/completion_candidate_head_v1'
    s=json.loads((source/'summary.json').read_text());assert s['complete'] and s['original_fit_reproduced']
    assert sha(source/'completion_input_probes.pt')==s['checkpoint_sha256']
    for name in ['summary.json','protocol.json','predictions.json','original_fit_reproduction.json']:shutil.copyfile(source/name,out/name)
    old=ROOT/'outputs/reference_kl_positive_smoke_v1';new=ROOT/'outputs/completion_manifest_legacy_smoke_v1'
    checks={}
    for key in ['policy.pth','policy.optimizer.pth']:
        values=[]
        for folder in [old,new]:
            with zipfile.ZipFile(folder/'final_model.zip') as z:values.append(torch.load(io.BytesIO(z.read(key)),map_location='cpu',weights_only=False))
        checks[key]=equal(*values)
    checks['episode_rewards']=json.loads((old/'episode_rewards.json').read_text())==json.loads((new/'episode_rewards.json').read_text())
    checks['normalization_bytes']=(old/'fixed_raw_vecnormalize.pkl').read_bytes()==(new/'fixed_raw_vecnormalize.pkl').read_bytes()
    assert all(checks.values())
    (out/'legacy_equivalence.json').write_text(json.dumps(dict(passed=True,compared_to=str(old.relative_to(ROOT)),checks=checks),indent=2)+'\n')
    smoke=json.loads((ROOT/'outputs/completion_candidate_ppo_smoke_v1/training.json').read_text())
    assert smoke['complete'] and smoke['engineering_only'] and smoke['parity_frames']==360
    assert smoke['bc_reference_kl']['reference_minibatches']==smoke['optimizer_steps']
    assert smoke['bc_reference_kl']['reference_unchanged'] and smoke['completion_scorer']['checkpoint_unchanged']
    shutil.copyfile(ROOT/'outputs/completion_candidate_ppo_smoke_v1/training.json',out/'new_reward_smoke.json')
    table=['| 验证分布 | 明确样本头准确率→新头 | AUC旧→新 | 假阳性旧→新 | 假阴性旧→新 |','|---|---:|---:|---:|---:|']
    groups=[('original_all','旧BC轨迹36观察'),('candidate_all','新KL-PPO轨迹36观察'),('pooled_all','合并72观察')]
    for key,label in groups:
        a=s['evaluation'][key]['original_frozen']['native_audit'];b=s['evaluation'][key]['augmented_primary']['native_audit']
        table.append(f"| {label} | {a['accuracy']:.1%} → {b['accuracy']:.1%} | {a['auc']:.3f} → {b['auc']:.3f} | {a['fp']} → {b['fp']} | {a['fn']} → {b['fn']} |")
    # These accuracy rows cover every native-audited observation, including uncertain weak labels.
    table[0]='| 全部原生审计验证观察 | 准确率旧→新 | AUC旧→新 | 假阳性旧→新 | 假阴性旧→新 |'
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));x=np.arange(3)
    for offset,kind,label,color in [(-.18,'original_frozen','Original106-sample head','#bf6c44'),(.18,'augmented_primary','Augmented206-sample head','#527e63')]:
        for ax,metric in zip(axes,['accuracy','auc']):
            ax.bar(x+offset,[s['evaluation'][key][kind]['native_audit'][metric] for key,_ in groups],.36,label=label,color=color)
            ax.set_xticks(x,['Original36','Candidate36','Pooled72']);ax.set_ylim(0,1.08);ax.set_ylabel(metric.upper() if metric=='auc' else 'Accuracy at0.5');ax.legend(fontsize=8)
    fig.suptitle('Frozen RL features; same fitting recipe; adaptive reward-validation states24..29')
    fig.tight_layout();fig.savefig(out/'supervision_comparison.png',dpi=160);plt.close(fig)
    predictions=json.loads((source/'predictions.json').read_text())
    failures=[r for r in predictions if r['label_split']=='validation' and (r['scores']['augmented_primary']>=.5)!=r['native_current_success_eval_only']]
    failure_rows=['| 观察 | 原生当前成功 | 弱标签 | 旧评分 | 新评分 |','|---|---|---|---:|---:|']
    failure_rows += [f"| {r['clip_id']} | {r['native_current_success_eval_only']} | {r['weak_label']} | {r['scores']['original_frozen']:.4f} | {r['scores']['augmented_primary']:.4f} |" for r in failures]
    report=out/'REPORT.md';prereg=report.read_text().split('## 预注册原文',1)[-1].strip()
    report.write_text('''# 完成度评分头：候选策略监督扩充结果

**只增加100条明确训练观察，同一主评分头在旧/新两个奖励验证分布均改善；尚未证明PPO成功率提高。**

'''+ '\n'.join(table)+'''

![同一评分头配方的监督扩充](supervision_comparison.png)

表格覆盖所有原生审计观察，包括视觉标签不确定者，不仅是容易辨认的明确标签。旧/新组来自相同6个已知验证初态的不同轨迹与观察，存在帧内/初态内相关和反复使用；不能把72观察当作72个独立任务或最终测试。

训练数据为旧106（57正/49负）加新100（48正/52负），共206（105正/101负）。新数据来自固定KL-PPO的新种子轨迹，180项视觉弱标签于Git9a3de7af先冻结后审计；新验证28/36明确标签全吻合原生判据，8不确定保持原样。没有训练侧原生标签，没有按模型分数筛选轨迹。

冻结同一原生224双相机SigLIP；每相机3072维pooled经LayerNorm后与8维proprio拼接，线性头6152→1。state统计仅用本轮206明确训练样本重算。零初始化、类别平衡BCE、权重L2=0.01、Adam lr0.01、1000次固定更新，effective batch206、microbatch64，未选超参或轮次。训练集准确率100%只表明可拟合，不是泛化证据。

原106样本拟合的参数和归一化逐位复现旧模型；旧180个预测最大差1.19e-7。首次启动因指标工具间接导入无关VFE包而退出，发生于训练前，日志保留；移除该依赖后复现门槛与正式拟合均通过。新头核心CPU拟合约'''+f"{s['training_seconds']:.3f}"+'''秒，视觉/Gemma/策略均无更新。这是单任务诊断完成度线性头，不是重训原RECAP/Gemma，也不是通用任务奖励或校准成功概率。

## 保留的错误

'''+ '\n'.join(failure_rows)+'''

新头仍有假阳性和假阴性，连续评分尚可能被后续策略利用；不能仅凭AUC提高断言RL必然成功。0.5只作分类报告，在线奖励继续使用连续分数差。

## PPO接入验证与下一步

已将离线/在线一致性清单绑定到所选奖励头：新头检查全部360缓存观察，最大误差'''+f"{smoke['offline_online_max_abs_difference']:.3g}"+'''；保持旧头默认行为时，16步短PPO的策略参数、优化器、回合奖励与归一化文件都与原实现逐位一致。新头16步短PPO通过终点/自动重置奖励检查，冻结参考BC和奖励头未变。这些是工程检查，不作为任务成功结果。

下一轮从同一官方BC初始化，保持KL=0.1、critic梯度隔离、seed901、4env和20,480步，只替换完成度头；不继续微调上一轮策略。固定最终模型评估历史30–39初态，并保存最终10条和预指定中期3条视频。新旧C头数值不能跨头直接比较；真实成功率可按同一评估协议比较，BC与新策略的代理分数要用同一个新头重新评分。

模型SHA256：'''+s['checkpoint_sha256']+'''

## 预注册原文

'''+prereg+'\n')
    nextout=ROOT/'doc/results/learned_completion_augmented_ppo_reference_kl_seed901_v1';nextout.mkdir(exist_ok=False)
    (nextout/'REPORT.md').write_text('''# PPO：扩充完成度监督后的固定预算消融（预注册）

仅把完成度奖励头从旧106样本拟合替换为新206样本拟合，其余保持上一轮固定BC-KL PPO协议。新头SHA256：'''+s['checkpoint_sha256']+'''

初始化仍为官方45示范BC，不沿用上轮PPO权重。原生224双相机冻结SigLIP、8维自身state、7维delta EEF动作、BC状态RMS冻结、critic梯度隔离、KL(current||fixed BC)=0.1。r=C(next)−C(current)，gamma1、负值保留、250步固定终止且不bootstrap。训练初态0–29，seed901，4env、n_steps256、batch256、epochs10、lr3e-5、GAE0.95、target_kl0.02，20,480交互。

固定最终策略评估历史30–39全部10条，报告曾成功及终点成功，不选checkpoint。10240步pre-update初态30/31/32仅做中期视频，固定最终10+中期3条全部保存；原生成功只用于独立评估。BC与本轮最终策略都用同一个新C头评分；新旧奖励头数值不作直接大小比较。实际梯度步数可能改变，单独记录，不宣称更新数匹配。

旧头短运行逐位等价、新头360离线/在线评分和16步终点/重置/冻结性检查已通过，证据见../completion_candidate_head_v1。单种子、同任务、反复使用的历史初态，不是独立泛化测试。正式启动确认一次后sleep1800，结束后分析全部结果再决定下一轮。
''')
    plan=ROOT/'doc/COMPLETION_SUPERVISION.md';text=plan.read_text();marker='## 206样本完成度头结果与固定PPO消融'
    assert marker not in text
    plan.write_text(text+'\n\n'+marker+'\n\n同主头配方，旧36验证准确率58.3%→75%、AUC0.831→0.903；新36验证83.3%→91.7%、AUC0.920→0.972，仍有错误且是自适应验证。原106拟合逐位复现，旧PPO默认短路径也逐位等价，新头360评分/终点/冻结性检查通过。下一轮从官方BC重新开始20,480步、KL=0.1，仅换新完成度头；报告真实成功和同新头BC配对评分，不能跨头比较C数值。详见[评分头结果](results/completion_candidate_head_v1/REPORT.md)与[PPO预注册](results/learned_completion_augmented_ppo_reference_kl_seed901_v1/REPORT.md)。\n')
    print(json.dumps(dict(complete=True,legacy_equivalence=checks,new_parity_frames=smoke['parity_frames'],remaining_validation_errors=len(failures))))

if __name__=='__main__':main()
