"""Publish all fixed BC-reference-KL PPO outcomes and preregister its paired diagnostic."""
import json,shutil
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rl_project.frozen_bc_inputs import sha

ROOT=Path(__file__).resolve().parents[1]
KEY='learned_completion_ppo_reference_kl_seed901_v1'

def main():
    source=ROOT/'outputs'/KEY;out=ROOT/'doc/results'/KEY
    training=json.loads((source/'training.json').read_text());evaluation=json.loads((source/'evaluation/summary.json').read_text())
    scores=json.loads((source/'paired_scores/summary.json').read_text());mid=json.loads((source/'midpoint_visualization/summary.json').read_text())
    pipeline=json.loads(source.with_name(KEY+'.pipeline.json').read_text())
    assert all(x['complete'] for x in [training,evaluation,scores,mid,pipeline])
    assert sha(source/'final_model.zip')==training['final_model_sha256']
    assert training['bc_reference_kl']['reference_minibatches']==training['optimizer_steps']==55
    for src,dst in [('training.json','training.json'),('protocol.json','protocol.json'),('inference_preflight.json','inference_preflight.json'),('episode_rewards.json','episode_rewards.json'),('evaluation/summary.json','evaluation.json'),('paired_scores/summary.json','paired_scores.json'),('paired_scores/protocol.json','paired_scoring_protocol.json'),('midpoint_visualization/summary.json','midpoint_visualization.json'),('reference_kl.jsonl','reference_kl.jsonl')]:shutil.copyfile(source/src,out/dst)
    shutil.copyfile(source.with_name(KEY+'.pipeline.json'),out/'pipeline.json')
    videos=[]
    for stage,folder in [('final','evaluation'),('midpoint_preupdate','midpoint_visualization')]:
        for path in sorted((source/folder).glob('*.mp4')):
            reader=imageio.get_reader(path);frames=sum(1 for _ in reader);reader.close();assert frames==251
            videos.append(dict(stage=stage,path=path.relative_to(ROOT).as_posix(),frames=frames,fully_decoded=True,sha256=sha(path)))
    assert len(videos)==13;(out/'videos.json').write_text(json.dumps(dict(complete=True,videos=videos),indent=2)+'\n')
    old={r['initial_state_id']:r for r in scores['episodes'] if r['policy']=='official_bc'}
    new={r['initial_state_id']:r for r in scores['episodes'] if r['policy']=='completion_ppo'}
    unanchored=json.loads((ROOT/'outputs/learned_completion_ppo_seed901_v1/paired_scores/summary.json').read_text())
    previous={r['initial_state_id']:r for r in unanchored['episodes'] if r['policy']=='completion_ppo'}
    fig,axes=plt.subplots(1,2,figsize=(13,4.5));ids=list(range(30,40));x=np.arange(10)
    for offset,rows,label,color in [(-.25,old,'Official BC','#426783'),(0,previous,'Completion PPO','#bf6c44'),(.25,new,'Completion PPO + BC KL','#6a8c57')]:
        axes[0].bar(x+offset,[rows[i]['final_score'] for i in ids],.25,label=label,color=color)
    axes[0].set_xticks(x,ids);axes[0].set(xlabel='Historical validation initial state',ylabel='Same frozen completion score',ylim=(0,1.08));axes[0].legend(fontsize=8)
    truth=np.array([[int(rows[i]['end_success']) for i in ids] for rows in [old,previous,new]])
    axes[1].imshow(truth,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto');axes[1].set_xticks(x,ids);axes[1].set_yticks(range(3),['BC','Completion PPO','PPO + BC KL']);axes[1].set_title('Native endpoint success (evaluation only)')
    for i in range(3):
        for j in range(10):axes[1].text(j,i,str(truth[i,j]),ha='center',va='center')
    fig.suptitle('Fixed final policies, seed901; KL coefficient0.1; no checkpoint selection');fig.tight_layout();fig.savefig(out/'reference_kl_comparison.png',dpi=160);plt.close(fig)
    rows=['| 初态 | BC终点成功 | KL-PPO终点成功 | BC终点C | KL-PPO终点C |','|---|---|---|---:|---:|']
    rows += [f"| {i} | {old[i]['end_success']} | {new[i]['end_success']} | {old[i]['final_score']:.4f} | {new[i]['final_score']:.4f} |" for i in ids]
    report=out/'REPORT.md';prereg=report.read_text().split('## 预注册原文',1)[-1].strip()
    text='''# 完成度奖励PPO + 固定BC参考KL：结果

**最终曾成功60%、终点成功50%；无约束PPO为40%/40%，官方BC为70%/70%。KL约束未恢复BC水平。**

| 条件 | 曾成功 | 终点成功 | 同一C头平均终点分数 | 实际PPO更新 |
|---|---:|---:|---:|---:|
| 官方BC | 70% | 70% | 0.7341 | 0 |
| 完成度PPO | 40% | 40% | 0.5760 | 78 |
| 完成度PPO + 固定BC KL=0.1 | 60% | 50% | 0.8062 | 55 |

![同一评分头与原生成功对比](reference_kl_comparison.png)

此次代理分数高于BC，真实成功却更低，出现评分与任务结果的分歧。这支持检查奖励模型的错误排序和策略访问分布变化；单种子、历史10初态不能证明策略有意利用漏洞或KL约束具有稳定收益。

相对BC没有新增终点成功，丢失初态30和39。30曾成功但终点失败，最终C仍0.9161；从未成功的31、33、39终点C分别为0.8122、0.9604、0.9852。成功的32只有0.5192，说明错误不仅是统一阈值的问题。

'''+ '\n'.join(rows)+'''

20,480步、4env、seed901、相同完成度奖励和critic隔离。实际55次PPO更新都包含同一minibatch上的参考KL，无额外示范样本或独立优化步骤；与无约束78次更新是同交互预算，不是相同梯度预算。参考BC、视觉、完成度头及状态归一化均冻结。望远镜奖励和误差最大3.03e-8，180离线/在线评分差最大5.96e-8。

核心训练102.9秒；训练、固定评估、精确配对评分、中期视频全流程232.8秒。最终10条视频及预指定10240步pre-update的3条视频均完整解码251帧、核验SHA并保留。中期只展示30/31/32，终点分别成功/失败/成功；最终分别失败/失败/成功，不用中期结果选择模型。

全部20条BC/候选验证轨迹5020帧精确重放，状态和原生成功一致。主模型SHA256：'''+training['final_model_sha256']+'''

下一步用原配对诊断的训练初态0–29、每初态2个相同采样噪声重复，比较冻结BC与本轮最终策略。检查训练侧C是否恢复，以及相对BC的Gaussian KL是否实际降低。该批不查询原生成功，不回流奖励训练标签；之后才决定重新采集评分盲化的候选轨迹来扩充完成度监督。已有带C/原生评估信息的轨迹不包装成新的盲标数据。

## 预注册原文

'''+prereg+'\n'
    report.write_text(text)
    overall=ROOT/'doc/results/official_bc_ppo_progress_comparison_v1';p=overall/'REPORT.md';s=p.read_text()
    row='| [完成度PPO+固定BC参考KL](../'+KEY+'/REPORT.md) | 55 | 20480 | 60% | 50% | 未评分 | 0.8062 |'
    anchor='| [学习完成度PPO+隔离critic梯度](../learned_completion_ppo_seed901_v1/REPORT.md) | 78 | 20480 | 40% | 40% | 未评分 | 0.5760 |'
    if row not in s:s=s.replace(anchor,anchor+'\n'+row)
    marker='## 固定BC参考KL的后续结果';s=s.split(marker,1)[0].rstrip()
    p.write_text(s+'\n\n'+marker+'\n\n固定系数0.1、同20,480步：曾成功60%、终点成功50%，C均值0.8062高于BC0.7341，真实成功仍低于BC70%。此次出现代理评分升高而任务结果下降，不能沿用无约束PPO“平均分也下降”的解释。实际55次更新，未做55次继续BC匹配。详见[KL消融完整报告](../'+KEY+'/REPORT.md)。\n')
    labels=['BC','BC +73','Progress PPO','Detached progress','Completion PPO','Completion + KL'];x=np.arange(6)
    fig,axes=plt.subplots(1,3,figsize=(16,5),gridspec_kw={'width_ratios':[1.6,1,1]})
    axes[0].bar(x-.18,[.7,.7,.6,.6,.4,.6],.36,label='Ever success',color='#84a6be');axes[0].bar(x+.18,[.7,.7,.4,.6,.4,.5],.36,label='Endpoint success',color='#315c78');axes[0].set_xticks(x,labels,rotation=35,ha='right');axes[0].set_ylim(0,1);axes[0].legend();axes[0].set_title('Native success, same10 initial states')
    axes[1].bar(range(3),[.6516212642,.6412802041,.6829542518],color=['#426783','#a87950','#698c58']);axes[1].set_xticks(range(3),['BC','Progress PPO','Detached PPO'],rotation=35,ha='right');axes[1].set_ylim(0,1);axes[1].set_title('Original frozen VFE progress p')
    axes[2].bar(range(3),[.7340733329,.5760396883,.8062459791],color=['#426783','#bf6c44','#6a8c57']);axes[2].set_xticks(range(3),['BC','Completion PPO','PPO + BC KL'],rotation=35,ha='right');axes[2].set_ylim(0,1);axes[2].set_title('New frozen completion score C')
    fig.suptitle('Six fixed final policies; exploratory single seed; p and C are different models');fig.tight_layout();fig.savefig(overall/'comparison.png',dpi=160);plt.close(fig)
    nextout=ROOT/'doc/results/training_reward_pair_reference_kl_v1';nextout.mkdir(exist_ok=True)
    (nextout/'REPORT.md').write_text('''# 固定BC-KL策略的训练侧配对诊断：预注册

冻结20,480步最终KL-PPO，与官方BC在训练初态0–29×2重复配对，使用原60条BC采集的reset/action seeds。每条250步，120回合共30,000动作；完整保留60条候选视频和120条状态/动作/评分轨迹。

复用已验证脚本，只增加候选路径参数；原无约束候选仍为默认值。要求历史BC动作/机器人state/完整simulator state逐位一致，两候选初始图像/state相同、标准化采样噪声差<1e-5。固定同一C头和RMS，不读取原生成功，不做梯度更新，不回流奖励标签训练。

主指标全部30初态两重复的平均配对C终点差，另报告奖励fit0–23和validation24–29。报告同一BC访问状态上的KL(current Gaussian||BC Gaussian)，与无约束候选的6.3864可作同状态比较。Gaussian为动作裁剪前分布，尚不能证明单一因果。

零原生标签诊断，不能推导训练侧真实成功率。区间沿用初态聚合bootstrap10000、seed901，仅作探索性描述。正式启动确认一次后sleep1800，结果出来后再决定奖励监督下一轮，不预先扩大训练或调系数。
''')
    shutil.copyfile(ROOT/'outputs/training_reward_pair_reference_kl_smoke_v1/summary.json',nextout/'smoke_summary.json')
    plan=ROOT/'doc/COMPLETION_SUPERVISION.md';s=plan.read_text();marker='## 固定BC参考KL结果与下一诊断';s=s.split(marker,1)[0].rstrip()
    plan.write_text(s+'\n\n'+marker+'\n\nKL=0.1完成20,480步/55次更新，曾成功60%、终点50%，仍低于BC70%；C均值0.8062高于BC0.7341，评分与任务结果分歧。已保存13条固定阶段视频。下一轮沿用原60对训练侧协议检查C目标恢复和累计KL，不查询原生成功、不重用评分已揭示轨迹作盲标。详见[结果](results/'+KEY+'/REPORT.md)与[配对协议](results/training_reward_pair_reference_kl_v1/REPORT.md)。\n')
    print(json.dumps(dict(complete=True,decoded_videos=13,endpoint_success=.5,mean_completion_score=.8062459791079164)))

if __name__=='__main__':main()
