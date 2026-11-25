"""Refresh the human report and Hub summary from fixed authoritative experiment outcomes."""
import hashlib,json,subprocess
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'doc/results/official_bc_ppo_progress_comparison_v1'
SOURCES={}

def read(path):
    p=ROOT/path;SOURCES[str(path)]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())

def main():
    definitions=[('official_bc_shared_rl224_seed901','官方45条示范BC',0),('official_bc_matched73_seed901','BC追加73次监督更新',0),
        ('learned_progress_ppo_seed901_v1','VFE时间进度奖励＋PPO',20480),('learned_progress_ppo_detached_seed901_v1','进度PPO＋隔离critic梯度',20480),
        ('learned_completion_ppo_seed901_v1','学习完成度PPO＋隔离critic梯度',20480),('learned_completion_ppo_reference_kl_seed901_v1','完成度PPO＋固定BC的KL约束',20480)]
    policies=[]
    for key,label,steps in definitions:
        e=read(f'outputs/{key}/evaluation/summary.json');assert e['complete'] and len(e['episodes'])==10
        assert {r['initial_state_id'] for r in e['episodes']}==set(range(30,40))
        ever=sum(r['ever_success'] for r in e['episodes'])/10;end=sum(r['end_success'] for r in e['episodes'])/10
        assert ever==e['success_rate'] and end==e['endpoint_success_rate']
        if steps:
            t=read(f'outputs/{key}/training.json');assert t['complete'] and t['transitions']==steps
        policies.append(dict(experiment=key,label=label,training_steps=steps,episodes=10,ever_success=ever,endpoint_success=end))
    head=read('outputs/completion_candidate_head_v1/summary.json');assert head['complete']
    reward=[]
    for key,label in [('original_all','旧BC轨迹验证'),('candidate_all','新策略轨迹验证')]:
        old=head['evaluation'][key]['original_frozen']['native_audit'];new=head['evaluation'][key]['augmented_primary']['native_audit']
        assert old['n']==new['n']==36
        reward.append(dict(label=label,n=36,old_accuracy=old['accuracy'],new_accuracy=new['accuracy'],old_auc=old['auc'],new_auc=new['auc']))
    failures=[]
    for v in [1,2]:
        key=f'learned_completion_augmented_ppo_reference_kl_seed901_v{v}'
        pipeline=read(f'outputs/{key}.pipeline.json');assert pipeline['failed']
        folder=ROOT/'outputs'/key;assert not (folder/'training.json').exists() and not (folder/'rollouts.jsonl').exists()
        failures.append(key)
    summary=dict(updated_at=datetime.now(timezone.utc).isoformat(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        task='把黑碗放进柜子的上层抽屉',headline='PPO尚未超过BC；新完成度评分头已改善，正式PPO对照仍待训练。',
        bc_explanation='BC（行为克隆）用专家示范监督学习“观察→动作”，是机器人策略的一种SFT；本基线用45条官方示范。',
        architecture='冻结SigLIP的原生224双相机视觉＋8维机械臂自身状态，输出7维末端增量动作。',
        policy_scope='单种子seed901、10个历史验证初态、固定最终模型；不是独立泛化测试。各PPO均20,480交互步，实际优化步数不同。',
        policies=policies,reward_validation=reward,reward_experiment='completion_candidate_head_v1',data_experiment='completion_candidate_training_v1',
        reward_note='这里是奖励模型的分类准确率，不是机器人任务成功率。验证观察有相关性且已用于探索。',
        reward_training='新采集60条轨迹、180个观察；标签60完成/68未完成/52不确定。新增100个明确训练样本，与旧106合计206。',
        vfe_conclusion='VFE能拟合示范时间进度，但目前未证明它改善PPO任务成功率；当前完成度线性头是另一种学习奖励，不是原版Gemma/RECAP输出。',
        pending=dict(experiment=failures[-1],status='资源阻塞；正式PPO尚未训练',detail='两次尝试均在初始化阶段OOM，没有环境采样或参数更新，不能记作0%成功率。',
            next_step='资源可用后从同一官方BC重新开始，保持4env、KL=0.1和20,480步，只替换新完成度头。'),source_sha256=SOURCES)
    (OUT/'current_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    report=OUT/'REPORT.md';text=report.read_text();old_table=text.index('| 方法 |');history=text[old_table:]
    marker='## 最新完成度监督结果与当前状态';history=history.split(marker,1)[0].rstrip()
    history=history.replace('下一步收集新种子的候选策略视觉材料，先冻结无评分/成功泄漏的弱标签，再扩充同一完成度头训练；保持同视觉和官方BC初始化。','这一数据采集、标签冻结及评分头复训现已完成，最新结果见下文；正式PPO仍待可用显存。')
    intro='''# BC与学习奖励PPO：当前研究总览

**PPO尚未超过官方BC的70%终点成功率。新一版完成度评分头已改善，但正式PPO对照尚未训练。**

当前任务是把黑碗放进柜子的上层抽屉。BC（Behavior Cloning，行为克隆）通过专家示范监督学习“观察→动作”，是机器人策略的一种SFT；这里用45条官方示范训练。PPO从同一BC出发，利用环境交互与奖励继续学习。

策略统一输入冻结SigLIP的原生224双相机视觉＋8维机械臂自身状态，输出7维末端增量动作。当前学习奖励为连续完成度分数差C(next)−C(current)，不加入按任务几何编写的塑形项；原生成功仅用于评估。

## 已完成的策略对照

'''
    rows=['| 奖励模型验证分布 | 旧头准确率 | 新头准确率 | 旧AUC | 新AUC |','|---|---:|---:|---:|---:|']
    rows += [f"| {r['label']}（{r['n']}观察） | {r['old_accuracy']:.1%} | {r['new_accuracy']:.1%} | {r['old_auc']:.3f} | {r['new_auc']:.3f} |" for r in reward]
    latest='''

## 最新完成度监督结果与当前状态

'''+'\n'.join(rows)+'''

这些是奖励模型的分类指标，不是机器人任务成功率。新增60条新策略轨迹、180个观察，视觉弱标签为60完成/68未完成/52不确定；标签先冻结，再只审计奖励验证初态。新增100个明确训练样本，与旧106合计206。保持同一冻结RL视觉和线性主头配方后，新旧验证分布均改善，但仍有错判，不能推断PPO一定获益。

当前完成度头是冻结RL视觉特征＋state上的线性评分头，不是原版Gemma/RECAP输出。我们尚未证明VFE时间进度奖励能改善任务成功率；BC与PPO的现有比较也不能单独定位VFE的因果作用，需要保持PPO设置一致的奖励对照。

新奖励头的360样本离线/在线评分一致性及短PPO工程检查已通过。两次正式启动均在初始化阶段因显存不足退出，没有rollout或参数更新，不是0%成功率。目前研究任务标记为资源阻塞，后续保持官方BC初始化、4env、KL=0.1和20,480步，仅替换奖励头再做固定最终评估。

- [新评分头完整结果与错误样本](../completion_candidate_head_v1/REPORT.md)
- [180个标签、数据划分和验证审计](../completion_candidate_training_v1/REPORT.md)
- [正式PPO协议及最新启动状态](../learned_completion_augmented_ppo_reference_kl_seed901_v2/REPORT.md)

视频与原始轨迹已保存在Experiment Hub对应实验档案；模型、视频不进入Git。结构化总览及原始结果哈希见current_summary.json。
'''
    report.write_text(intro+history+latest)
    print(json.dumps(dict(policy_conditions=len(policies),reward_validation_sets=len(reward),pending_training=True)))

if __name__=='__main__':main()
