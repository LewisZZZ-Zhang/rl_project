# E13 · T3 · 原生奖励多模态PPO开发结果

固定最终模型：**49/50 = 98%**；所有研究检查点均使用同样50个官方初态各一次。
单个开发seed 1101，200,704步，总耗时162.7分钟，不计入F01/F02五seed统计。

## 配置与范围

先BC初始化（30 epoch，4274训练帧），再纯PPO；冻结SigLIP视觉/语言＋state8，414×256融合，Actor/Critic各256×256。PPO两种损失更新融合器；标准PPO Critic/GAE，无辅助BC、VFE或手工塑形。
示范45/5划分独立于官方初态ID；40–49仅对RL训练留出，未证明对BC示范未见。额外示范成本见[BC记录](bc_initialization.json)。
复用已审计BC checkpoint，本run不重复BC梯度更新：`/data1/tz2668/projects/RL/rl_project/outputs/base_exploration_e06_t3_bc_ppo_200704_seed1101_145_v1`。
PPO初始动作std：0.1；state normalizer冻结：True。
PPO lr=3e-06，target_kl=0.01，最多10个epoch/rollout。
官方成功奖励1/0，首次成功即终止，400步超时；训练初态0–29，所有研究检查点评测官方0–49各一次。官方50包含训练初态，不能称为纯测试集。单任务恒定指令不证明语言理解。
执行设备：NVIDIA RTX 6000 Ada Generation；正常Conda：`/home/tz2668/miniconda3/envs/rl-report`。
执行源码：`c9ba07a23c077d678b60c198f4ca62b5e1200c91`。

[完整协议](protocol.json) · [逐回合最终结果](result.json) · [独立产物核验](artifact_audit.json) · [训练CSV](training.csv)



## 学习过程

| 步数 | 官方50回合成功率 |
|---|---|
| 0 | 86% |
| 50,176 | 70% |
| 100,352 | 82% |
| 150,528 | 96% |
| 200,704（最终官方50） | 98% |

![学习和更新诊断](learning_diagnostics.png)

训练采样曲线为最近100回合滚动统计，不是独立评测；所有独立评测点均为官方50初态各一次。SB3日志中的更新诊断对应日志写出前已完成的更新，不冒充最终checkpoint重测值。

最终失败初态：`[43]`。

## 视频与核验

核验62个视频帧数、trace哈希、成功终止和最终权重哈希。视频和权重留在outputs，不进入Git。

| 选取规则 | 视频 |
|---|---|
| 固定初态30 · 初始 | [播放](../../../outputs/base_exploration_e13_t3_bc_lr3e6_kl001_200704_seed1101_145_v1/initial_evaluation/state30.mp4) |
| 固定初态30 · 训练50% | [播放](../../../outputs/base_exploration_e13_t3_bc_lr3e6_kl001_200704_seed1101_145_v1/step100352/evaluation/state30.mp4) |
| 固定初态30 · 最终 | [播放](../../../outputs/base_exploration_e13_t3_bc_lr3e6_kl001_200704_seed1101_145_v1/evaluation_official50/state30.mp4) |
| 按ID排序的首个最终失败 | [播放](../../../outputs/base_exploration_e13_t3_bc_lr3e6_kl001_200704_seed1101_145_v1/evaluation_official50/state43.mp4) |

[单因素参考E09](../base_exploration_e09_t3_bc_std01_normfrozen_200704_seed1101_145_v1/REPORT.md) · [因素比较及下一步](../../BASE_MODEL_EXPLORATION_PLAN.md)

BC原先失败的7/28/34/35/38/44/45均成功，新增初态43失败；总计43→49/50，净增6。单seed仍未达50/50，不能宣称普遍稳定。
