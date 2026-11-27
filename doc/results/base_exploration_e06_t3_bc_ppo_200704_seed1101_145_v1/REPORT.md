# E06 · T3 · 原生奖励多模态PPO开发结果

固定最终模型：**0/50 = 0%**；所有研究检查点均使用同样50个官方初态各一次。
单个开发seed 1101，200,704步，总耗时196.4分钟，不计入F01/F02五seed统计。

## 配置与范围

先BC初始化（30 epoch，4274训练帧），再纯PPO；冻结SigLIP视觉/语言＋state8，414×256融合，Actor/Critic各256×256。PPO两种损失更新融合器；标准PPO Critic/GAE，无辅助BC、VFE或手工塑形。
示范45/5划分独立于官方初态ID；40–49仅对RL训练留出，未证明对BC示范未见。额外示范成本见[BC记录](bc_initialization.json)。
官方成功奖励1/0，首次成功即终止，400步超时；训练初态0–29，所有研究检查点评测官方0–49各一次。官方50包含训练初态，不能称为纯测试集。单任务恒定指令不证明语言理解。
执行设备：NVIDIA RTX 6000 Ada Generation；正常Conda：`/home/tz2668/miniconda3/envs/rl-report`。
执行源码：`1dcd510cf945362d2d4247c0f1d3a816e0dd017e`。

[完整协议](protocol.json) · [逐回合最终结果](result.json) · [独立产物核验](artifact_audit.json) · [训练CSV](training.csv)



## 学习过程

| 步数 | 官方50回合成功率 |
|---|---|
| 0 | 86% |
| 50,176 | 0% |
| 100,352 | 0% |
| 150,528 | 0% |
| 200,704（最终官方50） | 0% |

![学习和更新诊断](learning_diagnostics.png)

训练采样曲线为最近100回合滚动统计，不是独立评测；所有独立评测点均为官方50初态各一次。SB3日志中的更新诊断对应日志写出前已完成的更新，不冒充最终checkpoint重测值。

最终失败初态：`[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]`。

## 视频与核验

核验62个视频帧数、trace哈希、成功终止和最终权重哈希。视频和权重留在outputs，不进入Git。

| 选取规则 | 视频 |
|---|---|
| 固定初态30 · 初始 | [播放](../../../outputs/base_exploration_e06_t3_bc_ppo_200704_seed1101_145_v1/initial_evaluation/state30.mp4) |
| 固定初态30 · 训练50% | [播放](../../../outputs/base_exploration_e06_t3_bc_ppo_200704_seed1101_145_v1/step100352/evaluation/state30.mp4) |
| 固定初态30 · 最终 | [播放](../../../outputs/base_exploration_e06_t3_bc_ppo_200704_seed1101_145_v1/evaluation_official50/state30.mp4) |
| 按ID排序的首个最终失败 | [播放](../../../outputs/base_exploration_e06_t3_bc_ppo_200704_seed1101_145_v1/evaluation_official50/state0.mp4) |

## 配对比较

对应纯PPO：[E03](../base_exploration_e03_t3_lr3e5_200704_seed1101_145_v1/REPORT.md)。同一架构、seed1101、原生奖励、lr3e-5和200,704在线交互步。BC组另使用45条训练示范、30个epoch，并用训练示范拟合初始state normalizer，因此不是等总数据/计算量比较。

BC后43/50，PPO最终0/50。相对BC后新增成功初态`[]`，丢失成功初态`[0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31, 32, 33, 36, 37, 39, 40, 41, 42, 43, 46, 47, 48, 49]`；参见[逐初态变化](bc_to_ppo_comparison.json)。单seed结果不证明跨seed稳定性。
