# E05 · T2 · 原生奖励多模态PPO开发结果

固定最终模型：**40/50 = 80%**；所有研究检查点均使用同样50个官方初态各一次。
单个开发seed 1101，200,704步，总耗时191.9分钟，不计入F01/F02五seed统计。

## 配置与范围

先BC初始化（30 epoch，9137训练帧），再纯PPO；冻结SigLIP视觉/语言＋state8，414×256融合，Actor/Critic各256×256。PPO两种损失更新融合器；标准PPO Critic/GAE，无辅助BC、VFE或手工塑形。
示范45/5划分独立于官方初态ID；40–49仅对RL训练留出，未证明对BC示范未见。额外示范成本见[BC记录](bc_initialization.json)。
官方成功奖励1/0，首次成功即终止，400步超时；训练初态0–29，所有研究检查点评测官方0–49各一次。官方50包含训练初态，不能称为纯测试集。单任务恒定指令不证明语言理解。
执行设备：NVIDIA RTX 6000 Ada Generation；正常Conda：`/home/tz2668/miniconda3/envs/rl-report`。
执行源码：`7e6dbff99ba29ade5dd651314eed394804a3db47`。

[完整协议](protocol.json) · [逐回合最终结果](result.json) · [独立产物核验](artifact_audit.json) · [训练CSV](training.csv)



## 学习过程

| 步数 | 官方50回合成功率 |
|---|---|
| 0 | 80% |
| 50,176 | 58% |
| 100,352 | 70% |
| 150,528 | 74% |
| 200,704（最终官方50） | 80% |

![学习和更新诊断](learning_diagnostics.png)

训练采样曲线为最近100回合滚动统计，不是独立评测；所有独立评测点均为官方50初态各一次。SB3日志中的更新诊断对应日志写出前已完成的更新，不冒充最终checkpoint重测值。

最终失败初态：`[2, 5, 10, 22, 23, 24, 25, 26, 30, 46]`。

## 视频与核验

核验62个视频帧数、trace哈希、成功终止和最终权重哈希。视频和权重留在outputs，不进入Git。

| 选取规则 | 视频 |
|---|---|
| 固定初态30 · 初始 | [播放](../../../outputs/base_exploration_e05_t2_bc_ppo_200704_seed1101_145_v1/initial_evaluation/state30.mp4) |
| 固定初态30 · 训练50% | [播放](../../../outputs/base_exploration_e05_t2_bc_ppo_200704_seed1101_145_v1/step100352/evaluation/state30.mp4) |
| 固定初态30 · 最终 | [播放](../../../outputs/base_exploration_e05_t2_bc_ppo_200704_seed1101_145_v1/evaluation_official50/state30.mp4) |
| 按ID排序的首个最终失败 | [播放](../../../outputs/base_exploration_e05_t2_bc_ppo_200704_seed1101_145_v1/evaluation_official50/state2.mp4) |

## 配对比较

对应纯PPO：[E02](../base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/REPORT.md)。同一架构、seed1101、原生奖励、lr3e-5和200,704在线交互步。BC组另使用45条训练示范、30个epoch，并用训练示范拟合初始state normalizer，因此不是等总数据/计算量比较。

BC后40/50，PPO最终40/50。相对BC后新增成功初态`[4, 7, 8, 20, 29, 36, 39]`，丢失成功初态`[5, 10, 22, 24, 25, 26, 46]`；参见[逐初态变化](bc_to_ppo_comparison.json)。单seed结果不证明跨seed稳定性。
