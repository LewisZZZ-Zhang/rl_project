# E10 · T2 · 原生奖励多模态PPO开发结果

固定最终模型：**4/50 = 8%**；所有研究检查点均使用同样50个官方初态各一次。
单个开发seed 1101，401,408步，总耗时330.2分钟，不计入F01/F02五seed统计。

## 配置与范围

随机初始化；冻结SigLIP视觉/语言＋state8，414×256融合，Actor/Critic各256×256。PPO两种损失更新融合器；标准PPO Critic/GAE，无辅助BC、VFE或手工塑形。


PPO初始动作std：1.0；state normalizer冻结：False。
PPO lr=3e-05，target_kl=None，最多10个epoch/rollout。
官方成功奖励1/0，首次成功即终止，400步超时；训练初态0–29，所有研究检查点评测官方0–49各一次。官方50包含训练初态，不能称为纯测试集。单任务恒定指令不证明语言理解。
执行设备：NVIDIA RTX 6000 Ada Generation；正常Conda：`/home/tz2668/miniconda3/envs/rl-report`。
执行源码：`7b4375c0cdcd689d499254e0442ff31351013c78`。

[完整协议](protocol.json) · [逐回合最终结果](result.json) · [独立产物核验](artifact_audit.json) · [训练CSV](training.csv)



## 学习过程

| 步数 | 官方50回合成功率 |
|---|---|
| 0 | 0% |
| 100,352 | 0% |
| 200,704 | 0% |
| 301,056 | 0% |
| 401,408（最终官方50） | 8% |

![学习和更新诊断](learning_diagnostics.png)

训练采样曲线为最近100回合滚动统计，不是独立评测；所有独立评测点均为官方50初态各一次。SB3日志中的更新诊断对应日志写出前已完成的更新，不冒充最终checkpoint重测值。

最终失败初态：`[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]`。

## 视频与核验

核验62个视频帧数、trace哈希、成功终止和最终权重哈希。视频和权重留在outputs，不进入Git。

| 选取规则 | 视频 |
|---|---|
| 固定初态30 · 初始 | [播放](../../../outputs/base_exploration_e10_t2_lr3e-5_401408_seed1101_145_v1/initial_evaluation/state30.mp4) |
| 固定初态30 · 训练50% | [播放](../../../outputs/base_exploration_e10_t2_lr3e-5_401408_seed1101_145_v1/step200704/evaluation/state30.mp4) |
| 固定初态30 · 最终 | [播放](../../../outputs/base_exploration_e10_t2_lr3e-5_401408_seed1101_145_v1/evaluation_official50/state30.mp4) |
| 按ID排序的首个最终失败 | [播放](../../../outputs/base_exploration_e10_t2_lr3e-5_401408_seed1101_145_v1/evaluation_official50/state0.mp4) |

与[E02](../base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/REPORT.md)比较时需注意：同seed初始化一致，但早期训练轨迹不同；不能把结果差异单独归因于训练预算。见[工程对比](../../base_exploration/t2_repeat_engineering_v1/comparison.json)。
