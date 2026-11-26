# D03 · T3 · 原生奖励多模态PPO开发结果

固定最终模型：**0/50 = 0%**；本轮训练留出初态40–49为0%（仅10个不同初态）。
单个开发seed 1199，51,200步，总耗时54.7分钟，不计入F01/F02五seed统计。

## 配置与范围

随机初始化；冻结SigLIP视觉/语言＋state8，414×256融合，Actor/Critic各256×256。两种损失更新融合器；标准PPO Critic/GAE，无BC、VFE或手工塑形。
官方成功奖励1/0，首次成功即终止，400步超时；训练初态0–29，开发30–39。官方50包含训练初态，不能称为纯测试集。单任务恒定指令不证明语言理解。
执行设备：NVIDIA GeForce RTX 3080 Ti；正常Conda：`/scratch/tz2668/envs/rl-ppo-shhpc`。
执行源码：`78a4e1b49664ab0050953735ed4acf020bbdf1e0`。

[完整协议](protocol.json) · [逐回合最终结果](result.json) · [独立产物核验](artifact_audit.json) · [训练CSV](training.csv)

## 学习过程

| 步数 | 开发10回合成功率 |
|---|---|
| 0 | 0% |
| 20,480 | 0% |
| 25,600 | 0% |
| 40,960 | 0% |
| 51,200（最终官方50中的开发子集） | 0% |

![学习和更新诊断](learning_diagnostics.png)

训练曲线为最近100回合滚动统计；开发点为固定10初态，不能与官方50混用。SB3日志中的更新诊断对应日志写出前已完成的更新，不冒充最终checkpoint重测值。

最终失败初态：`[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]`。

## 视频与核验

核验62个视频帧数、trace哈希、成功终止和最终权重哈希。视频和权重留在outputs，不进入Git。

| 选取规则 | 视频 |
|---|---|
| 固定初态30 · 初始 | [播放](../../../outputs/report_development_t3_shhpc_seed1199_v1/initial_evaluation/state30.mp4) |
| 固定初态30 · 训练50% | [播放](../../../outputs/report_development_t3_shhpc_seed1199_v1/step25600/evaluation/state30.mp4) |
| 固定初态30 · 最终 | [播放](../../../outputs/report_development_t3_shhpc_seed1199_v1/evaluation_official50/state30.mp4) |
| 按ID排序的首个最终失败 | [播放](../../../outputs/report_development_t3_shhpc_seed1199_v1/evaluation_official50/state0.mp4) |
