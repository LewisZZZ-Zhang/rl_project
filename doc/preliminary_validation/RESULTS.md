# 前期验证结果：当前六组

当前采用关抽屉PV01、PV02、PV03，以及开抽屉PV04A、PV05A、PV06A。所有实验已完成；每条件n=1，评测只使用训练初态0–29，正式多seed及留出测试尚未启动。

## 结果表

| 实验 | 任务 | 时间惩罚c | 训练步数 | 官方成功 | 成功回合平均动作步 |
|---|---|---:|---:|---:|---:|
| PV01 | 关抽屉 | 0.0001 | 249,856 | 27/30（90.0%） | 20.33 |
| PV02 | 关抽屉 | 0.001 | 249,856 | 30/30（100.0%） | 31.20 |
| PV03 | 关抽屉 | 0.003 | 249,856 | 29/30（96.7%） | 30.48 |
| PV04A | 开抽屉 | 0.0001 | 786,432 | 13/30（43.3%） | 33.23 |
| PV05A | 开抽屉 | 0.001 | 786,432 | 30/30（100.0%） | 23.13 |
| PV06A | 开抽屉 | 0.003 | 786,432 | 0/30（0.0%） | — |

![当前六组成功率](figures/current_endpoints.png)

## 模型、奖励与评测

同一冻结ResNet-18、双相机＋8维本体状态、两个MLP：0.794M可训练参数，7维动作输出。全部纯PPO、无BC、无VFE；clip0.2、lr3e-4、gamma0.99、GAE lambda0.95、minibatch512、rollout4096、10epochs。

关任务奖励为进度增加量−c。开任务在此基础上统一增加0.25×(0.99×Phi_next−Phi)，Phi=1/(1+d/0.10)，d为夹爪抓取中心到把手中心的米制距离。成功终止后继势函数为0，超时保留实际后继势函数与Critic bootstrap；真值只用于奖励，不进入观测。

每次评测初态0–29各一次，参数和归一化冻结，官方成功即结束，否则400动作步超时。当前六组有8次完整评测、240回合。30–49仍未用于选型或评测。

## 如何读图与选择配置

每组的训练/评测奖励图、Approximate KL与Clip fraction见[18张图及统计口径](DIAGNOSTICS.md)。PV02有98,304/196,608/249,856步三个评测点，成绩分别3/30、30/30、30/30；其余五组只有终点，不补造中途评测曲线。

PV02早期运行曾中断，从196,608步恢复；未保留的优化段不计入当前曲线。第三次确认前移到249,856步是评测前做出的自适应预算选择，图中保留恢复标记。

当前推荐关任务PV02、开任务PV05A的配置。两者终点均30/30，不代表整个学习过程或完成效率相同。正式比较应预先固定训练预算与评测时点，观察学习速度、奖励和PPO诊断；本次单seed成绩不保证跨seed稳定性。

PV04A最终13/30；PV06A虽然评测中最大进度84.32%，最终仍0/30。不同c改变回报尺度，不能跨系数只看总回报，也不能把部分进展计为成功。

## 视频与记录

| 用途 | 视频 |
|---|---|
| 关抽屉早期，PV02 98,304步 | [播放](../../outputs/preliminary_validation/demos/PV02_step98304_state00.mp4) |
| 关抽屉学会，PV02 196,608步 | [播放](../../outputs/preliminary_validation/demos/PV02_step196608_state00.mp4) |
| 关抽屉确认，PV02 249,856步 | [播放](../../outputs/preliminary_validation/demos/PV02_step249856_state00.mp4) |
| PV01未完全关上，初态8 | [播放](../../outputs/preliminary_validation/demos/PV01_step249856_state08.mp4) |
| PV04A加接近奖励后成功，初态0 | [播放](../../outputs/preliminary_validation/demos/PV04A_step786432_state00.mp4) |
| PV06A部分拉开但未成功，初态0 | [播放](../../outputs/preliminary_validation/demos/PV06A_step786432_state00.mp4) |
| PV05A成功，初态0 | [播放](../../outputs/preliminary_validation/demos/PV05A_step786432_state00.mp4) |

[当前六组机器可读汇总](evidence/current_evaluations.json) · [当前配置选择](selection.json) · [18张图与数据下载](../../outputs/preliminary_diagnostics_current.zip)

原始模型、视频、日志保留在145对应outputs目录；当前页面仅使用上表六组。正式20次训练和12张报告图尚未执行，前期结果不充当正式训练seed。
