# 已确认的工作架构：冻结ResNet-18＋空间池化＋Actor/Critic MLP

用户确认使用冻结ResNet方案。新实现已实例化核验：PPO可训练参数793,871，冻结ResNet主干11,176,512；Actor与Critic均能更新共享投影，各自私有MLP保持分离。模型结构检查不代表任务性能已验证。

## 输入、视觉特征与拼接

每个任务训练独立权重，目标固定，因此去掉语言输入、文本编码器和可训练融合Transformer。保留外部相机、手腕相机的224×224 RGB及机械臂自身8维状态；不输入目标抽屉关节或物体真值。

两张图共用一个冻结的ImageNet预训练ResNet-18，计划使用torchvision的ResNet18_Weights.IMAGENET1K_V1，去掉分类头和全局平均池化，取最后卷积块7×7×512特征。采用2×2自适应平均池化，每图得到2×2×512=2048维；按固定空间顺序展平。冻结主干设置requires_grad=False并保持eval模式，BatchNorm统计量不随PPO更新。

两个相机各有一个独立可训练Linear(2048,128)＋Tanh投影。拼接两路128维特征与归一化后的8维状态，得到264维向量。视觉投影由Actor和Critic的损失共同更新。空间池化后、可训练投影前的特征可以存入rollout缓存；不能把投影结果永久缓存而跳过其梯度更新。

按用户最新要求，环境与评测图像流程对齐[OpenPI参考](../preliminary_validation/EVALUATION.md)：仿真渲染256×256，相机观测旋转180度，resize_with_pad到224×224，再按ResNet预训练通道均值/方差归一化。训练与评测统一，不做ImageNet默认中心裁剪。该流程覆盖此前原生224的候选方案；模型实际输入仍为224×224。图像精度、编码batch与状态统计方案待冻结。

## Actor与Critic

- Actor：264→256→256→7；两层隐藏层用Tanh，最终输出高斯动作均值。额外7个可学习log_std参数，本轮初始log_std=0，即标准差1。
- Critic：264→256→256→1；两层隐藏层用Tanh，输出标量V(o)。
- 两个头不共享隐藏层；共享的只是冻结视觉主干和两路可训练视觉投影。标准PPO目标与GAE，动作7维为EEF位置/旋转增量及夹爪命令。
- 本方案没有Transformer或语言模块，不使用VFE或辅助BC loss。视觉主干的预训练不等于动作策略的BC预训练。

## 参数量（M=1,000,000）

| 部分 | 参数个数 | 参数量 | 更新 |
|---|---:|---:|---|
| ResNet-18主干，去掉分类头 | 11,176,512 | 11.176512M | 冻结 |
| 两路视觉投影 | 524,544 | 0.524544M | Actor和Critic共同更新 |
| Actor专属MLP＋log_std | 135,438 | 0.135438M | PPO策略/熵目标 |
| Critic专属MLP | 133,889 | 0.133889M | PPO价值目标 |
| 可训练合计 | 793,871 | 0.793871M | 共享部分只算一次 |
| 整个模型参数 | 11,970,383 | 11.970383M | 包括冻结主干 |

计算包括Linear的bias；Tanh与池化无参数；状态归一化统计、BatchNorm运行统计等buffer不计入参数量。ResNet主干数字由标准ResNet-18的11,689,512参数减去512×1000＋1000的分类头得出。

Actor若连同共享可训练投影一起算为0.659982M，Critic为0.658433M，二者不能直接相加，否则重复计算投影。两路相机也不能各算一份ResNet主干。

## 当前前期验证：纯PPO、无BC

采用冻结的预训练ResNet已确定；用户已明确前期验证不使用示范训练Actor/投影，不加载BC策略权重。这是两个不同的预训练层次。

当前路线是先验证纯PPO与奖励系数，详见[前期验证计划](../preliminary_validation/PLAN.md)。验证失败时先定位奖励、探索、预算或优化问题，不自动改成BC。若未来重新讨论BC，必须明确变更协议，不能悄悄替换当前纯PPO条件。

若采用BC，同一任务、同seed的A/B从同一BC checkpoint及normalizer开始，PPO优化器重新初始化；BC只初始化Actor及共享投影，不把BC成功当PPO改善。保存BC起点评测，正式报告标注BC→PPO和示范成本；PPO过程中不继续添加BC loss。不同seed分别产生训练重复，不能复用一份PPO结果充数。

连续抽屉进度奖励在尚未接触/抓住抽屉时仍没有进度反馈，不能仅因奖励连续就断言不需要BC。小规模探索与正式5seed统计分开，不挑选有利seed。

参考：[torchvision ResNet-18参数与预训练权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)；[BC的监督学习定义](https://imitation.readthedocs.io/en/latest/algorithms/bc.html)。
