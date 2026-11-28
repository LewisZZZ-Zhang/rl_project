# 实现与启动前核验

本次独立实现位于src/ppo_report，未复用旧实验权重或示范。145正常Conda环境rl-report（Python3.10），完整包记录见environments/rl-report-145-pip-freeze.txt。物理GPU7为RTX6000 Ada 48GB；旧任务保留。

## 已完成检查

- 必要单元检查3项通过：开/关方向进度与回退、静止、累计奖励；视觉旋转与固定输入形状；Actor/Critic各自及共享投影的梯度路径。
- 真实LIBERO检查两任务各初态0/1/2通过；4步静止累计奖励-0.004，超时truncated，不伪装成功；终止后禁止继续step。
- 直接扰动抽屉位置核验官方判据：close的q>0、open的q<-0.14，与奖励目标边界匹配。此为工程检查，不是策略成功成绩。
- ResNet运行前后参数和BatchNorm保持冻结，11,176,512参数；PPO策略实例化793,871可训练参数。
- LIBERO固定f78abd68ee283de9f9be3c8f7e2a9ad60246e95c，两个初态文件SHA与此前记录一致；实际证据见evidence/runtime_check.json。
- 官方ImageNet ResNet18权重SHA256：f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec。145首次网络请求停滞后从本机下载再传输，哈希一致，不改初始化。

## 首轮共同配置

PV02/PV05均随机策略初始化，seed1201（不同任务独立训练），alpha1、c0.001、clip0.2；学习率3e-4、gamma0.99、GAE lambda0.95、epoch10、entropy0、vf_coef0.5、max_grad_norm0.5、不设KL早停。state8使用VecNormalize，reward不归一化。图像ResNet使用FP32，预投影池化特征缓存。

资源试跑起点8环境×512步=4096 rollout、PPO batch512、视觉编码batch32；配置尚须依据实际短试资源核验。试跑8192步，仅验证优化/资源，权重不进入PV02/PV05。

先跑两个基准，各最多98,304/196,608/393,216/786,432步评测；仅连续两个预定点30/30时自动提前结束并选择后一个点。其他四组待基准确定预算再启动，不从基准权重续训。每次研究评测30回合，后20个初态锁定。

截至本文记录，研究实验尚未启动；资源试跑和完整评测管线检查结果后续补充。
