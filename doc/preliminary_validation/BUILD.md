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

资源试跑通过，首轮固定8环境×512步=4096 rollout、PPO batch512、视觉编码batch32。试跑8192步，仅验证优化/资源，权重不进入PV02/PV05。

先跑两个基准，各最多98,304/196,608/393,216/786,432步评测；仅连续两个预定点30/30时自动提前结束并选择后一个点。其他四组待基准确定预算再启动，不从基准权重续训。每次研究评测30回合，后20个初态锁定。

资源试跑8192步完成，含初始化约73.09秒、112.09步/秒；PyTorch峰值allocated约0.199GB、reserved约0.266GB，不包括EGL渲染和CUDA上下文。真实30初态评测管线在工程horizon4下通过，记录了30份视频/trace，参数和归一化统计哈希不变。该短时检查不计为400步研究评测成绩。证据见evidence/resource512.json与evidence/evaluation_check.json。

研究训练已从头启动PV02/PV05，源提交4b3b061，seed1201；资源试跑权重不复用。145进程PID分别3214359、3214360，输出outputs/pv02_seed1201_v1与outputs/pv05_seed1201_v1。启动核验分别完成8192/12288步，无错误，GPU7总使用44840MiB、剩余3700MiB（含旧项目）；这些是启动时点观测，不是实时监控或最终成绩。随后每1800秒检查一次。

## 最终核验（2026-11-29）

新增接近奖励后4项单元检查通过，真实环境把手移动和成功/超时边界、30初态短程评测均通过。九组实际checkpoint重新加载核验参数量、8维输入7维动作、哈希、正常Conda和PPO共同配置；420个研究评测回合已审计。用户授权新增GPU6，旧J任务已按要求停止。本页前面的启动PID为历史记录，当前研究运行均已退出，见COMPLETION.md。
