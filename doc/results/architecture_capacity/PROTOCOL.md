# M28–M31：奖励基线与策略架构对照

2026-11-26，先使用同一放碗任务，不加入语言或辅助BC损失。本体输入始终是8维，输出是7维末端增量动作。

| 编号 | 配置 | 直接对照 | 状态 |
|---|---|---|---|
| M28 | 官方成功终止，冻结SigLIP＋手工奖励PPO，MLP64×64 | M29 | 已完成：22/50 |
| M29 | 与M28相同，改用冻结VFE进度奖励 | M28 | 已完成：46/50 |
| M30 | 保持M29的池化视觉和VFE奖励，Actor/Critic均扩大到256×256 | M29 | 准备工程验证 |
| M31 | 保持256×256输出头，改为完整视觉token＋state token＋Transformer融合 | M30；M29为次级参照 | 计划；尚未训练 |

M28/M29来源：`doc/results/reward_function_ablation_official50/results.json`，原始目录`outputs/reward_ablation_official50_shhpc_seed901_v1`。不可用M18、M24等不同初始化/终止/评估协议的历史成绩替代直接对照。

## 冻结的共同条件

- 任务：KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet。
- seed901，4环境，各20,480个PPO转移，lr3e-5、gamma1、GAE0.95、n_steps256、batch256、n_epochs10、target_kl0.02。
- VFE权重和奖励公式冻结，状态归一化冻结，Critic梯度不更新共享策略特征；无辅助BC、无BC参考KL损失。
- 原生LIBERO成功即终止；10步静置、最多400策略动作；最终每模型评估50个官方初态，包含训练初态。单seed探索不代表独立泛化或统计显著性。
- M30与M31按同一官方45条示范、同一随机采样序列、10,000次BC更新初始化；另外5条示范仅检查拟合。不能加载旧64宽度策略冒充相同结构。
- 分别评估BC初始化与PPO最终模型；训练前的差异也属于架构干预，不能将所有最终差异归因于RL。原M29共享BC需补同一50回合协议的初始化评估，历史70%来自10回合旧协议不可混用。
- 保留每条最终评估视频及3条预定中期视频，不挑成功案例；模型与视频不上传Git。

## M31架构候选

每相机196×768原始SigLIP patch特征，逐token投影到256维；两相机共392个token，另有8→128→256得到的1个state token。2层Pre-LN Transformer，4头，FFN1024，GELU，dropout0；加入相机/空间位置/模态标识。读取融合后的state token，独立Actor/Critic各两层256，Tanh，输出7维高斯均值和1维价值；保留7个可学习log_std。首轮不接入语言。

M31相对M30同时改变空间信息保留和融合方式，是整体架构比较。若要单独归因于Attention，需再做匹配的pooling/token消融；不能把M31提升全归因于Attention。Actor/Critic输入、训练与评估的图像编码流程必须一致；VFE继续使用原始共享视觉token，不随策略投影改变。

## 执行顺序

先登记编号与完成结果，再做M30工程检查、初始化评估、PPO训练和最终评估；分析后推进M31的实现与显存测试。M31标记计划状态，未运行不能填0%。正式训练确认启动后仅sleep1800再检查，不按分钟轮询。GPU作业仅在Slurm分配内使用正式Conda环境。
