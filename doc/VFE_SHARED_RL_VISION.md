# 以现有 RL 为基准统一 VFE 视觉输入

用户确认：以 RL 为基础，保留已有 RL 实验的视觉配置。本文是后续实现协议，尚未完成 VFE 适配或重训。
长期 AutoResearch 当前暂停；本次只更新方案，不自动启动新的训练。

## 固定公共视觉接口

以 `configs/native-5090/siglip-resolution/formal.json` 的 visual_representation 和现有 `Native224Siglip` 实现为权威：

- 编码器：冻结 google/siglip-base-patch16-224。
- revision：7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed。
- 两路相机：agentview、robot0_eye_in_hand，按此顺序。
- 原生 224×224 RGB，sim.render 后垂直翻转为正立；与现有 RL 完全一致。
- 使用同一份 pinned SiglipImageProcessor、权重、BF16、eval 模式、SDPA 和固定 8 图像批次/补零方法。
- 公共输出：每相机 196×768 的 last_hidden_state。
- RL 保留现有 2×2 空间池化、3072 维每相机特征和策略投影，不改变已验证的策略输入。
- VFE 接公共 patch tokens，再经自己的视觉投影、Gemma 和价值头。下游任务头不同不影响公共视觉接口一致。

优先复用现有编码器，不另写一套看似相同的 resize/normalization。
工程实现先在独立适配模块扩展公共 token 输出，并验证池化特征与旧实现一致；
保留历史模块和权重哈希，避免破坏旧实验审计。
后续在线每个观察计算一次编码器，供 Actor/Critic 和 VFE 使用；当前尚未实现共享计算。

## 官方示范适配与 VFE 重训

原官方 HDF5 的图像是 128 像素且使用 OpenGL 行顺序，不能直接当作原生 224。
按原始 XML 与逐帧 simulator state 重渲染同一批官方示范，得到原生 224 正立图像。
先验证恢复的机器人状态、图像朝向和原始帧时序，再缓存公共编码器特征。
不重新执行或替换示范动作，不引入旧规则教师示范。

保持原 demo ID 划分：45 条训练；demo_6、demo_9、demo_26、demo_45、demo_47 测试。
保持线性标注、3 epochs、batch64、原进度损失与精度配置，作为视觉适配对照。
公共视觉编码器保持冻结；重新初始化适配层和价值头，语言模型从原 Gemma 预训练权重初始化。
不直接加载已拟合 SO400M/384 特征的 VFE checkpoint；现有 VFE 作为独立历史结果保留。
重复使用已有测试集必须披露，不能把它重新称为未经探索的最终测试集。

## 验收与接 PPO

1. 同一帧经 RL 与 VFE 公共路径得到同一 token 特征；池化后复现旧策略特征与确定性动作。
2. 离线原生224示范与在线rollout使用同一公共处理函数、相机顺序、方向、dtype与批处理协议。
3. 重训后重新报告五条测试曲线，再做独立固定时长 rollout 诊断。
4. VFE 可靠性验证后再接 PPO 奖励；改视觉不等于已解决奖励泛化。
5. 训练启动后仍使用 sleep1800 的检查方式。

当前已经启动的旧视觉 rollout 诊断属于 SO400M/384 VFE 的历史诊断，
不能标为本统一方案的结果；不改写其预注册协议、来源或成绩。
