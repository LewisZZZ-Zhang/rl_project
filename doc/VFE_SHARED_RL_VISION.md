# 以现有 RL 为基准统一 VFE 视觉输入

用户确认：以 RL 为基础，保留已有 RL 实验的视觉配置。共享视觉适配与短程工程验证已完成，正式训练结果另行记录。
用户已恢复 AutoResearch，继续执行本方案。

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

## 实施更新：帧对齐与工程验证

官方 create_dataset.py 在 env.step(action) 后收集图像和 proprio，但保存 states[valid_index]；
对 demo_0、demo_25 的原始128渲染检查也显示 states[t+1] 通常更接近 obs[t]，仍非逐位相同。
因此不把旧 obs[t] 与恢复的 states[t] 混合，也不靠末帧重复来补齐移位。
新数据逐帧恢复原始 states[t]，同时生成原生224正立图像和8维 state；
保留每条轨迹的长度、顺序、demo ID 与线性相对时间标签。
这是同一批示范的 stored-state 重观察，不能声称与旧版 HDF5 图像同一时刻或仅替换视觉 backbone。
末端原生成功仅用于诊断记录，不用于过滤或训练标签。

工程验证已通过：8帧共享tokens池化特征和旧策略确定性动作逐位一致；
batch64 两步训练中视觉调用为0、视觉梯度为空、投影层有更新、Adam moments为FP32。
峰值allocated显存约6.60GiB（仅两步工程检查，不是正式训练峰值）。
使用原RL环境生成特征缓存，训练时VFE直接读取这些冻结tokens，从而消除两套transformers版本的编码差异。
VFE仍保留自己的Gemma与预测头；没有将RL与VFE强行变成同一个模型。

正式运行：
- 缓存及原生224衍生HDF5：`outputs/vfe_shared_rl224_v1`。
- 模型及五条测试曲线：`outputs/vfe_bowl_shared_rl224_bs64_3ep_seed901`。
- 固定5584训练帧、624测试帧、batch64、3epochs、264updates，最后不足64的batch不补帧。
- 复用VFE的 gaussian_soft_ce_huber，FP32 trainable/Adam moments + BF16 forward。
- 每个epoch覆盖训练帧恰好一次，epoch3之后才评估5条测试示范，不按测试结果选checkpoint。
- 较上一轮同时改变编码器、图像分辨率/方向与原始帧观察时序，结果属于适配实验，不能解读为单变量视觉消融。


## 本轮正式结果与配对诊断

三轮训练完成：264 updates，测试624帧，MAE0.0846743、RMSE0.103446。完整结果见 [实验报告](results/vfe_shared_rl224/REPORT.md)。训练阶段141.1秒，此前原生224重渲染与缓存97.2秒。全部50条末端原生成功诊断通过，但没有按它筛选数据或提供训练奖励。

下一轮 scripts/diagnose_shared_vfe.py 复用旧诊断预注册的全部15条轨迹，恢复所有251个记录状态，重渲染统一224图像并复用RL编码器。逐帧核对原8维state和原生成功事件，保留全部结果，不按VFE分数筛选。新VFE完全冻结，保存15条曲线与视频，检查失败高分；这不是新PPO训练。


配对诊断工程修正：直接set_state+forward与在线step后记录的几何观测有差异。首条轨迹测得EEF位置最大差0.376毫米、角度分量约0.003弧度，成功事件未变；这不足以声称逐帧完全一致。失败的v1保留为工程记录。正式v2改为按原reset seed与初态重放已记录动作，逐帧要求完整simulator state和8维robot state逐位相等，成功事件完全一致。15条共重放3750个动作，另有每条5步reset settling；无策略训练、无重新选动作。


配对诊断v2完成：全部3765帧的完整状态与8维观察逐位一致，15个视频已逐帧解码验证。结果见 [配对诊断报告](results/vfe_shared_rl224_diagnostics_v2/REPORT.md)。仍存在近成功失败高分，终点排序AUC并未提升。下一步先用官方45条示范准备无规则教师的BC初始化，再以明确的进度目标小预算测试PPO，完成度模型仍需独立监督。
