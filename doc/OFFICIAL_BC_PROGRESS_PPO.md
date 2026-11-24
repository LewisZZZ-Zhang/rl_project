# 官方示范 BC 与学习进度 PPO：探索协议

## BC 初始化

放碗任务使用统一RL视觉缓存的官方45条训练示范，共5584个状态/动作对；其余5条624帧只在最终模型上评估动作拟合。
输入保持8维机器人状态、冻结SigLIP-base16-224的两路2x2池化特征。策略沿用每相机128维可训练投影、actor/critic各两层64维MLP、7维OSC delta动作。
从随机策略开始，不加载旧规则教师BC或原生奖励PPO策略。

固定seed901、10000次监督更新、batch256、Gaussian NLL、Adam lr3e-4/eps1e-5。
沿用原BC helper的梯度裁剪0.5和动作标准差范围[0.1,1]，这些是通用优化设置，不是任务规则奖励。
state RMS只拟合45条训练数据；测试和在线评估固定归一化。
不按测试误差或成功率选checkpoint；最终10000步模型是唯一正式BC输出。
两步工程检查已通过，训练样本数5584，归一化计数5584.0001，PPO optimizer为空且PPO交互步数为0。

最终评估：历史validation初态30..39，deterministic，每条250个动作。成功仅记日志，不早停，不反馈训练；保留10个完整视频。
这一集合不是未经探索的最终测试集。初态40..49仍保留。
BC动作拟合与任务成功分别报告。

## 下一步小预算 PPO（需先完成实现与检查）

使用相同BC初始化、冻结VFE和共享视觉；首先研究学习进度目标，不把VFE叫作成功概率。
候选固定时域250，gamma=1，r_t=p(o_(t+1))-p(o_t)，保留负值，不做正增量裁剪，不把终端p设为0。
于是单条完整轨迹的总奖励应严格等于p(o_T)-p(o_0)；这是新学习目标，并非已有成功奖励的策略不变塑形。
固定时域末端terminated=True、truncated=False，停止bootstrap；不能继续使用历史按原生成功提前结束的wrapper。
训练的reward、done与policy observation都不读任务成功/几何量；原生成功只在独立评估中计算。

首个探索pilot拟用seed901、4env、20480交互步（20个1024步rollout），固定最终checkpoint。
对照至少包含冻结BC，并准备记录实际PPO梯度更新次数，供后续继续BC计算预算对照使用。
暂不宣称RL优于额外监督或跨任务泛化；检查奖励是否诱导近成功停滞/错误高分。
正式三种子扩展与SAC对照应在这一pilot及奖励诊断之后。

实现需验证：共享tokens只编码一次；VFE输入原始state，actor输入固定归一化state；
奖励telescope、终端bootstrap、每环境独立prev_progress、auto-reset与terminal_observation均正确。
RL视觉使用固定旧环境版本，VFE/Gemma运行在已有独立环境；若分进程推理，验证结果与离线VFE一致。
训练开始后使用sleep1800检查；视频保存在outputs，不入Git。


## 执行更新

官方BC完成：固定10000更新，7/10验证成功；测试动作MSE0.03145。见 [BC报告](results/official_bc_shared_rl224_seed901/REPORT.md)。

PPO smoke v2通过：16交互步、4个完整3步回合、3个实际optimizer step；在线离线VFE误差0，奖励telescope误差0，RMS计数5584.0001未变。原生成功/几何诊断查询会触发训练wrapper断言。初始化使用等价状态刷新序列绕开上游set_init_state隐藏的成功查询，独立对照确认重置与步进的完整状态和图像逐位一致。v1失败保留为工程记录。

正式pilot输出outputs/learned_progress_ppo_seed901_v1；固定20,480步、4env、gamma1。另保存10,240步pre-update快照，仅作可视化，不用于模型选择。VFE推理在独立固定环境中通过私有继承管道完成，不更换旧RL的视觉库版本。训练日志保存KL、损失与最终动作标准差。完成后自动评估同样10初态并保存视频。


## 首轮PPO结果与下一诊断批次

首轮20480步完成，实际73个optimizer step；BC曾成功/终点成功均70%，PPO分别60%/40%。训练平均进度未明显上升，不能直接断言是奖励被利用。下一批固定执行：(1) BC与PPO的全部20条验证轨迹精确重放并用同一VFE评分；(2) 同一BC初始化追加73次监督更新、batch256、lr3e-5、固定原RMS、沿用BC标准差边界，再在同样10个初态评估。该对照匹配实际optimizer step及每步batch大小，不宣称墙钟、交互或总算力完全匹配。

后续若优化问题仍是主要证据，考虑隔离critic梯度对共享策略视觉投影的影响，作为单独消融；不得将这一假设写成已证实原因。

初态40..49未做策略评估；尚未证明这些初态与官方训练示范的初始布局严格不重合，因此不宣称严格初态隔离的最终测试。


## 对照结果与critic消融预注册

继续BC73次更新后仍70%/70%，PPO60%/40%。同VFE对全部轨迹评分：BC平均终点0.6516，PPO0.6413；整体代理目标没有改善，但初态36失败末帧得分高于成功BC，局部奖励排序问题仍在。完整对照见 [报告](results/official_bc_ppo_progress_comparison_v1/REPORT.md)。

下一轮仅改变critic梯度路径：CriticDetachedMlpExtractor对value分支输入detach，actor分支梯度保留。初始参数、actor/value前向逐位一致。人工critic-only一步更新测试中，原共享策略actor最大变化0.01443，新策略变化0；这只证明机制，不证明学习收益。16步PPO smoke通过。正式使用同一官方BC初始化、seed901、4env、20480步、同奖励/学习率/gamma/终端；输出learned_progress_ppo_detached_seed901_v1，最终自动评估相同10初态，并单独评分新候选，复用已冻结的原BC/PPO评分。实际optimizer步数仍记录，因为KL早停可能改变次数。
