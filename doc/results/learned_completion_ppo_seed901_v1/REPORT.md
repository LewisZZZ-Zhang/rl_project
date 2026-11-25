# PPO：学习完成度连续奖励诊断（预注册）

## 研究问题
时间进度PPO未超过官方BC。完成度弱标注和多个分类探针也存在误报/漏报，不能当作可靠成功判定器。
本轮检验预先指定的RL视觉+state完成度头的连续分数能否改善策略，而不是通过调整0.5阈值改善分类数字。
这条诊断读取原有冻结RL视觉特征，区别于原RECAP/Gemma进度输出；不是声称原版VFE已学会通用完成度。

## 冻结奖励与目标
主候选固定为completion_input_probes_v1的rl_visual_state_linear，checkpoint SHA256 94584ac5bf523d79f4d54bcceb2f4448292fd1fe926cf2531dd0df29f9db9831。
输入原生224双相机SigLIP各3072池化特征与raw8 proprio；视觉逐相机LayerNorm、state使用奖励训练侧固定统计。sigmoid分数C不称校准成功概率。
奖励r_t=C(o_(t+1))-C(o_t)，保留负值，不截断、不做reward normalization、不应用分类阈值。
固定250动作、gamma=1，真正terminated、不bootstrap，不按原生成功早停。完整轨迹总奖励=C(o_T)-C(o_0)。
这是新学习目标，不声称与环境原生任务奖励最优策略等价。奖励/终端/策略输入不读对象几何或原生成功。

## 训练与评估
保持与critic-detached进度pilot相同：官方45示范BC初始化、seed901、4env、20480步、n_steps256、batch256、n_epochs10、lr3e-5、GAE0.95、targetKL0.02、固定BC状态归一化。
只改变奖励输出；actor/critic架构和critic梯度隔离保持不变。实际optimizer步数记录，不把名义交互预算称作完全相同计算量。
最终20480步为唯一主模型；10240步pre-update checkpoint仅作可视化，不按验证挑选。
自动在策略历史验证初态30–39做10条250步deterministic评估并保存完整视频，再精确重放全部BC与最终PPO20条轨迹用同一C评分。
另预指定30、31、32三初态渲染10240步pre-update策略视频；与已有BC/最终视频比较训练阶段。中期结果不用于选模。
原生成功只在独立评估中记录。奖励头、视觉、状态统计全部冻结；不回流验证成功标签到奖励拟合。
训练初态0–29；奖励弱标签训练只0–23，24–29为已适应性使用的奖励验证；30–39仍是历史策略验证，不是全新测试。
只做单种子诊断；即使改善也不直接宣称RL优势、统计显著性或跨任务泛化。匹配额外BC更新的对照需依据实际更新次数补齐后讨论。

## 工程证据与产物
16步smoke通过，3个optimizer update，4个完整3步回合，奖励累计误差0。
180个缓存样本离线/在线分数最大差5.96e-8；在线对照文件仅含clip ID与预测分数，不含原生标签、弱标签、初态ID或划分。
原生环境与训练wrapper重置/步进图像和状态逐位一致，BC RMS计数5584.0001不变，奖励头参数和checkpoint不变。
正式目录outputs/learned_completion_ppo_seed901_v1；自动pipeline状态位于同名.pipeline.json。
正式任务确认启动一次后sleep1800，等待期间不轮询或分析。结果完成后更新本报告，视频和模型只保存在outputs、不入Git。
