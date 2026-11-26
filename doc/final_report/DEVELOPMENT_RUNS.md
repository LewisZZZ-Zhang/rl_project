# 最终报告基准：开发实验登记

2026-11-27：用户授权按计划AutoResearch，随后指定本轮到NYUSH145 GPU7运行。该指令覆盖此前仅搭建/只更新计划的暂停执行范围。默认仍围绕最终报告工作基准，不重开VFE路线。

## D01：关抽屉，随机初始化的原生奖励PPO

- 当前资源：用户于2026-11-27 02:10 CST改为shhpc，Slurm 5392495/agpu9，RTX3080 Ti 12GB，8 CPU/32GB RAM；正常安装Conda `/scratch/tz2668/envs/rl-ppo-shhpc`，Torch2.7.1+cu128。NYUSH145只完成工程gate，没有启动D01。不能调用迁移复制的旧环境。
- 配置：[development_t1.json](../../configs/final_report/development_t1.json)。开发seed1199，不计入课程F01/F02五seed；初始随机策略，不加载旧BC或PPO权重，没有辅助BC损失。
- 模型：已搭建414×256三模态基准，两个256×256 MLP；Actor/Critic共同更新融合层；视觉/文本SigLIP冻结。
- 原生成功奖励1/0，成功立即终止；400步horizon，10步不计回报的静置。只接收机器人8维状态和两路原生224相机、官方Task.language。
- 预算51,200环境转移，4并行环境×256步=1024/rollout，batch256、10epoch、lr3e-4、gamma0.99、GAE0.95、clip0.2、value系数0.5、entropy系数0、max_grad_norm0.5、优势标准化；无额外KL早停。所有配置在启动前登记。
- 训练初态0–29；每20,480步及25,600步中点使用30–39开发评估，初始也评估30–39；保存固定0/50/100%阶段与额外开发检查点。最终按官方0–49各一次评估50回合，另报告其中40–49子集，但不冒充正式留出50回合协议。
- 初始/中间各保存30/31/32初态视频，最终50回合全部保存双相机视频与动作/state8 trace，核对视频帧数与策略步数；所有权重、视频、原始trace留在outputs，不进Git。
- 启动前门槛：T1–T4真实环境、各指令21位置上限、成功非零奖励、终止/超时、真实PPO更新、冻结编码器、batch256显存与视频检查全部通过。工程任务状态干预只用于检查reward=1分支，不能用于任何训练或成绩。
- gate输出：145为`outputs/report_native_gate_145_v3`；本轮shhpc为`outputs/report_native_gate_shhpc_v1`。实际运行目标改为`outputs/report_development_t1_shhpc_seed1199_v1`，原145目标未启动。gate与研究实验独立；gate不提供研究成功率。

本开发实验用于确认新基准的端到端行为及初步可学习性，不替代课程正式多seed对照。结束后检查完整预算、官方50、视频和全部诊断，再决定延长预登记预算、开展同协议T2或调整独立因素；不能挑中间最好分数当最终成绩。训练确认正常后sleep1800，结束统一检查；不在等待期间继续开发或轮询。

## 启动门槛结果

新环境安装与pip check通过，实际Python位于`/home/tz2668/miniconda3/envs/rl-report/bin/python`，Torch2.7.1+cu126、GPU7已验证。v3完整工程检查通过：T1–T4原生环境/奖励，指令长度分别8/4/8/7，32步真实PPO更新，batch256显存分配峰值4,027,304,448字节，冻结编码器无梯度、终态bootstrap和视频帧数核验。见[gate.json](report_native_gate_145_v3/gate.json)。

v1/v2未通过的原因是工程成功夹具：官方关闭要求qpos严格大于0，0在边界；0.003经过物理步后反弹为负。独立诊断证明0.001在下一步仍满足官方成功；仅修正测试夹具，原生奖励、成功判定与训练环境不变。旧失败目录保留，夹具干预不进入任何训练或评估。实际环境依赖见仓库根`requirements-report-145-lock.txt`。

## 当前执行状态（2026-11-27 02:06 CST）

环境安装于01:48完成；D01启动前检查发现GPU7被其他用户任务占用，保护性退出，尚未创建训练输出、日志或PID。02:06复查该进程仍运行，GPU利用率95%，显存37,744MiB；此前显存曾达到约47GB，因此不能按瞬时剩余显存启动并抢占。等待GPU7可用，不停止其他用户任务。工程gate通过不等于D01训练完成，不计为任何成功率。

## 切换shhpc（2026-11-27 02:10 CST）

用户明确改为shhpc执行。已有分配5392495运行于agpu9，结束时间2026-11-27 19:34:28 CST，GPU初始显存11MiB、利用率0%。模型、seed、预算、奖励及batch256保持原登记；仅执行硬件与对应正常Conda改变。先运行本机实际环境、PPO反向传播、视频gate，通过后启动D01。145不启动并行重复实验。

shhpc gate已通过（[gate.json](report_native_gate_shhpc_v1/gate.json)）：四任务、真实32步PPO、batch256反向、冻结编码器与视频帧数均通过，PyTorch分配显存峰值4,027,304,448字节（4.03GB，不含全部驱动/渲染开销）。D01通过Slurm分配5392495启动，入口`scripts/with_report_conda.sh`，输出`outputs/report_development_t1_shhpc_seed1199_v1`；执行代码提交a6fefafd，环境通过pip check。启动先执行随机策略开发初态评估，再进入51,200步训练，最后官方50回合；中间结果不能当作最终成功率。

## D01完成与下一步（2026-11-27）

D01在shhpc完成51,200步，固定最终模型官方50回合46/50=92%；本轮训练留出40–49子集9/10=90%。总耗时46.8分钟。初始开发成功0/10，20,480步1/10，25,600步3/10，40,960步10/10；最终官方50中开发子集为9/10，保留这种回落，不挑中间最好值。62个视频、90个trace、最终模型哈希已独立核验。详见[完整结果](../results/report_development_t1_shhpc_seed1199_v1/REPORT.md)。

最近训练日志approx KL约0.98、clip fraction约0.76，说明更新幅度值得关注，不能把clip=0.2解释为硬KL约束；暂不改变已登记配置或声称收敛稳定。之后学习率对照需要重点分析这些诊断。单任务结果不能证明语言作用。

## D02–D04：相同配置的任务诊断

执行平台统一为shhpc RTX3080 Ti，正常Conda与D01相同。按顺序分别重新随机初始化，不加载其他任务权重；仅task改变，其他模型、seed1199、51,200步预算、4环境、batch256、10epoch、lr3e-4、原生奖励和评估协议不变。每个结束核验官方50、视频、训练诊断后再决定下一项；不是四任务共享权重实验。

| 编号 | 任务 | 配置 | 运行目录 |
|---|---|---|---|
| D02 | T2关微波炉 | [development_t2.json](../../configs/final_report/development_t2.json) | `outputs/report_development_t2_shhpc_seed1199_v1` |
| D03 | T3开抽屉 | [development_t3.json](../../configs/final_report/development_t3.json) | `outputs/report_development_t3_shhpc_seed1199_v1` |
| D04 | T4碗放盘子 | [development_t4.json](../../configs/final_report/development_t4.json) | `outputs/report_development_t4_shhpc_seed1199_v1` |

D02优先启动；D03/D04为预登记候选，不能把登记当作已完成。保留零成功和失败结果；不依据官方50挑checkpoint或改写结果。联合四任务路线与正式F系列另行登记。

D02已于03:23 CST左右启动：Slurm步骤5392495.9，训练Python PID826255，执行提交4df6bcb3，已进入初始评估且无error.json。后续实际进度以输出和进程核验为准；启动确认后sleep1800。

## D02完成（2026-11-27 04:26 CST核验）

51,200步完整完成，最终官方50为2/50=4%，成功初态20、21；训练留出40–49为0/10。开发评估0、20,480、25,600、40,960步分别0/10、1/10、1/10、4/10；最终开发子集0/10，保留回落。总耗时56.9分钟，62视频和90 trace及权重哈希审计通过，见[报告](../results/report_development_t2_shhpc_seed1199_v1/REPORT.md)。最后日志approx KL1.48、clip fraction0.777；不能仅归结于探索不足或据此断言算法不适合任务。进行只读训练/评估模式一致性诊断，随后继续D03，不改变配置来掩盖负结果。

只读一致性诊断：检查D01/D02最终模型在初态0/30的eval、train与带梯度checkpoint模式。冻结编码特征重复计算完全相同；动作均值最大差0.000196、标准差无差异，同权重高斯KL（float64计算）最高4.03e-8，远低于训练日志约1的更新KL。两次初始探针的绝对阈值过严导致退出，完整记录后显示微小数值差；不改变模型、奖励或原研究结果。只覆盖四个观察，不能据此排除所有实现或优化问题。见[诊断](policy_mode_diagnostic/result.json)。继续同协议D03开抽屉。

D03于2026-11-27 04:31 CST左右通过现有5392495分配提交启动，执行提交78a4e1b4，输出`outputs/report_development_t3_shhpc_seed1199_v1`。配置保持预登记值。

## D03完成（2026-11-27 05:34 CST核验）

51,200步预算完整完成，官方50为0/50，训练留出10初态0/10；初始、20,480、25,600、40,960步开发评估均0/10。总耗时54.7分钟。见[完整负结果](../results/report_development_t3_shhpc_seed1199_v1/REPORT.md)。当前证据仅代表此架构/优化设置/单seed和预算下未学会，不能推断PPO永远无法完成。下一项D04碗放盘子，保持预登记相同协议；完成四项诊断后核定正式核心任务和学习率配置。

D04于2026-11-27 05:36 CST左右通过分配5392495提交启动，执行提交5d7bdae7，输出`outputs/report_development_t4_shhpc_seed1199_v1`；T4为LIBERO-Goal的`put_the_bowl_on_the_plate`，保持已登记协议。

## D04完成与正式对照（2026-11-27 06:39 CST核验）

51,200步完整完成，官方50为0/50，训练留出10初态0/10；全部开发评估均0/10。耗时56.8分钟，62视频、90 trace与模型哈希审计通过，见[完整结果](../results/report_development_t4_shhpc_seed1199_v1/REPORT.md)。至此D01–D04诊断完成：92%、4%、0%、0%，均单开发seed。依课程优先顺序进入[正式协议](FORMAL_PROTOCOL.md)：选择有学习信号的T1，两个预定学习率，各5个独立seed。其余任务保留为当前预算下的局限，不用额外模型修改掩盖负结果。
