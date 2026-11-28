# 前期验证完成审计（2026-11-29）

本轮范围为原PV01–PV06六组，加用户追加PV04A/PV05A/PV06A三组。九组均已完成；条件的成功或失败均如实报告，不以全部条件成功作为实验完整性的定义。选出的关PV02和开PV05A分别30/30。

| 要求 | 已核验的证据 |
|---|---|
| 原六组与新增三组各n=1、独立权重 | 九个有效运行manifest、保存checkpoint和最终结果；短运行不计为结果 |
| 8维本体＋双相机、两个MLP、无BC | 保存策略输入state8、输出7维、可训练参数793871；配置与初始化审计；工程梯度检查 |
| 固定纯PPO/GAE，不调整clip | 九组保存PPO配置一致，clip0.2，batch512，rollout4096；仅任务/c/新增奖励因素按计划变化 |
| 正常Conda与third_party布局 | manifest前缀/home/tz2668/miniconda3/envs/rl-report；LIBERO固定f78abd68，位于third_party/LIBERO |
| 只用训练初态选型 | 训练日志覆盖0–29；每次评测0–29各一次；环境拒绝30–49；正式未启动 |
| 原六组同任务共同预算 | 关249856、开786432；PV02中断恢复和自适应确认点已披露 |
| 新A组三个配对对照 | 保留原c与模型/PPO/786432预算；beta0.25、sigma0.10m、gamma0.99；原GPU6短PV06A已按用户要求删除 |
| 奖励与终止正确 | 420回合逐步分项和官方最终关节判据核验；A组折扣势函数恒等式、成功清零/超时bootstrap边界测试通过 |
| 冻结评测与权重对应 | 14次评测记录冻结参数/归一化；九份最终checkpoint实际加载后哈希与评测一致 |
| 视频与报告 | 145保存420段原始评测视频与轨迹；Hub同步17段代表视频、四张图、结果报告、全部表格与证据链接 |
| GPU使用与等待 | 原实验GPU7，新A组按新增授权GPU6/7；J01/J02按用户要求停止；正常训练实际sleep1800，下载/传输按10分钟规则 |
| 版本与课程框架 | report-clean-start分支；原课程文件和忠实翻译SHA由Hub构建核验；视频/权重不入Git |

机器证据：[保存权重与配置审计](evidence/completion_audit.json)、[420回合完整汇总](evidence/completed_evaluations.json)、[奖励工程检查](evidence/handle_reward_check.json)、[完整评测管线检查](evidence/handle_evaluation_check.json)。执行器：scripts/summarize_preliminary.py与scripts/audit_preliminary_completion.py。

边界：本轮每条件只有1个训练seed，评测是训练初态集合上的成绩，不是留出泛化或跨seed稳定性证明。正式clip0.1/0.2、每条件5seed、每次50初态和12张报告图尚未执行，不能记为已完成。
