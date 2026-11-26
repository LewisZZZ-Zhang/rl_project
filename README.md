# PPO＋LIBERO：从八维本体状态出发的具身学习

基础策略输入为末端位置3维、轴角姿态3维、两指位置2维，输出7维末端增量动作。actor和critic均不接收物体或目标真值。先从关抽屉开始，再向关微波炉、开抽屉、放碗推进；遇到失败后，受控修改观察、奖励、优化或探索方法。

- [项目计划与输入边界](doc/PROJECT_PLAN.md)
- [研究主线](doc/RESEARCH_STORY.md) · [任务×方法矩阵](doc/RESEARCH_MATRIX.md)
- [完整研究报告](doc/REPORT.md) · [浏览器版](doc/REPORT.html)
- [输入、输出和PPO方法](doc/METHODS.md)
- [课程要求检查表](doc/COURSE_DELIVERY.md)
- [最新50回合奖励消融协议](doc/results/reward_function_ablation_official50/PROTOCOL.md)

历史八维研究通常使用三个训练seed和10个验证初态；当前新实验使用LIBERO官方成功即终止和50回合最终评估。两类协议分开报告。课程两组各五seed的超参数对照尚待补齐。

视觉扩展在同一8维本体输入上加入双相机，后续采用冻结预训练SigLIP。手工塑形使用任务几何真值，作为有明确局限的对照；VFE路线研究学习得到的奖励。当前主要比较为相同初始化、策略、视觉和预算下的手工奖励PPO与VFE奖励PPO。

当前训练平台为shhpc，使用独立安装的`rl-ppo-shhpc`和`vfe-shhpc` Conda环境，入口为`scripts/with_shanghai_hpc_conda.sh`，锁定清单位于`environments/`。模型、数据和视频保存在outputs或本地数据目录，不上传Git。训练启动确认正常后每次sleep 1800秒再检查。
