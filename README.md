# PPO课程项目：重新开始

已完成追加：[G=0.025冻结计划](doc/final_report/LOWMID_PLAN.md)，两任务各5seed，现累计80项全部完成；原70项结果保留。

E/F追加20项已于2026-12-01 09:26完成并通过审计。七组共70项、280组评测、14000回合，详见[完整结果](doc/final_report/EXPANDED_RESULTS.md)。以下执行安排保留为冻结计划。

最新追加：E=0.5、F=0.05，两个任务各5seed，新增20次。见[追加计划](doc/final_report/MIDCLIP_PLAN.md)。

补充实验已于2026-11-30 22:05（上海时间）全部完成：Z/D 20/20通过审计；合并ABC后50/50、200组评测、10000回合。完整结果见[五组结果](doc/final_report/COMBINED_RESULTS.md)。


本分支为`report-clean-start`。当前已加入本次前期验证的最小训练实现、LIBERO子模块、配置和必要检查；当前采用六组前期验证，均已完成：正式实验采用关PV01（27/30）和开PV04A（13/30）的参数，从随机策略重新训练。旧项目记录保留在旧分支，不纳入本项目的正式结果。

- [前期验证结果、图表与视频](doc/preliminary_validation/RESULTS.md)：固定ResNet＋MLP，纯PPO、无BC，每配置n=1，筛选奖励和训练预算；batch仅作145 GPU6/7资源适配，可并行独立实验，前期checkpoint只评测训练集合30回合，正式评测50回合；前期不做复现研究。
- [项目计划](doc/final_report/PLAN.md)：关抽屉、开抽屉分别训练；A/B/C=0.1/0.2/0.3 已完成。
- [Z/D 极端 clip 补充计划](doc/final_report/EXTREME_CLIP_PLAN.md)：Z=0.01、D=1.0，新增20次训练、80组50回合评测；Z/D已在145 GPU4–7全部完成，不使用4090D，见[执行记录](doc/final_report/EXTREME_EXECUTION.md)。
- [已确认的模型架构](doc/final_report/ARCHITECTURE.md)：冻结ResNet-18、无语言/Transformer、Actor/Critic MLP；前期验证明确无BC。
- [奖励定义](doc/final_report/REWARD.md)：已确认使用进度增量奖励＋每步时间惩罚；正式已选PV01/PV04A参数，c=0.0001，开任务加入接近把手势函数。
- [实验协议草案](doc/final_report/PROTOCOL.md)：6个条件、每条件5seed，共30次训练；待定项明确列出。
- [18张图的定义](doc/final_report/FIGURES.md)：每条件一张奖励图、两张PPO诊断图。
- [课程要求对照](doc/final_report/REQUIREMENTS.md)：区分老师要求与我们自己的实验安排。
- [报告与展示框架](doc/final_report/REPORT_OUTLINE.md)。
- [正式要求英文文本](doc/RL_Fall_2026_Final_Project_Instructions.md)／[中文直译](doc/course_requirements/FORMAL_INSTRUCTIONS.zh-CN.md)。
- [课堂补充英文整理稿](doc/FinalProject-20260103.md)／[中文直译](doc/course_requirements/CLASS_NOTES.zh-CN.md)。

课程英文文件及翻译从旧分支逐字节保留，来源和SHA256见[清单](doc/course_requirements/manifest.json)。原始PDF尚未找到，整理稿不冒充原始手写页的逐字转录。

- [代码与文件结构](doc/FILE_STRUCTURE.md)：src、scripts、configs、third_party/LIBERO分开管理。
- [执行与等待规则](doc/EXECUTION.md)：下载/传输sleep 600，训练/评测sleep 1800，用户提问可响应。

Experiment Hub新项目：http://127.0.0.1:8765/projects/ppo-report/index.html 。用户授权的GPU7及后续GPU6前期验证已完成；[完成审计](doc/preliminary_validation/COMPLETION.md)。正式30次训练和全部评测已完成；逐seed结果与18张图见Hub最终报告页。


## 最终论文仓库

论文独立维护在 [RL-Project-Paper](https://github.com/LewisZZZ-Zhang/RL-Project-Paper)，本机路径为 `/home/lewis/projects/RL/RL-Project-Paper`，与本仓库并列。保留其 Overleaf `main.tex` 入口；论文和实验代码分别提交，不使用 submodule。论文仓库的 `EXPERIMENT_SOURCE.json` 固定记录本轮正式结果提交 `4cb518f`，避免论文图表来源随分支更新而漂移。

正式30次训练及全部评测已完成；[结果与讨论](doc/final_report/ANALYSIS.md)、[结果矩阵](doc/final_report/RESULTS.md)、[视频索引](doc/final_report/VIDEOS.md)。最终论文正文与展示材料在论文仓库继续整理。
