# PPO课程项目：重新开始

本分支为`report-clean-start`。当前已加入本次前期验证的最小训练实现、LIBERO子模块、配置和必要检查；研究成绩待实际训练完成。旧项目与正在运行的实验保留在旧分支，不纳入本项目的正式结果。

- [当前优先：前期验证](doc/preliminary_validation/PLAN.md)：固定ResNet＋MLP，纯PPO、无BC，每配置n=1，筛选奖励和训练预算；batch仅作145 GPU7资源适配，可并行独立实验，前期checkpoint只评测训练集合30回合，正式评测50回合；前期不做复现研究。
- [项目计划](doc/final_report/PLAN.md)：关抽屉、开抽屉分别训练，比较PPO裁剪系数0.1与0.2。
- [已确认的模型架构](doc/final_report/ARCHITECTURE.md)：冻结ResNet-18、无语言/Transformer、Actor/Critic MLP；前期验证明确无BC。
- [奖励定义](doc/final_report/REWARD.md)：已确认使用进度增量奖励＋每步时间惩罚；数值系数仍为建议。
- [实验协议草案](doc/final_report/PROTOCOL.md)：4个条件、每条件5seed，共20次训练；待定项明确列出。
- [12张图的定义](doc/final_report/FIGURES.md)：每条件一张奖励图、两张PPO诊断图。
- [课程要求对照](doc/final_report/REQUIREMENTS.md)：区分老师要求与我们自己的实验安排。
- [报告与展示框架](doc/final_report/REPORT_OUTLINE.md)。
- [正式要求英文文本](doc/RL_Fall_2026_Final_Project_Instructions.md)／[中文直译](doc/course_requirements/FORMAL_INSTRUCTIONS.zh-CN.md)。
- [课堂补充英文整理稿](doc/FinalProject-20260103.md)／[中文直译](doc/course_requirements/CLASS_NOTES.zh-CN.md)。

课程英文文件及翻译从旧分支逐字节保留，来源和SHA256见[清单](doc/course_requirements/manifest.json)。原始PDF尚未找到，整理稿不冒充原始手写页的逐字转录。

- [代码与文件结构](doc/FILE_STRUCTURE.md)：src、scripts、configs、third_party/LIBERO分开管理。
- [执行与等待规则](doc/EXECUTION.md)：下载/传输sleep 600，训练/评测sleep 1800，用户提问可响应。

Experiment Hub新项目：http://127.0.0.1:8765/projects/ppo-report/index.html 。用户已授权使用145 GPU7完成前期验证；当前正在搭建与核验实现，随后依计划训练。
