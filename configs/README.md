# 实验配置

`study-design.json` 记录尚未冻结的正式实验设计：v2 环境、每次 200,704 步、5 个新训练 seeds，测试初始状态 40–49。预算选为 1,024 步 rollout 的整数倍。

两组学习率根据预实验验证集结果选择，目前 configurations 为空。该文件 phase 为 design，不能启动测试集评估。候选选择完成后，另存 phase 为 confirmatory 的正式清单，记录运行时代码指纹、LIBERO commit 与依赖版本。之后不按测试成绩修改设置或挑模型。

正式训练使用 `python -m rl_project.run_study <冻结清单> --runs outputs/<研究名> --jobs 2`。完成后使用 `python -m rl_project.aggregate <冻结清单> --runs outputs/<研究名> --output doc/results/<研究名>` 生成两组各三张图。汇总拒绝不完整、预算不一致或配置不匹配的运行。
