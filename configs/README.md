# 实验配置

`study-design.json` 记录尚未冻结的正式实验设计：v2 环境、每次 200,704 步、5 个新训练 seeds，测试初始状态 40–49。预算选为 1,024 步 rollout 的整数倍。

两组学习率根据预实验验证集结果选择，目前 configurations 为空。该文件 phase 为 design，不能启动测试集评估。候选选择完成后，另存 phase 为 confirmatory 的正式清单，记录运行时代码指纹、LIBERO commit 与依赖版本。之后不按测试成绩修改设置或挑模型。

正式训练使用 `python -m rl_project.run_study <冻结清单> --runs outputs/<研究名> --jobs 2`。完成后使用 `python -m rl_project.aggregate <冻结清单> --runs outputs/<研究名> --output doc/results/<研究名>` 生成两组各三张图。汇总拒绝不完整、预算不一致或配置不匹配的运行。

## 任务阶梯的条件视觉对照

`ladder-open-drawer-visual-long.json` 和 `ladder-place-bowl-visual-long.json` 提前固定了两个候选任务的视觉配置。它们分别匹配对应 `proprio-long` 的任务、三个 seed、1,003,520 步预算、4 个环境、250 步回合、验证频率和原始稀疏奖励；仍包含相同 8 维机器人状态，另加两路 84×84 RGB。模型使用已实现的双 NatureCNN，GPU 环境的实际代码/依赖指纹已经核对。

这些清单不是已运行的结果，也不意味着两个任务都要启动视觉。必须先完成对应任务的 8 维长预算并审计全部预定验证检查点；只有尚无任何 seed/检查点达到 80% 时才使用该任务的视觉清单，规则见 [计划 11.1](../doc/PROJECT_PLAN.md)。若已有可行策略，继续任务阶梯。

满足条件后，本机单 GPU 并行运行全部三个 seed，输出目录必须为新目录。并行度 3 已在这台工作站完成短测；不同机器应先测资源余量，可使用 `--jobs 1` 或 `--jobs 2`：

```bash
bash scripts/with_wsl_gpu_rendering.sh .runtime/envs/rl-vision/bin/python \
  scripts/run_visual_pilots.py \
  --config configs/ladder-open-drawer-visual-long.json \
  --runs outputs/ladder_open_drawer_visual_long --jobs 3
```

放碗任务使用对应清单及独立输出目录。协调器会实际检查 CUDA 和 NVIDIA 渲染器；这里的命令仍需通过上述研究判据才执行。

单/双/三作业的短测合计吞吐量分别为约 62.8/78.4/83.3 步/秒，三作业峰值显存约 5.7 GiB、最低可用 RAM 约 4.4 GiB。原始资源采样和各作业日志见 [性能证据](../doc/results/task_ladder/preflight/visual_concurrency/comparison.json)。这是短工程测量，不能保证长训练速度。并行度只影响独立 seed 的运行安排，不改变其训练参数、预算或评估协议。

`scripts/continue_ladder_visual.py` 可等待一个正在运行的状态阶梯，并在满足上述条件后自动接续视觉实验。它固定配置哈希、核实状态调度器的进程身份，在调度器退出后重新审计实际状态检查点及全部验证，再调用单 GPU 协调器。若全部状态任务通过则停止并要求选择更难任务；异常只保留证据，不重启已有训练。视觉训练完成后自动审计，回放和报告仍需后续完成。当前工作站使用：

```bash
/home/lewis/miniconda3/envs/rl-ppo/bin/python scripts/continue_ladder_visual.py \
  --campaign outputs/ladder_state_campaign_v2 \
  --output outputs/ladder_visual_continuation \
  --vision-python .runtime/envs/rl-vision/bin/python
```

同一 campaign 只启动一个接续进程，先检查现有进程和输出状态，不能重复执行上述命令。

两组全部完成后，使用配对汇总重新审计六个最终模型，输出逐 seed 差值、逐验证初态结果、输入文件哈希和学习曲线。该入口拒绝未完成的运行以及任务、seed、预算、奖励或代码不匹配的对照：

```bash
/home/lewis/miniconda3/envs/rl-ppo/bin/python scripts/compare_ladder_modalities.py \
  --state-runs outputs/ladder_state_campaign_v2/open-drawer-proprio-long \
  --state-config configs/ladder-open-drawer-proprio-long.json \
  --visual-runs outputs/ladder_visual_continuation/open-drawer-visual-long \
  --visual-config configs/ladder-open-drawer-visual-long.json \
  --output outputs/ladder_open_drawer_modality_comparison
```
