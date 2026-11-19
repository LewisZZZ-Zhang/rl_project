# PPO 具身智能课程项目

使用 PPO 研究一个固定具身任务的学习表现与局限。首个任务为 LIBERO 关闭顶层抽屉，随后研究 8 维自身状态、视觉和奖励的任务阶梯。当前按用户决定，在 galaxea-5090 从零重跑全部有效实验，新的主结论只使用这轮结果。

## 当前主实验：5090 全量复现

固定 [47 次训练清单](configs/native-5090/rebaseline.json)，共 23,435,264 个训练转移；阶段与判据见 [计划第 16 节](doc/PROJECT_PLAN.md)。独立环境 `rl-ppo-5090` 使用 PyTorch 2.7.1+cu128 和 NVIDIA EGL，环境清单为 [requirements-native-5090-lock.txt](requirements-native-5090-lock.txt)。无视觉模型按原方案在服务器 CPU 上训练，视觉模型使用 RTX 5090。

```bash
conda activate rl-ppo-5090
bash scripts/with_native_gpu_rendering.sh python scripts/run_rebaseline_pool.py \
  --output outputs/native_5090_rebaseline --slots 6
```

并发调度器锁定配置及源码哈希、从零训练、记录真实退出状态，并在各阶段训练完成后审计和保存固定回放。默认同时安排最多 6 个独立 seed，允许 CPU 与视觉实验交叠；每个实验仍为 4 环境，阶段内部最多 3 个 seed 同时训练。低内存时不再启动新作业。纯 CPU 阶段可在实测内存允许时将总上限提高到 9，视觉上限保持 6；启动阶段另预留内存，避免多个新作业同时占用同一份余量。运行中的同目录有锁；未完成训练不会被静默覆盖重试。原始训练、权重和视频留在 outputs，不纳入 Git。

[当前主报告](doc/REPORT.md)标注复现进度，旧结果已移至 [历史报告](doc/REPORT_4070_HISTORY.md)。下方旧环境、旧路径和旧成绩属于可追溯的历史说明，不进入当前统计。[展示稿](doc/SLIDES.html)仍为旧平台历史版本，待复现报告完成后同步更新。

## 目录

- `doc/`：课程要求、PPO 论文与项目计划。
- `src/rl_project/`：项目自己的算法、环境适配、评估代码。
- `configs/`：冻结的环境与 A/B 超参数配置。
- `scripts/`：依赖获取等辅助脚本。
- `third_party/`：第三方源码与版本记录，见[依赖说明](third_party/README.md)。
- `outputs/`：运行时生成的日志、模型和图表，不纳入版本管理。

## 环境准备

创建独立环境并获取固定版本的源码：

```bash
conda env create -f environment.yml
conda activate rl-ppo
bash scripts/fetch_libero.sh 8f1084e3132a39270c3a13ebe37270a43ece2a01
bash scripts/install_python_deps.sh
```

已有 `third_party/LIBERO` 时跳过获取步骤，脚本会拒绝覆盖。当前使用 Python 3.10、MuJoCo 2.3.7、robosuite 1.4.0、CPU PyTorch 2.5.1 和 Stable-Baselines3 2.4.1。该组合已通过环境检查和 1,024 步 PPO 流程测试；`requirements.txt` 是直接依赖清单，`requirements-lock.txt` 记录当前 Python 包的精确版本。

运行环境检查和一次稀疏奖励预实验：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m rl_project.preflight
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m rl_project.train \
  --output outputs/example_v2_50k --seed 0 --steps 50000 --envs 4
```

任务资产和官方初始状态随 LIBERO 源码下载。从零训练 PPO 不使用人类示范动作，因此不下载整套示范数据。适配器把 `.pruned_init` 初始状态按顺序分成 60% 训练、20% 验证、20% 最终测试，预实验不读取测试分区。

默认使用修正版 `v2` 协议：策略输入为仿真器 qpos/qvel、末端位置、抽屉区域位置及其相对位置，再加两维夹爪内部命令，共 87 维，属于特权状态观测。每次 reset 清零夹爪命令累积器，防止上一回合影响下一回合。动作保留原始 Panda OSC_POSE 的 7 维接口。先执行 5 步零动作稳定仿真，随后开始计步；成功即终止，默认 250 步外部时间限制为截断。原始稀疏奖励保留，观测标准化，奖励不标准化。这些适配设置均需在报告中说明，不将结果宣称为标准视觉 LIBERO 榜单成绩。

实验目录保存配置清单、实际源码快照、逐回合训练日志、验证结果和模型及归一化统计。每次运行要求新的输出目录，以免覆盖已有结果。

## 旧工作站状态（历史）

Conda 环境与 LIBERO 已就绪。v2 协议通过接口、确定性 reset、跨回合相同动作轨迹重现和目标抽屉成功判据检查。早期 85 维 v1 预实验发现了软重置未清空夹爪累积命令的问题，其曲线仅保留为诊断历史，不能作为正式效果结论。v2 的 seed 0 预实验已完成：学习率 0.0003、0.001、0.003 的最终验证成功率分别为 100%、100%、30%。这些预实验用于选参。正式两组各五个新 seed 已全部完成：A=0.0003 的测试成功率为 100% ± 0 个百分点，B=0.003 为 68% ± 43.2 个百分点（跨训练 seed 的均值 ± 样本标准差）。B 的五个结果为 100%、0%、50%、100%、90%，不能解释为必然失败。六张正式图及审计证据见 [结果目录](doc/results/study_v2_lr/)。详见[实验记录](doc/RESEARCH_LOG.md)和[方法说明](doc/METHODS.md)。

初始场景截图：`MUJOCO_GL=egl python -m rl_project.render_task`。预实验汇总：`python -m rl_project.summarize outputs/pilot_sparse_seed0 --output doc/results/pilot_sparse_seed0`。

保持超参数不变继续训练到指定总步数：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m rl_project.train \
  --output outputs/example_v2_200k --resume outputs/example_v2_50k \
  --steps 200000 --envs 4 --eval-every 20000
```

续训保留模型、优化器和归一化统计，但重新初始化环境；它不是新的独立训练 seed。正式多 seed 实验应从零开始。

`--protocol v1` 仅用于复现旧预实验，不能与 v2 结果混用；不同观测版本禁止直接续训。视频评估会根据模型的清单选择相应协议。

记录指定验证状态的视频与动作轨迹：

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m rl_project.evaluate \
  outputs/pilot_sparse_seed0 --output outputs/pilot_sparse_seed0_video --video
```

默认回放验证状态 30、31、32，输出目录必须不存在。它用于行为诊断，正式数值结果以固定完整验证流程为准。

项目安排见 [PROJECT_PLAN](doc/PROJECT_PLAN.md)。

## 原学习率对照复现说明（历史）

学习率 A=0.0003、B=0.003，其他设置相同；两组各五个独立训练 seed，预算各 200,704 步。运行前冻结源码和依赖指纹，测试分区不用于调参或选择最佳模型。

```bash
python -m rl_project.run_study configs/study-v2-lr-confirmatory.json \
  --runs outputs/study_v2_lr --jobs 4
python -m rl_project.aggregate configs/study-v2-lr-confirmatory.json \
  --runs outputs/study_v2_lr --output doc/results/study_v2_lr
```

汇总要求全部十次运行完成并满足清单约定。运行器跳过已完成且匹配的运行，遇到未完成目录会停止并要求检查，不覆盖或静默重跑。

本轮工作站经测量采用四路独立训练并发，每次训练仍为四个环境；四路训练时可用内存约 3 GiB，其他机器应按资源降低 `--jobs`。资源检查见 `doc/results/resource_usage/`。可用 `python scripts/probe_resources.py --seconds 30 --output outputs/resource_audit/sample.json` 测量 CPU、内存及总训练吞吐量；应在能看见训练进程的宿主环境运行。WSL 当前只分配主机 24 个线程中的 16 个，正式训练期间未重启或扩容。

归档小型复现证据并生成展示稿：

```bash
python -m rl_project.archive_study configs/study-v2-lr-confirmatory.json \
  --runs outputs/study_v2_lr --output doc/results/study_v2_lr/evidence.zip
python scripts/build_slides.py
```

归档会核对保存的运行源码、冻结设置和完成预算，包含逐回合日志、训练/测试表、配置与模型哈希；模型权重不打包。统计覆盖由 `aggregate` 另行检查，两项检查都需要通过。中断或不匹配的运行不能作为完整证据归档。

## 报告与展示材料

- [研究报告](doc/REPORT.md)与 [PDF](doc/REPORT.pdf)：方法、预实验、完整正式结果和局限。
- [报告浏览版](doc/REPORT.html)：从 Markdown 原文生成，适合阅读和打印；使用独立工具环境中的 `requirements-presentation.txt` 依赖运行 `python scripts/build_report.py --pdf doc/REPORT.pdf` 可重新导出。
- [历史版 13 页展示稿](doc/SLIDES.html)与 [PDF](doc/SLIDES.pdf)：用浏览器打开，支持方向键翻页、演示模式和打印；每页含可展开讲稿，建议时间共 10 分钟。保留仓库相对目录以加载图片。
- 展示稿模板为 `doc/SLIDES.template.html`，修改后运行 `scripts/build_slides.py`。正式结果缺失时显示“待完成”，不会用预实验替代。
- 可选排版检查：在独立工具环境安装 Playwright 1.56.0 及匹配 Chromium 后运行 `python scripts/check_slides.py`。它检查本地图片、导航和横向溢出，并导出截图与 PDF 到 `.runtime/slide-review/`。Linux 还需浏览器依赖及可用中文字体；这些工具不属于冻结的训练环境。

十次正式训练、六张图、统计表、报告和展示材料已完成。组员名单、个人分工、截止日期、提交方式以及实际 10 分钟录制或现场展示仍需落实；当前不声称已完成课程提交。

## 新方向：只有机器人自身状态的基线

根据 2026-11-18 的研究调整，新任务为“把黑碗放进最上层抽屉”。先使用与 OpenPI LIBERO 对齐的 8 维机器人输入：末端位置 3 + 轴角姿态 3 + 夹爪关节位置 2；不使用图像、物体位置或目标位置。actor 和 critic 都只使用这 8 维。保持原始稀疏奖励，从零训练 PPO；这是部分可观测基线，不是 π0 复现。

三个探索 seed（301–303）各训练 51,200 步，只评估验证状态 30–39。新实现不改动原正式 drawer 实验的冻结训练代码，配置和结果分开管理。此前 87 维黑碗方案仅完成 1,024 步 smoke，完整 pilot 未启动，旧配置以 `superseded` 标记。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_proprio_observation.py -q
python scripts/run_bowl_pilots.py --config configs/bowl-proprio-pilot.json \
  --runs outputs/bowl_proprio_pilot
```

运行目录必须不存在；调度器最多同时运行三个独立 seed，每次四个采样环境，实际进程退出码记入 `status.json`。新计划与解释边界见 [PROJECT_PLAN 第 9 节](doc/PROJECT_PLAN.md)。


本轮 8 维 pilot 已完成：三个 seed 的最终验证成功率均为 0%；612 个完整训练回合中没有任务成功，5 个回合出现双指接触。结论限定为本预算内未学会，不认定视觉是唯一原因。结果见 [报告附录 A](doc/REPORT.md)、[曲线与逐 seed 数据](doc/results/bowl_proprio_pilot/)。

```bash
python scripts/summarize_bowl_pilots.py --runs outputs/bowl_proprio_pilot \
  --output outputs/bowl_proprio_summary_rebuilt
MUJOCO_GL=egl python scripts/replay_bowl_proprio.py \
  --run outputs/bowl_proprio_pilot/seed301 --output outputs/bowl_proprio_replay_rebuilt
```

以上输出目录也必须不存在。第一个 seed 的固定验证状态 30、31、32 视频已保存到 `outputs/bowl_proprio_replay_seed301/`；图像仅用于回放，不输入策略。


## 简单任务对照：8 维自身状态关抽屉

按最新研究顺序，回到原来的“推关最上层抽屉”，继续使用 8 维机器人自身状态，不输入图像或目标位置。配置为三个新 seed（401–403），各 200,704 步、学习率 0.0003、原始稀疏奖励；训练 0–29、验证 30–39，未使用测试集。配置见 [drawer-proprio-pilot.json](configs/drawer-proprio-pilot.json)。

```bash
python scripts/run_bowl_pilots.py --module rl_project.drawer_proprio \
  --config configs/drawer-proprio-pilot.json --runs outputs/drawer_proprio_pilot
python scripts/summarize_drawer_proprio.py --runs outputs/drawer_proprio_pilot \
  --output outputs/drawer_proprio_summary_rebuilt
MUJOCO_GL=egl python -m rl_project.evaluate outputs/drawer_proprio_pilot/seed401 \
  --output outputs/drawer_proprio_replay_rebuilt --video
```

所有输出目录要求不存在。关抽屉回放读取保存的模型清单，自动选择 8 维观测；图像只用于回放。不同于先前 87 维正式研究，本轮是三个 seed 的验证探索，不能直接当作与其严格配对的观测消融。


本轮关抽屉实验已完成：三个 seed 最终验证均为 10/10 成功，40,960 步起所有记录的验证检查点均为 100%。第一个最终模型在状态 30、31、32 分别用 14、16、15 步成功。见 [报告附录 B](doc/REPORT.md)、[PDF](doc/REPORT.pdf)及 [曲线和证据](doc/results/drawer_proprio_pilot/)。示例视频位于 `outputs/drawer_proprio_replay_seed401/state_30.mp4`。这些结果支持固定场景下的自身状态控制，不代表视觉或跨场景泛化能力。

## 当前扩展：8 维任务阶梯

简单关抽屉的三个 8 维 seed 已全部通过。随后依次完成关微波炉门、拉开抽屉，并在拉开抽屉时加入双相机。每个任务先三个 seed 各 200,704 步；预算内未观察到可行策略才验证 1,003,520 步预算，再决定是否在同任务加入双相机。可行性与跨 seed 稳定性分开记录，修正后的决策标准见[计划第 11.1 节](doc/PROJECT_PLAN.md)。此处各任务从零训练，并非策略迁移的 curriculum learning。

微波炉启动命令（要求全新的输出目录）：

```bash
python scripts/run_bowl_pilots.py --module rl_project.ladder_train \
  --config configs/ladder-microwave-proprio.json --runs outputs/ladder_microwave_proprio
```

完成后审计与汇总；模型回放固定选第一个 seed、验证初始状态 30–32：

```bash
python scripts/summarize_ladder.py --config configs/ladder-microwave-proprio.json \
  --runs outputs/ladder_microwave_proprio --output doc/results/task_ladder/microwave_proprio
MUJOCO_GL=egl python scripts/replay_ladder.py --run outputs/ladder_microwave_proprio/seed501 \
  --output outputs/ladder_microwave_replay_seed501 --video
```

视觉路径保留 8 维状态，另加 agentview/手腕相机各 84×84 RGB。改变门角度时图像会改变，而机器人状态不变；该输入检查已通过。视觉 CUDA 环境在 `.runtime/envs/rl-vision` 单独准备，尚未开始视觉研究训练；CPU 运行环境仍为 `rl-ppo`。

本机 WSL 的默认 EGL 实测落到 llvmpipe 软件渲染。视觉训练应通过以下包装器启动，使用已验证的 WSLg D3D12/NVIDIA 渲染路径；包装器只设置当前进程环境变量。独立视觉环境中的 CUDA 训练和相机渲染均已验证。

```bash
bash scripts/with_wsl_gpu_rendering.sh .runtime/envs/rl-vision/bin/python -m rl_project.ladder_train \
  --config <frozen-visual-config.json> --seed <planned-seed> --output <new-output-directory>
```

微波炉长预算最终验证为 100%、100%、0%。拉开抽屉的匹配百万步实验中，三个 seed 在仅用状态和加入双相机时最终均为 0/10。双相机组在训练中曾成功 6/12,039 次。完整任务阶梯、回放和配对数据见[报告附录 C–E](doc/REPORT.md)与[PDF](doc/REPORT.pdf)。

独立 GPU 环境已安装，CUDA 矩阵运算通过。重建可使用 `environment-vision.yml`，随后在仓库根目录执行 `python -m pip install -r requirements-vision-lock.txt`；先按前文获取固定版本 LIBERO。当前机器环境路径是 `.runtime/envs/rl-vision`。下面的三 seed 配置仅作短回合工程检查，不是研究成绩：

```bash
bash scripts/with_wsl_gpu_rendering.sh .runtime/envs/rl-vision/bin/python scripts/run_visual_pilots.py \
  --config configs/ladder-visual-gpu-smoke.json --runs outputs/vision_gpu_smoke --jobs 1
```

正式视觉协调器当前默认 `--jobs 3`，依据本机三作业短测选择；可显式指定 1/2/3。独立 seed 的学习协议不变。完整性能测量和运行方式见 [配置说明](configs/README.md)。当前视觉接续状态保存在 `outputs/ladder_visual_continuation/status.json`，不要重复启动同一实验。

开抽屉视觉奖励塑形对照已完成，三个最终模型的原生验证成功率为 0%、0%、70%，稀疏视觉组为三个 0%。完整曲线、首次成功时间及局限见[报告附录 F](doc/REPORT.md)。纯状态奖励塑形组也已完成，三个最终模型均为零成功。四组联合分析见[报告附录 G](doc/REPORT.md)，后续遵循[二维研究计划](doc/PROJECT_PLAN.md)自主迭代。
