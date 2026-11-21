# PPO 具身智能研究

我是ztl的爸爸，用 PPO 在 LIBERO 中研究“任务难度 × 方法配置”的学习边界。先从简单操作向更难任务推进，在遇到边界时比较输入、视觉编码、奖励、探索或优化方法；方法迭代不限于增加模块。

## 当前结果

已在 `galaxea-5090` 从零完成 **47 次复现训练**，并追加五十一次自主研究训练，累计 **98 次 PPO 研究训练、81,238,016 个训练转移**；六个BC初始化共60,000次监督更新另计，方法16–19的辅助BC批次及各三个匹配纯BC续训阶段也单列。当前效果结论仅使用 5090；工程短测不计入研究次数。方法7、10、18的PPO 重新初始化，视觉编码器采用冻结预训练权重。

| 实验 | 5090 最终结果 |
|---|---|
| 87 维关抽屉，学习率 A/B，各 5 seeds | A：100% ± 0；B：56% ± 47.2 个百分点 |
| 8 维关抽屉，3 seeds | 100% / 100% / 100% |
| 8 维关微波炉，百万步，3 seeds | 100% / 100% / 100% |
| 开抽屉：状态/视觉 × 稀疏/塑形，四组各 3 seeds | 最终验证全部为零 |
| 开抽屉：视觉塑形，仅增加 `target_kl=0.02` | **80% / 100% / 100%，稳定通过** |
| 视觉塑形放碗，短/长预算 | 最终验证全部为零 |
| 放碗：视觉塑形 + KL 控制，短/长预算 | 最终验证仍全部为零；完整预算均已完成 |
| 放碗：KL 控制 + 抓取/抬升奖励，百万步 | 0% / 0% / 0%；训练原生成功 0/12,036 |
| 放碗：KL 控制 + 原奖励 + 冻结 SigLIP，百万步 | 0% / 0% / 0%；训练原生成功 1/12,037 |
| 放碗：CNN + 原奖励 + KL + gSDE，百万步 | 0% / 0% / 0%；训练原生成功 1/12,036 |
| 放碗：gSDE + tanh 动作映射，百万步 | 0% / 0% / 0%；训练原生成功 0/12,036 |
| 放碗：冻结 SigLIP 原生 224×224，百万步 | 0% / 0% / 0%；训练原生成功 1/12,037 |
| 放碗：CNN + 碗边抓取位姿奖励，百万步 | 0% / 0% / 0%；训练原生成功 0/12,036 |
| 放碗：真实动作前缀课程初始化，百万 PPO 步 | 0% / 0% / 0%；原始起点训练 0/6,998，教师额外动作 2,837,300 步 |
| 开抽屉：视觉稀疏＋KL，移除塑形，百万步 | 0% / 0% / 0%；训练原生成功 0/12,036 |
| 放碗：示范初始化＋PPO，百万步 | BC-only：50%/20%/40%；PPO 最终：0%/0%/0% |
| 放碗：同一BC初始化，仅将PPO学习率降低十倍 | 最终0%/0%/0%；更多接触和抬升，但仍未完成放置 |
| 放碗：低学习率PPO＋持续0.1系数BC约束 | **70%/30%/60%，平均53.3%**；匹配纯BC续训50%/20%/30% |
| 放碗：相同方法，加倍预算 | **90%/50%/60%，平均66.7%**；长匹配纯BC续训50%/30%/20%，尚未稳定通过 |
| 放碗：冻结SigLIP原生224＋新BC＋PPO持续BC | **60%/90%/80%，平均76.7%**；BC-only均值50.0%，匹配纯BC均值56.7%，尚未稳定通过 |

原始视觉塑形组偶尔训练成功，却没有形成最终能力。冻结概率检查后，仅加入 `target_kl=0.02` 的配对实验将开抽屉平均最终验证成功率从 0 提高到 93.3%。它同时减少数据重复优化并改变探索轨迹，不能把影响只归结为某一个机制。相同方法推进放碗后仍失败；新增抓取/抬升反馈和冻结 SigLIP 也没有改善最终成功。确定性双指接触分别为原 CNN 17/30、新奖励 12/30、SigLIP 8/30；接触不等于安全夹持。

**最新进展：** 方法19已于2026-11-21 14:02（上海）完成全部正式训练、匹配纯BC、360回合独立回放、视频和归档。复用方法18的BC初始化和冻结SigLIP原生224视觉，只删除奖励塑形，最终60%／80%／90%，平均76.7%，仍未达到稳定门槛。原塑形组也是76.7%，但逐初态有5个仅塑形成功、5个仅稀疏成功；固定RNG采样回放从23/30降至17/30，不能把相同均值解释为奖励无关。完整结果见[报告第27节](doc/REPORT.md)、[研究主线](doc/RESEARCH_STORY.md)和[配对失败分析](doc/results/frozen_reward/paired_failure_diagnosis/README.md)。

**正在运行：** 方法20保持当前稀疏方案、相同BC初始化和全部三个seed，将每seed预算从2,007,040增至4,014,080，检验训练成功频率仍持续增长时增加预算是否有效。先核对原预算前缀及边界模型的一致性，再进行完整预算与监督匹配纯BC对照；实际重复交互和额外监督全部计账。已于2026-11-21 14:55:08（上海）从干净提交启动三个正式seed，实际进程、保存的源码和配置已核验，自动后处理／视频／归档及30分钟监控已启动；首次定时检查约15:25:08。当前没有正式最终成绩，仍只用固定最终模型判定，不挑选中途最高分。具体见[项目计划](doc/PROJECT_PLAN.md)。

方法 13 的开抽屉简化也保留负结果：删除塑形、只保留视觉和 KL 后最终全零，比方法 5 下降 93.3 个百分点。任务推进、回头做消融、再根据失败改方法，构成当前研究主线。

**运行位置更新：** 自 2026-11-20 10:12 起，后续项目操作全部在 5090 执行，4070 保持不动。新结果只做服务器内文件完整性核验并明确标记单机存储；历史双机备份记录保持原样。见[操作约定](doc/OPERATIONS_5090.md)。

奖励诊断补充：[方法17的逐步奖励与失败阶段](doc/results/reward_diagnosis/v1/README.md)。60条旧轨迹复放未发现公式或终止实现错误；是否为主要学习瓶颈仍待受控对照。

## 报告与证据

- [先读整体研究思路：任务推进、失败诊断与方法迭代](doc/RESEARCH_STORY.md)。
- [当前研究报告](doc/REPORT.md)、[HTML](doc/REPORT.html)、[PDF](doc/REPORT.pdf)。
- [任务难度 × 方法配置总览](doc/RESEARCH_MATRIX.md)、[单页矩阵 PDF](doc/results/research_matrix/matrix.pdf)。
- [方法说明](doc/METHODS.md)、[研究计划](doc/PROJECT_PLAN.md)、[执行记录](doc/RESEARCH_LOG.md)。
- [逐次运行表](doc/results/native_5090_rebaseline/per_run.csv)、[完整汇总](doc/results/native_5090_rebaseline/campaign_summary.json)、[视频索引与哈希](doc/results/native_5090_rebaseline/video_inventory.json)。
- [展示稿](doc/SLIDES.html)、[PDF](doc/SLIDES.pdf)。
- 旧工作站报告保存在 [历史归档](doc/REPORT_4070_HISTORY.md)，不进入新统计。4070 上未完成的长预算训练已停止，日志与检查点保留并迁移。

所有原始模型、归一化统计、日志和视频存放在两台机器的 `outputs/native_5090_rebaseline/`，不上传 Git。2,830 个完整运行文件已做服务器到本机的大小及 SHA256 校验。

新迭代另存于 `outputs/kl_drawer/`，连同补充基线录像的 591 文件已核对 SHA256。[配对结果与诊断图](doc/results/kl_drawer/final/comparison/comparison.json)和[新 demo 索引](doc/results/kl_drawer/final/demo_index.json)单独归档。放碗另存于 `outputs/kl_bowl/`，两档 559 文件已完成哈希核验，[长档证据](doc/results/kl_bowl/long/audit/summary.json)及[行为诊断](doc/results/kl_bowl/behavior_summary.json)保留失败结果。新奖励另存于 `outputs/grasp_clearance/formal/`，303 文件、192,165,957 字节两机哈希一致。SigLIP 正式组另存于 `outputs/siglip/formal/`，312 文件、164,289,948 字节完成两机核验。gSDE 正式组另存于 `outputs/gsde/formal/`，318 文件、193,000,389 字节完成两机核验。tanh gSDE 正式组另存于 `outputs/squashed_gsde/formal/`，324 文件、195,511,779 字节完成两机核验。原生 224 SigLIP 组另存于 `outputs/siglip_resolution/formal/`，330 文件、206,663,803 字节完成两机核验。方法 11 另存于 `outputs/grasp_pose/formal/`，333 文件、194,031,185 字节完成服务器内 SHA256 核验，未建立独立第二份副本。方法 12 另存于 `outputs/curriculum/formal/`，357 文件、210,780,990 字节完成服务器内 SHA256 核验，未建立独立第二份副本。方法 13 另存于 `outputs/sparse_kl_drawer/formal/`，349 文件、180,236,528 字节完成单服务器核验，三个 seed 最终均为 0%；[奖励消融结果](doc/results/sparse_kl_drawer/final/comparison/comparison.json)已归档。方法 14 另存于 `outputs/bc_initialization/formal/`，466 文件、249,577,613 字节完成单服务器核验，无独立第二副本；[BC/PPO 三方比较](doc/results/bc_initialization/final/bc_comparison/comparison.json)已归档。方法15另存于 `outputs/bc_learning_rate/formal/`，390文件、229,258,768字节完成同机核验，无独立第二副本；本轮新增BC拟合为零。方法16及其纯BC对照另存于 `outputs/aux_bc/`，540文件、340,084,743字节完成同机核验，无独立第二副本；新增21段原始回放和7个demo。方法17另存于 `outputs/aux_bc_budget/`，628文件、458,506,061字节完成同机核验，无独立第二副本；新增27段原始回放和8个demo。方法18另存于`outputs/frozen_bc/`，完成正式模型与日志、36段原始录像和8个demo的单机SHA核验；[归档证据](doc/results/frozen_bc/final/verification.json)。方法19另存于`outputs/frozen_reward/`，780文件、436,670,292字节完成同机SHA核验，新增36段原始录像与10个demo；[正式证据](doc/results/frozen_reward/final/verification.json)。累计504段原始研究回放、96段预定并排demo，另有一段[事后选例说明视频](doc/results/bc_initialization/illustration/verification.json)展示初态 31 的 BC 成功与 PPO 后失败；工程脚本视频另计。

## 模型与实验约定

机器人自身状态为末端位置 3 维、轴角 3 维、两指关节位置 2 维，共 8 维；动作是末端位姿增量 6 维加夹爪 1 维。视觉版本增加 agentview 和手腕相机各 84×84 RGB，原版本分别由从零训练的 NatureCNN 编码；方法 7 换成共享冻结 SigLIP、2×2 空间读出及可训练投影，方法10将相机原生渲染改为224×224，方法18在相同原生分辨率与冻结SigLIP下重新拟合下游BC，并在PPO训练中持续保留BC约束。课程主实验另使用 87 维特权状态，不能与 8 维方案混称。

每次训练固定四个环境、每环境 rollout 256 步，batch 256、10 轮更新；以固定预算最终模型为主成绩，保留全部 seed。8 维扩展只使用验证初态 30–39。87 维 A/B 沿用已经检查过的测试初态 40–49，明确属于平台复现。

## 运行环境与复现

服务器：RTX 5090、Ryzen 9 9950X、约 60 GiB RAM。独立 Conda 环境 `rl-ppo-5090` 使用 Python 3.10、PyTorch 2.7.1+cu128、MuJoCo 2.3.7、robosuite 1.4.0、SB3 2.4.1 和 NVIDIA EGL。精确依赖见 [requirements-native-5090-lock.txt](requirements-native-5090-lock.txt)，第三方固定源码见 [third_party](third_party/README.md)。

已有服务器环境可运行：

```bash
conda activate rl-ppo-5090
bash scripts/with_native_gpu_rendering.sh python scripts/run_rebaseline_pool.py \
  --output outputs/new_native_replication --slots 6 --visual-slots 6
```

冻结配置见 [rebaseline.json](configs/native-5090/rebaseline.json)。需要新的输出目录；未完成作业不会被静默覆盖或重试。小型状态 MLP 在服务器 CPU 执行，视觉模型使用 CUDA。资源允许时纯 CPU 阶段可将总上限提高到 9，视觉上限保持 6。调度器预留启动期内存并记录实际退出状态；每次训练的环境数和算法设置保持固定。

训练与验证用的资产、官方初态随 LIBERO 固定源码提供，从零 PPO 不使用示范动作，因此未下载整套示范数据。

完成四组配对检查后，归档与报告入口为：

```bash
python scripts/archive_native_replication.py \
  --runs outputs/native_5090_rebaseline --output doc/results/native_5090_rebaseline
python scripts/write_native_report.py
python scripts/build_report.py --pdf doc/REPORT.pdf
```

归档脚本要求完整运行并使用新的证据目录；当前证据已经生成，不要覆盖。报告生成器对应本轮冻结结果，检查主分数，后续新研究应独立追加。PDF 构建需要 Playwright/Chromium 和中文字体。

方法迭代 5 的 [冻结配置](configs/native-5090/kl-drawer/formal.json)对应开抽屉视觉塑形的三个 seed、每个 1,003,520 步，与 5090 对照仅改变目标 KL。独立工程短测通过训练、保存重载、实际参数审计及录像全流程，[证据](doc/results/kl_drawer/preflight/paired_protocol.json)单独标记，不进入研究成绩。正式入口要求干净 Git 版本：

```bash
python scripts/run_kl_experiment.py \
  --config configs/native-5090/kl-drawer/formal.json --output outputs/kl_drawer/formal
```

运行器完成三 seed 训练后，自动审计实际模型与基线参数、输出所有最终结果，并录制预定最终/早期/中期视频。结果位于独立目录，不覆盖 47 次复现基线。

同一方法的放碗推进配置位于 [kl-bowl](configs/native-5090/kl-bowl/short.json)。三个工程 seed 已通过训练、模型审计与录像检查；正式入口为 `python scripts/run_kl_bowl_campaign.py --output outputs/kl_bowl`。先完成三个 200,704 步作业、审计、录像及同预算配对分析；若未观察到预定可行策略，再从零执行三个 1,003,520 步作业。运行时状态保存在输出目录的 `campaign_status.json`，重复启动会拒绝覆盖已有实验。

## 目录

- `src/rl_project/`：环境、训练、奖励、评估和审计实现。
- `configs/`：冻结的研究配置和运行时指纹。
- `scripts/`：调度、性能检查、分析与报告工具。
- `doc/`：课程要求、方法、报告、计划和小型证据。
- `third_party/`：第三方源码和版本记录。
- `outputs/`：本地/服务器运行产物，Git 忽略。

PPO 使用 Stable-Baselines3 实现，环境来自 LIBERO、robosuite 和 MuJoCo。Codex 协助项目适配、实验和文稿；课程提交仍需补充组员、分工和讲者信息。
