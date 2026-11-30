# Z/D 补充实验执行：formal_extreme_v1

状态：**Z组在145后台执行；D组统一转往shhpc 4090D，尚未正式启动；自动研究目标已恢复，正在完成D组启动准备**。本次仅完成用户要求的短运行删除与新节点登记。

## 冻结定义与对照

- 新协议、配置和队列：`configs/formal_extreme/`；旧 `configs/formal/` 保持原始字节。
- 新输出：`outputs/formal_extreme_v1/`；旧 `outputs/formal_v1/` 保留。
- 新调度状态：`.runtime/formal_extreme_v1/queue_state.json`；新状态导出：`outputs/formal_extreme_status/`。
- 新增的配置协议路径验证只允许两个登记路径；训练、奖励、模型、动作/评测代码不变。`check_extreme.py` 对比已完成证据提交中的实际文件字节，并用原 A 组每个 seed 的初始化 hash 核对新策略。
- 工程检查中的合成特征短更新只检查 Z/A/D 极值更新、保存加载和初始化，不产生机器人成功率，不进入正式统计。

## 资源

开始准备时GPU4–7各已有其他账户作业占约15GB，剩余显存约33GB；不停止或修改其他作业。计划最多每卡3个新作业，每次启动检查空闲显存至少12000MiB、系统可用内存32GiB、磁盘15GiB；不足则排队等待。正常Conda `/home/tz2668/miniconda3/envs/rl-report`。每作业仍为8环境、rollout4096、minibatch512、10epochs。

## 命令

```bash
RL_PHYSICAL_GPU=4 bash scripts/on_145.sh python -m unittest discover -s tests -v
RL_PHYSICAL_GPU=4 bash scripts/on_145.sh python scripts/check_extreme.py
nohup /home/tz2668/miniconda3/envs/rl-report/bin/python -u scripts/launch_formal.py \
  --campaign formal_extreme_v1 --parallel-per-gpu 3 --gpus 4 5 6 7 \
  > .runtime/formal_extreme_scheduler.log 2>&1 < /dev/null &
```

首次确认启动正常后实际sleep1800，每30分钟检查一次：

```bash
RL_PHYSICAL_GPU=4 bash scripts/on_145.sh python scripts/check_formal_queue.py --campaign formal_extreme_v1
```

调度器自行处理队列与进程生命周期，助手不高频查看。完成判定必须通过全部预算、四checkpoint×50初态、视频/轨迹、奖励重构、参数冻结和配对初始化审计。失败保留证据，不替换seed或静默重跑。启动检查和补充实验产物分别管理；只有全部新旧结果完成审计后才更新论文的实验数量与结论。

## 启动核验

9项单元检查通过，极端clip工程检查通过；训练/环境/视觉/评测相关文件与原A/B/C实际字节一致，所有五个seed的新策略初始hash与原A组匹配。见[evidence](evidence/extreme/engineering_check.json)。

监督器PID `3675929`，训练提交 `f2fad3e`。首次核验于 2026-11-30T16:48:03.881098+08:00：监督器存活，5项已启动，首项Z-open-seed2201已完成4096步；无报告异常，磁盘余量80.7GiB。调度器继续按资源余量填充GPU4–7的最多12个槽位。此为启动快照，不代表当前进度；之后按sleep1800检查。见[启动记录](evidence/extreme/startup.json)。

## 最新分工与清理（用户追加指令）

- Z组全部留在145；新监督器PID3735848接管原6个Z训练PID，没有重启这些训练。后续监督器使用 `--groups Z --resume-supervisor`，D任务在145状态中标为external，不把它们当成本机完成项。
- D组全部安排到shhpc RTX4090D。旧4核分配5463685/gpu196已由用户换成8核分配：**5463842/gpu197，8 CPU、64GiB内存、1张RTX4090D 24GB，截止2026-12-01 17:04:17上海时间**。D正式训练尚未启动。
- 用户要求参数一致即可，不增加硬件敏感性对照实验；仍保留真实主机与版本元数据。
- 用户要求完全删除145上中断的D短运行。已核验进程退出后，删除 `outputs/interrupted_145_D_before_shhpc/` 中D-close/D-open的seed2201、2202、2203六项及整个目录；删除对应6个 `.runtime/formal_extreme_v1/D-*.log` 和一个迁移前快照。共删除199,908,190字节实验产物。未删除Z或A/B/C结果。队列中的D配置定义仍保留，供后续从头正式运行。
- 自动研究目标暂停期间不启动新的D训练；恢复后先检查新节点环境和分配剩余时间，沿用原seed/预算/50初态评测。

## 4090D执行入口

正常Conda继续使用 `/scratch/tz2668/envs/rl-ppo-shhpc`，显式锁定torch2.7.1+cu126/torchvision0.22.1+cu126，以免pip把已安装的cu128视为同主版本而跳过安装。独立checkout为 `/scratch/tz2668/projects/RL/ppo-report-clean`，LIBERO固定f78abd6。

`on_shhpc.sh`只允许在Slurm分配内使用已分配的GPU0；不在登录节点训练。`check_shhpc.py`检查原始任务资产、EGL真实渲染、冻结编码器、初始策略hash及生产batch的GPU PPO更新。工程fixture不属于研究成绩。

D队列入口为 `bash scripts/on_shhpc.sh python -u scripts/launch_shhpc_extreme.py`，先按一项同时运行。十项依次完整训练、四checkpoint各官方50回合评测、逐项审计。启动下一项前核对Slurm真实截止时间，首个open/close分别留6/3小时；有实测耗时后使用同任务最大耗时×1.35+30分钟余量。不足时以awaiting_allocation退出，新分配仅继续未启动项，不从中断权重拼接正式运行。

单次状态检查在当前分配内执行 `bash scripts/on_shhpc.sh python scripts/check_shhpc_queue.py`。队列状态为 `.runtime/formal_extreme_shhpc/queue_state.json`，结果仍使用 `outputs/formal_extreme_v1/d_*`。两机器结果完成后按唯一run ID汇总，外部D任务不会被145监督器当作本机完成项。
