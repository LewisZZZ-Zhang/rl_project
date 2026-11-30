# Z/D 补充实验执行：formal_extreme_v1

补充实验已于2026-11-30 22:05（上海时间）全部完成：Z/D 20/20通过审计；合并ABC后50/50、200组评测、10000回合。完整结果见[五组结果](COMBINED_RESULTS.md)。


状态：**Z/D 20/20完成，监督器已退出，无剩余训练；以下启动过程作为历史记录保留。**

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

## 当前分工与清理（2026-11-30 最新用户指令）

- 用户最终指令：完成补充实验，使用145 GPU4/5/6/7，不使用4090D。
- shhpc部署进程组445709已终止；停止时仍在下载，没有创建D队列，也没有D训练输出。未取消用户的Slurm分配。
- 145原Z监督器3735848已停止，仅替换监督器。新监督器3896253使用 `--groups Z D --resume-supervisor`，保留全部10个Z训练PID。10个D记录从external恢复queued，清除旧PID/日志等迁移元数据；从头运行完整预算，不继承中断权重。
- 资源、算法和审计要求沿用上文；最多每卡3项、共12项并行。确认启动后实际sleep1800，30分钟检查一次。
- 之前用户要求完全删除145上的D中断短运行。已核验进程退出后删除六项D-open/D-close seed2201–2203及整个 `outputs/interrupted_145_D_before_shhpc/`、对应6个运行日志和迁移前快照，共199,908,190字节；Z与A/B/C产物保留。
- 版本库中的shhpc部署脚本属于已取消部署的历史工具，本轮不执行。算法协议与20份配置未修改。
