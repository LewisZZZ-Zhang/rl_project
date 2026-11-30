# 正式实验执行：formal_v1

用户已授权按照最终报告计划在nyush145物理GPU4、5、6、7执行实验。本轮共30个独立训练：任务close/open × clip A0.1/B0.2/C0.3 × seed2201–2205。模型、奖励、预算来自PV01/PV04A；全部随机初始化策略，不使用前期权重或BC。冻结ResNet的ImageNet预训练保留。

## 冻结的机器可读协议

- `configs/formal/protocol.json`：全部公共参数、任务参数、seed、训练初态、固定checkpoint和资源安排。
- `configs/formal/queue.json`：30份配置及各自SHA256、唯一输出路径。协议SHA256写入每份配置和运行manifest，防止运行中静默变更。
- 训练仅从0–29均匀有放回重置。每次正式评测0–49顺序各一次，保存50个双相机视频及50份逐步轨迹；冻结参数与normalizer，官方成功即停止。

| 任务 | 总预算 | 四个固定后更新checkpoint | 时间惩罚c | 接近系数 |
|---|---:|---|---:|---:|
| close | 249856 | 61440 / 122880 / 184320 / 249856 | 0.0001 | 0 |
| open | 786432 | 196608 / 393216 / 589824 / 786432 | 0.0001 | 0.25 |

完整训练结束后关闭训练模拟器，再依次加载四份checkpoint做评测。评测不影响训练轨迹，也不根据测试分数挑选权重、提前停止或延长预算。共120次评测、6000回合；每seed的最终结果固定取最后checkpoint。

`optimizer_updates.jsonl`在每次原版PPO.train完成后记录诊断及准确环境步数，包含最终更新；不再依靠下一轮SB3 dump才能获得最后一轮指标。KL仍是最后epoch的minibatch估计均值，clip fraction是所有epoch/minibatch比例均值，不更改PPO loss或更新流程。训练奖励图按16384环境步分箱；先每seed求均值，再跨5seed统计mean±std。

## 设备与排程

正常Conda：`/home/tz2668/miniconda3/envs/rl-report`。以`scripts/on_145.sh`激活并设置CUDA UUID/EGL索引。每卡最多3个独立作业，最多12路、96个训练环境；每作业8环境、rollout4096、minibatch512、10epochs保持不变。只使用用户授权GPU4/5/6/7，不停止其他人的作业。

启动新作业需要至少12GiB空闲显存、32GiB系统可用内存和15GiB磁盘余量。实际资源不足时等待，不通过修改算法batch来改变实验。调度器仅处理进程生命周期和排队；模型端正常训练等待真实sleep1800，传输sleep600，规则见[执行与等待](../EXECUTION.md)。进程失败会保留failure和原始输出，暂停新作业启动，不静默重跑seed。

## 工程检查与启动命令

```bash
RL_PHYSICAL_GPU=6 bash scripts/on_145.sh python -m unittest discover -s tests -v
RL_PHYSICAL_GPU=6 bash scripts/on_145.sh python scripts/check_formal.py
nohup /home/tz2668/miniconda3/envs/rl-report/bin/python -u scripts/launch_formal.py --parallel-per-gpu 3 --gpus 4 5 6 7 > .runtime/formal_scheduler.log 2>&1 < /dev/null &
```

工程检查包含三个clip的实际PPO更新、优化日志、保存加载及配对初始化hash；50初态入口使用已有资源短试权重、每回合仅2步分别遍历两任务，验证ID覆盖、奖励分解、视频和冻结统计。这是工程fixture，不是研究评测，不进入正式统计或Hub成功率。

单次正式训练复现命令示例（必须使用未占用输出目录）：

```bash
RL_PHYSICAL_GPU=7 bash scripts/on_145.sh python -u scripts/train.py \
  --config configs/formal/a_close_seed2201.json \
  --output outputs/formal_v1/a_close_seed2201
```

队列状态：`.runtime/formal_v1/queue_state.json`。训练记录：`outputs/formal_v1/<group>_<task>_seed<seed>/`。运行manifest记录正常Conda前缀、Git提交、固定LIBERO版本、任务BDDL与50初态文件hash、协议hash和随机初始化策略hash。同任务同seed的A/B/C初始化hash必须一致。

完整运行的判定：全部预算已训练，四份checkpoint各完成50回合，视频/轨迹齐全、冻结检查通过、训练初态无30–49、优化日志覆盖全部更新。剩余异常、丢失文件或失败不能计为完成。所有seed（包括差结果）均保留。

## 用户追加并行度：3+3

首批4项训练正常运行后，用户授权GPU6/7各3项。资源覆盖记录于configs/formal/resources.json；不改动已冻结的算法协议hash、30份配置、batch或训练预算。只重启调度监督进程并接管原4个训练PID，训练本身不停止、不重新初始化、不从checkpoint恢复。新增槽位启动C-close/C-open；以后以整体吞吐评估并发，不因某个clip成绩调整资源。

调度器重启接管入口：`python scripts/launch_formal.py --parallel-per-gpu 3 --resume-supervisor`，必须先核对并仅停止旧监督进程，保持训练进程运行；双监督进程锁阻止重复调度。

## 已完成启动核验

7项单元检查通过；两任务各50初态的短时工程fixture通过，结果见evidence/engineering_check.json（不作为研究成绩）。正式队列已启动并调整3+3；首批为seed2201的A/B/C六条件，全部已有完整rollout。原4项训练PID与启动时刻保持不变，新增C两项的初始策略hash与A/B一致。所有运行参数及其协议hash保持冻结；真实进度见evidence/latest_status.json。

## 用户追加GPU4/5

2026-11-29用户追加授权物理GPU4、5。四卡均为RTX6000 Ada48GB；保持每卡最多3项，最多12项独立实验。仅替换监督器并接管原有六个训练PID，原作业不中断；优先把新排队实验放到GPU4/5。系统内存余量不足32GiB时暂停新增启动，不杀其他作业、不改算法参数。资源变更仍单独登记，不改冻结协议hash。

新监督器接管命令：`python scripts/launch_formal.py --parallel-per-gpu 3 --gpus 4 5 6 7 --resume-supervisor`。与此前接管相同，先核对并只停止旧监督进程，保留训练PID与启动时刻。

## 完成记录

全部30项于2026-11-30 08:19（上海时间）完成训练和评测，从第一项启动约18小时49分钟；监督器正常退出。120份checkpoint评测、6000回合、6000个视频均已逐项审计，无失败进程、无换seed、无训练中途恢复。15,544,320个训练环境步完成，30项训练使用相同源码树，按任务配对初始化与任务资产hash一致。

[整体审计](evidence/campaign_audit.json)、[最终结果](RESULTS.md)、[分析](ANALYSIS.md)、[视频](VIDEOS.md)。18张图的数据及来源hash已复核；完整大产物继续保存在145，不提交视频或模型到Git。
