# G追加实验：clip=0.025

G的10项已于2026-12-01 15:36全部完成并通过审计；八组80项结果详见[完整结果](EIGHTCLIP_RESULTS.md)。以下保留运行前冻结的计划。

用户在查看七组结果后要求补充0.01–0.05之间的一个数值，选定G=0.025。此为顺序追加的探索，不声称预注册八组或精确定位性能转折。所有参数在G运行前冻结。

|组|clip|关抽屉预算|开抽屉预算|种子|
|---|---:|---:|---:|---|
|G|0.025|249856|786432|每任务2201–2205|

新增10次独立完整训练、40组固定checkpoint评测、2000个回合及视频；完成后累计80次训练、320组评测、16000回合、16条件48张曲线。原70项证据保持原样。与对应A配置相比只有clip和标识/协议元数据不同；随机初始化hash逐seed配对，所有训练核心代码、软件环境、模型、奖励、初态、batch、epoch和预算不变。无BC/VFE、语言或Transformer；不做动态KL/clip。

训练IDs0–29；每checkpoint评测IDs0–49各一次，严格官方成功条件，成功立即结束。关抽屉checkpoint61440/122880/184320/249856，开抽屉196608/393216/589824/786432。先完整训练后离线评测，终点为最终成绩，不根据成绩选checkpoint、延长预算或替换失败seed。

145正常Conda `rl-report`；仅GPU4/5/6/7，最多每卡3项，总10项按3+3+3+1启动，沿用显存12GiB、主存32GiB、磁盘15GiB启动门槛。资源不足排队，不改算法batch。启动核验一次，训练/评测真实sleep1800，每30分钟检查；长传输sleep600，见[执行规则](../EXECUTION.md)。

配置`configs/formal_lowmid/`，输出`outputs/formal_lowmid_v1/`，队列`.runtime/formal_lowmid_v1/`。启动前验证配置与原A仅clip不同、训练代码逐字节一致、初始化hash一致、有限优化及保存加载。合成fixture不作为机器人结果。

启动命令：`python scripts/launch_formal.py --campaign formal_lowmid_v1 --parallel-per-gpu 3 --gpus 4 5 6 7`。完成后逐项及跨组审计、绘图、更新Hub和论文；保留全部视频，固定展示seed2201、初态0/30和四checkpoint，不按成功筛选。视频、权重不进入Git。

启动记录：训练源提交`2a0dfac`，监督器PID3693752；首次核验已有6项进程启动，首项8192步，无异常。调度器继续填充其余槽位，非最终实时状态。工程13项测试通过，合成优化fixture、原A初始化及训练核心一致性通过。见[evidence/lowmid/startup.json](evidence/lowmid/startup.json)。
