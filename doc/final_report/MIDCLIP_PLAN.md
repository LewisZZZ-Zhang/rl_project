# E/F追加实验：clip0.5与0.05

E/F追加20项已于2026-12-01 09:26完成并通过审计。七组共70项、280组评测、14000回合，详见[完整结果](EXPANDED_RESULTS.md)。以下执行安排保留为冻结计划。

用户在查看Z/A/B/C/D结果后追加两点；设置在本次运行前冻结。E=0.5、F=0.05，图表按Z/F/A/B/C/E/D（0.01/0.05/0.1/0.2/0.3/0.5/1.0）排序，不重命名旧组。

|组|clip|关抽屉|开抽屉|重复|
|---|---:|---:|---:|---|
|F|0.05|249856步|786432步|每任务seed2201–2205|
|E|0.5|249856步|786432步|每任务seed2201–2205|

新增20次完整训练、80组checkpoint评测、4000回合与视频。完成后总计70次训练、280组评测、14000回合；14条件各3张曲线，共42张。每任务独立权重，不使用BC/VFE。冻结ResNet18、8维state、actor/critic和所有非clip参数、奖励、初态划分与原A完全一致；随机初始化hash逐seed配对。训练IDs0–29，评测IDs0–49各一次，最终成绩取固定终点，不按结果挑checkpoint或延长预算。

关抽屉四个checkpoint：61440/122880/184320/249856；开抽屉196608/393216/589824/786432。每checkpoint50次官方成功评测。rollout8×512、minibatch512、10epochs、lr0.0003不变。

使用145正常Conda`rl-report`与GPU4/5/6/7，不使用4090D。最多每卡3项、共12项并行，余下排队；沿用显存12GiB、主存32GiB、磁盘15GiB启动门槛。训练/评测实际sleep1800，每30分钟一次；传输sleep600。启动核验一次后等待，不每分钟检查。

新协议`configs/formal_midclip/`、输出`outputs/formal_midclip_v1/`、队列`.runtime/formal_midclip_v1/`。原ABC与ZD协议及结果保持不变。完成后逐项审计、跨组对照、更新Hub和论文；保留完整视频，固定展示seed2201、初态0/30和四checkpoint。视频与权重不进入Git。

启动：`python scripts/launch_formal.py --campaign formal_midclip_v1 --parallel-per-gpu 3 --gpus 4 5 6 7`。启动前运行`check_midclip.py`；工程合成fixture不是机器人实验结果。
