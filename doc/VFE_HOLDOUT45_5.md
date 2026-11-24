# VFE：45条训练 / 5条留出测试

用户要求：重新初始化，45条训练，5条测试，3个epoch，最后在 Experiment Hub
展示5条测试示范的GT与预测进度图。本次不恢复暂停的长期自动研究。

划分按完整示范，split seed=20261124。测试：demo_6、demo_9、demo_26、
demo_45、demo_47；其余45条训练。训练5584帧，测试624帧，集合完全不重叠。
标签逐示范计算 t/(L-1)；这是 Linear Annotation，不是人工语义完成度。

初始化为原始 Google SigLIP/Gemma 权重与随机 VFE 连接层/输出头，seed901；
不加载已有全50条 VFE checkpoint。沿用当前双视角+八维自身状态、
冻结SigLIP、FP32可训练参数/BF16前向、Gaussian soft CE + Huber，
lr1e-5、batch64。每轮88次更新，三轮264次，最后批次16帧不填充；
正式训练曝光16752帧。短预检只使用训练集，预检权重丢弃后正式重新初始化。

固定最终第3轮后评估五条测试示范，未用测试集早停或选择checkpoint。
原始帧序号作横轴，进度0–1作纵轴，原始预测不平滑、不按测试范围重标定。
每条保存PNG、MAE、RMSE，另外保存全624帧加权指标及逐示范平均MAE。

需要披露：此前全50条探索使用过这些示范。它们对本轮训练留出，
但不是整个研究过程从未使用过的终局测试。测试分数不是机器人成功率。

训练入口：python3 scripts/run_vfe_holdout45_5.py
正式输出：outputs/vfe_bowl_holdout45_5_bs64_3ep_seed901/
最终测试：该目录的test/；模型仅保存在5090的checkpoints/latest.pt。
报告归档：doc/results/vfe_bowl_holdout45_5/
Hub入口：http://127.0.0.1:8765/experiments/rl/vfe_bowl_holdout45_5.html

状态：已完成全新45/5划分训练与最终测试，并已同步至本机Experiment Hub。
Hub专用页面展示全部五张GT/预测图、逐示范误差、划分与原始数据；旧M1–M20条目保持不变。
训练启动确认后等待1800秒再检查，不进行每分钟轮询。

## 最终结果

最终测试覆盖全部5条、624帧，MAE=0.092202，RMSE=0.111976。
三轮训练耗时 14.29 分钟，末轮固定最终checkpoint，无测试集选优。

[五条测试结果与逐条误差](results/vfe_bowl_holdout45_5/REPORT.md) · [划分清单](results/vfe_bowl_holdout45_5/split_manifest.json) · [核验记录](results/vfe_bowl_holdout45_5/verification.json)。
