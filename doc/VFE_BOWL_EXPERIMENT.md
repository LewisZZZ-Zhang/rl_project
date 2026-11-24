# 放碗任务：先训练线性进度 VFE

状态：已完成 BF16 三轮、FP32 三轮与 FP32 六轮预算对照。训练集 MAE 依次为 0.2371、0.1555、0.1121；连续进度损失配置已实现并验证；准备按三轮固定预算运行。

本轮只做 `place_bowl`：将黑碗放入已经打开的顶层抽屉。使用官方 LIBERO90
50 条示范，共 6,208 帧，全部用于训练，不留出验证集。标签逐条轨迹计算
`v_t=-1+t/(L-1)`；展示进度为 `p=1+E[v]`。这是时间进度弱监督，不是成功概率。

VFE 基于 `paper-cleanup` 分出的 `rl-learned-reward` 分支，沿用 RECAP 配置：
冻结 SigLIP So400M patch14-384，训练 Gemma3-270M 与连接层/201 档输出头；
无 context，双视角加八维本体状态。输入顺序为 agentview、wrist；本体状态为
EEF 世界坐标 xyz、axis-angle xyz、两指 qpos。没有动作、物体真值或时间步输入。

图像使用官方原始 128×128 RGB、OpenGL 方向，不翻转，不重渲染，由同一个
HF processor resize 到 384；以后接 PPO 时也必须 render 128 再走同样处理。
本轮不启动 PPO，也不修改已有 RL 奖励。

训练参数：batch 64、3 个完整 epoch、每 epoch 无放回访问全部帧、seed 901、
lr 1e-5、weight decay 1e-4、gradient clip 1、BF16、gradient checkpointing。
预计 97 updates/epoch，合计 291 updates / 18,624 frame exposures。
先独立做 8 次更新预检并验证 checkpoint 可重新加载，正式训练重新初始化。

环境 `.runtime/envs/vfe-recap-5090` 为独立 Python 包覆盖层，复用底层 Conda
的 PyTorch 2.7.1+cu128 / torchvision 0.22.1+cu128，不改 PPO 环境。
与上游清理版本的精确依赖有三项已知差异：torch、torchvision、numpy 1.26.4。
因此 `pip check` 的上游精确版本声明会报告这三项；以实际 CUDA 导入、数据
测试和 GPU 训练预检验证兼容性，不声称与历史训练环境完全一致。

5090 上的入口与产物：

- 工作流：`python3 scripts/run_libero_vfe_workflow.py --batch-size 64`
- 完整协议：`third_party/IC-VFE/LIBERO_RECAP.md`
- 数据配置：`third_party/IC-VFE/configs/libero_bowl_data.json`
- 模型配置：`third_party/IC-VFE/configs/libero_bowl_recap.json`
- 状态与日志：`outputs/vfe_recap_bowl/preparation/`
- 正式结果：`outputs/vfe_bowl_recap_bs64_3ep_seed901/`
- 权重：该结果目录下 `checkpoints/latest.pt`，每 epoch 原子替换。
- 拟合：`fit/metrics.json`、`fit/predictions.csv`、`fit/progress_curves.png`。

报告只能将这 50 条示范的 MAE、曲线称为训练集拟合，不能称为 held-out
泛化或机器人成功率。后续需用独立 rollout，尤其失败、停滞、回退轨迹检查
VFE 行为，然后再讨论接 PPO。不会用同一个 VFE 分数作为最终成功判据。

训练启动后使用 `sleep 1800`，结束后检查一次；运行中不每分钟检查。
下载等待间隔为 600 秒。数据、模型和视频保留在 5090 本地，不提交 Git。

## Batch size 调整记录

用户要求改用 batch 32。原 batch 4 正式运行主动中断、保留日志，不能计为
完成的三轮结果。batch 16/32 分别做独立 20-update 吞吐预检，忽略前 5 次
更新的启动开销：

| Batch | 帧/秒 | 峰值 allocated GB | reserved GB |
|---|---:|---:|---:|
| 16 | 20.53 | 5.93 | 7.21 |
| 32 | 21.70 | 8.42 | 10.05 |

原 batch 4 稳态约 17.8 帧/秒、峰值 allocated 4.57 GB。以上是短时吞吐测量，
不是模型质量对照。batch 32 的正式运行重新初始化，lr 保持 1e-5、总数据
曝光保持 18,624 帧，更新次数由 4,656 降至 582。

## 5090 恢复与 batch 64

2026-11-24 恢复连接后，batch 32 已无训练进程；最后记录 global step 200，
只完成第 1 个 epoch，检查点为 step 194。主机启动时间为当日 15:36:59，
保留所有 batch 32 日志和检查点，不将其称为完成的三轮对照。

按用户要求单独运行 batch 64，保持三轮、lr 1e-5 和 seed 901。修复工作流
中未向训练命令传入 batch 参数、正式输出名和完成检查沿用 4656 步的问题；
新增 batch 32/64 工作流回归测试。预检校验训练实际使用的 global batch。
日志分目录保存到 `outputs/vfe_recap_bowl/preparation/bs64/`。

## Batch 64 三轮结果与下一步（2026-11-24）

正式训练 15:44 启动，三轮累计 887.06 秒（14.78 分钟），各轮 97 updates，
最终 step 291，18,624 次帧曝光。拟合评估覆盖全部 50 条、6,208 帧。
冻结视觉，峰值 allocated 13.42 GB，reserved 15.41 GB；约 21.2 帧/秒。

| 指标 | 结果 |
|---|---:|
| 训练集 MAE | 0.23706 |
| 训练集 RMSE | 0.27201 |
| 常数 0.5 预测的 MAE | 0.25202 |
| 全部预测范围 | 0.4444–0.5434 |
| 平均首帧 / 末帧预测 | 0.4651 / 0.5265 |
| 与线性标签的 Pearson 相关 | 0.8222 |
| 相邻预测下降比例（逐 demo 平均） | 48.66% |

存在粗略时间相关性，但幅度严重收缩，局部相邻帧也不稳定，不能把相关系数
当成可用 RL 奖励的证据。以上全部是训练集拟合，不是独立成功率。
[曲线](results/vfe_bowl/bs64_hard_ce/progress_curves.png)、
[指标](results/vfe_bowl/bs64_hard_ce/metrics.json)、
[参数审计](results/vfe_bowl/bs64_hard_ce/optimization_audit.json)和
[三轮覆盖](results/vfe_bowl/bs64_hard_ce/epoch_coverage.json)已归档。

审计发现 Gemma 可训练权重和 Adam 一二阶矩使用 BF16；抽查第 0、17 层
多数矩阵只有约 8–21% 元素相对初始化发生变化，多数归一化权重完全未变。
这提示小学习率更新可能被 BF16 舍入，但不能仅凭该现象确定欠拟合原因。

下一轮只改变优化精度模式：可训练参数及 Adam 状态存 FP32，前向使用
BF16 autocast，损失计算 FP32；冻结 SigLIP 仍为 BF16。从同样的已量化
预训练值重新初始化，保持 seed 901、batch 64、三轮、lr 1e-5、hard CE、
201 bins、原始图像处理、所有 50 条示范与帧顺序不变。此实验不同时改
学习目标或训练预算。训练和离线评估共享精度工具，配置写入检查点。

运行入口增加 --fp32-trainable-parameters，结果目录为
outputs/vfe_bowl_recap_bs64_3ep_seed901_fp32amp/。基线检查点保留。
若该对照仍无法拟合，再分别考虑更新预算、学习率和连续进度损失；
不把未运行的候选写成已验证结论。本轮不启动 PPO。

基线可视化视频保留在5090的 outputs/vfe_bowl_recap_bs64_3ep_seed901/demo_videos/，包括 demo_0、demo_25、demo_49。它们是官方训练示范上的预测叠加，不是策略 rollout；仅展示时垂直翻转 OpenGL 图像，模型输入不变。视频不提交 Git，可用 scripts/render_vfe_demo_progress.py 重建。

## 精度对照结果与预算实验

两版均 batch 64、seed 901、50 条示范、3 epoch / 291 updates；单种子诊断。

| 模式 | 训练集 MAE | RMSE | 训练分钟 | 峰值 allocated GB |
|---|---:|---:|---:|---:|
| BF16 权重及 Adam 状态 | 0.23706 | 0.27201 | 14.78 | 13.42 |
| FP32 可训练参数及 Adam，BF16 前向 | 0.15553 | 0.17931 | 15.86 | 17.42 |

MAE 相对改善约 34.4%；这支持优化精度模式影响拟合，但不能将改善完全归因于
某一种舍入机制，也不代表泛化。新增模式同时使用 autocast，属于一个整体
优化精度模式对照。评估已验证所有优化器一二阶矩为 FP32；所有 6,208 帧均覆盖。

[精度对照曲线](results/vfe_bowl/bs64_fp32amp_3ep/progress_curves.png)、
[完整指标](results/vfe_bowl/bs64_fp32amp_3ep/metrics.json)、
[预测分布](results/vfe_bowl/bs64_fp32amp_3ep/prediction_summary.json)已归档。

下一轮预先固定总训练预算 6 epochs：从 FP32 三轮最终检查点恢复同一
优化器与 RNG，新增 3 epochs / 291 updates / 18,624 帧曝光，累计
582 updates / 37,248 帧曝光。保持 loss、lr、batch、数据、视觉预处理和
精度模式不变。这是同一训练轨迹的预算检查点，不是独立随机种子。
三轮原检查点保留，六轮输出另存；不挑中间最好分数。

## 六轮预算结果（2026-11-24）

恢复验证通过：新日志从 epoch 4 / global step 291 开始，epoch 4/5/6
依次结束于 global step 388/485/582。新增三轮耗时 947.27 秒（15.79 分钟），
原三轮结果和检查点未覆盖，新增 18,624 帧曝光，总计 37,248。

| 固定配置：batch 64，seed 901，hard CE | 训练集 MAE | RMSE |
|---|---:|---:|
| BF16 参数与 Adam，3 epochs | 0.23706 | 0.27201 |
| FP32 参数与 Adam + BF16 前向，3 epochs | 0.15553 | 0.17931 |
| 同一 FP32 训练轨迹延续至 6 epochs | 0.11210 | 0.12753 |

相比 FP32 三轮，MAE 再改善约 27.9%。这说明增加训练预算仍有帮助；
当前尚不能把问题完全归为奖励、视觉或标签定义。单种子、全训练集拟合，
没有 held-out 准确率或机器人成功率，也没有启动 PPO。

![三版训练集进度拟合](results/vfe_bowl/precision_budget_comparison.png)

[六轮指标](results/vfe_bowl/bs64_fp32amp_6ep/metrics.json)、
[续训来源与 SHA256](results/vfe_bowl/bs64_fp32amp_6ep/provenance.json)、
[覆盖记录](results/vfe_bowl/bs64_fp32amp_6ep/epoch_coverage.json)已归档。
六轮视频位于5090 outputs/vfe_bowl_recap_bs64_6ep_seed901_fp32amp/demo_videos/；
三版都保存相同的 demo_0、demo_25、demo_49，便于比较。均为训练示范，
不是模型控制机械臂的 rollout，显示翻转不影响模型预处理。

下一项候选是既有 gaussian_soft_ce_huber 目标：对时间进度做高斯软标签
并约束期望进度（sigma=0.01、Huber beta=0.02、weight=1）。计划从相同
预训练初始化跑 FP32/batch64/3 epochs，与 FP32 hard-CE 三轮对照；
不把六轮与三轮差异混称损失改进。该项尚未实现配置或启动。

## 连续进度损失：启动前配置核对

已实现独立 preset recap_style_libero_2cam_progress_loss。解析后的模型配置
与三轮 FP32 hard-CE 对照只有 loss_type 不同，context 配置完全一致。
既有 soft_label_sigma=0.01、huber_beta=0.02、huber_weight=1 在新目标中启用：

L = -sum_k q_k(v) log p_k + smooth_l1(sum_k p_k*b_k, v; beta=0.02)

q 是围绕同一个连续线性标签 v 的离散高斯分布，b 为原来的 201 个 bin。
数据标签和输入不变，输出仍取分布期望；没有添加任务几何规则。
这是一项组合损失对照，不能单独归因于标签平滑或 Huber。
从同样预训练权重和 seed 901 重新初始化，不延续六轮 checkpoint。
batch64、FP32优化/BF16前向、lr1e-5、3epochs、291updates固定。

入口：python3 scripts/run_libero_vfe_workflow.py --batch-size 64
--fp32-trainable-parameters --progress-loss
输出：outputs/vfe_bowl_recap_bs64_3ep_seed901_fp32amp_softce_huber/
预检将核对实际 loss_type、batch 和精度，再启动正式训练。
