# 放碗任务：先训练线性进度 VFE

状态：5090 已恢复连接；batch 32 中断、未完成三轮。按用户要求从预训练权重重新训练 batch 64。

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
