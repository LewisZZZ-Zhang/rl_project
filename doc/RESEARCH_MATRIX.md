# 任务难度 × 方法配置：5090 研究总览

横轴是本项目安排的任务推进顺序，纵轴是方法配置。方法可以增、删、替换模块；图中 `from` 标明直接对照，不表示所有方法不断叠加，也不代表跨任务迁移同一个策略。

![5090 任务与方法矩阵](results/research_matrix/matrix.png)

[下载单页 PDF](results/research_matrix/matrix.pdf) · [逐单元格数据与来源 SHA256](results/research_matrix/matrix.json) · [完整研究报告](REPORT.md)

每格展示最终原始起点验证的平均成功率、三个训练 seed 的成功率及每 seed 的 PPO 步数。绿色表示达到既定稳定门槛（均值至少 80%，最差 seed 至少 60%）；红色是已测试但未达到该门槛；灰色是未测试，不等同于失败；黄色表示尚无最终结果，不使用中途成绩填充。

本图是任务推进总览，当前覆盖 24个已完成配置、72次训练，不是全部98次 PPO 研究训练的流水账。同一配置有短、长预算时固定展示长预算；关抽屉为 200,704 步，纯八维放碗初探仅 51,200 步，方法17–19放碗为2,007,040步，其余已完成格为 1,003,520 步。不能把不同预算格直接解释成公平的单因素因果对照。87 维课程 A/B、4070 历史、工程教师脚本、较短重复预算及中途检查点不放进此图。原生成功判定按任务定义，塑形函数也因任务而异；各任务独立初始化训练。重复使用验证初态的结果属于探索性证据，不是新的独立测试集泛化结论。

方法 12 已完整归档，最终原始初态成功率为 0%/0%/0%；方法 13 视觉稀疏＋KL 也已完整归档，最终为 0%/0%/0%；删除塑形后尚未保留开抽屉能力。方法 14（BC 初始化后接续 PPO）已完整归档，PPO 最终为 0%/0%/0%；独立 BC-only 为 50%/20%/40%，该初始化成绩不替代矩阵中的最终 PPO 分数。该方法额外使用训练示范和监督更新，不能只凭相同 PPO 步数称为相同总成本。方法 15 复用方法 14 完全相同的 BC 初始化，只降低 PPO 学习率；完整归档的最终成功率仍为 0%/0%/0%。该方法不新增 BC 拟合，历史示范和监督成本仍单列。方法16在同一初始化上持续加入0.1系数BC，最终为70%/30%/60%，均值53.3%，未达到稳定门槛；匹配纯BC续训50%/20%/30%单独列在报告，不混入矩阵中的PPO分数。该方法额外的辅助BC批次和纯BC续训成本分别记录。方法17保持方法16的学习配置，仅加倍预算，最终90%/50%/60%，平均66.7%，仍未稳定通过；长匹配纯BC平均33.3%。重复前缀和全部监督曝光单列成本，不称为结构改进。教师辅助起点训练成功不进入原始起点主分数。更新命令为 `python scripts/build_research_matrix.py`，仅读取明确列出的服务器正式归档；图像和 PDF 均在 5090 生成，自动布局与文本/非空渲染检查通过，未做人工目视审阅。

## 每格来源

| 方法 | 任务 | 三个 seed 最终成功率 | 每 seed 步数 | 摘要 |
|---|---|---|---:|---|
| 1  State / sparse | Close drawer | 100% / 100% / 100% | 200,704 | [来源](results/native_5090_rebaseline/drawer_close_state/audit/summary.json) |
| 1  State / sparse | Close microwave | 100% / 100% / 100% | 1,003,520 | [来源](results/native_5090_rebaseline/microwave_state_long/audit/summary.json) |
| 1  State / sparse | Open drawer | 0% / 0% / 0% | 1,003,520 | [来源](results/native_5090_rebaseline/drawer_open_state_long/audit/summary.json) |
| 1  State / sparse | Place bowl | 0% / 0% / 0% | 51,200 | [来源](results/native_5090_rebaseline/bowl_state_pilot/audit/summary.json) |
| 2  State + CNN / sparse | Open drawer | 0% / 0% / 0% | 1,003,520 | [来源](results/native_5090_rebaseline/drawer_open_visual_sparse/audit/summary.json) |
| 3  State / shaping | Open drawer | 0% / 0% / 0% | 1,003,520 | [来源](results/native_5090_rebaseline/drawer_open_state_shaped/audit/summary.json) |
| 4  State + CNN / shaping | Open drawer | 0% / 0% / 0% | 1,003,520 | [来源](results/native_5090_rebaseline/drawer_open_visual_shaped/audit/summary.json) |
| 4  State + CNN / shaping | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/native_5090_rebaseline/bowl_visual_shaped_long/audit/summary.json) |
| 5  CNN + shaping + KL limit (from 4) | Open drawer | 80% / 100% / 100% | 1,003,520 | [来源](results/kl_drawer/final/audit/summary.json) |
| 5  CNN + shaping + KL limit (from 4) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/kl_bowl/long/audit/summary.json) |
| 6  Grasp/lift shaping (from 5) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/grasp_clearance/final/audit/summary.json) |
| 7  Frozen SigLIP, camera 84 (from 5) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/siglip/final/audit/summary.json) |
| 8  gSDE exploration (from 5) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/gsde/final/audit/summary.json) |
| 9  tanh gSDE actions (from 8) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/squashed_gsde/final/audit/summary.json) |
| 10  SigLIP, camera 224 (from 7) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/siglip_resolution/final/audit/summary.json) |
| 11  Grasp-pose shaping (from 6) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/grasp_pose/final/audit/summary.json) |
| 12  Prefix curriculum (from 11) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/curriculum/final/audit/summary.json) |
| 13  Sparse + KL (from 5) | Open drawer | 0% / 0% / 0% | 1,003,520 | [来源](results/sparse_kl_drawer/final/audit/summary.json) |
| 14  BC init + PPO (from 11) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/bc_initialization/final/audit/summary.json) |
| 15  Same BC, PPO lr 3e-5 (from 14) | Place bowl | 0% / 0% / 0% | 1,003,520 | [来源](results/bc_learning_rate/final/audit/summary.json) |
| 16  Same BC, PPO + BC loss (from 15) | Place bowl | 70% / 30% / 60% | 1,003,520 | [来源](results/aux_bc/final/audit/summary.json) |
| 17  Same method, double budget (from 16) | Place bowl | 90% / 50% / 60% | 2,007,040 | [来源](results/aux_bc_budget/final/audit/summary.json) |
| 18 Frozen SigLIP + new BC + PPO/BC (from 17) | Place bowl | 60% / 90% / 80% | 2,007,040 | [来源](results/frozen_bc/final/verification.json) |
| 19 Same frozen vision, sparse reward (from 18) | Place bowl | 60% / 80% / 90% | 2,007,040 | [来源](results/frozen_reward/final/verification.json) |

方法18平均76.7%，尚未稳定通过；本行对应完整视觉方案替换，不是单独分辨率消融。新增BC初始化、59,243个联合辅助批次及同曝光纯BC分别计账，BC-only与纯BC分数不混入PPO主成绩。

方法19复用同一BC初始化，只删除完整塑形；最终平均仍为76.7%，尚未稳定通过。确定性配对有5个仅塑形成功、5个仅稀疏成功，不能将相同均值解释为相同行为；匹配纯BC及采样模式诊断见报告。方法20预算对照尚未启动，不提前填入结果。
