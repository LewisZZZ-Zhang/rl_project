# X01 · 开抽屉BC→PPO退化诊断

固定E06 checkpoint，每组50个官方初态各一次。没有训练、没有改变奖励或模型架构。随机采样组不能替换正常确定性基线结果。

| 权重 | state归一化 | 动作选择 | 成功数/50 |
|---|---|---|---|
| BC初始 | BC初始 | 确定性（复用已审计参考） | 43 |
| BC初始 | BC初始 | 随机std1 | 0 |
| BC初始 | BC初始 | 随机std0.1 | 13 |
| BC初始 | PPO 50,176步 | 确定性 | 0 |
| PPO 50,176步 | BC初始 | 确定性 | 1 |
| PPO 50,176步 | PPO 50,176步 | 确定性（复用已审计参考） | 0 |

动作噪声降低后，固定BC策略的随机成功率有所改善，但仍低于确定性结果。仅改变归一化统计量也能使相同BC权重的行为退化；将已更新的PPO权重换回初始归一化，只恢复1/50，说明不能只在评测时换回归一化来解决问题。这些证据支持下一轮分别测试降低初始std、训练中冻结归一化及其组合，不保证这些干预必然有效。

新评测共200条trace、12段固定初态视频；参考两组复用E06已审计结果。源模型/normalizer SHA未变，评估中统计量未更新，reset/action随机seed=7000+初态ID。官方成功即终止，horizon400。

[完整结果](result.json) · [协议](protocol.json) · [独立审计](artifact_audit.json) · [下一轮计划](../../BASE_MODEL_EXPLORATION_PLAN.md)

视频（每组保存初态30、31、32，以下为30）：

- [bc_std1_stochastic](../../../outputs/base_bc_regression_t3_v1/bc_std1_stochastic/state30.mp4)
- [bc_std01_stochastic](../../../outputs/base_bc_regression_t3_v1/bc_std01_stochastic/state30.mp4)
- [bc_weights_ppo_norm](../../../outputs/base_bc_regression_t3_v1/bc_weights_ppo_norm/state30.mp4)
- [ppo_weights_bc_norm](../../../outputs/base_bc_regression_t3_v1/ppo_weights_bc_norm/state30.mp4)
