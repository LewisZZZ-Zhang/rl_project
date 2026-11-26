# M30：PPO的MLP容量对照

| 模型 | 官方成功 |
|---|---:|
| baseline_bc | 45/50 |
| capacity_bc | 49/50 |
| capacity_ppo | 13/50 |
| baseline_ppo | 46/50 |

同一放碗任务、单训练seed；官方50初态含训练初态。BC分别按相同数据与监督预算拟合，初始化模型不同，不能把全部最终差异解释为RL收益。
