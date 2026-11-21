# 失败阶段诊断：仅工程验证

从已归档的固定模型回放计算，不新增环境动作或梯度更新。每组30个唯一seed／初态组合，重复回放仅用于一致性检查。

| 策略 | 模式 | 成功 | 无接触且未抬起 | 接触但未抬起 | 抬起但未成功 |
|---|---|---:|---:|---:|---:|
| Shared BC | deterministic | 13 | 5 | 1 | 11 |
| Long PPO + BC | deterministic | 13 | 1 | 2 | 14 |
| Long matched BC | deterministic | 13 | 7 | 2 | 8 |
| Shared BC | sampled | 6 | 12 | 0 | 12 |
| Long PPO + BC | sampled | 4 | 11 | 1 | 14 |
| Long matched BC | sampled | 4 | 12 | 1 | 13 |

“抬起”沿用超过2cm的定义；接触不等于稳定夹持，接触丢失不等于主动释放。上述阶段用于提出下一轮假设，不能单独证明奖励、视觉或探索的因果问题。目标距离也不等同于LIBERO原生成功判据。

![Failure stages](failure_stages.png)
