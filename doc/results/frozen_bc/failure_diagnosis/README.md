# 失败阶段诊断

从已归档的固定模型回放计算，不新增环境动作或梯度更新。每组30个唯一seed／初态组合，重复回放仅用于一致性检查。

| 策略 | 模式 | 成功 | 无接触且未抬起 | 接触但未抬起 | 抬起但未成功 |
|---|---|---:|---:|---:|---:|
| SigLIP BC | deterministic | 15 | 2 | 1 | 12 |
| SigLIP PPO + BC | deterministic | 23 | 1 | 1 | 5 |
| SigLIP matched BC | deterministic | 17 | 3 | 2 | 8 |
| SigLIP BC | sampled | 5 | 8 | 1 | 16 |
| SigLIP PPO + BC | sampled | 23 | 1 | 1 | 5 |
| SigLIP matched BC | sampled | 12 | 2 | 1 | 15 |

“抬起”沿用超过2cm的定义；接触不等于稳定夹持，接触丢失不等于主动释放。上述阶段用于提出下一轮假设，不能单独证明奖励、视觉或探索的因果问题。目标距离也不等同于LIBERO原生成功判据。

![Failure stages](failure_stages.png)
