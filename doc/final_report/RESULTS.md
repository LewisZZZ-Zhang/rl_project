# 正式结果：已完成

快照：2026-11-30T00:26:24.777534+00:00。30/30次完整训练与评测已完成，0次运行中。

每格是固定最终checkpoint在官方50初态上的成功数。每条件必须完成5个独立seed后才汇总mean±std；未完成不是0%。此前前期验证不计入此表。

| 条件 | clip | seed2201 | seed2202 | seed2203 | seed2204 | seed2205 | 5seed成功率 mean±std |
|---|---:|---:|---:|---:|---:|---:|---:|
| A-close | 0.1 | 50/50 | 48/50 | 44/50 | 47/50 | 46/50 | 94.0% ± 4.5pp |
| A-open | 0.1 | 47/50 | 49/50 | 33/50 | 50/50 | 50/50 | 91.6% ± 14.5pp |
| B-close | 0.2 | 48/50 | 50/50 | 50/50 | 41/50 | 50/50 | 95.6% ± 7.8pp |
| B-open | 0.2 | 49/50 | 32/50 | 49/50 | 0/50 | 47/50 | 70.8% ± 42.1pp |
| C-close | 0.3 | 48/50 | 44/50 | 49/50 | 50/50 | 44/50 | 94.0% ± 5.7pp |
| C-open | 0.3 | 2/50 | 50/50 | 31/50 | 50/50 | 44/50 | 70.8% ± 40.4pp |

## 已完成seed的训练/留出初态拆分

| 运行 | 全部 | 训练初态 | 留出初态 | 独立产物审计 |
|---|---:|---:|---:|---|
| A-close-seed2201 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/a_close_seed2201.json) |
| A-open-seed2201 | 47/50 | 28/30 | 19/20 | [通过](evidence/audits/a_open_seed2201.json) |
| B-close-seed2201 | 48/50 | 29/30 | 19/20 | [通过](evidence/audits/b_close_seed2201.json) |
| B-open-seed2201 | 49/50 | 29/30 | 20/20 | [通过](evidence/audits/b_open_seed2201.json) |
| C-close-seed2201 | 48/50 | 29/30 | 19/20 | [通过](evidence/audits/c_close_seed2201.json) |
| C-open-seed2201 | 2/50 | 2/30 | 0/20 | [通过](evidence/audits/c_open_seed2201.json) |
| B-close-seed2202 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/b_close_seed2202.json) |
| B-open-seed2202 | 32/50 | 19/30 | 13/20 | [通过](evidence/audits/b_open_seed2202.json) |
| C-close-seed2202 | 44/50 | 25/30 | 19/20 | [通过](evidence/audits/c_close_seed2202.json) |
| C-open-seed2202 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/c_open_seed2202.json) |
| A-close-seed2202 | 48/50 | 29/30 | 19/20 | [通过](evidence/audits/a_close_seed2202.json) |
| A-open-seed2202 | 49/50 | 30/30 | 19/20 | [通过](evidence/audits/a_open_seed2202.json) |
| C-close-seed2203 | 49/50 | 30/30 | 19/20 | [通过](evidence/audits/c_close_seed2203.json) |
| C-open-seed2203 | 31/50 | 17/30 | 14/20 | [通过](evidence/audits/c_open_seed2203.json) |
| A-close-seed2203 | 44/50 | 25/30 | 19/20 | [通过](evidence/audits/a_close_seed2203.json) |
| A-open-seed2203 | 33/50 | 20/30 | 13/20 | [通过](evidence/audits/a_open_seed2203.json) |
| B-close-seed2203 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/b_close_seed2203.json) |
| B-open-seed2203 | 49/50 | 29/30 | 20/20 | [通过](evidence/audits/b_open_seed2203.json) |
| A-close-seed2204 | 47/50 | 28/30 | 19/20 | [通过](evidence/audits/a_close_seed2204.json) |
| A-open-seed2204 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/a_open_seed2204.json) |
| B-close-seed2204 | 41/50 | 25/30 | 16/20 | [通过](evidence/audits/b_close_seed2204.json) |
| B-open-seed2204 | 0/50 | 0/30 | 0/20 | [通过](evidence/audits/b_open_seed2204.json) |
| C-close-seed2204 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/c_close_seed2204.json) |
| C-open-seed2204 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/c_open_seed2204.json) |
| B-close-seed2205 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/b_close_seed2205.json) |
| B-open-seed2205 | 47/50 | 28/30 | 19/20 | [通过](evidence/audits/b_open_seed2205.json) |
| C-close-seed2205 | 44/50 | 28/30 | 16/20 | [通过](evidence/audits/c_close_seed2205.json) |
| C-open-seed2205 | 44/50 | 28/30 | 16/20 | [通过](evidence/audits/c_open_seed2205.json) |
| A-close-seed2205 | 46/50 | 28/30 | 18/20 | [通过](evidence/audits/a_close_seed2205.json) |
| A-open-seed2205 | 50/50 | 30/30 | 20/20 | [通过](evidence/audits/a_open_seed2205.json) |

同任务A/B/C仅改变clip，采用同一套配对seed和预算。最终结果只取预定终点；其余3个checkpoint用于测试回报学习曲线。较差结果保留，不换seed、不因测试成绩延长训练。

标准差采用独立训练seed之间的样本标准差（ddof=1），不是50回合间的标准差，也不是置信区间。单seed差异不作为最终组间结论。

[冻结协议与执行说明](EXECUTION.md) · [18张图定义](FIGURES.md)
