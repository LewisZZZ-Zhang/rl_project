# 前期验证：每组奖励图与两张PPO合理性检查图

九组实验各3张，共27张。绘图只读取现有日志，没有重新训练或补做评测。每组n=1，不绘制跨seed均值±标准差，也不将回合差异冒充seed间不确定性。

## 坐标与统计口径

| 图 | 横轴 | 纵轴 | 统计口径 |
|---|---|---|---|
| 奖励 | 累计环境交互步数（图中千步） | 平均未折扣回合累计奖励 | 训练回报：按结束步数落在(left,right]内的回合取平均，每16,384步一段，末段可更短；评测：实际checkpoint的30回合平均 |
| Approximate KL | 对应优化更新使用的累计环境步数 | 无量纲近似KL | SB3 2.4.1最后执行epoch内各minibatch估计的均值；每次minibatch更新之前测量，不是整轮最终策略的重新测量 |
| Clip fraction | 同上 | 动作概率比超出[0.8,1.2]的比例，显示为% | 每轮所有epoch/minibatch的均值；不等于对应样本梯度归零比例 |

训练动作包含随机探索，评测使用确定性动作，两条曲线的采样方式不同。A组奖励包含接近把手塑形；不同c或不同奖励结构不能直接按回报高低排名。

KL使用相同纵轴范围，clip fraction统一0–100%；原始优化诊断不平滑。训练回报只有分箱聚合，不另做平滑或外推。空区间保留缺失；评测只显示实际点。PV02有3个评测点，PV05有4个，其余每组只有终点1个，无法从这些数据画出完整的中途评测曲线。

## 日志对齐与PV02恢复

核对实际安装的SB3源码：OnPolicyAlgorithm.learn先采样、写日志，再执行PPO.train。因此日志行的train/*来自前一次更新，横轴需减去一个rollout（4096步）。绘图器另外用train/n_updates÷n_epochs×rollout_size独立核对该对齐。最终一次优化没有后续日志写出，不补造末点：关任务诊断止于245,760步，开任务止于782,336步。

PV02原运行只采用截至196,608步的保留分支，再拼接恢复运行大于196,608步的记录；原分支之后未保留的1,734条回合记录被排除。恢复边界用竖线标注，两个训练段分别绘制；模拟器/RNG重建这一限制仍然存在。

源日志SHA256、每图样本数量与源码指纹见[绘图清单](evidence/diagnostics/manifest.json)。生成脚本：scripts/plot_preliminary_diagnostics.py。

[下载全部PNG、PDF与绘图数据](../../outputs/preliminary_diagnostics.zip)

## 图表索引

| 实验 | 训练分箱数 | 实际评测点 | PPO诊断点 |
|---|---:|---:|---:|
| PV01 | 16 | 1 | 60 |
| PV02 | 16 | 3 | 60 |
| PV03 | 16 | 1 | 60 |
| PV04 | 48 | 1 | 191 |
| PV05 | 48 | 4 | 191 |
| PV06 | 48 | 1 | 191 |
| PV04A | 48 | 1 | 191 |
| PV05A | 48 | 1 | 191 |
| PV06A | 48 | 1 | 191 |

## PV01 · 关抽屉

时间惩罚c=0.0001，实际评测点1个。

### 训练与评测奖励

![PV01 训练与评测奖励](figures/diagnostics/PV01/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV01/reward.pdf) · [绘图CSV](evidence/diagnostics/PV01/training_return.csv)

### Approximate KL

![PV01 Approximate KL](figures/diagnostics/PV01/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV01/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV01/optimizer_diagnostics.csv)

### Clip fraction

![PV01 Clip fraction](figures/diagnostics/PV01/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV01/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV01/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV01/evaluation_return.csv)

## PV02 · 关抽屉

时间惩罚c=0.001，实际评测点3个。

### 训练与评测奖励

![PV02 训练与评测奖励](figures/diagnostics/PV02/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV02/reward.pdf) · [绘图CSV](evidence/diagnostics/PV02/training_return.csv)

### Approximate KL

![PV02 Approximate KL](figures/diagnostics/PV02/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV02/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV02/optimizer_diagnostics.csv)

### Clip fraction

![PV02 Clip fraction](figures/diagnostics/PV02/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV02/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV02/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV02/evaluation_return.csv)

## PV03 · 关抽屉

时间惩罚c=0.003，实际评测点1个。

### 训练与评测奖励

![PV03 训练与评测奖励](figures/diagnostics/PV03/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV03/reward.pdf) · [绘图CSV](evidence/diagnostics/PV03/training_return.csv)

### Approximate KL

![PV03 Approximate KL](figures/diagnostics/PV03/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV03/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV03/optimizer_diagnostics.csv)

### Clip fraction

![PV03 Clip fraction](figures/diagnostics/PV03/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV03/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV03/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV03/evaluation_return.csv)

## PV04 · 开抽屉

时间惩罚c=0.0001，实际评测点1个。

### 训练与评测奖励

![PV04 训练与评测奖励](figures/diagnostics/PV04/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV04/reward.pdf) · [绘图CSV](evidence/diagnostics/PV04/training_return.csv)

### Approximate KL

![PV04 Approximate KL](figures/diagnostics/PV04/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV04/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV04/optimizer_diagnostics.csv)

### Clip fraction

![PV04 Clip fraction](figures/diagnostics/PV04/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV04/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV04/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV04/evaluation_return.csv)

## PV05 · 开抽屉

时间惩罚c=0.001，实际评测点4个。

### 训练与评测奖励

![PV05 训练与评测奖励](figures/diagnostics/PV05/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV05/reward.pdf) · [绘图CSV](evidence/diagnostics/PV05/training_return.csv)

### Approximate KL

![PV05 Approximate KL](figures/diagnostics/PV05/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV05/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV05/optimizer_diagnostics.csv)

### Clip fraction

![PV05 Clip fraction](figures/diagnostics/PV05/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV05/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV05/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV05/evaluation_return.csv)

## PV06 · 开抽屉

时间惩罚c=0.003，实际评测点1个。

### 训练与评测奖励

![PV06 训练与评测奖励](figures/diagnostics/PV06/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV06/reward.pdf) · [绘图CSV](evidence/diagnostics/PV06/training_return.csv)

### Approximate KL

![PV06 Approximate KL](figures/diagnostics/PV06/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV06/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV06/optimizer_diagnostics.csv)

### Clip fraction

![PV06 Clip fraction](figures/diagnostics/PV06/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV06/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV06/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV06/evaluation_return.csv)

## PV04A · 开抽屉

时间惩罚c=0.0001，实际评测点1个。

### 训练与评测奖励

![PV04A 训练与评测奖励](figures/diagnostics/PV04A/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV04A/reward.pdf) · [绘图CSV](evidence/diagnostics/PV04A/training_return.csv)

### Approximate KL

![PV04A Approximate KL](figures/diagnostics/PV04A/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV04A/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV04A/optimizer_diagnostics.csv)

### Clip fraction

![PV04A Clip fraction](figures/diagnostics/PV04A/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV04A/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV04A/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV04A/evaluation_return.csv)

## PV05A · 开抽屉

时间惩罚c=0.001，实际评测点1个。

### 训练与评测奖励

![PV05A 训练与评测奖励](figures/diagnostics/PV05A/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV05A/reward.pdf) · [绘图CSV](evidence/diagnostics/PV05A/training_return.csv)

### Approximate KL

![PV05A Approximate KL](figures/diagnostics/PV05A/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV05A/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV05A/optimizer_diagnostics.csv)

### Clip fraction

![PV05A Clip fraction](figures/diagnostics/PV05A/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV05A/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV05A/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV05A/evaluation_return.csv)

## PV06A · 开抽屉

时间惩罚c=0.003，实际评测点1个。

### 训练与评测奖励

![PV06A 训练与评测奖励](figures/diagnostics/PV06A/reward.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV06A/reward.pdf) · [绘图CSV](evidence/diagnostics/PV06A/training_return.csv)

### Approximate KL

![PV06A Approximate KL](figures/diagnostics/PV06A/approx_kl.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV06A/approx_kl.pdf) · [绘图CSV](evidence/diagnostics/PV06A/optimizer_diagnostics.csv)

### Clip fraction

![PV06A Clip fraction](figures/diagnostics/PV06A/clip_fraction.png)

[矢量PDF](../../outputs/preliminary_diagnostics/PV06A/clip_fraction.pdf) · [绘图CSV](evidence/diagnostics/PV06A/optimizer_diagnostics.csv)

[评测回报CSV](evidence/diagnostics/PV06A/evaluation_return.csv)
