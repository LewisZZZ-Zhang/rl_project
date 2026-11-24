# 官方示范 BC 基线

放碗任务：官方45条训练示范、5584帧；统一冻结RL SigLIP-base16-224，两路视觉+8维机械臂state，7维delta动作。随机初始化原RL策略，不复用规则教师或历史RL模型。

固定seed901、10000次BC更新、batch256。最终模型在历史validation初态30..39固定250步，成功7/10（70%），失败31、33、37。没有按验证成绩选checkpoint，40..49未使用。

监督训练阶段8.62秒，使用已缓存的冻结视觉特征。训练动作MSE为0.000073，5条测试示范624帧MSE为0.031448；拟合差距较大，不能以训练误差代替闭环成功率。

PPO训练交互步数为0；2500步仅用于固定模型评估。state归一化只拟合训练5584帧。视觉编码器冻结，策略投影与actor训练，critic heads不变。

首次评估因RL环境没有av而退出，未产生轨迹；改用已有imageio后仅补跑评估，模型权重未改。10个完整视频保存在outputs，Git只记录小型报告。

| 初态 | 曾成功 | 最终成功 | 首次成功步数 |
|---|---|---|---|
| 30 | True | True | 94 |
| 31 | False | False | None |
| 32 | True | True | 113 |
| 33 | False | False | None |
| 34 | True | True | 119 |
| 35 | True | True | 110 |
| 36 | True | True | 118 |
| 37 | False | False | None |
| 38 | True | True | 102 |
| 39 | True | True | 104 |
