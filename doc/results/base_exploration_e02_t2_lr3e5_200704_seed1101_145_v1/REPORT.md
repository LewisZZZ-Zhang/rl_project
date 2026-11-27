# E02 · T2 · 固定最终模型评测

官方50个初态各一次：**40/50 = 80%**。最终权重、trace、官方成功终止及50个视频帧数已核验；初始和中途检查点仍在完整50回合补评，暂不发布整条学习曲线。

随机初始化的视觉＋语言＋state8模型；标准PPO/GAE，原生稀疏成功奖励，无BC/VFE/手工塑形。seed1101，lr3e-5，PPO batch256，4环境，固定200,704步。执行版本 `9e5f0365b5f69f9015e7a91ba568be0a07e37edb`。

训练采样共有602个完整回合，其中147次成功；这是采样统计，不是独立评测。最终失败初态：`[3, 11, 13, 30, 32, 33, 34, 35, 37, 44]`。

[完整协议](protocol.json) · [逐回合结果](result.json) · [最终产物核验](final_artifact_audit.json)

下一步：与E05的BC初始化→纯PPO按相同最终预算和官方50回合比较；现有结果还未达到目标50/50。

| 初态 | 成功 | 步数 | 视频 |
|---|---|---|---|
| 0 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state0.mp4) |
| 1 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state1.mp4) |
| 2 | 是 | 111 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state2.mp4) |
| 3 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state3.mp4) |
| 4 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state4.mp4) |
| 5 | 是 | 51 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state5.mp4) |
| 6 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state6.mp4) |
| 7 | 是 | 37 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state7.mp4) |
| 8 | 是 | 48 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state8.mp4) |
| 9 | 是 | 117 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state9.mp4) |
| 10 | 是 | 53 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state10.mp4) |
| 11 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state11.mp4) |
| 12 | 是 | 47 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state12.mp4) |
| 13 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state13.mp4) |
| 14 | 是 | 84 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state14.mp4) |
| 15 | 是 | 62 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state15.mp4) |
| 16 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state16.mp4) |
| 17 | 是 | 30 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state17.mp4) |
| 18 | 是 | 35 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state18.mp4) |
| 19 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state19.mp4) |
| 20 | 是 | 47 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state20.mp4) |
| 21 | 是 | 33 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state21.mp4) |
| 22 | 是 | 41 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state22.mp4) |
| 23 | 是 | 53 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state23.mp4) |
| 24 | 是 | 73 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state24.mp4) |
| 25 | 是 | 38 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state25.mp4) |
| 26 | 是 | 39 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state26.mp4) |
| 27 | 是 | 36 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state27.mp4) |
| 28 | 是 | 39 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state28.mp4) |
| 29 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state29.mp4) |
| 30 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state30.mp4) |
| 31 | 是 | 40 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state31.mp4) |
| 32 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state32.mp4) |
| 33 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state33.mp4) |
| 34 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state34.mp4) |
| 35 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state35.mp4) |
| 36 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state36.mp4) |
| 37 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state37.mp4) |
| 38 | 是 | 28 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state38.mp4) |
| 39 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state39.mp4) |
| 40 | 是 | 54 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state40.mp4) |
| 41 | 是 | 50 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state41.mp4) |
| 42 | 是 | 33 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state42.mp4) |
| 43 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state43.mp4) |
| 44 | 否 | 400 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state44.mp4) |
| 45 | 是 | 35 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state45.mp4) |
| 46 | 是 | 37 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state46.mp4) |
| 47 | 是 | 34 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state47.mp4) |
| 48 | 是 | 29 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state48.mp4) |
| 49 | 是 | 32 | [播放](../../../outputs/base_exploration_e02_t2_lr3e5_200704_seed1101_145_v1/evaluation_official50/state49.mp4) |
