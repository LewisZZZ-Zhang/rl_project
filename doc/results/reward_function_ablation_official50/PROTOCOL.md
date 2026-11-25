# PPO 奖励消融：官方成功终止与 50 次评估

2026-11-25，按用户要求重新训练。执行主机为 Shanghai HPC，使用 Slurm 分配的 agpu9 / RTX 3080 Ti，不再使用 nyush145。

## 对照

- A：PPO + 既有手工奖励（原生奖励 + 0.99 Phi(next) - Phi(current)；成功终止时下一势能置零，超时不置零）。
- B：PPO + 冻结 VFE 奖励 p(next) - p(current)，保留负值及真实终点预测。
- 同一初始策略、8维机器人状态、冻结 SigLIP 双相机 native224、7维动作；VFE 不重训。两个分支都使用原生成功终止信号。
- seed901，4个环境，各20,480步，PPO gamma1、GAE0.95、lr3e-5、batch256、n_steps256、n_epochs10、target_kl0.02；允许KL提前停止，因此实际优化次数可能不同。
- 初始化、归一化与首次更新前观察/动作轨迹必须相同；只比较整套奖励，不将差异单独归因于进度预测质量。

## 官方成功与评估

任务：LIBERO-90 的 KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet。

- 使用 LIBERO OffScreenRenderEnv 的原生 `step` 返回值 `done`，成功立即结束，不执行成功后的动作。
- 训练超时为 Gymnasium truncation，并按 SB3 的标准超时价值 bootstrap 处理；成功为 termination，不 bootstrap。
- 每回合恢复官方初态，先执行10个 `[0,0,0,0,0,0,-1]` 静置动作，再允许最多400个策略动作。
- 最终模型逐一评估官方初态0–49，共50次；环境seed7，每组相同顺序；固定最终模型，不依评估挑选checkpoint。
- 主指标仅为成功次数 / 50。不再使用“最终仍成功”作为第二项成功率。
- 记录失败、实际回合长度、终止原因及每条视频；每组50条最终录像，另外固定初态30–32保存中期录像，不挑选展示案例。
- 训练初态仍为0–29，因此官方50初态包含训练初态；不是独立留出集测试。此实验是单任务、单训练seed，不能代表整个LIBERO或显著性结论。

上述次数、静置动作、时限与成功终止参照 [OpenPI LIBERO evaluation](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py)。我们保留已有RL/VFE共同的native224图像流程，并非OpenPI的256渲染后resize流程；策略也不是pi0，没有复制其动作分块。

## 正式 Conda 环境

- Conda 管理器：`/scratch/tz2668/miniconda3`。
- `rl-ppo-shhpc`：独立Python3.10环境，PPO/LIBERO/SigLIP依赖从官方包重新安装。
- `vfe-shhpc`：独立Python3.10环境，冻结VFE推理所需依赖从官方包重新安装。
- 不使用conda-pack归档、环境目录复制、venv继承或环境clone。先下载官方软件包，再在计算节点离线安装。
- VFE源码由 `PYTHONPATH=third_party/IC-VFE/src` 明确加载，未改写上游训练依赖清单；第三方代码及项目版本用Git记录。
- 环境规格、安装后pip锁定清单和Conda explicit清单保存于 `environments/`；GPU门禁通过后删除旧基础环境、两个venv及迁移环境压缩包。
- 使用 `scripts/with_shanghai_hpc_conda.sh` 激活环境并保留Slurm GPU映射。VFE子进程必须显式使用 `RL_VFE_PYTHON`，不再硬编码临时目录。

## 执行顺序

1. 新环境安装、pip check、CUDA/渲染/真实成功终止/超时/在线离线VFE一致性检查。
2. 两个16步工程训练，验证初始化与首次轨迹一致。
3. 删除旧环境，确认新环境不依赖旧路径，再提交正式训练。
4. 确认真正采样开始后，训练等待使用 `sleep1800`（30分钟），不在等待期间反复查询。用户主动询问可立即检查。
5. 完成后检查50次结果与全部视频，更新报告和Experiment Hub，再分析下一轮。下载/传输等待按10分钟检查。

旧固定250步、不因成功停止的结果保留为历史协议，不作为这次重跑结果。

## 待探索：Actor/Critic容量

现有主线尚无系统容量消融。先完成本轮官方成功与50次评估对照，再固定奖励、视觉和交互预算，对比Actor/Critic各自的[64,64]、[128,128]、[256,256]。若扩容有效，再分离只扩Actor和只扩Critic。正式结论需多个训练seed及每模型50次评估。

当前264维输入下两个MLP加动作log_std分别约42,767、101,903、269,327个参数，不含视觉投影与冻结SigLIP。Actor扩容无法直接加载原64宽度权重；应使用相同示范数据和监督更新预算初始化各容量，并单列初始化后与PPO后的成功率，不将初始化差异冒充RL增益。
