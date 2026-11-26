# 视觉＋语言＋状态的 PPO 候选架构

本轮范围：实现用户确认的架构，完成输入输出、梯度、冻结权重、padding与保存加载检查。没有启动BC、PPO训练或LIBERO评估，不产生成功率，也不将候选标成已选定的最终主模型。

## 已实现结构

```text
agentview RGB224 ─ 冻结SigLIP ─ 196×768 ─┐
                                      ├─ 共享Linear768→256 ─ 392×256 ─┐
wrist RGB224 ──── 冻结SigLIP ─ 196×768 ─┘                            │
instruction ─ 冻结SigLIP文本塔 ─ 21×768 ─ Linear768→256 ─ 21×256 ─────┤
robot state8 ─ Linear8→128 ─ GELU ─ Linear128→256 ─ 1×256 ──────────┘
                                  ↓ 按视觉、语言、状态顺序拼接
                              414×256 token序列
                                  ↓
                  2层Pre-LN Transformer，4头，FFN1024
                                  ↓
                    最后状态token（索引413）＋LayerNorm
                                  ↓ 256维
                    ┌─────────────┴─────────────┐
             Actor 256→256→256→7         Critic 256→256→256→1
              两层Tanh＋7个log_std          两层Tanh＋标量V(o)
```

视觉位置embedding在两相机间共享，另有相机和三模态embedding。语言在冻结文本塔中已经编码位置，不再增加融合层语言位置参数。语言原始有效长度包括EOS，融合位置容量固定21，短指令右侧padding；文本塔仍按原有64位置输入编码。EOS与PAD同ID，使用原始长度生成融合mask。超过21的指令明确报错，不截断。

视觉＋语言前缀内双向attention；前缀不读取状态；状态读取所有有效前缀及自身。所有层都屏蔽语言padding key/value。没有逐token的下三角causal mask，也没有π0的动作token或flow matching。

使用标准SB3 `MultiInputPolicy`：Actor与Critic共享同一个融合网络，两个损失均反向更新其投影、Attention和FFN。预训练视觉/文本编码器均冻结，并位于PPO优化器外。动作分布为对角高斯；环境执行时裁剪到[-1,1]，不是tanh-squashed分布。`Actor=7`指末端位姿增量6＋夹爪1，不是7个关节角。

## 参数量

| 模块 | 参数量 |
|---|---:|
| 视觉投影 | 0.196864M |
| 语言投影 | 0.196864M |
| 状态投影 | 0.034176M |
| 位置、相机、模态embedding | 0.051456M |
| 两层融合Transformer | 1.579520M |
| 最后LayerNorm | 0.000512M |
| Actor含log_std | 0.133390M |
| Critic | 0.131841M |
| **可训练合计** | **2.324623M** |
| 冻结视觉塔 | 92.884224M |
| 冻结文本塔 | 110.271744M |
| **已加载模型合计** | **205.480591M（约0.205B）** |

两路相机共享同一套视觉权重。两个完整SigLIP塔中仍包含本次读出不使用的pooling/head；若移除这些模块，总参数约197.803M。未加载完整对比学习模型的logit_scale/logit_bias两个标量，所以比直接统计整个权重文件少2个参数。

## 代码与使用

- `src/rl_project/multimodal_policy.py`：融合层、观察空间、标准PPO配置、参数统计。
- `src/rl_project/multimodal_encoder.py`：冻结真实SigLIP、指令缓存、统一相机编码和VecEnv终态处理；不导入VFE。
- `scripts/check_multimodal_architecture.py`：不收集环境转移、不执行优化器更新的可复现工程检查。
- `tests/test_multimodal_architecture.py`：梯度路径、有效EOS/padding、checkpointing一致性、成功/超时终态适配检查。

实际训练接入方式：

```python
from stable_baselines3 import PPO
from rl_project.multimodal_policy import policy_kwargs
from rl_project.multimodal_encoder import FrozenMultimodalEncoder, MultimodalVecObservations

# native_vec_env须先提供原生奖励、正确成功终止和归一化state8；
# instructions每个环境一个固定官方任务instruction。
encoder = FrozenMultimodalEncoder(model_directory, tokenizer_directory,
                                 device="cuda", precision="bfloat16")
env = MultimodalVecObservations(native_vec_env, encoder, instructions)
model = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs(), device="cuda")
# 本轮不调用model.learn；正式预算/超参数需在实验登记后传入。
```

`ArchitectureSpaceEnv`仅供构建/保存检查使用，reset/step会明确报错，不能拿它训练。适配器不生成奖励，原样传递底层reward、done以及超时信息；底层实际LIBERO原生奖励环境仍须单独接好并验证，不能直接复用历史返回零奖励的VFE环境。

## 验证范围

本地正式Conda环境`/home/lewis/miniconda3/envs/rl-ppo`，CPU检查命令：

```bash
PYTHONPATH=src python scripts/check_multimodal_architecture.py \
  --output outputs/multimodal_architecture_build_v1
PYTHONPATH=src python -m unittest discover -s tests -p test_multimodal_architecture.py -v
```

本地5项检查通过。工程样本batch=2；分别仅对Actor loss和Critic loss求梯度，检查两路均到达所有投影和两层Attention；随机改变padding后输出逐元素相同；四种输入改变均会影响融合表示；保存/加载后均值与价值逐元素相同。测试有效EOS收到梯度、padding无梯度，激活checkpointing与直接计算梯度一致，以及终态帧/固定任务指令配对正确。

GPU真实权重验证在上海HPC已有分配5392495/agpu9、正式Conda `/scratch/tz2668/envs/rl-ppo-shhpc` 中执行；结果见本目录`multimodal_architecture_checks/`。加载实际冻结视觉和文本塔，并检查全部LIBERO40指令。相机工程输入为合成原生224图像，不冒充LIBERO rollout。没有运行生产batch的吞吐或显存测试，也没有声称任务成功。

未训练工程checkpoint在各机器`outputs/multimodal_architecture_build_v1/architecture_untrained.zip`，不提交Git。只有紧凑验证JSON和源码进入版本管理。正式实验、50回合评估、视频与成功率仍未开始。
