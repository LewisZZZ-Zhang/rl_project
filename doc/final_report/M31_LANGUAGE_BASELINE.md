# M31加入语言：最终报告基准候选

2026-11-27更新：本架构已确定为后续最终报告实验的工作基准；任务集合更新为关抽屉、关微波炉、开抽屉、碗放盘子。原放碗进抽屉移至第五项扩展。以[下一步计划](NEXT_STEPS.md)为准；训练未启动，任务效果尚未验证。

2026-11-26，用户确认：最终主模型必须带语言输入；基准使用PPO自身的Actor、Critic和GAE，奖励由LIBERO原生环境提供，完全不使用VFE。本文件是代码与官方文档核对后的具体方案，本轮已实现架构并做工程检查，尚未启动实验训练，不把候选写成已验证有效的最终模型。

## 已核实的资产与接口

现有google/siglip-base-patch16-224固定revision为7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed。读取现有safetensors文件头确认同时存在视觉与文本权重；text token embedding为32000×768、position embedding为64×768、文本head为768×768。现有程序仅加载SiglipVisionModel，未使用文本分支。同revision tokenizer资产已在语言长度审计中补齐；现有视觉资产清单保持不变。

LIBERO Task.language提供官方任务自然语言描述，使用该字段而非整数任务ID、目标物体坐标或VFE进度。当前四任务为关抽屉、关微波炉、开抽屉、碗放盘子（libero_goal/put_the_bowl_on_the_plate）。冻结SiglipTextModel编码原始instruction，按官方tokenizer固定padding到64，检查无截断；保存instruction、tokenizer版本及缓存来源。读取last_hidden_state逐位置特征；不使用pooler_output，不自行随机初始化文本编码器。

## 长度实测更新：先统计，再决定拼接

此前只统计LIBERO-Spatial/Object/Goal/10共40条，不含LIBERO-90；实测最长21个token（含EOS），详情见[长度报告](libero40_language_lengths/REPORT.md)。随后讨论确定当前候选采用完整语言token序列，固定容量21。最新顺序改为视觉→语言→状态，覆盖此前视觉→状态→语言的草案。

## 已搭建候选：视觉、语言、状态；共享融合层联合梯度

实现与检查入口见[架构搭建记录](MULTIMODAL_ARCHITECTURE_BUILD.md)。本轮用户只授权搭建和工程验证，不启动训练实验。实现新增独立模块，不改写历史M31。

输入按[外部相机196个视觉token，腕部相机196个视觉token，21个语言位置，1个状态token]拼接，固定414×256。状态为末端xyz3、轴角3、夹爪关节2；策略不接收物体坐标或VFE信息。

冻结SigLIP base-patch16-224视觉和文本编码器；两路相机共享视觉编码器及768→256投影。状态投影8→128→256。文本编码器继续原有64位置padding预处理，读取last_hidden_state，按原始有效长度保留正文和EOS，经独立768→256投影，融合容量固定21。语言顺序由文本编码器的位置编码保留，不额外增加语言位置参数。新增指令超过21时明确拒绝，不静默截断。

SigLIP的EOS与PAD同为ID1，融合mask根据无padding时的原始token数量构造，不能使用token_id!=pad_id。短指令右侧补齐；所有融合层均屏蔽padding的key/value。

融合使用2层、4头、宽度256、FFN1024的Pre-LN Transformer，GELU、dropout0。视觉和语言前缀内部双向注意，但不能读取状态；状态可读取所有有效视觉/语言和自己。没有逐token下三角causal mask。读取固定状态索引413（最后一个位置），经LayerNorm输出256维。

Actor为256→256(Tanh)→256(Tanh)→7均值，另有7个可训练log_std；Critic为256→256(Tanh)→256(Tanh)→1。使用标准SB3 MultiInputPolicy，Actor和Critic共享同一个融合器，策略损失和价值损失均更新投影、Attention及融合FFN。此选择覆盖此前沿用M31的Critic梯度隔离草案。梯度隔离保留为后续独立ablation，不作为本候选默认。

冻结文本逐token特征可按instruction缓存；可训练投影或融合特征不能跨优化步骤缓存。相机使用原生224 RGB，两路统一预处理、固定八图编码批量；同一个encoder供训练输入、rollout、终态bootstrap和eval使用。新VecEnv观察适配器原样传递奖励和done，不引入VFE或塑形。当前适配器要求每个并行环境固定任务instruction；动态切换任务需额外接入指令来源。

可训练参数精确为2.324623M；加载的两个完整冻结SigLIP塔共203.155968M（不包含未加载的两个对比学习标量），合计205.480591M。完整塔中保留的pooling/head参数不参与我们的token读出；全部移除后总计约197.803M。权重、视频和未训练工程checkpoint不提交Git。

## PPO和原生奖励必须真正打通

PPO观察为o=(images,proprioception,instruction)，Actor输出pi(a|o)，Critic输出V(o)。LIBERO reward默认reward_scale=1，成功1、否则0；原生成功立即终止，超时truncate并正确bootstrap。GAE使用环境奖励和Critic估计，value loss拟合return target；PPO clip更新策略。不加载VFE，不调用VFE，不使用VFE分数作为任何输入或监督。

关键代码发现：历史OfficialSuccessEnv._advance已返回native_reward，但step为VFE实验主动返回0。只关闭VFE会导致全零训练奖励，必须新建原生奖励分支，直接返回_advance的native_reward。旧实验源码保持可追溯，不追溯改变M31的含义。原有SharedProgressVecEnv在use_environment_reward模式把日志标成handcrafted，也需由独立原生奖励适配器修正，不能把新结果误标手工奖励。

PPO训练器新增native奖励路径，不启动FrozenVFEClient、不要求VFE checkpoint或推理参考；视觉/语言观察适配与奖励包装解耦。保留标准GAE、clipped policy loss、value loss和固定最终评估。首次先沿用M31的PPO参数作为工程候选，学习率和容量是否适合仍需实测。

## 四任务如何组织

此前四任务分别训练适合诊断每个任务的可学习性；每个模型只收到固定instruction，无法充分证明语言有贡献。用户现在明确最终模型要带语言，因此建议最终基准为同一组Actor/Critic、同一融合网络，在四任务混合rollout上训练。四任务分别评估50回合，另报等权宏平均和最差任务，不用汇总平均掩盖某一任务失败。

先完成单任务端到端工程验证，再决定并登记共享多任务训练预算与采样。建议任务等权采样，明确每任务交互数；总20480步不能冒充每任务20480步。若四环境各固定一个任务，每轮每任务256转移；应允许为所有任务记录独立episode统计。同任务初始化/示范划分、归一化、BC预算必须预先统一，不把放碗BC模型直接当作四任务公平的共同初始化。若采用BC，按任务平衡的示范采样、各45/5划分及BC-only成绩均须记录；与后续原生奖励PPO共用同一初始化。

共享多任务与有语言是两个维度；语言模块需有无语言/打乱指令对照。四任务场景不同可能允许策略仅靠图像识别任务，所以即使联合训练成功，也不能直接声称语言理解。更强的验证需在任务语义允许的相同视觉起点下提供不同合法目标指令，不能把不可执行的错指令失败当作语言证据。

## 工程验证与报告边界

先验证官方instruction获取、文本权重完整加载及缓存一致；再核对BC/rollout/eval视觉语言路径相同，三模态到Actor/Critic输出形状正确，语言投影收到梯度且冻结编码器无梯度。奖励测试必须包含成功和非成功转移、原生奖励逐项一致、成功即结束、超时bootstrap和autoreset终态；同时核验VFE调用次数为零。工程测试不当作正式成功率。

已有M31（无语言＋VFE）与新候选（语言＋原生奖励）同时改变输入和奖励，不能标成单因素奖励消融。若需要奖励对照，须在同一有语言模型及相同初始化下比较；当前VFE暂停，后续F系列围绕此工作基准登记训练协议。此前无语言四任务训练尚未启动，本次完成架构搭建与工程检查，实验运行仍未开始。

## 参考

- [SigLIP官方Transformers文档](https://huggingface.co/docs/transformers/model_doc/siglip)：SiglipTextModel、固定长度padding、last_hidden_state与pooler_output。
- [SB3 2.4.1 PPO文档](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)：GAE、clip、value loss、Dict观察与独立网络配置。
- [LIBERO任务接口](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/__init__.py)：Task.language。
- 本仓库代码：src/rl_project/token_fusion.py、siglip_features.py、shared_rl_vision.py、official_success_env.py及LIBERO bddl_base_domain.reward。
