# M31加入语言：最终报告基准候选

2026-11-26，用户确认：最终主模型必须带语言输入；基准使用PPO自身的Actor、Critic和GAE，奖励由LIBERO原生环境提供，完全不使用VFE。本文件是代码与官方文档核对后的具体方案，尚未实现或启动新训练，不把候选写成已冻结模型。

## 已核实的资产与接口

现有google/siglip-base-patch16-224固定revision为7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed。读取现有safetensors文件头确认同时存在视觉与文本权重；text token embedding为32000×768、position embedding为64×768、文本head为768×768。现有程序仅加载SiglipVisionModel，未使用文本分支。训练端和本地目录均缺tokenizer相关文件，需补齐同revision资产；不改现有视觉资产清单以免破坏历史来源核对。

LIBERO Task.language提供官方任务自然语言描述，使用该字段而非整数任务ID、目标物体坐标或VFE进度。四任务为关抽屉、关微波炉、开抽屉、放碗进抽屉。冻结SiglipTextModel编码原始instruction，按官方tokenizer固定padding到64，检查无截断；保存instruction、tokenizer版本及缓存来源。取模型自带pooler_output作为768维句向量，不自行随机初始化文本编码器。

## 长度实测更新：先统计，再决定拼接

用户要求暂不决定整句压缩或逐token拼接。仅统计LIBERO-Spatial/Object/Goal/10共40条，不含LIBERO-90；实测最长21个token（含EOS），详情见[长度报告](libero40_language_lengths/REPORT.md)。原单语言token方案已被下方最新的视觉→状态→语言序列设计替代。

## 当前拼接顺序：视觉、状态、语言

用户指定顺序为[外部相机196个视觉token，腕部相机196个视觉token，1个状态token，L个语言token]。这一决定覆盖此前“整句压成1个语言token并放在状态前”的候选；本次只改设计，不修改或启动训练。按当前SigLIP tokenizer，LIBERO40的L最大21（含EOS、不含padding），因此有效序列为(393+L)×256，最长414×256。

视觉保持M31两张原生224图像与冻结SigLIP，每图196×768，经共享可训练Linear 768→256；状态保持相同归一化及8→128→256投影。语言使用冻结SiglipTextModel的逐位置last_hidden_state（L×768），经独立可训练Linear 768→256；这里不取pooler_output，不把整句压成一个token。文本编码器仍保持官方64位置预处理，编码后依据保存的有效长度取正文及EOS位置进入融合，不能把其64位置padding误算为真实语言token。训练、rollout与eval采用完全相同路径。

状态token固定在零起始索引392。原M31代码读取x[:,-1]是因为状态在最后；新设计必须显式读取x[:,392]，经过LayerNorm后得到h∈R256。语言放最后不会自动赋予因果或时间顺序；本模型使用当前观测的非因果融合，因此状态可以注意到它后面的语言。语言内部保留顺序与位置编码，模态标识区分视觉/状态/语言。

沿用2层、4头、FFN1024的Pre-LN Transformer作为首版候选。若延续M31的注意力规则：视觉与语言可以互相注意，状态可以读取所有有效token，而视觉/语言不读取状态。mask应按状态索引392构建，不能沿用旧mask[:-1,-1]；padding位置作为key/value屏蔽，状态读取范围不能包含padding。不能使用下三角causal mask，否则位于语言前面的状态无法读取语言。另一种全模态双向注意力作为独立候选，不在修改拼接时悄悄引入。

固定LIBERO40时，可将融合层语言容量设为21并对短指令右侧补齐；也可用batch内最大长度并传递padding mask。具体批处理容量尚未冻结，不能将所有padding当有效文本。SigLIP的EOS与PAD均为ID1，应依据原始有效长度/attention mask保留EOS，不能用token_id!=pad_id生成mask。原始最长20个正文token加1个EOS；加入新指令或prompt后必须重新检查长度，不能静默截断。

Actor继续以256维h为输入，经两层256隐藏层输出7维动作均值和7个log_std；Critic经两层256隐藏层输出1维价值。这是从M31延续的首版候选，最终容量仍待选型。首版保留M31的Critic梯度隔离，以免同时改变梯度路径；它仍是在线学习的PPO Critic，不是VFE，是否让value loss更新共享特征作为另一个明确开关。

冻结文本逐token特征按instruction缓存；不能缓存可训练语言投影后的结果或融合结果跨越优化步骤。新增语言会改变Attention上下文，因此直接加载M31旧权重不保证行为等价。旧实验不被新拼接顺序追溯修改。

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

已有M31（无语言＋VFE）与新候选（语言＋原生奖励）同时改变输入和奖励，不能标成单因素奖励消融。若需要奖励对照，须在同一有语言模型及相同初始化下比较；当前VFE暂停，后续F系列在主模型选定后再冻结。此前无语言四任务训练尚未启动，本次只调查和记录新方向。

## 参考

- [SigLIP官方Transformers文档](https://huggingface.co/docs/transformers/model_doc/siglip)：SiglipTextModel、固定长度padding、last_hidden_state与pooler_output。
- [SB3 2.4.1 PPO文档](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)：GAE、clip、value loss、Dict观察与独立网络配置。
- [LIBERO任务接口](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/__init__.py)：Task.language。
- 本仓库代码：src/rl_project/token_fusion.py、siglip_features.py、shared_rl_vision.py、official_success_env.py及LIBERO bddl_base_domain.reward。
