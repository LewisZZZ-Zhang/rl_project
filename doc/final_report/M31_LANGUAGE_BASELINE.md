# M31加入语言：最终报告基准候选

2026-11-26，用户确认：最终主模型必须带语言输入；基准使用PPO自身的Actor、Critic和GAE，奖励由LIBERO原生环境提供，完全不使用VFE。本文件是代码与官方文档核对后的具体方案，尚未实现或启动新训练，不把候选写成已冻结模型。

## 已核实的资产与接口

现有google/siglip-base-patch16-224固定revision为7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed。读取现有safetensors文件头确认同时存在视觉与文本权重；text token embedding为32000×768、position embedding为64×768、文本head为768×768。现有程序仅加载SiglipVisionModel，未使用文本分支。训练端和本地目录均缺tokenizer相关文件，需补齐同revision资产；不改现有视觉资产清单以免破坏历史来源核对。

LIBERO Task.language提供官方任务自然语言描述，使用该字段而非整数任务ID、目标物体坐标或VFE进度。四任务为关抽屉、关微波炉、开抽屉、放碗进抽屉。冻结SiglipTextModel编码原始instruction，按官方tokenizer固定padding到64，检查无截断；保存instruction、tokenizer版本及缓存来源。取模型自带pooler_output作为768维句向量，不自行随机初始化文本编码器。

## 长度实测更新：先统计，再决定拼接

用户要求暂不决定整句压缩或逐token拼接。仅统计LIBERO-Spatial/Object/Goal/10共40条，不含LIBERO-90；实测最长21个token（含EOS），详情见[长度报告](libero40_language_lengths/REPORT.md)。下方单语言token仅为早先候选，不是已选定的结构。

## 第一版最小架构改动

视觉保持M31的两张原生224图像、同一冻结SigLIP和每图196×768 patch特征；可训练共享视觉Linear 768→256，形成392×256。八维状态保持相同归一化和8→128→256投影，形成1×256。新增冻结文本句向量768，经可训练Linear 768→256，形成1×256语言token。

融合顺序为[392视觉token，1语言token，1状态token]，共394×256。沿用2层、4头、FFN1024的Pre-LN Transformer以及最终状态token读出。扩展modality embedding为视觉/文本/本体三种；视觉与语言前缀可互相注意，状态可读取所有前缀，前缀不读取状态。mask和观察空间必须随token数修改。模型前端已经对完整句子做了文本Attention；融合端用一个句向量不代表只读取一个词。保留64个文本token的457-token版本仅作为后续候选，不与第一版同时改动。

融合结果h为256维。Actor继续256→256→256→7均值及7个log_std，Critic继续256→256→256→1。先保持M31头部大小进行有语言原生奖励工程验证；最终MLP容量仍由选型结果决定。首版保留M31的Critic梯度隔离，以免同时改变梯度路径；它仍是PPO在线学习的Critic，不是VFE。是否改为Actor/Critic共同更新共享特征，作为单独实现消融明确登记。

冻结文本特征按instruction缓存；每步不重复执行文本编码器，可在构建缓存后释放该编码器。训练只更新语言投影、融合网络及Actor/Critic，图像与文本基础编码器冻结。冻结视觉token可进入rollout缓存，但可训练投影后的语言token和融合结果不能跨优化步骤缓存。新增token改变Attention归一化，因此即使复制旧M31参数，也不能声称行为与旧模型完全相同。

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
