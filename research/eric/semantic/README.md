> 已停用外部VFE权重下载。当前按用户指示直接复用Diffusion Policy训练主模型，见 [dp_progress](../dp_progress/README.md)。

# 主模型：通用语义IC-VFE进度＋直接动作RL

当前只运行主模型。原版IC-VFE根据当前观测、任务指令和执行前已提供的参考示范，输出统一0–1语义进度；冻结估计器，进度及其变化作为独立动作策略的输入。SFT真实执行前缀，交接后RL直接输出完整七维连续动作。逐阶段缩短SFT，达不到成功门槛则停止提前交接。

原IC-VFE和Force项目只读。这里保留固定版本的VFE源码副本，加载发布的context177权重，严格匹配全部模型参数。没有任务专用距离预测头，没有按位移比例构造进度。Force副本只增加第三个观测相机，原动作、物理和评分保持一致。Panda相机与15维本体状态映射不同于VFE预训练机器人，具体映射与来源见PROTOCOL.json；真实效果由主模型任务执行评估。

为提高效率，原生视觉与270M语言模块直接从发布的完整VFE状态加载，跳过未使用的4B文本解码器。只从公开镜像读取配置和tokenizer。参考示范编码一次，保留原slot embedding后去除无效左填充；在线进度5Hz、动作20Hz。支持时用BF16，其余用FP32。原版完整参考模型被冻结，不训练替代的小进度头。

## 云端执行

部署根目录位于上海HPC自己的physical-rl/semantic-vfe-v1。保留`source/`、`upstream/src/`与同级`direct_action/source/`模块，提供已有本项目的`assets/sft.pt`、`assets/bc.pt`、预先保存的训练示范动作`assets/reference-actions.npz`。所有大文件都留在云端。

`prepare_assets.py`下载固定版本原版VFE权重及所需配置/tokenizer。`setup_and_release.sh`在私有虚拟环境准备依赖，然后释放已经提交的held主模型作业。`main.sbatch`使用现成PyTorch2.7容器，在ps147/gpu请求单卡、4CPU、24GB内存、4小时。拿卡后运行`run_semantic.py`，原子写出终态事件。启动前须登记唯一完成/失败事件；等待期间无模型轮询。不在登录节点执行模型或训练。

当前仅包含方法、来源和执行入口，没有实验结果。失败结果不提交Git；已完成研究结果保存在共享故事板。仿真不增加机械损坏类安全检查，保留原任务评分用于比较。集群资源权限仍按站点规则执行。
