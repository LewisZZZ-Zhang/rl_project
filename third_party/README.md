# 第三方依赖

LIBERO 源码放在 `third_party/LIBERO/`，本项目通过脚本下载独立 checkout，暂不使用 submodule。保留上游 LICENSE，不直接修改第三方代码；适配代码放在 `src/rl_project/`。

```bash
bash scripts/fetch_libero.sh
# 复现时传入已记录的完整 commit SHA：
bash scripts/fetch_libero.sh <commit-sha>
```

首次默认解析上游 master，并将实际 commit 写入 `third_party/libero-revision.txt`。正式实验前需保存该记录；master 本身不是固定版本。脚本不会覆盖已有目录，下载失败会清理临时目录。

依赖分工：

- LIBERO：机器人任务、场景和基准定义，需要该任务集时下载源码。
- robosuite：LIBERO 使用的机器人仿真框架，通过 Python 包安装。
- MuJoCo：底层物理引擎，通过 `mujoco` Python 包安装，无需将引擎源码放入本目录。

当前使用 LIBERO，源码已下载，固定 commit 为 `8f1084e3132a39270c3a13ebe37270a43ece2a01`，另见 `libero-revision.txt`。任务资产和初始状态在源码中；本轮从零训练 PPO 不使用人类示范数据。

官方来源：

- [LIBERO 源码与安装说明](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [LIBERO 上游依赖列表](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/requirements.txt)
- [MuJoCo Python 安装说明](https://mujoco.readthedocs.io/en/stable/python.html)

## IC-VFE：学习任务进度

源码位于 `third_party/IC-VFE/`，采用独立 Git checkout，与 LIBERO 相同，不将嵌套仓库源码重复提交到主项目。

- 仓库：[LewisZZZ-Zhang/IC-VFE](https://github.com/LewisZZZ-Zhang/IC-VFE)（私有，需要对应读取权限）。
- 基点：`paper-cleanup`，提交 `c6dd5a7319904ffb05b5b91956ecaad70bde6c5d`。
- 开发分支：[`rl-learned-reward`](https://github.com/LewisZZZ-Zhang/IC-VFE/tree/rl-learned-reward)，已创建远端分支；5090 checkout 跟踪同名远端。
- 固定版本：[ic-vfe-revision.json](ic-vfe-revision.json)。分支可能继续推进，复现以 `checkout_commit` 为准。
- 用户确认从 `paper-cleanup` 分出新分支；后续 VFE 源码改动在开发分支提交，不修改论文基线分支。本项目环境适配代码优先放在 `src/rl_project/`。

新的 checkout 可执行：

```bash
bash scripts/fetch_ic_vfe.sh
```

脚本按记录的完整提交恢复开发分支，拒绝覆盖已有目录。Git 认证沿用已配置的凭据，不将凭据写入脚本或版本记录。以后修改 IC-VFE 时，先在独立仓库提交并推送，再更新主项目的 `checkout_commit`；`base_commit` 保留最初分支基点。

当前只完成源码获取和分支建立，未安装 VFE 依赖、下载模型权重或运行推理／训练。模型权重和数据仍不纳入 Git。原实现以三相机和原机器人状态为输入，接入 LIBERO 双相机与八维状态需要后续适配验证；本次没有声称可直接运行。
