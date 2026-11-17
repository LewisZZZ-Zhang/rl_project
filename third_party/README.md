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
