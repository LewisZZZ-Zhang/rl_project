# PPO 具身智能课程项目

使用 PPO 研究一个固定具身任务的学习表现与局限。当前环境候选为 LIBERO 或其他基于 MuJoCo 的任务，尚未确定具体任务。

## 目录

- `doc/`：课程要求、PPO 论文与项目计划。
- `src/rl_project/`：项目自己的算法、环境适配、评估代码。
- `configs/`：后续环境配置与 A/B 超参数配置。
- `scripts/`：依赖获取等辅助脚本。
- `third_party/`：第三方源码与版本记录，见[依赖说明](third_party/README.md)。
- `outputs/`：运行时生成的日志、模型和图表，不纳入版本管理。

## 环境准备

先获取源码：

```bash
bash scripts/fetch_libero.sh
```

LIBERO 上游依赖包含 `robosuite==1.4.0`、`numpy==1.22.4` 和 `gym==0.25.2`。应使用独立环境，按下载版本的 README 安装，不直接混入新的仿真或训练依赖。MuJoCo 的具体版本需结合该版本 robosuite 做兼容验证；本项目暂未生成经过验证的依赖锁文件。

上游安装入口为：

```bash
# 激活按上游 README 准备的独立 Python 环境后执行
python -m pip install -r third_party/LIBERO/requirements.txt
python -m pip install -e third_party/LIBERO
```

这些命令仅是上游安装入口，并不表示 PPO 环境已就绪。下一步需验证环境 reset/step、奖励、成功条件和渲染，再选定 PPO 实现与接口适配方式。暂不下载示范数据集或预训练权重。

## 当前状态

仓库骨架和依赖获取脚本已建立，本地 Git 仓库已初始化，主分支为 `main`。LIBERO 未下载，仿真依赖未安装，训练与测试尚未实现。

项目安排见 [PROJECT_PLAN](doc/PROJECT_PLAN.md)。
