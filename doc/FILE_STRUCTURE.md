# 文件结构

沿用旧项目的src / scripts / configs / third_party分工，但只引入本次前期验证所需实现。

```text
src/ppo_report/         自己的环境封装、ResNet编码、Actor/Critic与训练评测逻辑
scripts/               部署、环境检查、训练和结果整理入口
configs/preliminary/   PV01–PV06参数与执行安排
tests/                 奖励、模型梯度、评测边界等必要检查
environments/          正常Conda使用说明与依赖锁定记录
third_party/LIBERO/    上游LIBERO，Git submodule固定提交，不混入自研src
doc/                   课程原文/翻译、计划、报告及执行记录
data/                  数据（忽略Git）；纯PPO无需下载示范训练集
outputs/               运行日志、权重、评测、视频和trace（忽略Git）
.runtime/              项目级缓存、LIBERO配置、PID等（忽略Git）
```

MuJoCo、robosuite、PyTorch、SB3通过正常Conda环境安装，不复制环境到.runtime，也不把pip依赖源码塞进third_party。冻结ResNet权重放.runtime或模型缓存，保持训练/评测同一份权重。

LIBERO固定OpenPI参考版本f78abd68ee283de9f9be3c8f7e2a9ad60246e95c。真实第三方文件位于third_party/LIBERO，父仓库只记录submodule提交和来源。不复制旧src、configs或历史结果进入新项目。


## 论文与实验仓库

`/home/lewis/projects/RL/RL-Project-Paper/` 是并列的独立论文仓库，远端为 https://github.com/LewisZZZ-Zhang/RL-Project-Paper 。保留其 Overleaf `main.tex` 入口；论文图表和展示材料在该仓库组织。它不是代码依赖，不放在 `third_party/`，当前也不作为 submodule。

本仓库继续作为实验配置、结果和审计证据的来源；论文仓库通过 `EXPERIMENT_SOURCE.json` 记录固定的实验提交。两个仓库各自 commit/push，论文内容变化不要求更改实验仓库的子模块指针。
