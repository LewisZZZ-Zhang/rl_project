# 145上的正常Conda

使用/home/tz2668/miniconda3/envs/rl-report，非复制临时环境。已核对Python3.10、torch2.7.1+cu126、torchvision0.22.1+cu126、SB3 2.4.1、robosuite1.4.0。运行入口激活该环境，并设置本项目src路径；不导入旧项目rl_project模块。

scripts/on_145.sh按RL_PHYSICAL_GPU=4/5/6/7设置对应CUDA UUID与EGL索引。依赖完整锁定由实际环境导出，后续新增依赖不得静默修改旧运行中的环境。
