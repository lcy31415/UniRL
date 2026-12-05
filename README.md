# UniRL

最小 G1 平地行走训练项目，使用 Isaac Lab 2.3.2、Python 3.11 和 RSL-RL PPO。
保留 robot_lab 的 G1 29 自由度模型及执行器参数，基础行走环境复用 Isaac Lab。
环境尚未配置，GPU 仿真和策略收敛尚未验证。

```text
source/unirl/
├── robot.py           # G1 模型、初始姿态、执行器与动作尺度
├── environment.py     # 平地行走环境，直接继承 Isaac Lab 配置
├── training.py        # PPO 网络、学习率和训练参数
└── assets/g1/         # 本地 G1 URDF 和网格
scripts/
├── train.py           # 训练与恢复
└── play.py            # checkpoint 回放
environments/
├── local/             # 预留本地环境接口
└── docker/            # 预留 Docker 环境接口
logs/                  # checkpoint、TensorBoard 和配置快照
tests/                 # 无仿真依赖的代码与资产检查
```

只有一个任务，不需要任务名称、注册表、算法选择或额外配置文件。
直接修改 `robot.py`、`environment.py`、`training.py` 即可。
没有自定义奖励副本，基础奖励和观测沿用 Isaac Lab G1 平地行走配置；
需要调整时在 `environment.py` 中覆盖。它与此前 robot_lab 的完整奖励配方不同，旧 checkpoint 不保证兼容。

在准备好的本地环境或 Docker 内，使用该环境的 Python：

```bash
cd /home/lcy/workspace/working/UniRL

# 训练
python scripts/train.py --num_envs 4096 --iterations 1500 --headless

# 小规模运行检查
python scripts/train.py --num_envs 16 --iterations 2 --headless

# 从 checkpoint 恢复训练；iterations 表示本次额外训练迭代数
python scripts/train.py --checkpoint /path/to/model.pt --iterations 500 --headless

# 有界面回放，默认向前走
python scripts/play.py --checkpoint /path/to/model.pt --num_envs 16

# 无界面有限步数回放
python scripts/play.py --checkpoint /path/to/model.pt --headless --steps 200
```

脚本直接读取源码，无需先安装 UniRL。解释器必须已具备 Isaac Lab、Isaac Sim、
RSL-RL 及相关依赖；`pyproject.toml` 不负责安装它们。本地和 Docker 运行相同脚本。
RSL-RL 接口以 3.0.1 为基础，实际版本应随训练环境验证。

输出固定保存到项目 `logs/<时间>/`，包括训练配置、TensorBoard 日志和 checkpoint。
迁移时复制项目和需要的 checkpoint，目标电脑单独准备运行环境。

不启动仿真器的检查：

```bash
python3 -m unittest discover -s tests -v
```
