# MiniGrid RL in Godot

**中文** | [English](README.md)

在一个 Godot 引擎制作的游戏中里实时观察强化学习智能体在 MiniGrid 游戏环境下如何完成找路、拾钥、开门并抵达目标等任务。
此项目用 Python 训练模型和执行策略，Godot 引擎搭建的游戏环境实时展示全局地图、智能体在 MiniGrid 环境的 7×7 局部观测、动作、轨迹和回报。
可以用该仓库附带的权重直接体验推理，也可以训练自己的策略并接入演示。

## 环境与策略

| MiniGrid 环境 | 任务 | 演示策略 |
| --- | --- | --- |
| `MiniGrid-Empty-5x5-v0` | 从固定起点走到目标 | 随机、Q-learning、DQN、PPO |
| `MiniGrid-Empty-Random-6x6-v0` | 从随机起点和朝向走到目标 | 随机、DQN、PPO |
| `MiniGrid-DoorKey-5x5-v0` | 找钥匙、拾取、开门并抵达目标 | 随机、DQN、PPO |
| `MiniGrid-DoorKey-6x6-v0` | 在更大的地图上完成同一任务 | 随机、DQN、PPO |

## 快速开始

准备 Python 3.11、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [Godot 4.8](https://godotengine.org/download/archive/4.8-stable/)。在仓库根目录运行以下命令，创建虚拟环境并安装依赖，其中 PyTorch 使用 CPU 构建。

```powershell
uv venv --python 3.11
uv pip install --torch-backend cpu -r requirements.txt
```

以下示例使用 Windows PowerShell。Linux 上的虚拟环境解释器路径为 `.venv/bin/python`。把 `--godot` 后面的路径换成你的 Godot 可执行文件路径。如果 `godot` 或 `godot4` 已在 `PATH` 中，可以省略 `--godot`。


示例：

```powershell
.\.venv\Scripts\python.exe -m scripts.launch_demo --godot "C:\Apps\Godot\Godot_v4.8-stable_win64.exe" --env MiniGrid-DoorKey-6x6-v0 --policy dqn --seed 69
```

启动器会打开 Godot 窗口并运行本机 Python 服务。在窗口中切换地图和策略，固定种子可重放相同开局。点击「单步」查看一次决策，或用「开始自动」连续播放。关闭窗口时，启动器会停止服务。

![](./docs/文档展示素材/game_showing.png)


仅启动服务，不打开游戏窗口：

```powershell
.\.venv\Scripts\python.exe -m scripts.serve_demo
```

## 训练与评估

- 在仓库根目录选择一种算法训练。每次指定一个新输出目录，或省略 `--output` 让脚本创建带时间戳的目录。

示例：

```powershell
.\.venv\Scripts\python.exe -m scripts.q_learning train --output experiments/q_learning/empty5
.\.venv\Scripts\python.exe -m scripts.dqn train --env MiniGrid-Empty-5x5-v0 --device cpu --output experiments/dqn/empty5
.\.venv\Scripts\python.exe -m scripts.ppo train --env MiniGrid-Empty-5x5-v0 --device cpu --output experiments/ppo/empty5
```

- 可以直接评估附带的演示权重。评估自己训练的策略时，将 `--checkpoint` 指向新生成的 `q_table.npy` 或 `final.pt`。

示例：

```powershell
.\.venv\Scripts\python.exe -m scripts.q_learning evaluate --checkpoint checkpoints/demo/q-table-empty-5x5.npy --seed 42
.\.venv\Scripts\python.exe -m scripts.dqn evaluate --checkpoint checkpoints/demo/dqn-doorkey-6x6.pt --seed 69 --episodes 1
.\.venv\Scripts\python.exe -m scripts.ppo evaluate --checkpoint checkpoints/demo/ppo-doorkey-6x6.pt --seed 69 --episodes 1
```

DoorKey 的评估报告包含通关率、拾钥和开门等阶段指标，以及相对于参考最短路线的步数。训练配置和指标的用法见 [DQN 参数调整指南](docs/DQN%20参数调整指南.md) 与 [PPO 参数调整指南](docs/PPO%20参数调整指南.md)。

## 阅读代码与接入模型

- [`environments/`](environments/) 封装 MiniGrid 的交互、观测编码和奖励。Empty 的 DQN/PPO 使用局部观测编码，DoorKey 的 DQN/PPO 使用包含朝向、钥匙与门状态的全局编码。
- [`agents/`](agents/)、[`networks/`](networks/)、[`buffers/`](buffers/) 和 [`configs/`](configs/) 放置策略实现、网络、经验数据结构和训练配置。
- [`scripts/`](scripts/) 提供训练、评估和演示入口。[`baselines/`](baselines/) 包含调用 Stable-Baselines3 的 DoorKey DQN 训练与评估入口。
- [`scripts/serve_demo.py`](scripts/serve_demo.py) 负责推进环境并返回状态，[`godot/`](godot/) 负责场景显示和交互。

开发 Godot 界面时，在编辑器中导入 [`godot/project.godot`](godot/project.godot)。从编辑器运行场景前，在仓库根目录另开终端启动 `.\.venv\Scripts\python.exe -m scripts.serve_demo`。

把新策略接入演示时，以 [默认模型清单](configs/demo_models.json) 为模板填入对应的地图、策略和权重路径。权重路径相对于仓库根目录解析，启动时用 `--models` 指定新清单。

## 许可

本仓库的原创代码、文档及 [`checkpoints/demo/`](checkpoints/demo/) 中由本项目训练的演示权重采用 [MIT License](LICENSE)。第三方依赖适用各自的上游许可。 [Farama MiniGrid](https://minigrid.farama.org/) · [Godot Engine](https://godotengine.org/)
