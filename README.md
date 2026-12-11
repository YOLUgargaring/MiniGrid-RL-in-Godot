# MiniGrid RL in Godot

[中文](README.zh-CN.md) | **English**

In this Godot game, you can watch reinforcement learning agents in real time as they navigate MiniGrid environments, pick up keys, open doors, and reach the goal.
This project uses Python to train models and run policies. The Godot game displays the full map, the agent's 7×7 local observation in MiniGrid, its actions, its path, and its rewards in real time.
Try inference with the weights included in this repository, or train your own policy and use it in the demo.

## Environments and Policies

| MiniGrid environment | Task | Demo policies |
| --- | --- | --- |
| `MiniGrid-Empty-5x5-v0` | Reach the goal from a fixed starting position | Random, Q-learning, DQN, PPO |
| `MiniGrid-Empty-Random-6x6-v0` | Reach the goal from a random starting position and orientation | Random, DQN, PPO |
| `MiniGrid-DoorKey-5x5-v0` | Find the key, pick it up, open the door, and reach the goal | Random, DQN, PPO |
| `MiniGrid-DoorKey-6x6-v0` | Complete the same task on a larger map | Random, DQN, PPO |

## Quick Start

Install Python 3.11, [uv](https://docs.astral.sh/uv/getting-started/installation/), and [Godot 4.8](https://godotengine.org/download/archive/4.8-stable/). From the repository root, run the following commands to create a virtual environment and install the dependencies, including the CPU build of PyTorch.

```powershell
uv venv --python 3.11
uv pip install --torch-backend cpu -r requirements.txt
```

The examples below use Windows PowerShell. On Linux, the virtual environment's Python interpreter is `.venv/bin/python`. Replace the path after `--godot` with the path to your Godot executable. If `godot` or `godot4` is on your `PATH`, you can omit `--godot`.


**Example**

```powershell
.\.venv\Scripts\python.exe -m scripts.launch_demo --godot "C:\Apps\Godot\Godot_v4.8-stable_win64.exe" --env MiniGrid-DoorKey-6x6-v0 --policy dqn --seed 69
```

The launcher opens the Godot window and starts the local Python service. Switch maps and policies in the window, and use a fixed seed to replay the same starting state. Click **单步** (Step) to view one decision or **开始自动** (Start Auto) to play continuously. Closing the window stops the service.

![](./docs/文档展示素材/game_showing.png)


To start the service on its own, run the following command.

```powershell
.\.venv\Scripts\python.exe -m scripts.serve_demo
```

## Training and Evaluation

- From the repository root, choose an algorithm to train. Specify a new output directory each time, or omit `--output` to let the script create a timestamped directory.

**Example**

```powershell
.\.venv\Scripts\python.exe -m scripts.q_learning train --output experiments/q_learning/empty5
.\.venv\Scripts\python.exe -m scripts.dqn train --env MiniGrid-Empty-5x5-v0 --device cpu --output experiments/dqn/empty5
.\.venv\Scripts\python.exe -m scripts.ppo train --env MiniGrid-Empty-5x5-v0 --device cpu --output experiments/ppo/empty5
```

- You can evaluate the bundled demo weights directly. To evaluate a policy you trained, point `--checkpoint` to the new `q_table.npy` or `final.pt` file.

**Example**

```powershell
.\.venv\Scripts\python.exe -m scripts.q_learning evaluate --checkpoint checkpoints/demo/q-table-empty-5x5.npy --seed 42
.\.venv\Scripts\python.exe -m scripts.dqn evaluate --checkpoint checkpoints/demo/dqn-doorkey-6x6.pt --seed 69 --episodes 1
.\.venv\Scripts\python.exe -m scripts.ppo evaluate --checkpoint checkpoints/demo/ppo-doorkey-6x6.pt --seed 69 --episodes 1
```

DoorKey evaluation reports show the success rate, progress through stages such as picking up the key and opening the door, and how the agent's step count compares with the reference shortest route. See the [DQN Tuning Guide](docs/DQN%20参数调整指南.md) and [PPO Tuning Guide](docs/PPO%20参数调整指南.md) for training settings and metrics.

## Reading the Code and Integrating Models

- [`environments/`](environments/) wraps interactions with MiniGrid, observation encoding, and rewards. DQN and PPO use a local observation encoding for Empty and a global encoding for DoorKey that includes the agent's orientation, the key, and the door state.
- [`agents/`](agents/), [`networks/`](networks/), [`buffers/`](buffers/), and [`configs/`](configs/) contain policy implementations, networks, experience data structures, and training configurations.
- [`scripts/`](scripts/) provides entry points for training, evaluation, and demos. [`baselines/`](baselines/) provides entry points for training and evaluating a DoorKey DQN with Stable-Baselines3.
- [`scripts/serve_demo.py`](scripts/serve_demo.py) advances the environment and returns its state. [`godot/`](godot/) handles scene display and interaction.

To work on the Godot interface, import [`godot/project.godot`](godot/project.godot) in the editor. Before running the scene from the editor, open a separate terminal at the repository root and run `.\.venv\Scripts\python.exe -m scripts.serve_demo`.

To use a new policy in the demo, take the [default model manifest](configs/demo_models.json) as a template and fill in the corresponding map, policy, and checkpoint path. Checkpoint paths are relative to the repository root. Use `--models` to select the new manifest at startup.

## License

The original code and documentation in this repository, along with the demo weights trained by this project in [`checkpoints/demo/`](checkpoints/demo/), are released under the [MIT License](LICENSE). Third-party dependencies retain their upstream licenses. [Farama MiniGrid](https://minigrid.farama.org/) · [Godot Engine](https://godotengine.org/)
