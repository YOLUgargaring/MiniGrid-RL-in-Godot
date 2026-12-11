# DQN 参数调整指南

本指南适用于项目自写的 MLP-DQN。请在项目根目录用 PowerShell 运行命令。单次试验用命令行覆盖默认值，长期默认值在配置文件中调整。下文分开列出程序允许的取值和适合当前地图的试验起点。一次先改少量相关项，并用同一组训练种子、相同训练步数和固定评估种子复测。

## 先读结果，再选参数

- `evaluation.csv` 和 `learning_curve.png` 中的 `success_rate` 表示通关率。DoorKey 同时记录 `pickup_rate`、`door_open_rate`、`door_cross_rate`，分别表示完成拾钥、开门和过门的回合比例。四项都除以全部评估回合。相邻两项的差距能定位掉在哪个阶段。 [阶段记录](../environments/doorkey_observation.py#L46) · [定期评估和存档](../scripts/dqn.py#L196)
- `optimal_path_rate` 是成功且动作数等于最短步数的回合比例，分母也是全部回合。`mean_optimal_steps` 是这批开局的平均最短步数，`mean_excess_steps` 只在成功回合上求平均，失败回合没有步数差值。最短路搜索计入朝向、拾钥和开门等动作，每个动作计一步。相同开局可以有多条等长的最短路线。 [最短路搜索](../environments/shortest_path.py#L34) · [评估实现](../scripts/dqn.py#L30)
- `training.csv` 中的成功率受 ε-贪心探索影响，`evaluation.csv` 使用 Q 值最大的动作。判断策略质量时看固定种子的贪心评估，把训练回合用于判断有没有采到有价值的经验。项目按通关率、再按原始平均回报选 `best.pt`，`final.pt` 对应指定训练预算的最后一步。 [训练采样与检查点](../scripts/dqn.py#L152) · [贪心动作](../agents/dqn.py#L26) · [SB3 DQN 机制与参数](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/dqn.html)

## 训练参数

参数都由 `python -m scripts.dqn train` 接收。两张 Empty 图使用基础默认值，DoorKey-5×5 和 DoorKey-6×6 共用 DoorKey 覆盖项。 [命令行入口](../scripts/dqn.py#L264) · [基础默认值](../configs/dqn.py#L32) · [DoorKey 覆盖项](../configs/dqn.py#L36)

### 训练地图

- **命令行** `--env`
- **默认值** `MiniGrid-Empty-5x5-v0`
- **适用范围** `MiniGrid-Empty-5x5-v0`、`MiniGrid-Empty-Random-6x6-v0`、`MiniGrid-DoorKey-5x5-v0`、`MiniGrid-DoorKey-6x6-v0`。
- **用途与入口** 选择环境和对应观测。地图清单在 [`DQN_ENVIRONMENTS`](../configs/dqn.py#L5)，训练以此建立 [`observation_spec`](../scripts/dqn.py#L123)。

### 训练步数

- **命令行** `--steps`
- **默认值** 两张 Empty 为 `40000`，DoorKey 为 `200000`。
- **适用范围** 正整数。当前地图可用 Empty `20000–80000`，DoorKey `100000–400000` 试验。预算要高于 `--warmup-steps` 并留够正式更新的步数。
- **用途与入口** 统计与环境交互的步数，训练循环才计入预算。 [Empty 默认值](../configs/dqn.py#L6) · [DoorKey 默认值](../configs/doorkey.py#L2) · [交互循环](../scripts/dqn.py#L152)
- **调大调小** 延长预算可以让仍在上升的阶段成功率继续改善。缩短便于快速排查，但可能在策略刚发现开门或学会关键转向前停止。

### 训练种子

- **命令行** `--seed`
- **默认值** `42`
- **适用范围** `0–4294967295` 内的整数。同一配置可用 `42`、`43`、`44` 分别训练。
- **用途与入口** 控制网络初始化、训练回合种子、ε 探索和回放采样。 [`SEED`](../configs/dqn.py#L7) · [随机数初始化](../scripts/dqn.py#L119) · [范围校验](../scripts/q_learning.py#L175)

### 隐藏层宽度

- **命令行** `--hidden-size`
- **默认值** `128`
- **适用范围** 正整数。当前 MLP 可比较 `64`、`128`、`256`。
- **用途与入口** 设置两层 MLP 各自的宽度。 [`HIDDEN_SIZE`](../configs/dqn.py#L8) · [`QNetwork`](../networks/q_network.py#L5)
- **调大调小** 增大可以表达更多地图和朝向之间的差异，也增加计算量。减小可以提高每步更新速度，但要用相同布局检查是否更容易把不同状态的动作排序学混。

### 学习率

- **命令行** `--learning-rate`
- **默认值** `0.0005`
- **适用范围** 有限的正数。以 `0.00025–0.001` 为首轮区间，波动明显时可试 `0.0001`。
- **用途与入口** 控制 Adam 更新在线网络的幅度。 [`LEARNING_RATE`](../configs/dqn.py#L9) · [优化器](../agents/dqn.py#L39)
- **调大调小** 调大可能更快改变 Q 值排序，也可能让少量新经验造成动作选择突然改变。调小有助于稳住已经学会的拾钥和开门动作，但在同一预算内可能学得更慢。

### 折扣因子

- **命令行** `--gamma`
- **默认值** 两张 Empty 为 `0.90`，DoorKey 为 `0.98`。
- **适用范围** `0–1`。Empty 可试 `0.85–0.98`，DoorKey 可从 `0.96–0.995` 小幅比较。
- **用途与入口** 给 TD 目标中的未来 Q 值加权。 [Empty 默认值](../configs/dqn.py#L10) · [DoorKey 默认值](../configs/doorkey.py#L6) · [`td_targets()`](../agents/dqn.py#L18)
- **调大调小** 调大让同一个终点奖励更容易传播到早期的拾钥和转向状态，也会缩小折扣带来的长短路径差距。原始奖励本身仍会随通关用步增加而减少。调小会更重视短期收益，已经高成功率但还有绕路时可比较 `0.98 → 0.97`，并随时检查拾钥和开门是否退化。

### 回放池容量

- **命令行** `--buffer-size`
- **默认值** 两张 Empty 为 `30000`，DoorKey 为 `60000`。
- **适用范围** 不小于 `--batch-size` 的正整数。当前地图可试 `10000–100000`。
- **用途与入口** 指定可保留的环境转移数。写满后覆盖最早的记录，从现有记录中均匀抽样。 [Empty 默认值](../configs/dqn.py#L11) · [DoorKey 默认值](../configs/doorkey.py#L8) · [`ReplayBuffer`](../buffers/replay_buffer.py#L14)
- **调大调小** 增大更容易记住早期稀少的成功经验和多种布局，内存用量也会增加，新收集的经验在满池中所占比例更小。减小更关注近期数据，有丢掉罕见开门或最短路线经验的风险。

### 批大小

- **命令行** `--batch-size`
- **默认值** `64`
- **适用范围** `1–buffer-size` 内的整数。优先比较 `32`、`64`、`128`。
- **用途与入口** 每次梯度更新回放抽样的转移数。样本数达到一批才可开始训练。 [`BATCH_SIZE`](../configs/dqn.py#L12) · [抽样和更新条件](../scripts/dqn.py#L161)
- **调大调小** 较大批次往往降低单个样本对一次更新的影响，也增加一次更新的算量。较小批次能更快做完一次更新，但不同批次采到的成功转移数更容易波动。

### 预热步数

- **命令行** `--warmup-steps`
- **默认值** 两张 Empty 为 `1000`，DoorKey 为 `2000`。
- **适用范围** 正整数。当前地图可试 `500–10000`，观察预算内剩多少步用于学习。
- **用途与入口** 在指定步数前采用全随机探索并积累回放，达到该步数且回放凑满一批时，按更新频率开始训练。 [Empty 默认值](../configs/dqn.py#L13) · [DoorKey 默认值](../configs/doorkey.py#L9) · [探索率公式](../scripts/dqn.py#L25) · [更新条件](../scripts/dqn.py#L161)
- **调大调小** 增大有助于覆盖更多初始布局和动作，但全随机通常很难稳定完成多阶段任务，也会压缩学习时间。缩短适用于简单任务或初始样本很快就足够的情况。

### 每隔多少环境步更新在线网络

- **命令行** `--train-every`
- **默认值** `4`
- **适用范围** 正整数。优先比较 `2–8`。
- **用途与入口** 步数满足整除条件且有足够经验时，更新一次在线网络。 [`TRAIN_EVERY`](../configs/dqn.py#L14) · [更新条件](../scripts/dqn.py#L161)
- **调大调小** 调小会提高每条新经验对应的更新次数，耗时增加，策略对近期抽样也可能更敏感。调大减少更新次数和训练计算量，固定步数下可能学得较慢。

### 目标网络同步间隔

- **命令行** `--target-every`
- **默认值** `500`
- **适用范围** 正整数。当前地图可比较 `250–2000` 个环境步。
- **用途与入口** 达到间隔时把在线网络参数完整复制给目标网络。 [`TARGET_EVERY`](../configs/dqn.py#L15) · [同步时机](../scripts/dqn.py#L175) · [`sync_target()`](../agents/dqn.py#L79)
- **调大调小** 调大让 TD 目标在更多更新中保持固定，过大时会延迟成功经验向前传播。调小能更快跟上在线网络，但目标变化过频会增加训练波动。

### 探索率下限

- **命令行** `--epsilon-end`
- **默认值** `0.05`
- **适用范围** `0–1`。当前地图优先试 `0.02–0.15`。
- **用途与入口** ε 下降到下限后，训练仍以该概率随机选动作。 [`EPSILON_END`](../configs/dqn.py#L16) · [探索率公式](../scripts/dqn.py#L25) · [动作抽样](../agents/dqn.py#L44)
- **调大调小** 调大能继续发现较少访问的状态或更短转向，训练中也会出现更多随机失误。调小使后期数据更接近贪心策略，可能错过替代路线。贪心评估始终按 Q 值最大动作运行。

### 探索率衰减步数

- **命令行** `--epsilon-decay-steps`
- **默认值** 两张 Empty 为 `16000`，DoorKey 为 `80000`。
- **适用范围** 正整数。可从总步数的 `30%–70%` 比较，想覆盖稳定的低探索阶段时要为它留出预算。
- **用途与入口** 预热结束后，控制 ε 从 `1` 线性降到下限所用的步数。 [Empty 默认值](../configs/dqn.py#L17) · [DoorKey 默认值](../configs/doorkey.py#L10) · [`epsilon_at()`](../scripts/dqn.py#L25)
- **调大调小** 调大会让中前期保留更多探索，可能较晚看到贪心成功率提升。调小会更早利用当前学到的动作，若钥匙或开门经验仍很少，策略容易停在已熟悉的阶段。

### 定期评估间隔

- **命令行** `--eval-every`
- **默认值** 两张 Empty 为 `2500`，DoorKey 为 `10000`。
- **适用范围** 正整数。DoorKey 可用 `5000–20000` 检查训练进度。第 0 步和最后一步也会评估。
- **用途与入口** 控制贪心评估和筛选 `best.pt` 的频率。调小容易捕捉短暂退化，墙钟耗时增加。对比时使用同一间隔。 [Empty 默认值](../configs/dqn.py#L22) · [DoorKey 默认值](../configs/doorkey.py#L3) · [触发条件](../scripts/dqn.py#L196)

### 定期评估局数

- **命令行** `--eval-episodes`
- **默认值** 固定 Empty 为 `1`，随机 Empty 为 `48`，DoorKey 为 `96`。
- **适用范围** 正整数，`eval_seed + eval_episodes - 1` 不超过 `4294967295`。DoorKey 日常可用 `48–128`。
- **用途与入口** 决定每个检查点评估多少局。增大后更有机会覆盖少见开局，也会增加评估耗时。 [`EVAL_EPISODES`](../configs/dqn.py#L23) · [按地图应用默认值](../scripts/dqn.py#L315)

### 定期评估起始种子

- **命令行** `--eval-seed`
- **默认值** `10000`
- **适用范围** `0–4294967295` 内的整数，最后一局的种子也要在范围内。
- **用途与入口** 每局用起始种子依次加一来重置。做参数对照时用相同种子区间。 [`EVAL_SEED`](../configs/dqn.py#L26) · [重置种子](../scripts/dqn.py#L46)

### 计算设备

- **命令行** `--device`
- **默认值** `cpu`
- **适用范围** `cpu` 或 `cuda`。使用 `cuda` 要求当前 PyTorch 能访问显卡。
- **用途与入口** 指定网络前向和优化设备。CPU 线程数默认 `1`，可在配置中修改。小 MLP 在单环境中频繁做小输入推理，如果要比较速度，可固定参数和预算测总耗时。 [设备和线程默认值](../configs/dqn.py#L28) · [设备检查和线程设置](../scripts/dqn.py#L316)

### 输出目录

- **命令行** `--output`
- **默认值** `experiments/dqn/<环境>-s<种子>-<UTC时间戳>`。
- **适用范围** 尚未创建的新目录，可用相对于项目根目录的路径。
- **用途与入口** 保存 `best.pt`、`final.pt`、日志、评估示例和曲线。 [`OUTPUT_ROOT`](../configs/dqn.py#L30) · [目录生成](../scripts/dqn.py#L117)

## 根据异常选择参数组合

- **拾钥、开门率低，训练日志也很少出现通关。** 先用默认学习率与折扣，将 DoorKey 的 `--epsilon-decay-steps` 从 `80000` 延到 `110000`，或单独把 `--epsilon-end` 从 `0.05` 提到 `0.08`。若已偶尔成功，但后段又退回原有行为，再试 `--buffer-size 80000` 以保留罕见经验。看到成功样本刚开始积累时，可单独延长预算。
- **曾经学会，但通关率或阶段完成率反复大起大落。** 先把 `--learning-rate 0.0005` 降到 `0.00025`。若仍频繁跳变，下一次试验可配合 `--target-every 1000`，或试 `--batch-size 128` 来减小抽样波动。每次比较跳变前后的同一批开局。
- **成功率稳定，但部分布局绕路或原地转向。** 先固定评估种子对比 `actions` 和 `optimal_actions`，确认卡在拾钥前、开门前还是门后。若训练数据覆盖了那类开局，可试把 `--learning-rate` 降到 `0.00025`，然后单独比较 `--gamma 0.97`。若那类布局的短动作序列很少被采到，可先比较较慢的 ε 衰减。用全批回合的最优路径达成率确认收益。
- **通关率和最优路径达成率仍缓慢上升。** 先保持其余参数，单独增加 `--steps`，例如 DoorKey 的 `200000 → 300000`。若曲线长时间变平且成功样本充足，再比较 `--train-every 2`，按环境步和实际耗时都记录结果。

以下命令给出 DoorKey 更新波动的一个可运行对照。把该组的其他训练种子也跑一遍后，再与同一批种子的默认配置比较。

```powershell
.\.venv\Scripts\python.exe -m scripts.dqn train --env MiniGrid-DoorKey-5x5-v0 --learning-rate 0.00025 --seed 42 --output experiments/dqn/doorkey-low-lr-s42
```

## 复测单个权重

```powershell
.\.venv\Scripts\python.exe -m scripts.dqn evaluate --checkpoint checkpoints/demo/dqn-doorkey-5x5.pt --seed 422 --episodes 1
```

这条命令在 JSON 的 `example` 中列出实际动作、参考最短动作和多走步数。评估使用权重里记录的地图。

### 权重文件

- **命令行** `--checkpoint`
- **默认值** 必填
- **适用范围** 对应环境的 DQN `.pt` 文件
- **用途与入口** 载入网络权重和地图标识。 [`evaluate()`](../scripts/dqn.py#L244)

### 复测局数

- **命令行** `--episodes`
- **默认值** 固定 Empty `1`、随机 Empty `48`、DoorKey `512`
- **适用范围** 正整数，最后一个种子在有效范围内
- **用途与入口** 单局排查可用 `1`，整批复测保留默认值。 [地图评估局数](../configs/dqn.py#L44)

### 复测起始种子

- **命令行** `--seed`
- **默认值** `20000`
- **适用范围** `0–4294967295` 内的整数
- **用途与入口** 设置独立评估的起始开局。 [`TEST_SEED`](../configs/dqn.py#L27) · [评估选项](../scripts/dqn.py#L295)

### 复测设备

- **命令行** `--device`
- **默认值** `cpu`
- **适用范围** `cpu` 或 `cuda`
- **用途与入口** 放置推理网络。 [评估选项](../scripts/dqn.py#L296)

### 复测输出

- **命令行** `--output`
- **默认值** 仅输出到终端
- **适用范围** 父目录已存在的新 JSON 路径
- **用途与入口** 把同一份报告额外保存到文件。 [JSON 写入](../scripts/dqn.py#L259)

## 复测多次独立训练

用配置相同、训练种子不同的运行目录。先对每组训练参数各做一次跨种子统计，再比较组与组。工具以相同评估种子复测各目录的 `final.pt`。`runs.csv` 逐训练种子列结果，`summary.json` 汇总有效种子数、均值、样本标准差和极值。没有通关的权重仍会纳入成功率和最优路径达成率，成功步数和多走步数留空。有效值少于两个时，样本标准差留空。 [匹配训练配置](../scripts/seed_statistics.py#L72) · [统计入口](../scripts/seed_statistics.py#L112)

先用相同配置训练两次，再复测下面两个新生成的目录。报告中的 `periodic_eval_seed_overlap` 为 0 时，复测与定期评估使用的开局种子互不重叠。

```powershell
.\.venv\Scripts\python.exe -m scripts.dqn train --env MiniGrid-DoorKey-5x5-v0 --seed 42 --output experiments/dqn/doorkey5x5-s42
.\.venv\Scripts\python.exe -m scripts.dqn train --env MiniGrid-DoorKey-5x5-v0 --seed 43 --output experiments/dqn/doorkey5x5-s43
.\.venv\Scripts\python.exe -m scripts.seed_statistics --runs experiments/dqn/doorkey5x5-s42 experiments/dqn/doorkey5x5-s43 --output experiments/comparisons/dqn-door-seed-repeat
```

### 运行目录

- **命令行** `--runs`
- **默认值** 必填
- **适用范围** 至少两个不同训练种子的匹配目录
- **用途与入口** 从各目录读取 `summary.json` 和 `final.pt`。 [配置与权重加载](../scripts/seed_statistics.py#L93)

### 每个权重的局数

- **命令行** `--episodes`
- **默认值** 固定 Empty `1`、随机 Empty `48`、DoorKey `512`
- **适用范围** 正整数，最后一个评估种子在有效范围内
- **用途与入口** 决定每个权重共用的评估局数。 [默认值应用](../scripts/seed_statistics.py#L185)

### 共享评估起始种子

- **命令行** `--eval-seed`
- **默认值** `20000`
- **适用范围** `0–4294967295` 内的整数
- **用途与入口** 固定各次训练后的复测开局。 [统计命令选项](../scripts/seed_statistics.py#L172)

### 复测设备

- **命令行** `--device`
- **默认值** `cpu`
- **适用范围** `cpu` 或 `cuda`
- **用途与入口** 统一各权重的推理设备。 [统计命令选项](../scripts/seed_statistics.py#L174)

### 统计目录

- **命令行** `--output`
- **默认值** `experiments/comparisons/seed-statistics-<UTC时间戳>`
- **适用范围** 尚未创建的新目录
- **用途与入口** 保存逐种子结果与汇总。 [目录生成](../scripts/seed_statistics.py#L180)
