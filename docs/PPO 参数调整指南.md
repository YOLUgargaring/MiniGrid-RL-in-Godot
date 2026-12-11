# PPO 参数调整指南

本指南适用于项目自写的 MLP Actor–Critic PPO。请在项目根目录用 PowerShell 运行命令。单次试验通过命令行覆盖默认值。下文的试验区间用于当前地图，可按曲线逐步收窄。调一个参数组合时，要用固定的评估区间和相同的环境交互预算复现，并比较多个训练种子。

## 看懂成功、最短路线与阶段进度

- `evaluation.csv` 和 `learning_curve.png` 使用贪心策略。DoorKey 记录拾钥 `pickup_rate`、开门 `door_open_rate`、过门 `door_cross_rate` 和到达目标 `success_rate`。四项都以全部评估回合为分母。先找到第一个大幅下降的阶段，再看采样和优化指标。 [采样动作](../agents/ppo.py#L53) · [贪心动作](../agents/ppo.py#L31) · [阶段记录](../environments/doorkey_observation.py#L46) · [共用评估](../scripts/dqn.py#L30)
- `optimal_path_rate` 是成功且动作数等于最短步数的回合数除以全部回合数。`mean_optimal_steps` 是这批开局的平均最短步数，`mean_excess_steps` 是成功回合平均多走几步。最短路包含朝向、拾钥、开门等动作，每个都计一步。只要动作数相等就算最短，动作序列可以不同。 [最短路入口](../environments/shortest_path.py#L34)
- 训练时 PPO 根据概率分布采样，评估和演示时选概率最高的动作。排查绕路时，用同一开局的 `actions` 和 `optimal_actions` 对照实际动作与最短路线。

## 四个 PPO 内部指标

每个 rollout 优化后，在 `updates.csv` 写入一行数据，并按累计环境步数生成 `ppo_diagnostics.png`。熵、Approx KL 和 Clip Fraction 基于每个小批次更新前的策略输出，按样本数加权汇总所有优化轮次。Explained Variance 使用采样时的 Critic 预测。把四联图和 `learning_curve.png` 的训练步数对齐，观察一段持续变化以及同一时段的阶段完成率。 [更新逻辑](../agents/ppo.py#L64) · [CSV 写入](../scripts/ppo.py#L123) · [作图入口](../utils/ppo_diagnostics_plot.py#L8)

### Entropy · 策略熵

- **含义与范围** `entropy` 衡量每个状态的动作概率有多分散。以自然对数计算，当前 7 动作环境中范围为 `0–ln(7)`，上界约为 `1.946`。接近上界表示多个动作概率接近，接近 0 表示某个动作占据大部分概率。训练目标中的熵项是 `-entropy_coef × entropy`。 [熵与损失](../agents/ppo.py#L90)
- **如何判断** 训练前期熵较高常见。若拾钥和开门仍处于低位时熵已很低，策略可能过早集中在几种动作上。成功率很高时，熵下降也可能表示学到了更明确的动作。评估曲线仍绕路时，要回看对应开局的贪心动作。
- **怎么调** 前期早早塌缩可试 `--entropy-coef 0.02`，或者增加 `--rollout-steps` 收集更多状态。若已经稳定通关，后期仍保持高熵且最优率停滞，可试 `0.01 → 0.005`，用多种开局复查阶段完成率和转向。

### Approx KL · 近似 KL 散度

- **含义与范围** 令 `d` 为采样动作的当前对数概率减去采样时的对数概率。`approx_kl` 近似比较当前策略和采样策略的分布差异，用 `mean(expm1(d) - d)` 估计。接近 0 表示当前策略更新幅度小，理论值非负，没有固定上界。 [本项目估计式](../agents/ppo.py#L94) · [SB3 2.7.1 估计式](https://stable-baselines3.readthedocs.io/en/v2.7.1/_modules/stable_baselines3/ppo/ppo.html#PPO.train)
- **如何判断** 一段时间持续高于本次运行的常态、并伴随成功率下跌的 KL 峰值值得检查。`0.01–0.02` 可作为粗略警戒区间。实际以同一配置下的波动和评估表现为准。非常低的 KL 可能是稳定收敛，也可能是更新幅度太小。
- **怎么调** KL、裁剪比例同时上升且策略退化时，先减小 `--learning-rate` 或 `--epochs`。若已反复采到成功轨迹，KL 长期很低、裁剪很少且进展停滞，可单独试 `0.0001 → 0.00015`，观察下一轮有无大幅跳变。

### Clip Fraction · 超出裁剪区间的比例

- **含义与范围** `clip_fraction` 在 `0–1` 之间，表示采样动作的概率比 `r = exp(d)` 落在 `[1 - clip_ratio, 1 + clip_ratio]` 之外的样本比例。方向与优势符号共同决定裁剪是否实际改变某个样本的策略损失。 [概率比与裁剪](../agents/ppo.py#L25) · [比例计算](../agents/ppo.py#L95) · [PPO-Clip 目标](https://spinningup.openai.com/en/latest/algorithms/ppo.html#key-equations)
- **如何判断** 比例接近 0 表明大部分概率比留在区间内。若长期有两三成样本越界，同时 KL 上升、阶段完成率急降，优先检查更新是不是过猛。同一组概率比下收窄 `clip_ratio` 就可能提高此比例，跨配置比较时要一起看 KL。
- **怎么调** 越界比例和 KL 一起偏高时，优先减小学习率或减少轮数，再比较裁剪宽度。若只是裁剪提高而 KL 和阶段表现正常，先查看这个值是否由裁剪区间变窄引起。

### Explained Variance · 解释方差

- **含义与范围** `explained_variance = 1 - Var(目标 - 预测) / Var(目标)`。本项目用未标准化的 GAE 优势作为预测残差，用 rollout 的 Critic 预测加上该优势作为目标。最大为 1，可以低于 0。目标方差为 0 时，CSV 对应单元格留空，图中保留断点。遇到较大负值时，图会在 `[-1, 1]` 之外使用对数刻度，便于同时查看零附近的变化。 [评估实现](../agents/ppo.py#L64) · [GAE 目标](../buffers/rollout_buffer.py#L58)
- **如何判断** 接近 1 表示 Critic 捕捉到大部分目标的变化。接近 0 表示残差变化与目标变化相当，负值表示残差变化更大。该指标依据方差，对所有预测都偏高或都偏低的情况不敏感。目标几乎为常数时，微小误差就可能造成大幅负值，此时结合 `value_loss` 和阶段完成率看。
- **怎么调** 如果 rollout 中有多种回报、解释方差仍长期为负，且阶段完成率不稳，先试更长的 `--rollout-steps`。随后可试适度提高 `--value-coef`，例如 `0.5 → 0.65`，并同时检查 KL 和最优率。若高波动来自长回报链上的优势估计，可以再单独比较稍低的 `--gae-lambda`。

## 训练参数

参数都由 `python -m scripts.ppo train` 接收。两张 Empty 地图使用一套基础配置。DoorKey-5×5 和 DoorKey-6×6 共用步数、学习率、折扣、裁剪宽度和评估间隔的覆盖项。 [命令行入口](../scripts/ppo.py#L167) · [基础默认值](../configs/ppo.py#L30) · [DoorKey 覆盖项](../configs/ppo.py#L34)

### 训练地图

- **命令行** `--env`
- **默认值** `MiniGrid-Empty-5x5-v0`
- **适用范围** `MiniGrid-Empty-5x5-v0`、`MiniGrid-Empty-Random-6x6-v0`、`MiniGrid-DoorKey-5x5-v0`、`MiniGrid-DoorKey-6x6-v0`。
- **用途与入口** 选择环境和对应观测。 [`PPO_ENVIRONMENTS`](../configs/ppo.py#L4) · [`observation_spec`](../scripts/ppo.py#L35)

### 训练步数

- **命令行** `--steps`
- **默认值** 两张 Empty 为 `40000`，DoorKey 为 `200000`。
- **适用范围** 正整数。当前可比较 Empty `20000–80000`，DoorKey `100000–400000`。
- **用途与入口** 环境交互预算，按 rollout 采样到指定步数结束。 [Empty 默认值](../configs/ppo.py#L5) · [DoorKey 默认值](../configs/doorkey.py#L2) · [交互循环](../scripts/ppo.py#L62)
- **调大调小** 增加步数可以继续利用阶段曲线仍在改善的趋势。缩短便于排查实验，但稀疏奖励下可能只覆盖了探索期，甚至还没有采到通关经历。

### 训练种子

- **命令行** `--seed`
- **默认值** `42`
- **适用范围** `0–4294967295` 内的整数。同一配置可用 `42`、`43`、`44` 训练三次。
- **用途与入口** 控制网络初始化、按策略采样、训练回合布局以及小批数据的打乱顺序。 [`SEED`](../configs/ppo.py#L6) · [随机数初始化](../scripts/ppo.py#L33) · [范围校验](../scripts/q_learning.py#L175)

### 隐藏层宽度

- **命令行** `--hidden-size`
- **默认值** `128`
- **适用范围** 正整数。当前 MLP 可比较 `64`、`128`、`256`。
- **用途与入口** 设置 Actor 与 Critic 共用的两层隐藏层各自的宽度。 [`HIDDEN_SIZE`](../configs/ppo.py#L7) · [`ActorCritic`](../networks/actor_critic.py#L7)
- **调大调小** 增大可以区分更多布局、朝向和阶段，也会增加推理与优化耗时。减小有利于提速，但需要检查多种开局的路径表现及价值估计。

### 每批 rollout 的采样步数

- **命令行** `--rollout-steps`
- **默认值** `250`
- **适用范围** 正整数。当前地图试 `128–2048`，通常先比较 `250`、`500`、`1000`。
- **用途与入口** 设置开始一轮优化前，从单环境最多采集的转移数。到评估点或预算末尾时可能提前收尾。评估间隔取其整数倍可减少非完整 rollout。 [`ROLLOUT_STEPS`](../configs/ppo.py#L16) · [rollout 长度](../scripts/ppo.py#L63)
- **调大调小** 调大有机会覆盖更多状态和通关样本，优势估计有更多连续转移，固定预算中采样策略的更新轮次减少。调小可以更快用新策略接着采样，单批样本的阶段分布更容易波动。

### 批大小

- **命令行** `--batch-size`
- **默认值** `64`
- **适用范围** 正整数，通常用 `32–256` 且不超过 rollout 步数。程序会用较小的尾批，超过 rollout 大小时每轮用整批。
- **用途与入口** 控制一批 rollout 在每轮优化时如何拆为小批。例如 250 步按 64 拆为 64、64、64、58。 [`BATCH_SIZE`](../configs/ppo.py#L17) · [拆分小批](../agents/ppo.py#L80)
- **调大调小** 调大通常减小梯度抽样噪声，同时固定 rollout 和轮数下 Adam 更新次数也更少。调小增加更新次数，留意 KL 和裁剪比例是否随之上升。

### 每批优化轮数

- **命令行** `--epochs`
- **默认值** `6`
- **适用范围** 正整数，优先比较 `3–10`。
- **用途与入口** 规定同一批 rollout 重新打乱并遍历优化的次数。 [`EPOCHS`](../configs/ppo.py#L18) · [优化循环](../agents/ppo.py#L80)
- **调大调小** 调大可以从当前数据做更多更新，也会让策略更容易偏离采样时的策略。调小常用于 KL、裁剪比例和阶段退化同时出现时。

### 学习率

- **命令行** `--learning-rate`
- **默认值** 两张 Empty 为 `0.0003`，DoorKey 为 `0.0001`。
- **适用范围** 有限的正数。当下优先比较 `0.00005–0.0003`，DoorKey 可试 `0.00005`、`0.0001` 和 `0.00015`。
- **用途与入口** 控制 Adam 对 Actor、Critic 和共用特征层的更新幅度。 [Empty 默认值](../configs/ppo.py#L19) · [DoorKey 默认值](../configs/doorkey.py#L11) · [Adam 初始化](../agents/ppo.py#L44)
- **调大调小** 调大可能更快从成功样本中学到有效动作，也可能使更新后已经学会的转向失效。调小会使更新温和，需要更多预算才看得到幅度相近的进展。

### 折扣因子

- **命令行** `--gamma`
- **默认值** 两张 Empty 为 `0.90`，DoorKey 为 `0.98`。
- **适用范围** `0–1`。Empty 可试 `0.85–0.98`，DoorKey 可在 `0.96–0.995` 小幅比较。
- **用途与入口** 控制未来回报对当前优势和价值目标的影响。 [Empty 默认值](../configs/ppo.py#L8) · [DoorKey 默认值](../configs/doorkey.py#L6) · [GAE 中使用折扣](../buffers/rollout_buffer.py#L14)
- **调大调小** 调大有利于远处的终点奖励影响到早期拾钥，也弱化了折扣带来的长短路径差异。原始奖励仍随通关步数增加而降低。调小在成功率较高时可用于验证策略是否会选择更短路线，同时复核钥匙和开门能否保持。

### GAE 衰减系数

- **命令行** `--gae-lambda`
- **默认值** `0.95`
- **适用范围** `0–1`。先比较 `0.90–0.99`。
- **用途与入口** 控制 TD 残差序列按 `gamma × gae_lambda` 向前传递的权重，影响优势估计和 Critic 目标。 [`GAE_LAMBDA`](../configs/ppo.py#L20) · [`generalized_advantages()`](../buffers/rollout_buffer.py#L14)
- **调大调小** 调大能利用较远的实际回报，减弱对当前 Critic 的依赖，也可能提高样本方差。调小让优势估计更短、更依赖当前 Critic，价值估计不准时可能加大偏差。

### 概率比裁剪宽度

- **命令行** `--clip-ratio`
- **默认值** 两张 Empty 为 `0.2`，DoorKey 为 `0.1`。
- **适用范围** 严格大于 `0`、小于 `1`。当前可试 `0.08–0.30`，DoorKey 先用 `0.08–0.20` 小幅比较。
- **用途与入口** 决定 PPO-Clip 策略损失的裁剪区间。 [Empty 默认值](../configs/ppo.py#L21) · [DoorKey 默认值](../configs/doorkey.py#L12) · [裁剪实现](../agents/ppo.py#L25)
- **调大调小** 调大允许更宽的概率比区间，策略可能改进更快，也更容易产生较大的变化。调小会更早削弱部分样本继续拉大概率比的动力，区间外的比例可能上升。梯度更新后的策略仍需用 Approx KL 和评估检验。

### Critic 损失权重

- **命令行** `--value-coef`
- **默认值** `0.5`
- **适用范围** 有限的非负数，优先试 `0.25–1.0`。
- **用途与入口** 乘在价值均方误差上的系数。同一损失通过共用特征层优化两个输出头。 [`VALUE_COEF`](../configs/ppo.py#L22) · [组合损失](../agents/ppo.py#L91)
- **调大调小** 调大会加重拟合价值目标对共用层的影响，价值估计落后时可以尝试。过大可能挤压策略优化的作用。调小可降低 Critic 梯度的影响，也可能使优势估计长期不稳。

### 熵权重

- **命令行** `--entropy-coef`
- **默认值** `0.01`
- **适用范围** 有限的非负数，当前可试 `0–0.05`，先比较 `0.005`、`0.01`、`0.02`。
- **用途与入口** 加强熵对联合损失的作用，使训练采样保留一定动作多样性。 [`ENTROPY_COEF`](../configs/ppo.py#L23) · [熵项](../agents/ppo.py#L91)
- **调大调小** 调大可延缓过早确定动作，但已经稳定学习时也会给低收益动作更多采样机会。调小可能让已学到的动作排序更明确，过早时也会减少找到其他路线的机会。当前 `0.03` 的训练检查点要用逐开局的最优率判断效果。

### 梯度范数上限

- **命令行** `--max-grad-norm`
- **默认值** `0.5`
- **适用范围** 有限的正数，先在 `0.3–1.0` 内比较。
- **用途与入口** 反向传播后，对 Actor、Critic 与共用层的全局梯度做范数裁剪。 [`MAX_GRAD_NORM`](../configs/ppo.py#L24) · [梯度裁剪](../agents/ppo.py#L103)
- **调大调小** 调大让较大梯度较少被缩放，更新可能更激进。调小可以缓解单次大梯度，但频繁触发时会压低更新幅度。用 KL 和阶段进展配合判断。

### 定期评估间隔

- **命令行** `--eval-every`
- **默认值** 两张 Empty 为 `2500`，DoorKey 为 `10000`。
- **适用范围** 正整数。DoorKey 可用 `5000–20000`，优先取 `rollout-steps` 的整数倍。
- **用途与入口** 决定贪心评估及筛选 `best.pt` 的频率。第 0 步和最后一步也评估。检查点可能改变 rollout 的分割，同组对照时请固定该值。 [Empty 默认值](../configs/ppo.py#L9) · [DoorKey 默认值](../configs/doorkey.py#L3) · [检查点步数](../scripts/ppo.py#L46)

### 定期评估局数

- **命令行** `--eval-episodes`
- **默认值** 固定 Empty 为 `1`，随机 Empty 为 `48`，DoorKey 为 `96`。
- **适用范围** 正整数，`eval_seed + eval_episodes - 1` 不超过 `4294967295`。DoorKey 日常可用 `48–128`。
- **用途与入口** 控制每个检查点的评估样本数。局数增加更有机会覆盖少见开局，也延长评估时间。 [`EVAL_EPISODES`](../configs/ppo.py#L10) · [按地图应用默认值](../scripts/ppo.py#L218)

### 定期评估起始种子

- **命令行** `--eval-seed`
- **默认值** `10000`
- **适用范围** `0–4294967295` 内的整数，最后一局的种子也须满足该范围。
- **用途与入口** 设置各检查点按顺序重置的首局种子。做参数对照时使用同一评估区间。 [`EVAL_SEED`](../configs/ppo.py#L11) · [重置种子](../scripts/dqn.py#L46)

### 计算设备

- **命令行** `--device`
- **默认值** `cpu`
- **适用范围** `cpu` 或 `cuda`。使用 `cuda` 要求当前 PyTorch 能访问显卡。
- **用途与入口** 指定网络采样、推理和优化所用的设备，CPU 线程数默认 `1`，可在配置中修改。比较耗时时，固定环境预算、训练种子和其余参数。 [设备和线程](../configs/ppo.py#L13) · [设备检查与线程设置](../scripts/ppo.py#L219)

### 输出目录

- **命令行** `--output`
- **默认值** `experiments/ppo/<环境>-s<种子>-<UTC时间戳>`。
- **适用范围** 尚未创建的新目录，可用相对于项目根目录的路径。
- **用途与入口** 保存权重、训练和评估日志、优化指标与两张曲线图。 [`OUTPUT_ROOT`](../configs/ppo.py#L28) · [目录生成](../scripts/ppo.py#L31)

## 根据异常选择参数组合

- **拾钥或开门很少成功，熵已经很低。** 先把 `--entropy-coef` 从 `0.01` 调到 `0.02`。再观察采样是否仍很难得到含回报的 rollout，必要时试 `--rollout-steps 500` 并给足预算。如果已经反复采到通关，却很少将回报传播到较早阶段，可单独比较 `--gae-lambda 0.97` 或 `--gamma 0.99`。
- **已学会通关，成功率突然跌落，KL 和 Clip Fraction 在同段上升。** 学习率先从 `0.0001` 降到 `0.00005–0.000075`，或把 `--epochs` 从 `6` 减到 `4`。还存在尖峰时，再试适度增大批大小或将裁剪区间小幅收窄到 `0.08`。观察通关、阶段率和 KL 有没有共同恢复。
- **阶段率长期停滞，KL 和 Clip Fraction 都很小。** 若已反复采到完整成功轨迹，可试把 `--learning-rate` 提到 `0.00015`，先保持 `--clip-ratio 0.1 --epochs 6`。若训练中几乎没通关，先沿第一种情况补充探索和有效样本。
- **价值估计长期不稳定。** 目标回报有差异、解释方差持续为负且 `value_loss` 偏高时，先试 `--rollout-steps 500`。再单独试 `--value-coef 0.65`。若依然有大幅波动，可把 `--gae-lambda` 从 `0.95` 小幅降到 `0.92` 作对照，同时检查拾钥和开门学习是否变慢。
- **已稳定通关，平均成功步数或最优路径达成率停在次优。** 先用 `--seed 422 --episodes 1` 一类的复测定位多走的动作，并在完整评估中看同类状况出现多少。后期高熵时可试 `--entropy-coef 0.005`。若熵早已很低且固定绕行，先用更充分的采样或略高的熵系数验证能否发现替代转向。若成功稳定但长短路线仍分不清，再小幅对照 `--gamma 0.97`，用全批最优率、多走步数和阶段率共同验收。

下面的命令适合做一次较小学习率的稳定性对照。

```powershell
.\.venv\Scripts\python.exe -m scripts.ppo train --env MiniGrid-DoorKey-5x5-v0 --learning-rate 0.000075 --seed 42 --output experiments/ppo/doorkey-low-lr-s42
```

## 复测单个权重

```powershell
.\.venv\Scripts\python.exe -m scripts.ppo evaluate --checkpoint checkpoints/demo/ppo-doorkey-5x5.pt --seed 422 --episodes 1
```

在 JSON 的 `example` 中查看 `actions`、`optimal_actions`、`excess_steps` 和阶段里程碑。现有权重可以直接复测最短路线和阶段。四项内部指标需要 rollout 采样时的概率和价值预测，由带诊断日志的训练生成。选演示权重时，用同批起点分别复测 `best.pt` 与 `final.pt`。项目在定期评估中先按通关率、再按原始平均回报选 `best.pt`。 [权重复测](../scripts/ppo.py#L145) · [最佳权重选择](../scripts/ppo.py#L112)

### 权重文件

- **命令行** `--checkpoint`
- **默认值** 必填
- **适用范围** 对应环境的 PPO `.pt` 文件
- **用途与入口** 载入权重和地图标识。 [`evaluate()`](../scripts/ppo.py#L145)

### 复测局数

- **命令行** `--episodes`
- **默认值** 固定 Empty `1`、随机 Empty `48`、DoorKey `512`
- **适用范围** 正整数，最后一个种子在有效范围内
- **用途与入口** 单局排查用 `1`，整批复测保留默认值。 [地图评估局数](../configs/ppo.py#L41) · [加载复测局数](../scripts/ppo.py#L149)

### 复测起始种子

- **命令行** `--seed`
- **默认值** `20000`
- **适用范围** `0–4294967295` 内的整数
- **用途与入口** 选择复测开局序列。 [`TEST_SEED`](../configs/ppo.py#L12) · [评估选项](../scripts/ppo.py#L198)

### 复测设备

- **命令行** `--device`
- **默认值** `cpu`
- **适用范围** `cpu` 或 `cuda`
- **用途与入口** 放置推理网络。 [评估选项](../scripts/ppo.py#L199)

### 复测输出

- **命令行** `--output`
- **默认值** 仅输出到终端
- **适用范围** 父目录已存在的新 JSON 路径
- **用途与入口** 把同一份报告额外保存到文件。 [JSON 写入](../scripts/ppo.py#L161)

## 复测多次独立训练

训练种子决定一次独立训练的随机过程，评估种子决定复测用的开局。请用训练配置相同、训练种子不同的若干运行做一次统计，换一组参数就另做一次。工具用同一批开局复测各目录的 `final.pt`。`runs.csv` 列各训练种子的结果，`summary.json` 列每项指标的有效种子数、均值、样本标准差与极值。没有成功回合的训练种子仍参与成功率和最优路径达成率统计，成功步数和多走步数记为空。有效值少于两个时，样本标准差留空。 [匹配训练配置](../scripts/seed_statistics.py#L72) · [统计入口](../scripts/seed_statistics.py#L112)

先用相同配置训练两次，再复测下面两个新生成的目录。报告中的 `periodic_eval_seed_overlap` 为 0 时，复测与定期评估使用的开局种子互不重叠。

```powershell
.\.venv\Scripts\python.exe -m scripts.ppo train --env MiniGrid-DoorKey-5x5-v0 --seed 42 --output experiments/ppo/doorkey5x5-s42
.\.venv\Scripts\python.exe -m scripts.ppo train --env MiniGrid-DoorKey-5x5-v0 --seed 43 --output experiments/ppo/doorkey5x5-s43
.\.venv\Scripts\python.exe -m scripts.seed_statistics --runs experiments/ppo/doorkey5x5-s42 experiments/ppo/doorkey5x5-s43 --output experiments/comparisons/ppo-door-seed-repeat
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
- **用途与入口** 统一每个权重复测的样本数。 [默认值应用](../scripts/seed_statistics.py#L185)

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
