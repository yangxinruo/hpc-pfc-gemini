# PLAN

> **草稿（2026-10-02），待用户审核。** 从用户的 Obsidian 核心笔记摘出执行需要的部分：
> `_Core Note v4.0 - PFC对海马检索的控制形式 - 2026-09-29`。
> "HPC 的实现"一节是 2026-10-02 和用户讨论后定的，比核心笔记更细；其余部分两者不一致时以核心笔记为准，并提醒用户更新这里。

## 当前阶段

**阶段 1（搭 HPC 底座）已收尾（2026-10-03）；阶段 2 已开始。** Vector-HaSH 已原样跑通并记下基线（Fig. 2–3 的 scaffold 与 cue 回忆、`Grid_place_tuning`、`11Rooms` 的路径积分；见 `agent-lab/handoffs/2026-10-02_*`）。
numpy 重写的最小 Vector-HaSH 已完成（`agent-lab/hpcpfc_lab/hpc/`，1D 环和 2D 同一套代码），用同样的随机数流逐 seed 复现了全部基线数字（`agent-lab/handoffs/2026-10-02_vhash-numpy-rewrite.md`）。
T0 式的不训练检查（只检查 HPC 底座：路径积分 + cue 回忆接成一个流程，位置 → item、item → 位置）在 1D、2D 上通过（`agent-lab/handoffs/2026-10-02_t0-walk-recall.md`）。
T0 里"每个接口条件能存能取"的部分等 PFC 接入后再做，那时把 T0 的定义整理进 `shared/`。
aliasing（同一个 item 绑定到两个位置）的不训练检查已记录（`agent-lab/handoffs/2026-10-02_aliasing.md`）。
路径积分噪声的四个候选已实现并比较（`agent-lab/handoffs/2026-10-02_pi-noise.md`），已定：默认精确，需要时加速度噪声（见 `decisions.md`）。
CA1 比较层已实现（`agent-lab/hpcpfc_lab/ca1.py`，ŝ 线性），三个不训练的 sanity check 在 1D、2D 上通过（`agent-lab/handoffs/2026-10-03_ca1-check.md`）。
为了尽快搭出雏形（读完文献后模型还会调整），阶段 1 到此收尾，更细的检查留到阶段 2 再看（见"待定的设计选择"）。

**阶段 2 第一步：T1 第一种形式（"往方向 d 走 k 步是什么"）的手工 ceiling 在 1D、2D 上通过**（2026-10-03，`agent-lab/handoffs/2026-10-03_t1-handset.md`）。
手工 PFC 发想象速度 → HPC 平移 grid → CA1 读出 → 低秩读回 → 理想解码器，闭环接通；精确条件下全对（构造使然，检查的是接口）。
想象速度加噪声时，正确率随 k 下降，和"多走的步净位移为 0"的概率一致；读回的秩不起作用（ŝ 落在已绑定位置时是干净的 item）。
I-command 的 HPC 一侧在 `agent-lab/hpcpfc_lab/interface.py`，手工 PFC 在 `agent-lab/hpcpfc_lab/pfc/handset.py`，task 在 `agent-lab/hpcpfc_lab/t1_task.py`。

**阶段 2 第二步：T1 第二种形式的手工 ceiling（两个变体）在 1D、2D 上通过**（2026-10-03，`agent-lab/handoffs/2026-10-03_t1-goal.md`）。
PFC 每步用一个开关决定 LEC 内容是否驱动 CA3 的模式补全（`interface.Command.complete`）。精确条件下两个变体全对（构造使然，检查的是接口）。
- 变体 1"按内容跳过去"（"从 X 所在的地方往 d 走 k 步，那里是什么"）：回忆正确率和 T0 的带噪 cue 一致；跳的那一步 CA1 的 e 能挑出回忆错的情况（full 读回 AUC ≈ 1，低秩读回差）。
- 变体 2"沿着走，走到为止"（"从这里往 d 走，几步到 X"）：full 读回每次都恰好停在目标；想象速度不准时从不停在错的位置（错误只是步数错或没找到）；
  低秩读回会提前误停，**读回的秩第一次起作用**（随机 V 需要秩 32–128），误停率可以定量预测。目标噪声 f ≥ θ/4 时固定阈值找不到目标（构造使然）。

**阶段 2 第三步：训练的 RNN 替换手工 PFC，T1 第一种形式在 1D、2D 上达到手工 ceiling**（2026-10-03，`agent-lab/handoffs/2026-10-03_t1-rnn.md`；设定见 `decisions.md`）。
GRU（H = 128）经低秩读回接 HPC（numpy，固定），监督训练（teacher forcing），在没见过的环境（item 摆放）上闭环测试：读回秩 ≥ 4 时闭环正确率 ≥ 0.98（多数 ≥ 0.99）；
切断读回 → chance，切断速度 → 起点的 item；想象速度带噪时正确率和手工 PFC 的预测一致。
- 读 item 只需要秩 4（随机 V 也一样）：已绑定位置的 ŝ 是干净的 item（构造使然），第一种形式里读回的秩不是瓶颈。
- 唯一的困难是数步，只在直接读 CA1 输出的可训练权重很多时出现（学出来的高秩 V、full），是 Adam 的步长问题；这些权重的学习率按 fan-in 缩放后解决（full 在 5000 步内还没到 ceiling）。
HPC 一侧的 bridge 在 `agent-lab/hpcpfc_lab/pfc/bridge.py`，训练的 PFC 在 `agent-lab/hpcpfc_lab/pfc/rnn.py`，任务、训练和评估在 `agent-lab/hpcpfc_lab/t1_rnn.py`。

**阶段 2 第四步：训练的 RNN 替换手工 PFC，T1 第二种形式变体 2（"从这里往 d 走，几步到 X"）在 1D、2D 上达到手工 ceiling**（2026-10-04，`agent-lab/handoffs/2026-10-04_t1-rnn-seek.md`；设定见 `decisions.md`）。
第一次用到内容通道 s̃：PFC 每走一步把 s̃ 放进 LEC，CA1 比较后读回；停 = 速度里的"不动"，答案 = 走的步数。X 是词表编号的 one-hot；2A 里 X 进 RNN，2B 里 X 只进内容通道（RNN 看不到 X）。
- 学出来的 V 读回秩 2–4 就到 ceiling（2A、2B 都是）；手工阈值规则要秩 32–64（它只用 ‖e‖ 一个数）。读回固定为随机 V、且 PFC 只能靠 CA1 的比较（2B）时要秩 16–32，接近手工规则。
- CA1 的比较和读回都是线性的，PFC 知道 X 时内容通道在信息上是多余的（构造使然，不训练的检查 D6 验证）：2A 里没有内容通道的模型也到 ceiling，只是学得慢；2B 里内容通道是必需的。
  训练出来的 PFC 用不用内容通道取决于读回的形式（学出来的 V 完全依赖；随机 V 秩 ≥ 8 和 full 读回大部分不依赖），所以"用了"不能当成"需要"的证据。
- 想象速度不准时从不停在错的位置，正确率 = 手工的 first-passage 预测；不在场的目标不停。
任务、训练和评估在 `agent-lab/hpcpfc_lab/t1_seek.py`，不训练的检查在 `agent-lab/hpcpfc_lab/t1_seek_check.py`，内容通道在 `agent-lab/hpcpfc_lab/pfc/rnn.py`。

**阶段 2 第五步：训练的 RNN 替换手工 PFC，T1 第二种形式变体 1（"从 X 所在的地方往 d 走 k 步，那里是什么"）在 1D、2D 上达到手工 ceiling**（2026-10-05，`agent-lab/handoffs/2026-10-05_t1-rnn-cue.md`；设定见 `decisions.md`）。
第一次用到 LEC → CA3 的模式补全：bridge 用每个摆放自己的 W_ps = P S_env⁺ 做 cue 回忆（和 Vector-HaSH 的回忆逐个相同）；PFC 第一步发"跳"（速度 softmax 里的一类）并把 s̃ 放进 LEC，
之后走 k 步、读出答案（词表 softmax）。s̃ 从 X 的词表 one-hot 读出（RNN 看不到 X），用 X 的模式监督。
- 读回秩 ≥ 4 时闭环 ≥ 0.99（学出来的 V、随机 V 都是），同第一种形式；切断读回 → chance，不做模式补全 → 答案是当前位置 + kd 处的 item，切断速度 → 答案是 X。
- **内容线索要高秩**：训练出来的 s̃ 回忆正确率正好等于秩 r_c 的上限（X 在词表前 r_c 个主成分上的投影），秩 ≈ 192 才 ≥ 0.98（≈ 词表大小 K = 256）。
  这依赖"s̃ 用 X 的模式监督"；为回忆本身优化的线索需要多少秩没有测。从 RNN 状态（H = 128）读出的 s̃ 回忆对只有 0.62–0.64。
- 低秩线索下，训练时放 PFC 自己的 s̃ 会让大部分训练 trial 回忆错、答案标签够不着，PFC 读答案也变差（秩 32 回忆对时答对 0.44–0.59；训练时放 X 的对照 0.93）。
- 带噪的线索（测试时）：回忆正确率 = 手工版 / T0；但训练里跳那一步的 e 总是 0，带噪时 e ≠ 0 让 PFC 数错步（full 读回严重，秩 4 几乎不受影响）。
任务、训练和评估在 `agent-lab/hpcpfc_lab/t1_cue.py`，不训练的检查在 `agent-lab/hpcpfc_lab/t1_cue_check.py`，模式补全在 `agent-lab/hpcpfc_lab/pfc/bridge.py`。

**阶段 2 第六步：T1 第一种形式上比较 I-command 与 I-query**（2026-10-05，`agent-lab/handoffs/2026-10-05_t1-iquery.md`；设定见 `decisions.md`）。
I-query 的 HPC 是 L 个槽的 key-value 记忆（key = value = [g; item]）：PFC 每步发 query，softmax 取回，收到取回的地址和 item；没有想象速度，PFC 自己把地址转一格。
内容寻址（key 只有 item）做不了第一种形式（目标没有内容线索，构造使然），所以这里比较的是"地址运算放在 PFC 还是 MEC"。
- 训练房间：query 秩 ≤ 4 在 chance，1D 秩 ≥ 8、2D 秩 ≥ 16 到约 0.97（手写 query 秩 4–6 / 8–12 就够，随机子空间要 ≈ 24）。
  I-query 学得慢：5000 步 0.97（错在 k = 1、2），15000 步 0.994 / 0.999；I-command 5000 步就到。
- **新房间**（同一个 scaffold 上另一处同样大小的房间，只评估）：I-command 不变（不加地址时逐项相同，构造使然）；
  I-query 1D 0.57–0.88、2D 0.04–0.41，训练到 ceiling 的 15000 步模型 1D 0.83、2D 0.10。失败在"把地址往 d 转一格"（2D 新房间每个移动步 0.54 对），复制地址没有问题。
- 训练环境的数量（1D）：I-query 要 64 个环境才接近 ceiling，I-command 16 个就到 0.97（I-query 更容易背地图）。留出的 k（内插）、item 读回秩 4–64 分不开两者。
- 配对的 I-command（读回里加 MEC 的地址）会用地址数步（切断 → 0.06–0.08），但在新房间里照样不变。
- 保留：两者都只在一个房间里训练；新房间的差距有一部分来自 MEC 的转动本来就精确、和位置无关（构造），测到的是"单房间训练的 GRU 学不到可迁移的转动"。
任务、训练和评估在 `agent-lab/hpcpfc_lab/t1_query.py`，记忆在 `agent-lab/hpcpfc_lab/pfc/query.py`，不训练的检查在 `agent-lab/hpcpfc_lab/t1_query_check.py`，新房间在 `agent-lab/hpcpfc_lab/t1_ood.py`。

下一步：**多房间训练的 I-query**（分开"接口本身"和"训练分布"；设定已定，见 `decisions.md` 2026-10-06；新开任务）。之后待用户定：T2；训练时 LEC 里放 PFC 自己的 s̃ 还是 X（或训练时加线索噪声）；变体 1 回忆错了要不要重试；为回忆优化的线索需要多少秩（内容线索算不算低维指令）；
aliasing 的目标（两个变体都有训练的 PFC 了）；CA1 误差的非线性变体（见"待定的设计选择"）；ŝ 不干净的条件下的变体 2（带噪的 s̃、L > Np）。

## 核心问题

PFC 对海马检索的控制是什么形式？三个候选，各对应一个已发表的模型族：

1. **高维内容 query**：PFC 学出 query，匹配海马里按内容存的 key（Zheng et al. 2025）。
2. **不需要 PFC 控制**：海马内部的时间 context 选出正确的经历（Hasselmo & Eichenbaum 2005）。
3. **向有 scaffold 的海马–内嗅记忆发出低维指令**：想象速度、context、内容线索、读 / 写模式。**主假设。**

## HPC 的实现

**分清哪些是 Vector-HaSH 已有的，哪些是新加的。** 新加的部分没有现成代码可以对照，每一块都要先做不训练的 sanity check。

| 组件 | 实现 | 来源 | 状态 |
|---|---|---|---|
| MEC | 多周期 grid modules，由速度驱动（真实速度或 PFC 的想象速度）；`g ← CAN(B h)` 纠错（cue 回忆时用；路径积分的每一步不用）。路径积分默认精确，可选速度噪声 | Vector-HaSH；速度噪声是新加的选项 | 已有 |
| DG / CA3 | `h = ReLU(A g − θ)`；`A` 随机固定，`B` 在建 scaffold 时学好后固定 | Vector-HaSH | 已有 |
| LEC：内容 | 就是 Vector-HaSH 的 sensory layer `s`；item 用固定的随机 ±1 向量（便于精确控制 aliasing）；`E = H S⁺`、`D = S H⁺` | Vector-HaSH | 已有 |
| PFC → MEC 想象速度 | PFC 每步给一个速度，驱动 MEC 的路径积分（精确；可选速度噪声） | Vector-HaSH 的路径积分 | 新：速度的来源是 PFC；已接通（手工 PFC，T1 第一种形式） |
| PFC → LEC 内容线索 | PFC 经低秩投影给出 `s̃`，之后走原有的 cue 回忆路径：`h0 = ReLU(E s̃)` → scaffold 纠错 → 读出。PFC 每步用一个开关决定 LEC 内容是否驱动这条模式补全；关着时只作 CA1 的比较目标 | Vector-HaSH 的通路 | 新：线索的来源是 PFC；已接通（手工 PFC，T1 第二种形式；训练的 PFC，变体 2 只作 CA1 的比较目标，变体 1 驱动模式补全） |
| CA1 比较层 | 见下 | 借用 Chen et al. 2024 的原理 | **新**；已实现，sanity check 通过 |
| LEC：时间 context | TCM，见下 | Howard & Kahana 2002；Hasselmo & Eichenbaum 2005 | **新**，只在 I-internal 里用（阶段 3） |
| context 入口 | 见下 | — | **新**（阶段 3） |

### CA1 比较层

保留 Chen 2024 的核心：CA1 比较"CA3 的预测"和"经 EC3 直接到达的输入"。
区别在于：**预测来自 path integration + 一次性回忆**，而不是训练出来的 CA3 RNN。

```text
g_{t+1} = PI(g_t, v_t)          # 按速度更新 grid 地址
h_{t+1} = ReLU(A g_{t+1} − θ)   # CA3：这个地址的索引
ŝ_{t+1} = D h_{t+1}             # CA3 → CA1：记忆中这里应该是什么（线性，不取 sign）
e_{t+1} = x_{t+1} − ŝ_{t+1}     # x：经 EC3 直接到达 CA1 的输入
CA1 输出 = [ŝ, e]               # 同时编码预测和误差（同 Chen 2024）
→ PFC：读出 U Vᵀ [ŝ; e]，秩 r 要扫（不预设为低维，2026-10-05）
```

- **编码模式**：`x` 是当前的真实观测，`e` 是新奇信号（熟悉的地方接近 0）。paper 2 用它决定何时写入。**保留**（2026-10-03，见 `decisions.md`）。
- **检索模式**：`x` 是 PFC 放在 LEC 里的**目标内容**；`e` 表示"想象走到的位置是不是目标"，到达时接近 0，供 PFC 判断何时停下。（这是本项目的设计，不是 Chen 的原文。）
  T1 第一种形式（"往 d 走 k 步是什么"）里 PFC 不知道答案，没有目标可放：`x = 0`，`e = −ŝ`，PFC 只读 ŝ（2026-10-03 决定）。
  这时想象速度不准、偏到环境里的邻居，ŝ 是一个干净但错的 item，PFC 从读回里看不出自己走错了。
  T1 第二种形式里检索模式的比较用上了：变体 1 跳过去后比较 ŝ 和线索（回忆对了 e ≈ 0），变体 2 用 e 判断到达（2026-10-03）。
  训练的 PFC（变体 2，2026-10-04）：比较和读回都是线性的，读回 = (V 上半 − V 下半)ᵀŝ + V 下半ᵀx；PFC 知道目标 X 时 x 那一项它自己能算，
  所以检索模式的比较在信息上是多余的（不训练的检查 D6），只在 PFC 不知道 X 时（变体 2B）是必需的。线性的比较也不能绕过读回的瓶颈（比较和降秩可以交换次序）。
- 模式由 PFC 给出（读 / 写模式信号）。
- CA1 在 paper 1 里**不学习**：`D` 已经由伪逆写好，相当于 Chen 模型里的 CA3→CA1 权重；不使用 Chen 的 Hebbian 规则。CA1 的维度等于 `N_s`。
- 写论文时要说明：因为 CA3 是一次性绑定，这个模型不复现 Chen 的"CA3 学得慢、CA1 反应快"。
- **sanity check**（不训练）：熟悉位置与新位置的误差分布能分开；path integration 加速度噪声后，`e ≠ 0` 的比例随时间（漂移的概率）增大；检索模式下到达目标时误差接近 0。
  item 是随机 ±1、没有空间平滑，所以 `e` 只表示位置偏没偏，不表示偏多远（构造使然）。
  **已通过**（2026-10-03，1D、2D，见 `agent-lab/handoffs/2026-10-03_ca1-check.md`）。"新位置"指环境外、没绑定过的位置。
  测得：只看 `e` 分不开"位置偏到环境内的邻居"和"新位置"（两者 `e` 都约为 2）；只看 `ŝ` 看不出位置偏了（`ŝ` 是邻居的干净 item）；`[ŝ, e]` 合起来能分开。
- **对照**：去掉 CA1，让 PFC 直接拿到 `ŝ` 自己比较。变体 2 里做了（不放内容 = 只读 ŝ、自己比较）：PFC 知道 X 时也到 ceiling，只是学得慢（2026-10-04）。

### 时间 context（TCM，只在 I-internal 里用）

```text
c_t = ρ c_{t−1} + β M x_t     # ρ 取值使 ‖c_t‖ = 1；M 是固定的随机投影
```

- **sanity check**：自相关随时间间隔衰减，ρ 控制衰减速度。

### context 入口

- **I-internal 和 I-command 共用同一个入口，只有来源不同**：I-internal 的 context 是 HPC 内部漂移的 TCM，I-command 的 context 由 PFC 经"Re"给出。
  这样两者的比较只回答"context 从哪来"，一次只改一个变量。
- 三种候选入口，**都要实现并比较**：

| 变体 | 做法 | 主要问题 |
|---|---|---|
| ② `ca1`（**先实现**） | `CA1 += C c`，对应 Re → CA1 | 不改变 CA3 取回什么；CA1 的轨迹依赖编码是构造出来的 |
| ① `map` | context 决定使用 scaffold 的哪一块区域（Vector-HaSH 的 splitter 实验是手动平移路径，这里改为由 context 决定） | 连续的 context 怎么变成离散的 map 选择，需要另外规定 |
| ③ `hpc` | `h = ReLU(A g + C c − θ)` | 会扰动 scaffold 的吸引子，要重新验证纠错是否成立 |

- 三种入口在"Re 失活"时的预测不同（例如 ② 预测只有 CA1 失去轨迹依赖编码，① 和 ③ 预测 CA3 也会失去），可能成为可检验的预测。

## PFC

rate RNN（GRU 或 vanilla），不用 DNC。先用监督训练。
手工 PFC（不训练）作为 ceiling：`agent-lab/hpcpfc_lab/pfc/handset.py`。训练的 RNN 接同一个接口（`agent-lab/hpcpfc_lab/interface.py`）。
每个 PFC → HPC 通道用低秩线性读出 `U Vᵀ`（秩要扫，不用 MLP）；速度是对几种单位步的 softmax；监督训练时 HPC 是固定的环境，不需要可微（PFC 用 torch，HPC 保持 numpy）；
答案的类别用固定的 item 词表（2026-10-03，见 `decisions.md`）。
训练的 PFC（T1 第一种形式，2026-10-03）：GRU，H = 128（vanilla 作为变体）；cell 的输入 = 线索 + 读回 `Vᵀ[ŝ; e]`（V 学出来；full = 没有瓶颈）；速度、答案都是线性读出 + softmax；
teacher forcing 训练、闭环测试；item 词表 K = 256，按环境（摆放）划分训练 / 测试；直接作用在 CA1 输出上的权重的学习率按 fan-in 缩放（见 `decisions.md`）。
变体 2（2026-10-04）：线索 = d 的 one-hot + X 的词表 one-hot（2B 里 X 不进 cell）；内容通道 s̃ = U_c V_cᵀ h（2B：U_c V_cᵀ·X 的 one-hot），每步用 X 的模式监督、读回里 detach；
停 = 速度 softmax 里的"不动"，答案 = 走的步数；不在场的目标训练、测试都放。
变体 1（2026-10-05）：线索 = d 的 one-hot + k / k_max（X 不进 cell）；模式补全的开关 = 速度 softmax 里加一类"跳"；s̃ = U_c V_cᵀ·X 的 one-hot，
只在"跳"的那一步放进 LEC（之后 LEC 清空），用 X 的模式监督、CA1 比较里 detach，teacher forcing 时放 PFC 自己的 s̃；答案 = 词表 softmax；回忆错了不重试。
I-query（T1 第一种形式，2026-10-05）：同一个 GRU、读回和答案头，没有速度头；query q = U_q V_qᵀ h（秩要扫），打分 = 10·q·key，softmax 取回；
PFC 每步收到取回的地址 ĝ（full，接在 cue 后面）和 item（读回秩 32）；teacher forcing 时按正确槽取回，loss = 打分对正确槽的交叉熵 + 答案交叉熵。

## 接口条件（自变量）

| 条件 | 内容 | 对应已有工作 |
|---|---|---|
| I-bottom-up | 只有 HPC → PFC | Xie et al. 2025 |
| I-internal | 没有自上而下通道，靠 HPC 内部的时间 context（经上面的 context 入口） | Hasselmo & Eichenbaum 2005 |
| I-query | PFC 学 query → softmax 取回 → 送回 PFC（T1 第一种形式已实现：L 个槽，key = value = [g; item]，2026-10-05） | Zheng et al. 2025 |
| I-command | PFC → {想象速度 → MEC，context → context 入口，内容线索 → LEC，模式}；HPC → PFC 经 CA1 读回 | 主假设 |
| I-command + I-query | 两者都有 | — |

每个通道扫秩（1、2、4、8……）。各条件的参数量、训练量要匹配。
**H1 只约束 PFC → HPC 的指令是低维的；HPC → PFC 读回的秩是扫描变量，不预设为低维**（2026-10-05，见 `decisions.md`）：
笔记和文献里没有 HPC → mPFC 低维的证据；Julian 2026 说的是读回落在 PFC 的哪个子空间（H3），不是读回的容量。

## 任务（task 定义放 `shared/`）

| 任务 | 目的 | 设计要点 | 优先级 |
|---|---|---|---|
| T0 路径积分与回忆 | sanity check，确认底座和每个接口条件能存能取 | 1D 环 / 2D 网格走一遍，每个位置绑定一个 item；位置 → item，item → 位置 | 必做 |
| T1 心理导航式检索 | H1：低维指令是否足以操控 scaffold 并泛化 | "往方向 d 走 k 步是什么"；"去 landmark X，途中经过什么"；操纵 aliasing、没走过的路径、新环境、k、接口秩 | 必做 |
| T2 轨迹依赖编码的来源 | H2：区分变量在记忆里 vs 在感觉流里 | T2a 连续交替 T-maze；T2b towers 类任务；模型内"Re 失活" | 必做 |
| T3 复现 Julian 2026 | H3：读回只改变 PFC 的 context 子空间 | Pro / Anti T-maze；delay 期把 HPC 钳制到某个 context | 必做（验证） |
| T4 反向检索 | 沿 trajectory 反向驱动 | "经过 X 之前经过了什么" | 最好做 |

## 阶段

| 阶段 | 内容 | 产出 / 决策点 |
|---|---|---|
| 0 文献收尾 | 读清单上的论文 | 一页定位说明 |
| 1 搭底座 | 原样跑通 Vector-HaSH（先 1D 后 2D），复现路径积分与 cue 回忆，记下基线数字；加 CA1 比较层并做它的 sanity check | T0 通过 |
| 2 T1 与接口比较 | PFC → LEC 线索、检索模式下的 CA1 目标匹配；先手工设定线索 / 指令得到 ceiling，再换训练出来的 RNN；比较 I-command 与 I-query；扫秩；测 OOD | H1 是否成立 |
| 3 T2 | TCM、context 入口（先 `ca1`，再 `map`、`hpc`）；T2a、T2b；模型内 Re 失活 | H2 的结果 |
| 4 验证与写作 | T3、读回子空间分析；有余力做 T4 | 短文 |

## 待定的设计选择（遇到时问用户）

- context 入口：三种都会实现，哪一种作为主结果，等用户读完相关文献（Ito 2015 等）后再讨论。
  暂时沿用上面"context 入口"一节的设定（I-command 与 I-internal 共用同一个入口，先实现 ② `ca1`），用户要改时再改（2026-10-03）。
- Ito 2015 有没有 CA3 的数据（决定入口之间的不同预测能否用数据检验）。
- aliasing 时内容 cue 指向多个地址，scaffold 纠错实际会怎样：**完全相同的 item 绑定到两个位置的情况已记录**（`agent-lab/handoffs/2026-10-02_aliasing.md`；结论由用户判断）。
  还没做：部分相同的 item（共享一部分 bit）、一个 item 绑定到三个以上位置、用路径积分或 context 消除歧义。
- 路径积分的噪声模型：**已定**（2026-10-03，见 `decisions.md`）。默认精确；需要时用速度噪声 `velocity`。四个候选的比较见 `agent-lab/handoffs/2026-10-02_pi-noise.md`。
- CA1 检索模式下，留到阶段 2 再看的三件事（2026-10-03 决定不在阶段 1 单独做，见 `agent-lab/handoffs/2026-10-03_ca1-check.md`）：
  - 部分匹配：环境外、和目标共享 grid 模块的位置，`e` 偏低（1 个 seed 的探查：共享 2 个模块时最低 0.78），目标模糊时可能被误判为"到了"。2D 的周期 (3, 4, 5) 小，更容易出现。
    T1 第二种形式变体 2（full 读回、θ = 1）里没有出现环境外的误停；但只在错过目标后继续直走时经过环境外，不是系统的测试（`agent-lab/handoffs/2026-10-03_t1-goal.md`）。
  - aliasing 的目标：同一个 item 绑在两个位置时，两处的 `e` 都是 0。还没做（T1 第二种形式按计划没做，看完两个变体的结果再定）。
  - 想象速度不准（`velocity` 噪声）时，想象的路径错过目标。T1 第一种形式里已测（正确率 = 净位移为 0 的概率，偏离是局部的，见 `agent-lab/handoffs/2026-10-03_t1-handset.md`）；
    第二种形式变体 2 里也已测：full 读回从不停在错的位置，错误只是步数错或没找到，正确率 = 第一次到达目标恰好在第 k 步的概率。
- CA1 的比较是否只在回忆时起作用：用户 2026-10-03 的意见是"CA1 的 predictive coding 的作用可能在回忆时才起效"。编码模式的新奇信号：**已定保留**（2026-10-03，见 `decisions.md`）。
- 目标带噪时的停止判据、回忆错了要不要重试：**暂用最简单的形式**（固定 θ = 1、不重试），备选记在 `decisions.md`，不够用时再换（2026-10-03）。
  训练的 PFC（变体 1，2026-10-05）：跳那一步 CA1 的 e 能分出回忆错（AUC ≈ 1），但 PFC 不用它；带噪的线索让 e ≠ 0（训练里没见过），反而让 PFC 数错步。
- 训练时 LEC 里放 PFC 自己的内容还是正确的内容（2026-10-05 提出，待用户定）：变体 1 默认放 PFC 自己的 s̃；低秩线索下大部分训练 trial 回忆错、答案标签够不着，PFC 读答案也变差。
  训练时放 X 的对照（`cue.content_teacher`，默认关）恢复读答案。备选：训练时加线索噪声；两者混合。以后 context 等通道也会遇到同样的选择。
- PFC 训练：**已定先监督**（2026-10-03，见 `decisions.md`）；需要行为自然涌现时（T2 / T3）再考虑 RL。
  T1 第一种形式里 teacher forcing 训练、闭环测试够用（闭环和 teacher forcing 只差在数步，2026-10-03）。
- T1 训练的 PFC 还没做的：vanilla RNN 变体；full 读回训练更久确认能到 ceiling。OOD 在 I-query 比较里做了（新房间、留出的 k 内插、训练环境的数量，2026-10-05）；
  还没做：k 的外推、aliasing、多房间训练。
- I-query（2026-10-05 起）还没做的：**多房间训练的 I-query**（每个 trial 换房间，测试用没见过的房间；区分"接口本身"和"训练分布"，决定 H1 里"泛化"那一半怎么写）；
  k 的外推；第二种形式变体 1 上的 I-query（用内容 X 查地址）和 I-command + I-query；aliasing（key 含地址时第一种形式不受影响，内容 key 会混淆）；
  score_scale（固定 10，没扫）；query 的参数量（key 含 3600 维 item，秩 r 的 query 有 3778·r 个参数）。
  变体 2 还没做的：ŝ 不干净的条件；分析学出来的 V（为什么低秩就够、为什么偏向用内容通道）。
  变体 1 还没做的：为回忆本身优化的线索（不用 X 的模式监督，需要梯度穿过模式补全或 RL）；训练时加线索噪声；回忆错了重试。
- 绑定的实现：沿用 Vector-HaSH 的 pseudo-inverse / Hebbian，还是其他。
- 什么时候从 1D 上 2D（T1 的 shortcut 需要 2D）。
- `W_pg` 的稀疏 mask：目前原样复现 Vector-HaSH（有放回地剪枝，实际连接概率约 `exp(−(1−c))`，不是 c）；是否改成严格按概率 c 连接，之后再定。改了以后基线数字不再适用。
- 接口秩的扫描范围。T1 第一种形式里读回的秩不起作用（ŝ 落在已绑定位置时是干净的 item）；秩要在 ŝ 不干净（未绑定的位置、L > Np、带噪的线索）或 PFC 训练之后才有意义。
  T1 第二种形式里秩开始起作用：变体 1 用 e 检测回忆错误、变体 2 用 e 判断到达，随机 V 需要秩 32–128。学出来的 V 是否需要更少（例如张成 item 词表时秩 ≈ 词表大小）留到训练 PFC 时看。
  训练的 PFC（第一种形式）读 item 需要秩 ≥ 4，学出来的 V 和随机 V 一样（ŝ 干净，构造使然）；秩要到变体 2 这类 ŝ 不干净的条件才会起作用（2026-10-03）。
  训练方法会影响秩的比较：读回的可训练参数多时，学习率不合适会让数步失败（已用按 fan-in 缩放的学习率解决，见 `decisions.md`）。
  训练的 PFC（变体 2，2026-10-04）：学出来的 V 秩 2–4 就够（PFC 知道 X 或不知道都一样）；读回固定为随机 V、PFC 只能靠 CA1 的比较时要秩 16–32。
  也就是说，秩只在"读回固定 + 只能靠 CA1 的比较"时是瓶颈；变体 2 里 ŝ 仍是干净的，ŝ 不干净的条件还没测。
  训练的 PFC（变体 1，2026-10-05）：读回秩 4 就够（同第一种形式）；**内容线索**（用 X 的模式监督）要秩 ≈ 192 才能可靠回忆（≥ 0.98，≈ 词表大小 K = 256），
  秩 128 约 0.82。内容线索是 I-command 里唯一需要高秩的通道；它算不算"低维指令"、为回忆优化的线索要多少秩，待用户判断。
  I-query（第一种形式，2026-10-05）：query 秩 1D ≥ 8、2D ≥ 16（手写下限 4–6 / 8–12，随机子空间 ≈ 24）；HPC → PFC 读回秩不再预设为低维，主比较用秩 32；
  item 读回秩 4–64 不起作用（attention 很尖，取回的 item 是干净的）。
- CA1 的误差是否非线性（2026-10-04 提出，待用户定）：线性的 e 下，CA1 的比较绕不过读回的瓶颈，PFC 知道目标时也不需要它（见"CA1 比较层"）。
  如果 CA1 的误差是非线性的（例如正、负误差两群各自整流，均值就是一个秩 1 的不匹配信号），CA1 在 Ns 维里比较、只送回低维信号，可能比 PFC 自己比较有优势。还没实现。
- T2a 怎样把回溯性编码和前瞻性编码分开。
