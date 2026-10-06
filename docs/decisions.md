# 决策记录

每条：日期 + 决定 + 理由。只记已经由用户确认的决定。新的写在最上面。

## 2026-10-05 T1 第一种形式：I-query 与 I-command 的比较（结果详见 `agent-lab/handoffs/2026-10-05_t1-iquery.md`）

- **先做第一种形式**。理由：I-command 的结果和 checkpoint 都在，控制只有速度一个通道，比较最干净。
- **I-query 的记忆：key = value = [g; item]**，只存环境里编码时走过的 L 个位置（和 I-command 绑定的是同一批"位置–item"）；
  key_i = [g_i/√M; s_i/√Ns]（两部分各自归一到模长 1），取回 [ĝ; ŝ] = Σ a_i value_i，用任何一部分去查都取回整个槽。
  理由：第一种形式里目标没有内容线索，key 只有 item（Zheng 式）时构造上做不了；value 含 g，以后按内容查（变体 1）才能取回地址。
  备选：key 只有 grid 码；key 只有 item（只作不训练的对照）；key = CA3 的 place 码。
- **地址读回**：PFC 每步收到取回的地址 ĝ（full，接在 cue 后面，普通学习率）；t = 0 取回动物所在位置的槽（自下而上）。
  **配对的 I-command 对照**：读回里加 MEC 的 grid 码（`task.address_readback`），两者每步都拿到"地址 + item"，只差控制方式。
  备选：把起点的 grid 码作为输入（PFC 自己记、自己转）；PFC 用当前 item 按内容查自己的槽（两跳，内容 query 要高秩）。
- **query**：q = U_q V_qᵀ h（秩要扫；full = W_q），打分 = score_scale · q · key，softmax；不另设温度（PFC 学 ‖q‖）。score_scale = 10（训练方法，没有扫）。
- **纯 I-query**（没有想象速度）；trial 结构同 I-command：每步一个 query，第 t 步正确的槽 = 起点 + min(t, k)·d。
  备选：一次 query 直接点名终点；I-command + I-query（第一种形式里 query 多余，放到第二种形式）。
- **HPC → PFC 读回的秩不预设为低维**：item 读回主比较用学出来的 V 秩 32，另扫 {4, 16, 64}。
  理由：笔记和文献里没有 HPC → mPFC 低维的证据（Core Note 5.4 引的三篇都不是 HPC → mPFC；Julian 2026 说的是读回落在 PFC 的哪个子空间，任务变量只有一比特）；
  H1 只约束 PFC → HPC，读回落在哪个子空间是 H3；之前"读回秩 4 就够"是构造使然（已绑定位置的 ŝ 是干净的 item）。
- **训练**：同 I-command（GRU H = 128、5000 步、学习率规则、同一套测试集）；teacher forcing 时按正确槽取回（没有梯度穿过记忆），
  loss = 每步打分对正确槽的交叉熵 + 答案交叉熵；闭环测试用 soft 取回，另报 hard。I-query 5000 步没到 ceiling 时训练更久（15000 步）再下结论。
- **OOD**：新房间（同一个 scaffold 上另一处同样大小的房间，测试 trial 平移过去，只评估）、留出的 k（内插）、训练环境的数量（1D）。
  aliasing 在第一种形式里不影响含地址的 key，没做；k 的外推、多房间训练没做。

## 2026-10-05 T1 第二种形式变体 1：训练的 PFC（结果详见 `agent-lab/handoffs/2026-10-05_t1-rnn-cue.md`）

- **s̃ 直接从 X 的词表 one-hot 读出**（`pfc.content_source = "goal"`，同变体 2B 的内容通道），RNN 的 cue 只有 d 的 one-hot 和 k / k_max，RNN 看不到 X。
  理由：变体 1 里 RNN 用不到 X（答案在 A + kd，不重试）；秩 r 的 s̃ 最好也只是 X 在词表前 r 个主成分上的投影，秩 128 时回忆对约 0.84，
  从 H = 128 的状态读出（同 2A）到不了手工 ceiling。备选（作为对照跑过）：X 进 RNN、s̃ 从状态读出。
- **模式补全的开关 = 速度 softmax 里加一类"跳"**（1D 4 类、2D 6 类）。理由：接口规定补全的那一步不能有速度，两者本来互斥；同变体 2 的"停 = 不动"。备选：单独的门。
- **跳的那一步 s̃ 用 X 的模式监督（‖s̃ − X‖²/Ns），CA1 比较里 detach；teacher forcing 时 LEC 里放 PFC 自己的 s̃**（同变体 2）。
  已知后果：低秩线索下大部分训练 trial 回忆错、答案标签够不着，PFC 读答案也变差。备选：训练时放 X（`cue.content_teacher`，只作对照，默认关）；训练时加线索噪声。
- **s̃ 只在"跳"的那一步放进 LEC，之后清空**（x = 0，同手工版）；空的 LEC 不触发补全。备选：s̃ 一直留在 LEC 作 CA1 目标。
- **答案 = 词表（K = 256）softmax，最后一次读回之后读出**（同第一种形式）。trial 固定 T = k_max + 1 步：t = 0 在当前位置 P（环境里均匀随机）读回，t = 1 跳，t = 2..k+1 走 d，之后不动。
- **回忆错了不重试**（同 2026-10-03 的默认）；跳那一步 CA1 的 e 只记录、报告。
- **扫描**（一次一个变量，3 个 seed，1D、2D）：读回秩 {1, 2, 4, 8, 16, 32, 64, full} × {学出来的 V、随机 V}（内容 full）；内容线索的秩 {16, 32, 64, 96, 128, 160, 192, full}
  （读回 = 学出来的 V 秩 4）；线索噪声 f ∈ {0.1, 0.2, 0.3, 0.4} 只在测试时加（翻转 s̃ 分量的符号）。
- **对照**：不做模式补全、切断读回、切断内容线索、带噪的 s̃、切断速度、想象速度噪声；s̃ 从 RNN 状态读出；训练时放 X（`cue.content_teacher`）。
- 训练方法同第一种形式和变体 2（GRU H = 128、teacher forcing、作用在 CA1 输出上的权重的学习率按 fan-in 缩放）；内容通道普通学习率，初始 s̃ = 0。

## 2026-10-04 T1 第二种形式变体 2：训练的 PFC（结果详见 `agent-lab/handoffs/2026-10-04_t1-rnn-seek.md`）

- **先 2A、再 2B**：X 用词表编号的 one-hot（K = 256），和 d 的 one-hot 一起整个 trial 一直给着。2A：X 进 RNN 的 cell；2B：X 只进内容通道（s̃ 是编号的低秩查表），RNN 看不到 X。
  理由：CA1 的比较和读回都是线性的，读回 = (V 上半 − V 下半)ᵀŝ + V 下半ᵀs̃，PFC 知道 X 时第二项它自己能算，内容通道在信息上多余；
  2B 让 CA1 的比较成为必需，两者只差"X 进不进 RNN"。
- **s̃ₜ = U_c V_cᵀ hₜ₋₁（2B：U_c V_cᵀ·X 的 one-hot），每步直接用 X 的模式监督（‖s̃ − X‖²/Ns），读回里 detach**；t = 0（第一个指令之前）LEC 里没有内容。
  理由：s̃ 是"X 的样子"；不 detach 的话任务 loss 经 CA1 传回 s̃，PFC → LEC → CA1 → PFC 可以变成额外的记忆回路。
  备选：两种梯度都要；不监督、只靠任务梯度（e 的减法可以在 torch 里做，HPC 不需要可微）。
- **停 = 速度 softmax 里已有的"不动"；答案 = 第一次"不动"之前走的步数**，不加答案头。正确动作：前 k 步 d，之后不动。horizon T = k_max + 4（1D 20、2D 17）。
  备选：softmax 里另加一类"停"；单独的答案头读出 k。
- **不在场的目标训练、测试都放**：词表里、不在这个环境里的 item（1D 56 个、2D 60 个），份额同一个 k；正确 = 一直走 d、从不停。
  理由：不放的话训练里所有 trial 都在 k_max 步内停，PFC 可能学到"到 k_max 就停"的计时，对照测到的是计时而不是识别。备选：只在测试时出现。
- **扫描**（一次一个变量，3 个 seed，1D、2D）：2A 读回秩（学出来的 V 为主、随机 V 对照，内容通道 full）；2A 内容线索的秩 r_c ∈ {0, 1, 4, 16, 32, 64, full}，
  读回固定为学出来的 V 秩 4（2A 里第一个到 ceiling 的秩）；2B 读回秩，内容通道秩 128（= 2A 从 H = 128 维状态读出的上限，使两者只差"X 进不进 RNN"）。
- **对照**：不在场的目标、切断读回、切断内容线索（x = 0）、切断速度、想象速度噪声；r_c = 0（没有内容通道）；
  s̃ 照样监督但不放进 LEC（`seek.content_to_lec = false`，分开"有内容通道学得快"的两个原因）。
- 训练方法同第一种形式（GRU H = 128、teacher forcing、作用在 CA1 输出上的权重的学习率按 fan-in 缩放）；内容通道的权重用普通学习率，初始 s̃ = 0。

## 2026-10-03 T1 第一种形式：训练的 PFC（结果详见 `agent-lab/handoffs/2026-10-03_t1-rnn.md`）

- **先做第一种形式**（"往 d 走 k 步，那里是什么"，验证训练管道），再做变体 2。
- **PFC = GRU，H = 128**；vanilla 作为变体（同一个 config 只换 cell）。
- **item 词表 K = 256**（固定的随机 ±1 模式，Ns = 3600）。一个环境 = 房间 + 从词表里挑 L 个不同的 item 随机摆到 L 个位置（1D 200、2D 196；不重复，主实验没有 aliasing）。答案 = 对 K 类的 softmax。
  理由：K > L，以后才有"不在场"的 item（变体 2 的"目标没存过"、aliasing 时别的 item 不在场）。备选：K = L（每个环境是整个词表的排列）；K 远大于 L。
- **读回秩的扫描**：r ∈ {1, 2, 4, 8, 16, 32, 64} 和 full；学出来的 V 为主，固定随机 V 为对照；速度通道不扫（最多 5 类）；3 个 seed。
- **full 读回 = 没有瓶颈**：cell 的输入权重直接作用在 2Ns 维的 `[ŝ; e]` 上。GRU 的输入权重有 3H 行，所以 full 等价于秩 ≥ 3H = 384（vanilla 是 ≥ H）。
- **按环境划分训练 / 测试**：训练时每个 trial 一个新的随机摆放；验证、测试的摆放来自各自的随机数流，PFC 都没见过。所有 k 都在训练集里。
  OOD 的位置留在 config 里（`split.train_k` 留出的 k、`split.n_train_envs` 训练环境的数量），还没做。
- **问题和 trial 的结构**：1D track 200、k = 1–16；2D 14×14、k = 1–13（k 到 128 的长序列以后再加）。线索 = d 的 one-hot + k / k_max，整个 trial 一直给着。
  每个 trial 固定走 T = k_max 步，正确的动作是前 k 步 d、之后不动（PFC 自己数）；最后一次读回之后读出答案。
  teacher forcing 训练（loss = 每步速度的交叉熵 + 答案的交叉熵），闭环（PFC 自己 argmax 的动作驱动 HPC）测试。
  备选：k 用 one-hot（不可能泛化到没训练过的 k）；问题只在开头给（多一个工作记忆的要求）；PFC 自己决定何时作答；闭环比 teacher forcing 差很多时用 PFC 自己的动作训练。
- **想象速度的噪声只加在 PFC 移动的步上**（`pfc/bridge.py` 的 `HPCBatch`，默认）。
  理由：PFC 停下以后还要"不动"到第 T 步；噪声如果也加在不动的步上，正确率就不能和手工 PFC 的预测（k 步的噪声）比较。备选：每步都加（`noise_on_stay=True`，同 `interface.HPCLoop`）。
- **直接作用在 CA1 输出上的权重（学出来的 V；full 时 cell 对 `[ŝ; e]` 的输入权重）的学习率按 fan-in 缩放**：`lr × 720 / fan_in`（fan_in = 2Ns = 7200 时为 1e-4），其他权重 lr = 1e-3（Adam）。
  理由：所有权重同一个 lr 时，学出来的高秩 V 和 full 学不会数步（1D 秩 64 0.81、full 0.24，训练 2 万步也不变；随机 V 在所有秩下 ≥ 0.98）；整体降 lr、缩小初始权重都不行；
  只把这些权重的 lr 降到 1e-4 后，秩 ≥ 4 都 ≥ 0.98。Adam 下每个权重每步大约移动 lr，一步对输入驱动的改变约为 lr × fan_in，所以按 1/fan_in 缩放（同 μP 对 Adam 的做法）。
  现在这类权重的 fan-in 都是 2Ns，规则和固定的 1e-4 给出同一个值；Ns 改变、或比较读回维度不同的接口条件（例如 I-query 的矩阵）时，规则自动适用，不用逐个调。
  已知：指数（1/fan_in）来自上面的论证，没有扫；常数 720 按测过的 1e-4 标定；full 读回在 5000 步内还没到 ceiling（1D 0.875、2D 0.935，仍在上升）；秩 1 在这个 lr 下变差（V 几乎不学）。
  备选：固定 1e-4；按 1/√fan_in 缩放；full 训练更久。

## 2026-10-03 T1 第二种形式之后的默认（结果详见 `agent-lab/handoffs/2026-10-03_t1-goal.md`）

- **原则：先用满足需求的最简单形式，记下备选，不够用时再换。**
- **变体 2 的停止判据：固定阈值 θ = 1.0**（读回估计的 ‖e‖²/Ns 第一次 ≤ θ 就停，同上一条的设定）。
  已知后果（构造使然）：目标的 bit 翻转比例 f ≥ θ/4 = 0.25 时，full 读回永远停不下（目标处 ‖e‖²/Ns ≈ 4f）。
  备选：相对判据（e 相对于沿途基线的下降）；随目标的可信度调整 θ；走一段后取 e 最小的位置作答。
- **变体 1 回忆错了不重试**：PFC 只读出答案，不根据跳过去那一步的 e 采取行动。
  已知：full 读回下这个 e 能挑出回忆错的情况（AUC ≈ 1），但分界随线索噪声移动（回忆对时 ≈ 4f）。备选：e 大时换一个线索再跳；退回变体 2（从当前位置沿着走）。
- **编码模式的新奇信号保留**（CA1 的 e 在编码时作为新奇信号，检索时作为目标匹配信号）。
  理由：CA1 check 里熟悉 / 新位置的 e 能分开；同一个比较在 T1 第二种形式的检索里也起作用（检测回忆错误、判断到达）。
- **context 入口暂时沿用 PLAN 的设定**：I-command 与 I-internal 共用同一个入口，只有 context 的来源不同；先实现 ② `ca1`。
  三种入口都实现并比较，哪一种作为主结果之后再定；用户要改时再改。

## 2026-10-03 T1 第二种形式的手工 ceiling：设定

- **两个变体问不同的问题**：变体 1"按内容跳过去"问"从 X 所在的地方往 d 走 k 步，那里是什么"；变体 2"沿着走，走到为止"问"从这里往 d 走，几步到 X"。
  理由：跳过去只得到一个地址，PFC 看不到 MEC，得不到距离；要让两者回答同一个问题，需要一条 MEC → PFC 的通道，不在 I-command 里。
- **LEC 里只有一个内容信号；PFC 每步用一个开关决定它是否驱动 CA3 的模式补全**（cue 回忆，经 scaffold 纠错，MEC 被设到回忆出的地址）。
  开关关着时，LEC 内容只作为 CA1 的比较目标 x。理由：否则变体 2 一放进 X，CA3 就直接被拉到 X 的地址，不用走。
  变体 1 跳过去的那一步，CA1 拿 ŝ 和 LEC 里的 X 比较（回忆对了 e ≈ 0）；之后走 k 步时 LEC 清空（x = 0，同第一种形式）。
- **变体 2 的停止规则**：PFC 从读回估计 ‖e‖²/Ns（full 读回时精确），第一次 ≤ θ = 1.0 就停（目标处 0、其他已绑定位置约 2）；
  最多走环境边长那么多步，没停算"没找到"。方向 d 由问题给出；PFC 自己搜索方向留到以后。
- **扫描**（一次一个变量）：变体 1 扫线索噪声 f；变体 2 扫读回的秩、目标噪声 f、想象速度噪声 q。**aliasing 不在这次做**，看完两个变体的图再定。

## 2026-10-03 训练的 PFC 怎样发指令、怎样训练（阶段 2 用训练的 RNN 替换手工 PFC 时）

- **PFC → HPC 的每个通道用线性读出，写成低秩 `U Vᵀ`，秩是要扫的自变量；主模型不用 MLP。**
  理由：两区之间的通路看作 communication subspace，维度就是线性映射的秩（I-query 里 W_q、W_o 的秩；数据里用 reduced-rank regression 估计），
  线性读出的秩可以直接扫，也能和数据对比；MLP 的"维度"没有明确定义。RNN 本身是非线性的，需要的特征在 RNN 状态里算好，读出只负责投出去。
  秩为 r 的线性读出有 r·(N_pfc + N_target) 个参数，各接口条件容易匹配。MLP 读出只作对照：线性读出学不会时，用它分清问题在读出还是在 RNN。
- **各通道的形式**：速度 = 线性读出得到几种单位步的 logits（1D：±1、不动；2D：±x、±y、不动），softmax 选择，测试时取 argmax；
  内容线索 = 连续的 `s̃`（经 `U Vᵀ`），不是选类别；HPC → PFC 的读回 `Vᵀ[ŝ; e]` 由训练得到；答案 = 线性读出 + softmax。
- **先监督**：每步正确的单位步和最后的答案作为标签。这样梯度不需要穿过 HPC：HPC 是固定的环境，逐步把读回交给 RNN，速度用 teacher forcing 或 RNN 自己选的动作。
  所以 **HPC 保持 numpy、不需要可微**，PFC 和接口矩阵用 torch。需要梯度穿过 HPC 的情况（内容线索没有监督、改用 RL）出现时再处理。
- **答案的类别用固定的 item 词表**：K 种 item，每种有固定的 LEC 模式，环境把它们放在不同位置。aliasing（同一种 item 放两处）和"新环境"由此定义。K 和放法等训练时再定。

## 2026-10-03 T1 第一种形式的手工 ceiling（详见 `agent-lab/handoffs/2026-10-03_t1-handset.md`）

- **起点 = MEC 已经处在当前真实位置的精确 grid 状态**（动物站在那里）。第一种形式只用到想象速度这一个通道；起点由内容线索给出的情况属于第二种形式。
- **想象速度一步一个单位步，走 k 个时间步，步数由 PFC 数。** 理由：这是遍历，时长随距离增长，对应 Neupane 2024；精确路径积分下和"一次跳 k·d"数学上相同。
- **第一种形式里 PFC 不往 LEC 放东西：x = 0，e = −ŝ，答案从 ŝ 读出。**
  理由：PFC 不知道答案，没有目标内容可放；放真实观测的话，e 比较的是想象和现实，对这个问题没有用。
- **答案 = 终点的 item 是环境里 L 个 item 中的哪一个（分类）。** 手工 PFC 用理想解码器（读回空间里最近的 item 模板）作 ceiling，它不是模型的一部分。
- **读回 `Vᵀ[ŝ; e]`**：手工 ceiling 里用 full 和固定的随机 V（秩 1–16）。
- **想象速度的噪声用 `velocity` 模型**，只加在想象的行走上（编码和起点精确）。
- **T1 的 task 代码先放 agent-lab**（`hpcpfc_lab/t1_task.py`，不依赖 HPC 模型），比较接口条件时再整理进 `shared/`。**手工阶段用 numpy**，torch 等训练 RNN 时再定。
- **T1 第二种形式（"去 landmark X"）的手工 ceiling：两种找目标的方式都做**：
  (1) PFC 给出内容线索（目标 item）→ cue 回忆直接得到目标地址；(2) 从当前位置想象着走，直到 CA1 的 e ≈ 0。
  理由：两者对应不同的记忆场景，也就是不同的回忆方式。

## 2026-10-03 CA1 比较层（详见 `agent-lab/handoffs/2026-10-03_ca1-check.md`）

- **CA1 的预测 `ŝ = D h` 是线性的，不取 sign**（同 PLAN 的写法；实现在 `hpcpfc_lab/ca1.py`）。另外报告 `sign(ŝ)` 和 x 不同的 bit 比例。
  理由：`e = x − ŝ` 是连续量；保留 ŝ 的形状：在新位置 ŝ 是已存 item 的混合，偏到邻居时 ŝ 是干净的已存 item，`[ŝ, e]` 合起来才能区分两者。
  两种写法在熟悉位置（L ≤ Np）都是精确的，只在未绑定的位置不同。
- **"新位置"= 环境外、没绑定过的位置**，那里的观测是没绑过的随机 item。"熟悉位置放了新东西"不做（它在 CA1 上和"偏到邻居"的信号相同）。
- **CA1 sanity check 的设置**：沿用 T0 的 scaffold 和 item；主环境 L/Np ≈ 0.5（1D 长 200、2D 14×14），熟悉 vs 新另外扫 L；
  漂移用 `velocity` 噪声；检索模式的目标加翻转噪声 f（阶段 2 里 PFC 给出的目标是带噪的）。
- **阶段 1 到此收尾，进入阶段 2。** 检索模式下的部分匹配、aliasing 的目标、想象速度噪声不在阶段 1 单独做，留到阶段 2 手工设定指令时再看（记在 PLAN 的"待定的设计选择"）。
  理由：先尽快搭出整个模型的雏形；读完文献后模型还会调整，现在把底座的细节做透收益不大。

## 2026-10-03 路径积分的噪声（详见 `agent-lab/handoffs/2026-10-02_pi-noise.md`）

- **路径积分默认精确**（同 Vector-HaSH：每个模块内的置换）。**需要位置偏差时，用速度噪声**（`hpcpfc_lab/hpc/pi_noise.py` 的 `velocity`：每步以概率 q 多走一个单位步，所有模块相同）。
  目前只在 CA1 的 sanity check 里用。
  理由：项目的重点在 PFC 和 HPC 的交互，底座尽量简单、和 Vector-HaSH 一致。
  所有模块共用同一个速度输入，所以速度误差是共模的，位置估计只会偏到附近，状态始终是某个合法位置的码；PFC 给出的想象速度不准时，产生的也是这一类误差。
  另外三个候选（`module_slip`、`grid_gauss_argmax`、`grid_gauss_scaffold`）留在代码里，不作为主模型。
- **路径积分的每一步不跑 scaffold**（同 Vector-HaSH Fig. 4），scaffold 只在 cue 回忆时用。
  理由：scaffold 在整个 grid 范围上训练，argmax 之后的状态几乎都是它的不动点，跑了也不会改变；
  直接拿 scaffold 给 grid 活动上的噪声纠错，比模块内 argmax 差一个数量级以上。
- **item 保持随机 ±1，不做空间平滑**（同 Vector-HaSH 和 PLAN 的 LEC）。
  后果（构造使然）：CA1 的误差 `e` 只表示位置偏没偏，不表示偏多远；CA1 sanity check 相应地看 `e ≠ 0` 的比例随时间增大。
- **编码时用精确的路径积分**，噪声只加在之后的行走 / 检索里。理由：简单，和 Vector-HaSH 一致；编码时的误差会和绑定混在一起。

## 2026-10-02 伪逆绑定的截断（详见 `agent-lab/handoffs/2026-10-02_aliasing.md`）

- **新代码（`EpisodeMemory`）用伪逆绑定时，截断小奇异值用数值秩容差 `max(M, N)·eps`**（`np.linalg.matrix_rank` 的容差）；
  Vector-HaSH 的回归保留 numpy 的旧默认（`rcond = 1e-15`）。实现在 `hpcpfc_lab/hpc/sensory.py` 的 `pinv(A, cutoff)`。
  理由：同一个 item 绑定到多个位置时 item 矩阵秩亏，理论上为 0 的奇异值数值上约为 1e-15，有时会留在旧默认的截断之上，
  伪逆就会在两个位置之间给出不确定的分配（例：0.67 / 0.33，而不是 0.5 / 0.5）。没有重复 item 时两种截断结果相同（T0 逐项核对过）。

## 2026-10-02 T0 式的不训练检查（详见 `agent-lab/handoffs/2026-10-02_t0-walk-recall.md`）

- **T0 沿用 Fig. 2–3 的 scaffold**：1D 周期 (9, 16, 25)，2D 周期 (3, 4, 5)（两者的 grid 状态集合相同）；Np = 400，Ns = 3600，c = 0.6，θ = 0.5。
  环境是 grid 范围里的一段（1D）/ 一个房间（2D）；scaffold 固定，扫环境大小 L（L/Np = 0.25–9，最大的是整个环 / 环面）。路径积分保持精确，不加噪声。
  理由：同一个 seed 下 1D 和 2D 的 scaffold 完全相同，1D → 2D 只改变路径积分的几何，一次只改一个变量；
  1D 从 x = 0 开始的一段就是 Fig. 3 的"前 L 个模式"，可以直接用基线数字检查。
- **T0 的代码在探索阶段先放 agent-lab**（`hpcpfc_lab/hpc/t0_check.py`），不放 `shared/`。接入 PFC、各接口条件要在同一个 task 上比较时，再把 T0 的定义整理进 `shared/`。
- **aliasing 推迟**到 T0 之后的下一个小任务。

## 2026-10-02 阶段 1 重写 Vector-HaSH 的实现选择

- **用 numpy，不用 torch。** 理由：阶段 1 全是不训练的检查，numpy 最容易和原样运行的基线数字对比；到阶段 2 训练 PFC 时再决定是否移到 torch（以及 HPC 是否需要可微）。
- **1D 环和 2D 用同一套代码**，检查先在 1D 上做，再上 2D（T1 的捷径需要 2D）。
- 路径积分的噪声模型**未定**（暂定 grid 状态加连续噪声），见 `PLAN.md` 的"待定的设计选择"。
- **`W_pg` 的稀疏 mask 先原样复现 Vector-HaSH**（有放回地剪枝，实际连接概率约 `exp(−(1−c))`：名义 0.6 实际约 0.67，名义 0.1 实际约 0.41），
  在代码里命名为 `mask="vhash"`。理由：回归测试要逐 seed 对上基线；严格按概率 c 连接的变体以后需要时再加。
- **1D 回归用周期 (9, 16, 25)。** 理由：Fig. 2–3 的 `gen_gbook([9,16,25])` 在数学上就是这组周期的 1D 环，可以直接用它的基线数字。T0 用什么周期之后再定。
- **代码沿用 Vector-HaSH 的权重名**（`W_pg`、`W_gp`、`W_ps`、`W_sp`），docstring 里写明对应 PLAN 的 A、B、E、D。理由：和原代码对照时更好读。

## 2026-10-02 agent-lab 的代码结构（详见 `agent-lab/AGENTS.md`）

- **包名 `hpcpfc_lab`**，flat layout（`agent-lab/hpcpfc_lab/`）。core、shared 建包时用同一个前缀：`hpcpfc_core`、`hpcpfc_shared`。
  理由：三者互不相同、都不叫 `src`，从 import 语句就能看出代码来自哪个区域。
- **环境**：`agent-lab/.venv`，Python 3.13（Homebrew）；`pyproject.toml` 写宽松依赖、`requires-python >= 3.11`，`requirements.lock` 记精确版本。
  numpy 用 2.x（macOS 上是 Accelerate；numpy 1.26 的 OpenBLAS 在这台机器上 `pinv` 慢上千倍）。torch 等到 PFC 阶段再装。
- **目录**：`scripts/`（入口）、`scripts/external/`（在第三方模型的 venv 里跑，不 import `hpcpfc_lab`）、`configs/`、`tests/`、`handoffs/`。

## 2026-10-02 HPC 中新加组件的实现（详见 `docs/PLAN.md` 的"HPC 的实现"）

- **区分已有和新加**：LEC 的内容就是 Vector-HaSH 的 sensory layer（已有）；CA1 比较层、LEC 时间 context、context 入口是新加的，每一块都要先做不训练的 sanity check。
- **CA1 比较层**：借 Chen 2024 的原理，比较"预测"和"经 EC3 直接到达的输入"；预测来自 path integration + 一次性回忆，不来自训练出来的 CA3 RNN。
  编码模式下输出新奇信号，检索模式下输出"是否到达目标"。paper 1 中 CA1 不学习。
  理由：和 Vector-HaSH 的一次性绑定兼容，不引入第二套慢学习；同一个比较器同时服务 T0 和 T1。
- **时间 context 用 TCM**，只在 I-internal 里用。
- **I-internal 和 I-command 共用同一个 context 入口，只有来源不同。** 理由：这样两者的比较只回答"context 从哪来"，一次只改一个变量。
- **context 入口三种都实现**（`ca1`、`map`、`hpc`），**先实现 `ca1`**（`CA1 += C c`）。理由：不改动 scaffold，能直接接上连续的 context，最贴近 Re → CA1 的解剖。主结果用哪一种，等用户读完文献后再讨论。

## 2026-10-02 项目结构

- **一个 repo**（`hpc_pfc/`）同时装 core、agent-lab、shared、docs。
  理由：shared 是两边的共同基准，需要和两边一起版本化；task 定义改动时两边要在同一个 commit 里变；pod 上一次 clone 拿到全部；
  分开 repo 带来的隔离是假的，真正的隔离靠权限规则和 diff review。
- **core 和 agent-lab 靠规则隔离**：`.claude/settings.json` 禁止 agent 编辑 core 和 legacy；改 shared 需要用户确认；Codex 靠 `AGENTS.md`。
- **第三方模型放 repo 外，平铺**：`~/Dev/external/<模型>/`，各自独立环境，本 repo 的代码不 import 它们。
  理由：依赖隔离；同一模型可被多个项目共用；git 不会误加嵌套 repo。从属关系记在 `docs/external.md`。
- **结果放 repo 外**：`~/Dev/runs/hpc_pfc/`。理由：worktree 被清理时里面的结果会一起删掉；固定位置让主目录、worktree、pod 指向同一处。
- **路径通过环境变量**：`HPC_PFC_EXTERNAL`、`HPC_PFC_RUNS`，有默认值。
- **branch**：用户在主目录里用 `core/*`、`shared/*`；agent 一律在 worktree 里用 `lab/*`；未合并的 branch 删除前打 `archive/*` tag。
- **旧 Level 1/2A 代码**用 git subtree 搬进 `agent-lab/legacy_level12/`，保留历史（旧 run 记录的 commit 仍然有效），冻结。
  原 GitHub repo `hpc-pfc-agent-lab` 归档。

## 2026-09-29 科学方向（详见 Obsidian 核心笔记 v4.0）

- 核心问题定为"PFC 对海马检索的控制形式"，主假设是向有 scaffold 的记忆发出低维指令。
- paper 1 的 HPC 底座用 Vector-HaSH；非欧结构 / TEM 留到 paper 2。
- PFC 用 rate RNN，不用 DNC。
- Level 1/2A 的结果大多是构造使然，作为参照，不作为发现。
