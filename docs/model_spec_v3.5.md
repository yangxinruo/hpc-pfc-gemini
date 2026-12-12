# 模型规格 v3.5.1（完整版）｜EC 分层、CA1 的 rate remapping、RLS 写入与物体补全

> **当前版本（2026-12-12）**　`preset_config("v3.5.1")` 在 v3.5 上增加两个同一步完成的恒等中继。文件沿用原路径，`"v3.5"` 预设继续可用。
> 内容整理自增量规格 v3.1–v3.5、任务规格 v2.0 / v2.1（Obsidian `hpc-pfc-model/`）和 repo 的 `lab/v3.4-m0` 代码（`fb7a5b8`，v3.4 已实现部分的约定）。
> v3.5 和 v3.5.1 均已实现。第 4.2 节列出实际预设。第 5–9 节保留 11 月的任务设计、检查计划和当时的待定项，历史实验数值沿用其原参数。解剖依据与简化见 [连接对照](connectivity.md)。
> - **标注。** **已定**：用户确认过。**agent 定**：Claude 的假设，可以换。**待定**：等用户定。⚠️：凭记忆的文献或没核实的生物学对应。
> - **数的来源。** 标"repo"的数是在 repo 的 `step()` 上、3 个 seed 量的；标"临时"的来自不进 repo 的 numpy 脚本（单个 landmark，见第 11 节），只当估计。

---

## 0. 一页总结

模型 = **PFC**（GRU 控制器）+ **海马**（MEC → CA3 → CA1 ↔ EC）。一个 episode 里，海马在 landmark 上一次写入"这里有什么"；查询时 PFC 发指令让海马的指针移动、按内容跳转，读回物体、空白、失配和存在 landmark 上的路线方向，再给出答案。

1. **地址。** MEC 是 5 个模块的连续相位 grid（30 维）。CA3 是规则铺开的位置细胞（1156 个，每个位置约 12 个放电）。HPC 的慢权重全部是构造出来就固定的。
2. **CA1 带 rate remapping。** 每个 CA3 细胞配 8 个 CA1 细胞（共 9248 个），位置野和 CA3 相同。每个 CA1 细胞对每个环境有一个固定的对数正态增益。换环境时位置野不动，rate 各自变。同一个位置两个环境的 CA1 pattern 余弦约 $e^{-m_e^2}$（默认 $m_e$ = 0.5 时约 0.78）。
3. **内容用伪逆写（在线形式是 RLS）。** CA1 → EC 深层的快突触，始终是"把每个存过的 key 精确送到它的内容"的最小范数线性映射。同一个 landmark 在两个环境存两样东西，读回时互不混入；只在一个环境存过的东西，到相似的环境里还读得到约 $\rho$ 份（沿用）。
4. **读出以后在本 episode 的物体词表上软补全。** "有没有东西"（空白）按补全之前的强度判断；失配用补全之后的内容算。
5. **按内容跳转。** CA1 默认用带环境先验的反向 RLS 从线索取回位置 pattern，经固定权重得到 MEC 深层的候选位置，再交给浅层处理未命中回退和移动。
6. **PFC** 每步读 HPC 的读数（看到的物体、读回的物体、空白、失配、进入 / 离开方向、位置读出 $r$），发移动或跳转指令、线索和答案；靠模仿脚本控制器训练。
7. **任务。** 稀疏 landmark 上的路线任务：6 个基础任务、3 个用位置读出的空间任务、第一个需要 context 的任务（同一块场地两种"颜色"）。
8. **v3.5.1 的改动。** LEC V → 浅层只转发 PFC 线索，MEC V → 浅层只转发跳转候选。两个接口分别可替换，无参数、无延迟，不复制状态。保留原来的 CA3 位置出口、环境增益和所有学习规则。

**和 v3.4 相比只改了这些**（v3.4 是 v3.5 的一组开关取值，第 4.2 节）。前四行是 v3.5 的四处改动，后两行是跟着变的：

| 项目 | v3.4 | v3.5 | 状态 |
| --- | --- | --- | --- |
| context | 关（备选 `"paths"`） | `"gain"`：每个 CA1 细胞每个环境一个固定增益 | 已定 11-24 |
| CA1 细胞数 | 1156，和 CA3 一一对应 | 9248，每个 CA3 细胞配 $R$ = 8 个 | 已定 11-24 |
| 写入 | 一次 delta：$W \mathrel{+}= (x - W\hat a)\,\hat a^{\top}$ | RLS（在线伪逆） | 已定 11-24 |
| 读出以后 | 直接给 PFC | 在物体词表上软补全 | 已定 11-24 |
| 新建还是改写（跟着变） | 写之前的强度 $s \le \tau_w$ 算新建 | key 的新颖度 $\nu \ge \tau_\nu$ 算新建，否则替换最像的那条 | agent 定 |
| 出口 1（跟着变） | 读 CA1 的活动（v3.4 里等于 $h$） | 读 CA3 的 $h$，不带增益 | agent 定 |

---

## 1. 框架

### 1.1 结构

```mermaid
flowchart LR
    T["任务"] -- "观测" --> S1
    T -- "真实移动优先" --> MEC
    T -- "环境、write" --> CA1
    T -- "token" --> PFC
    PFC["PFC：GRU，N_z = 128"] -- "指令：移动 / 跳转" --> MEC
    PFC -- "选择物体，经 E 编码" --> LC["LEC V · 线索 cue_deep"]
    LC -- "恒等 · 只传线索" --> S1
    MEC["MEC II/III · 回退与移动，唯一 grid g"] -- "W_hg，固定" --> CA3["CA3：位置细胞，h，1156 个"]
    CA3 -- "每个细胞复制 8 份，乘环境增益" --> CA1["CA1：a，9248 个"]
    S1["LEC II/III · x_perc、x_cue"] -- "按内容查、比较、写入" --> CA1
    CA1 -- "W，快，RLS" --> S2["LEC V · 内容补全 x_rec"]
    CA1 -- "W_gh，逐对归一化" --> MD["MEC V · 候选 candidate_deep"]
    MD -- "恒等 · 只传候选" --> MEC
    CA1 -- "a_0、n、v_in、v_out" --> PFC
    CA3 -- "出口 1：r = P_r h" --> PFC
    S1 -- "仅 x_perc 经 R_p，秩 32" --> PFC
    S2 -- "R_r，秩 32" --> PFC
```

图中的 II/III、V 表示计算分工。LEC V 的线索和回忆是两个独立信号。PFC 在下一步才读到本步的观测和回忆。深浅层中继本身不跨步。

### 1.2 尺寸

| 模块 | 量 | 维度 |
| --- | --- | --- |
| MEC | 浅层 $g$、深层临时候选 | 各 $N_g$ = 30（5 个模块 × 3 个方向 × (cos, sin)），只保留一个 $g$ |
| CA3 | $h$ | $N_h$ = 1156 |
| CA1 | $a$、$\hat a$ | $N_a = R\,N_h$ = 9248 |
| LEC（旧称 S） | $x_{\text{perc}}$、$x_{\text{cue}}$、$x_{\text{rec}}$ | 各 $N_s$ = 128 |
| 词表 | $E$ | $(V + 3) \times N_s$ = 103 × 128（100 个物体，加 BEGIN、END、FLOOR） |
| 出口 1 | $r$ | $d_r$ = 16 |
| PFC | $z$ | $N_z$ = 128 |

### 1.3 权重的时间尺度

| 权重 | 连接 | 时间尺度 | 怎么定 |
| --- | --- | --- | --- |
| 波矢 $K$、相位偏移 $\varphi^0$ | MEC 内部 | 固定 | 构造；$\varphi^0$ 由 seed 抽 |
| $W_{hg}$、$\theta$ | MEC → CA3 | 固定 | 构造（第 2.4 节） |
| 近端权重 1 | CA3 细胞 $i$ → CA1 细胞 $(i, r)$ | 固定 | 构造 |
| 增益 $\gamma(e)$ | 环境编号 → CA1（推测可经 LEC） | 固定 | 每个（seed，环境编号）抽一次 |
| $W_{gh}$ | CA1 → MEC V（下托并入路径） | 固定 | 第 $(i, r)$ 列是 $g(p_i)$ |
| $I_{\mathrm{LEC}}$、$I_{\mathrm{MEC}}$ | 各自的 V → 浅层 | 恒等 | `nn.Identity`，没有权重矩阵 |
| $E$ | 物体 → LEC | 固定 | 随机 ±1/√128；训练时每个 episode 重抽物体行 |
| $W$、$V^{\text{in}}$、$V^{\text{out}}$ | CA1 → LEC V 内容读出、CA1 → PFC 方向读出 | **快** | RLS 写入；每个 episode 清零 |
| $P_r$ | 出口 1 | 慢，固定 | 岭回归拟合成固定格式 `x32`（第 2.9 节） |
| GRU、$R_p$、$R_r$、输出头 | PFC 和它的接口 | 慢 | 跨 episode 用 Adam 训练 |

**护栏（已定，从 v1.2 起不变）。** 快突触只在 HPC 一侧；PFC 里没有 episode 内可写的权重；HPC 一侧没有用梯度训练的参数（梯度可以穿过 HPC 传到 PFC，不传进 HPC 的权重）；PFC 和 HPC 之间只有低秩通道。

### 1.4 数值约定

- batch 在第 0 维（下面的式子都省略）。默认 float64（RLS 在 float32 下累积误差）。
- $\lVert v\rVert = \sqrt{\textstyle\sum v^2 + \varepsilon^2}$，$\mathrm{unit}(v) = v / \lVert v\rVert$，$\cos(u, v) = u\cdot v / (\lVert u\rVert\,\lVert v\rVert + \varepsilon)$，$\varepsilon$ = 1e-12。所以空的记忆上 $b = \sigma(-8) \approx 3.4\times10^{-4}$，不是 0。
- 指令和线索的 one-hot 用 straight-through：前向取 argmax，反向用 softmax 的梯度（`st_onehot`）。
- 写入不原地修改；写进去的量默认 detach（`write_grad = False`）。

---

## 2. 各部件

### 2.1 场地和移动

- 平面上 60 × 60 的方块，整数格点 $x, y \in \{0, \dots, 59\}$，**不绕回**。
- 5 种移动：+x、−x、+y、−y、停，单位向量 $v$ = (1, 0)、(−1, 0)、(0, 1)、(0, −1)、(0, 0)。每步最多走 1 格。

### 2.2 LEC 的知觉、线索与回忆

- **词表 $E$。** 103 行：0–99 是物体，100 BEGIN、101 END、102 FLOOR（FLOOR 的类别在答案里表示"没有"）。每个元素独立取 ±1/√128，每行范数为 1；两个物体的余弦约 0 ± 0.09。
  训练时每个 episode 重抽物体的 100 行（`resample_items`），三个记号行固定。
- **知觉**直接进入浅层，$x_{\text{perc}} = E[o_t]$，无观测时为 0。上游感觉处理折叠为词表查找。
- **线索**先进入深层，$q^V_t=E^{\top}c_t$（$c_t$ 是 PFC 线索头的 one-hot），再由 `lec_cue_relay` 送到浅层，$x_{\text{cue}}=I_{\mathrm{LEC}}(q^V_t)$。浅层线索用于按内容查、无观测时的比较和可选的移动前写入。
- **回忆** $x_{\text{rec}}$ 是 CA1 内容经补全后的深层读出，独立送给 PFC。它不进入中继。恒等映射假设两层的线索编码已对齐，保留与本 episode 知觉和记忆的可比性。
- **比较目标** $x = x_{\text{perc}}$（有观测时），否则 $x_{\text{cue}}$。
- 评估时把一个 pattern 解码成物体：$\mathrm{nearest}(x) = \arg\max_j E_j \cdot x$。

### 2.3 MEC 的连续相位 grid 与深层候选

浅层维护唯一的跨步 grid $g$，负责路径积分和跳转选择。深层只在计算跳转分支时生成临时候选（第 2.8 节）。命令和真实移动均不经过 `mec_target_relay`。

5 个模块，周期 $\lambda_m$ = 16、22.6、32、45.2、64 格（已定 11-13；22.6、45.2 就取这两个小数，不是 $16\sqrt2$、$32\sqrt2$）；每个模块 3 个平面波，方向 $a_k$ = 0°、60°、120°：

$$
\varphi_{m,k}(x) = K_{m,k}\cdot x + \varphi^0_{m,k},\qquad K_{m,k} = \omega_m(\cos a_k,\ \sin a_k),\qquad \omega_m = \frac{4\pi}{\sqrt 3\,\lambda_m}
$$

- $g(x)$ = 15 对 $(\cos\varphi, \sin\varphi)$，按（模块，方向）排、每对相邻，共 30 维，$\lVert g\rVert = \sqrt{15}$。
- **随机数的顺序**（repo 的约定）：`rng = np.random.default_rng(seed)`，先抽 $\varphi^0 \sim U(0, 2\pi)$（形状 5 × 3），再抽词表 $E$（103 × 128 个 ±1，除以 √128）。位置细胞型的 CA3 不抽别的。
- **核**：$k(d) = g(x)\cdot g(x + d) / 15$，只依赖位移，不依赖 seed。$k(1,0)$ = 0.980，$k(2,0)$ = 0.923，$k(3,0)$ = 0.834，$k(4,0)$ = 0.722。
- **更新：**

| 来源 | 更新 |
| --- | --- |
| 真实移动 $v$ | 每对旋转角度 $K\cdot v$（精确，$g$ 留在码流形上） |
| PFC 的移动指令 $p$（5 类的 straight-through one-hot） | $g_{\text{move}} = (\sum_k p_k)\,R\big(\sum_k p_k v_k\big)\,g$：在速度空间里混合；one-hot 时等于真实移动 |
| PFC 的跳转 | $g_{\text{jump}}$，来自 CA1（第 2.8 节） |
| 合起来 | $g_t = g_{\text{move}} + p_{\text{jump}}\,g_{\text{jump}}$（$p$ 是 6 类指令的 one-hot）；有真实移动时真实移动优先 |

- $\mathrm{normalize}(u)$：每对 $(\cos, \sin)$ 除以自己的模（逐对归一化）。

**备选：** 周期 ×1（8–32，v3.2）、×1.5、×2.5；各模块的朝向错开 12°（把远处的旁瓣从 0.69 压到 0.35–0.50，阈值余量更宽）；global remapping（每个模块按环境平移不同的量，`"realign"`，推后）；页码模块（推后）。

### 2.4 CA3：位置细胞

- **野中心**：每个坐标取 $t = 0.25 + 2m$（$m$ 为整数），保留落在 $(-4, 63)$ 里的：−3.75、−1.75、…、62.25，共 34 个。$N_h = 34^2 = 1156$，细胞 $i = 34a + b$ 的野中心 $p_i = (t_a, t_b)$。
- **式子：**

$$
W_{hg}[i] = \frac{g(p_i)}{15},\qquad h = \mathrm{relu}\big(W_{hg}\,g - \theta\big),\qquad \theta = 0.72
$$

- $g$ 在码流形上时 $W_{hg}[i]\cdot g(x) = k(x - p_i)$：细胞只看离野中心多远。野半径约 4 格，峰值 $1 - \theta$ = 0.28；每个位置 11–13 个细胞活跃（约 1%），每个细胞全场只有一个野。
- 两个位置的 $h$ 余弦随距离：1 格 0.935、2 格 0.72、3 格 0.52、4 格 0.26、8 格 0。所以**相隔 8 格的两个位置没有共同的活跃细胞**。
- CA3 只由 MEC 驱动，没有循环，不投回 MEC。
- **构造使然**：单野、野的大小、覆盖、相似度曲线都由格子、阈值和 grid 周期直接决定，不能当发现报。

**为什么这样取**：平移 0.25 是为了每个位置至少 3 个细胞放电（对齐整数格点时约一半位置上位置码对移动没有一阶反应，梯度为 0）；周期 ×2 是为了野变宽而不出重影（只降阈值会让每个细胞多出 5–25 个远处的野）。阈值只比场地里最大的旁瓣（0.69，约在相隔 (56, 32) 处）高 0.03。

**备选：** 随机投影的 CA3（v3.1，每个细胞约 17 个野）；间距 1.5 或 1（细胞更多，各项指标更好）；平移 0（`ca3_offset = 0`）；循环 CA3（和 replay 一起，推后）；招募（推后）。

### 2.5 CA1 的活动：复制加环境增益（`context = "gain"`）

$$
a_{ir} = h_i\,\gamma_{ir}(e),\qquad \gamma_{ir}(e) = \exp\!\big(m_e\,z_{ire} - m_e^2/2\big),\qquad z_{ire} \sim \mathcal N(0, 1),\qquad \hat a = \mathrm{unit}(a)
$$

- 细胞 $(i, r)$，$r = 0 \dots R - 1$，$R$ = 8（已定 11-24）。近端输入只来自 CA3 的细胞 $i$，权重 1。**展平的下标是 $iR + r$**（同一个 CA3 细胞的 $R$ 个复制相邻；整理时补），$\gamma(e)$、$W$ 的列、$W_{gh}$ 的列都按这个顺序。
- $e$ 是**环境编号，由任务每一步给**（已定 11-21）。只有一个环境的任务用 $e$ = 0。
- $z_{ire}$ 按（模型的 seed，环境编号）抽一次，之后固定（agent 定）。随机流（整理时补）：`z[e] = np.random.default_rng([seed, 1, e]).standard_normal((N_h, R))`，展平成 $iR + r$。这样同一个 $e$ 在任何 episode 里得到同一组增益，和 $\varphi^0$、$E$ 的随机流互不干扰。没见过的编号就是一个"全新的房间"。
- **增益和位置无关**：同一个细胞在一个环境的所有位置上乘同一个数，所以野的位置和形状不变，只有高度变。这就是 rate remapping。$-m_e^2/2$ 让增益的平均为 1。
- **$m_e$ 默认 0.5**。一个细胞在两个环境的 rate 之比，典型地差 $e^{m_e\sqrt 2}$ 倍（早期取 0.7 时约 2.7 倍）。
- 同一个位置两个环境的 $\hat a$ 余弦 $\rho \to e^{-m_e^2}$（细胞多时）：$m_e$ = 0.5 / 0.7 / 1 时约 0.78 / 0.61 / 0.37。
- **注意**：`context = "gain"` 时，即使只有一个环境（$e$ = 0），位置 pattern 也带着那组增益，形状被扭过（影响跳转的落点，第 2.8 节）。
- `context = "off"`：所有增益为 1，$R$ 个复制完全相同。按位置读、写都只用 $\hat a$ 的方向和内积，所以这时和 $R$ = 1（v3.4）的读数相同。按内容查只差一点（第 2.8 节末尾）。

**生物上 ⚠️**：增益对应 LEC 给每个 CA1 细胞的、随环境变的固定输入；"换颜色、位置不变时 CA1 的 rate 变"是 rate remapping 的典型实验设定（Leutgeb 2005）。$m_e$ 和实验里的 rate 变化幅度对不对得上，没有核对。

**备选：**

| 做法 | 是什么 | 为什么不是默认 |
| --- | --- | --- |
| `"paths"`（v3.4 的主线，保留作对照） | CA1 的活动不随 context 变；每个细胞的快突触有 $K$ 组，context 向量 $c$ 决定开哪组：$\hat x = \sum_k c_k W_k\hat h$，写 $W_k \mathrel{+}= c_k\,e\,\hat h^{\top}$ | 不给 rate remapping；正交的 context 之间不沿用 |
| 每个 context 一份细胞，硬的门 | 和 `"paths"` 是同一个张量，解读成细胞在开关 | 不是 rate remapping |
| 方案 B（11-22）：增益 $\exp(m\,\kappa_{ir}\cdot c)$，context 是连续向量 | 本节的一般形式（这里 $c$ 取 one-hot 的环境编号） | 一次 delta 写入时要 $R \approx 64$ 才分得开；换成 RLS 以后 $R$ = 8 够了 |
| $R$ = 1 或 32 | | $R$ = 1 时每个位置只有十几个细胞，伪逆的噪声放大压不住（一半细胞沉默时最差 5% 的混入 6.1）；32 的计算量大 |
| 内容一路的增益 $m_d$（v3.4 §5.4） | 按位置读时也打开一点内容一路，rate 只在存了东西的地方变 | 没定义完，没量过 |
| global remapping | context 进 MEC，各 grid 模块重新对齐 | 推后；位置细胞型 CA3 上还没有定义 |

### 2.6 CA1 的记忆：快突触和 RLS 写入（`field_write = "rls"`）

#### 2.6.1 状态

| 突触 | 通路 | 维度 | 存什么 |
| --- | --- | --- | --- |
| $W$ | CA1 → LEC V。仅 `w_columns` 对照直接用这些列匹配线索 | $128 \times N_a$ | 内容 |
| $V^{\text{in}}$、$V^{\text{out}}$ | CA1 → PFC | $2 \times N_a$ 各一 | 到达这个 landmark 时的方向、离开时的方向 |

每个 episode 开始时全为 0。**一条记忆** = 一对（key $\hat a_m$，目标 $y_m = [x_m;\ v^{\text{in}}_m;\ v^{\text{out}}_m] \in \mathbb R^{132}$），key 是写入时 CA1 的 pattern。

#### 2.6.2 定义：最小范数的精确映射

记存下的 key 为 $\mathcal K = [\hat a_1 \dots \hat a_M]$（$N_a \times M$），目标为 $Y = [y_1 \dots y_M]$（$132 \times M$）。任何时刻

$$
\begin{bmatrix} W \\ V^{\text{in}} \\ V^{\text{out}} \end{bmatrix} = Y\,\mathcal K^{+}
$$

即把每个存过的 key 精确送到自己的目标、范数最小的那个线性映射（$\mathcal K^{+}$ 是伪逆）。写入只改 $\mathcal K$ 和 $Y$：加一列、换一列，或者改某一列的目标。**这就是 Vector-HaSH 构造 HPC → 感觉区连接的办法**（`MTT.py`：`Wsp = sbook @ pinv(pbook)`）。

#### 2.6.3 写一次（知觉写入：有观测、任务的 write 标志打开）

在当前的 key $\hat a$ 写内容 $x = x_{\text{perc}}$，按下面的顺序判断（顺序是整理时补的，agent 定）：

| 情况 | 判断 | 效果 |
| --- | --- | --- |
| 1. 内容一致 | $\lVert x - W\hat a\rVert \le 10^{-6}$ | 不写，没有任何张量改变 |
| 2. 新的 key | $\nu = \hat a^{\top}P\,\hat a \ge \tau_\nu$ | 加一条：key $\hat a$，目标 $[x;\ v^{\text{in}};\ 0]$。之后 $W\hat a = x$，其他已存 key 的读出逐位不变。**算"新建"** |
| 3. 改写 | $\nu < \tau_\nu$ | 找最像的已存 key $j^* = \arg\max_m \cos(\hat a, \hat a_m)$，把它的 key 换成 $\hat a$、内容换成 $x$，方向的目标不动；按伪逆重算 |

- $P = I - \mathcal K\mathcal K^{+}$ 是到已存 key 张成的空间的正交补上的投影。$\nu \in [0, 1]$ 是 **key 的新颖度**：当前 pattern 有多少不能被已存的 key 解释。
- $\tau_\nu$ 默认 0.15（早期比较了 0.2 和 0.1）。它要把这些情况分对：
  - 同一个环境、同一个 landmark（跳转后指针偏 0.067 格、位置噪声到 0.5 格）：$\nu$ 约 0.0006–0.04，判成改写 ✓；
  - 相距 1 格：$\nu \approx 1 - 0.935^2 \approx 0.13$，判成同一个 ✓；
  - 同一个 landmark、另一个环境：$\nu = 1 - \rho^2$，$m_e$ = 0.5 / 0.7 / 1 时约 0.39 / 0.63 / 0.86，判成新的 ✓（$m_e$ = 0.5 时个别位点最小约 0.21，离 0.2 太近，这是 v2.1 建议改成 0.1 的原因）。
- **为什么要单独处理改写**：同一个 key 存两次、内容不同时，最小二乘会给两者的平均，而且 $\nu \approx 0$ 时下面的递推除以零。改写整条替换，保持"新的盖掉旧的"语义（同 v3.3、v3.4）。
- `v_in` 是这一步真实移动的单位向量（没有真实移动或"停"时为 0）。
- **离开方向**：如果上一步的知觉写入新建了 key $\hat a_{\text{new}}$，并且这一步有真实移动（不是"停"）、write 标志打开，就把那条的 $v^{\text{out}}$ 目标改成这一步的方向。不新加 key。
- 改写内容、再次经过都不动方向（同 v3.3）。
- 新建一条时不另外清 $V^{\text{out}}$：目标里写的是 0，伪逆保证读出正好是 0。

#### 2.6.4 在线形式（RLS，Greville 递推）

情况 2 等价于

$$
u = \frac{P\hat a}{\nu},\qquad W \leftarrow W + (x - W\hat a)\,u^{\top},\qquad P \leftarrow P - \frac{(P\hat a)(P\hat a)^{\top}}{\nu}\qquad (P_0 = I)
$$

（两组方向突触同样，各用自己的目标。）$u \perp \hat a_m$、$u^{\top}\hat a = 1$，所以写完 $W\hat a = x$，旧的读出不变。和 v3.4 的式子只差一处：突触前那一项是 $u$（当前 pattern 里"新的那部分"），不是 $\hat a$；key 互相正交时 $u = \hat a$，两者完全相同——所以**只有一个环境、landmark 隔 8 格时，RLS 和 v3.4 的一次 delta 写出来一样**。Vector-HaSH 的在线形式（`MTT.py` 的 `pseudotrain_2d_iterative_step`）是带一点岭正则的同一个递推。

#### 2.6.5 实现：对偶形式（agent 定）

权重形式要存 $9248 \times 9248$ 的 $P$（每个 batch 元素一份），太大。代码里存：

- $\mathcal K$（稀疏：每列约 $12R \approx 96$ 个非零）、$Y$（$132 \times M$）、$G^{-1} = (\mathcal K^{\top}\mathcal K + \lambda I)^{-1}$（$M \times M$）。一个 episode 里 $M$ 不过几十。
- $\lambda$ = 1e-10（只为数值稳定；整理时改，增量版写的是 1e-6）。岭正则让读出偏离精确伪逆约 $\lambda / \lambda_{\min}(G)$：两个 key 余弦 0.6 时 $\lambda_{\min}$ = 0.4，$\lambda$ = 1e-6 会偏 2.5e-6，和检查 B、"内容一致"的 1e-6 判据冲突。新颖度门槛保证存下的 key 不会几乎重合（$\lambda_{\min}(G)$ 不会太小），float64 下 1e-10 足够。
- 读：$Y\,G^{-1}\,(\mathcal K^{\top}\hat a)$，等于 $[W; V^{\text{in}}; V^{\text{out}}]\,\hat a$。
- 新颖度：$\nu = 1 - k_s^{\top}G^{-1}k_s$，$k_s = \mathcal K^{\top}\hat a$。
- 写：新建加一列、改写换一列、离开方向改 $Y$ 的一项；$G^{-1}$ 增量更新或直接重算。
- 按内容查要用 $W$ 的列：$W[:, j] = X\,G^{-1}\,\mathcal K[j, :]^{\top}$（$X$ 是 $Y$ 的内容部分），只有落在已存 key 支撑上的细胞非零。
- **这只是计算上的写法**；模型的状态是 $W$，两种写法的读出在数值上相同（检查 B）。

#### 2.6.6 为什么是伪逆（11-23 的结论，临时）

同一个 landmark，环境 A 存苹果、B 存梨，两个 key 的余弦 $\rho$。任何对 $\hat a$ 线性、按 Hebbian 学的读出（$W = \sum_m x_m\hat a_m^{\top}$）在 A 里读到 $x_A + \rho\,x_B$：梨混进来约 0.6 份。几种"相似度锐化"的办法（rate 的 n 次方、随机扩展加阈值、CA3 吸引子、DG 式稀疏）都是**用同一个重叠同时决定分开和沿用**，只能此消彼长。伪逆把读的线索投到已存 key 张成的空间里做最小二乘：存过的线索系数正好是 1 和 0（不混，**构造使然**）；没存过的线索（只在 A 写过、在 B 里读）最好的拟合是 $\rho\,\hat a_A$，所以读出 $\rho$ 份 A（沿用保留）。

$m_e$ = 0.7、$R$ = 8 时（"份额" = 另一个环境的物体系数 / 自己的，中位 / 最差 5%；"沿用"相对在 A 里读）：

| 读法 | 存过的 key 上 | 偏 1 格 | 一半细胞沉默 | 沿用 | 补全后读对 |
| --- | --- | --- | --- | --- | --- |
| 线性叠加（Hebbian） | 0.65 / 0.89 | 0.65 / 0.91 | 0.66 / 1.10 | 0.60 | 178 / 180 |
| 一次 delta，先 A 后 B（v3.4）：A 处 | 1.13 / 1.90 | 0.30 / 1.72 | 0.50 / 2.17 | 0.60 | 123 / 180 |
| rate² | 0.27 / 0.84 | 0.26 / 0.94 | 0.27 / 2.14 | 0.25 | 174 / 180 |
| 随机扩展加阈值，留 1% | 0.26 / 0.44 | 0.30 / 0.53 | 0.32 / 1.27 | 0.23 | 180 / 180 |
| **伪逆（RLS）** | **0 / 0** | **0.00 / 0.11** | **−0.01 / 0.75** | **0.59** | **180 / 180** |
| 一次 delta + 交错回放 20 轮 | 0 / 0 | 0.00 / 0.11 | 0.03 / 0.84 | 0.59 | 180 / 180 |

**生物上 ⚠️。** RLS 不是局部的规则（$P$ 记着所有已存 key 的空间，一个突触只看两端的活动算不出 $u$）。可能的读法：(a) "在线写入 + 离线交错回放整合"（回放 20 轮收敛到伪逆；互补学习系统一类，Kumaran 2016），但写完马上读时来不及；(b) 突触前那一项 $u$ 是"当前 rate 减去已存 pattern 能预测的部分"，像 BCM 的滑动阈值或抑制性去相关（Földiák 1990），没核实。模型里直接用 RLS，生物实现记为开放问题——和 Vector-HaSH 的处理一致。

**备选：**

| 做法 | 为什么不是默认 |
| --- | --- |
| 一次 delta（v3.4，`field_write = "delta"`） | key 有重叠时旧的被新的盖过（A 处份额 1.13，梨多于苹果） |
| 一次 delta + 离线回放 | 写完马上读时来不及；保留作生物上的解释 |
| rate 的 n 次方加权读写 | 等于把 $m_e$ 放大 n 倍；要很多细胞，沿用同样掉；n = 2 在生物上可行，以后可以和 RLS 一起试 |
| 随机扩展加阈值、DG 式稀疏 | 同样的取舍；DG 在 CA1 前面，改不了 CA1 的读出 |
| CA3 的循环吸引子（Hebbian、投影、协方差规则） | 能补全含糊的线索，但不减小两个存下的状态之间的重叠 |
| 每条记忆一个单位，对记忆做 softmax | 用户不接受"每条记忆一个单位"（11-23） |

### 2.7 按位置读：四个读数和补全

$$
\hat x = W\hat a,\qquad s = \lVert\hat x\rVert,\qquad b = \sigma\big(\beta_h(s - \tau_h)\big),\qquad \beta_h = 16,\ \tau_h = 0.5
$$

**物体补全**（`item_cleanup = "soft"`，已定 11-24）。`item_cleanup` 是独立的字段：预设 `"v3.5"` 取 `"soft"`；把 context 关掉和 v3.4 比的时候（已定："context 关着时不补全"），要同时设成 `"off"`：

$$
q = \mathrm{softmax}\big(\beta_c\cos(E_j, \hat x)\big)_{j = 1\dots103},\qquad \tilde x = \mathrm{unit}\Big(\textstyle\sum_j q_j E_j\Big),\qquad \beta_c = 50
$$

（`"off"` 时 $\tilde x = \hat x / (s + \varepsilon)$。）然后

$$
x_{\text{rec}} = b\,\tilde x,\qquad a_0 = 1 - b,\qquad n = 1 - b\cos(\tilde x,\ x),\qquad v_{\text{in}} = \frac{b}{s + \varepsilon}V^{\text{in}}\hat a,\qquad v_{\text{out}} = \frac{b}{s + \varepsilon}V^{\text{out}}\hat a
$$

- $E$ 是本 episode 的词表（物体行每个 episode 重抽）。补全在全部 103 行上做（agent 定）。方向不补全。
- **空白按补全之前的强度 $s$ 判断**，所以沿用和空白的分界不受补全影响；**失配用补全之后的 $\tilde x$ 算**：A 里明明正确存着苹果、读出混了一点梨时，补全之后不显示失配（已定 11-24）。
- 三种基本情况：命中且内容一致（$a_0 \approx 0$，$n \approx 0$）；命中但内容不一致（$a_0 \approx 0$，$n \approx 1$）；空白（$a_0 \approx 1$，$n \approx 1$，$x_{\text{rec}} \approx 0$）。

**典型的值**（$m_e$ = 0.7，$R$ = 8；临时，除注明的以外）：

| 站在哪 | $s$ | $b$ | 说明 |
| --- | --- | --- | --- |
| 在当前环境存过的 landmark 上 | 1 | ≈ 1 | |
| 离 landmark 1 / 2 / 3 / 4 格（只有一个环境，v3.4 的 CA1，临时） | — | 1.00 / 0.97 / 0.55 / 0.08 | 读得到的范围约 3 格；repo 量到朝 +x、+y 3 格、朝 −x、−y 2 格（野中心平移 0.25 造成的不对称） |
| 只在另一个环境存过的 landmark（沿用） | ≈ $\rho$，中位 0.64（5%–95%：0.52–0.77） | 中位 ≈ 0.9 | 算"读到了"；约 5% 的位点 $s < 0.5$，读成空白。$m_e$ = 0.5 时 $s$ ≈ 0.79、$b$ ≈ 0.99；$m_e$ = 1 时 $s$ ≈ 0.43、$b$ ≈ 0.25，基本算空白。（这一行的 $s$ 来自 v2.1 的脚本，站在位点上量、5 个 seed 的中位；第 2.6.6 节、第 8.3 节的"沿用"0.74 / 0.59 / 0.40 来自 v3.5 的另一个脚本，40 个 landmark、3 个 seed，两者差约 0.05） |
| 全新环境、A 和 B 都存过的地方 | ≈ 0.53 | ≈ 0.6 | 读出是两者的平均混合（各约 0.37），补全随便落到一个；正好在阈值附近 |
| 空 | 0 | 3.4e-4 | |

**可选的严格空白信号**（任务规格 v2.1 的建议，**待定**）：$a_0^{\text{strict}} = 1 - \sigma\big(50(s - 0.95)\big)$，作为 PFC 的又一个输入。本环境写的位点上约 0.08，沿用的位点上（$s \le 0.89$，$m_e$ = 0.5）≥ 0.95。用来回答"只算这个环境"的问题（第 5.6 节）。

**生物上 ⚠️。** 补全对应物体层面的吸引子或竞争（EC 深层、嗅周、感觉皮层，或 PFC 自己），是"每个物体一个吸引子"，不是"每条记忆一个单位"。弱点：词表是"这个 episode 的世界里有哪些物体"，不是终身学会的物体。

**备选：**

| 做法 | 说明 |
| --- | --- |
| `field_readout = "divisive"`：$b = \min\big(1, (1 + c)s/(s + c)\big)$，$c$ = 0.5 | repo 的检查 E：v3.3 的 checkpoint 放上去掉 13–35 个点 |
| `field_readout = "raw"`：$b = \min(s, 1)$ | 同上 |
| `item_cleanup = "argmax"`（硬补全） | 不可导；只在检查里比 |
| 读出的锐度（$\tau_h$、$\beta_c$）由 PFC 或乙酰胆碱调 | 小时相似环境之间泛化，大时分开。【Claude 的看法】贴"PFC 控制检索"的主题；以后 |
| HPC 和 EC 的大环路当联合吸引子 | 补全以后送回 HPC，（位置，物体）一起迭代；单向读出加补全应该已经够用 |

### 2.8 按内容查和跳转

**第一步，浅层 LEC 线索查 CA1。** v3.5 和 v3.5.1 的当前预设都是 `content_query="reverse_rls"`、`content_query_gain="prior"`。以 $x_{\text{cue}}$ 查已存内容，用当前环境增益与各 key 的对齐程度加权反解，重建 CA1 pattern。取正部后，根据正部范数占比和内容回读匹配度计算未命中权重 $a^x_0$，其余权重归一到 $1-a^x_0$。空记忆直接返回 $a^x_0=1$。详见 [`_recall_reverse`](../agent-lab/hpcpfc_lab/model/ca1_rls.py)。

**早期对照 `content_query="w_columns"`。** 在绑过东西的细胞（$\rho_j = \lVert W[:, j]\rVert > 0$）上做一次带空槽的 softmax，每个细胞的权重再乘它的绑定强度：

$$
d_j = \cos\big(W[:, j],\ x_{\text{cue}}\big),\qquad
a^x_j = \frac{\rho_j\,e^{\beta_x d_j}}{e^{\beta_x\tau_x} + \sum_l \rho_l\,e^{\beta_x d_l}},\qquad
a^x_0 = \frac{e^{\beta_x\tau_x}}{e^{\beta_x\tau_x} + \sum_l \rho_l\,e^{\beta_x d_l}},\qquad \beta_x = 50,\ \tau_x = 0.5
$$

- logit 是 $\beta_x d_j + \log\rho_j$：存着同样内容的那批细胞得分相同，按绑定强度分权重，所以只有一个环境时 $a^x$ 正比于那个 landmark 写入时的 pattern $\hat a$。$a^x_0$ 是"没找到"。
- 用的就是 $W$ 这组突触（$K^x = V^x$）：改写以后旧物体自然不再匹配，不需要另外处理反向的绑定。
- **为什么要竞争**：不竞争（直接 $W^{\top}x_{\text{cue}}$）时每条无关的记忆都以物体之间的相似度（±0.09）漏进来，存 64 条时落在 landmark 0.25 格以内的只有约一成（临时）。

**第二步，两种查询共用的 MEC 路径。** 以默认的 `jump_decode="centres"` 为例，$N$ 表示每对相位分量分别归一化。

$$
d^V_t = N(W_{gh}\,a^x_{1:}),\qquad d_t=I_{\mathrm{MEC}}(d^V_t),\qquad
g_{\text{jump}} = N\big((1-a^x_0)d_t+a^x_0\,g_{t-1}\big).
$$

- $W_{gh}[:, (i,r)] = g(p_i)$ 固定。`mec_target_relay` 只处理第一次归一化的结果 $d^V_t$。未命中时向上一位置回退，第二次归一化后再由 JUMP 指令选择（第 2.3 节）。全部为真实移动时跳过候选计算，混合批次逐行覆盖。
- **落点（repo，v3.4，无增益）**：离 landmark 0.067 格，64 个位点上是同一个偏移 (+0.048, +0.047)，来自野中心格子的 0.25 格平移；所以两个 landmark 之间的相对位移没有误差，偏移也不累积。
- **早期落点估计**（11 月检查 F 之前）：存下的 pattern 被增益扭歪，按野中心回 MEC 会偏。v3.4 的方案 B 临时量过：$m$ = 1 时 $R$ = 16 平均偏 0.21 格、$R$ = 64 偏 0.12 格；$m_e$ = 0.7、$R$ = 8 没量。

**以下四点是早期 `w_columns` 对照的分析。** 默认反向 RLS 用当前环境先验处理跨环境同物体的歧义，同环境重复内容仍可能引起混合。

- **一个 landmark 存了两个环境时**（RLS），被两条记忆共用的细胞的列是两个物体的有正有负的混合；按"像不像线索"选出来的是偏向那个环境的细胞，位置应该仍然对，没量过（检查 F）。
- **限制**：同一个内容存在两处（或两个环境）时，取回的是两个位置的混合，不是合法的位置。所以 context 任务里每次跳转的线索都要是只属于一个环境的物体（第 5.6 节）。
- 梯度：$\beta_x$ = 50 时完全饱和，线索经跳转得到的梯度约为 0。
- **和 $R$ 的关系**：一个 landmark 的那批细胞的 $\sum_j \rho_j = \lVert\hat a\rVert_1$ 随 $R$ 约按 $\sqrt R$ 变大，所以 $a^x_0$ 和 $R$ = 1 时不完全相同。差别是 $e^{-\beta_x(1 - \tau_x)} = e^{-25}$ 量级，可以忽略；检查 A 比的是按位置读的读数，不受影响。

**备选：**

| 做法 | 说明 |
| --- | --- |
| `jump_decode = "stored_rls"` | grid 码作为同一个 key 的又一个 RLS 目标，跳转精确；但要一次可塑的 CA1 → MEC 突触（v3.4 想去掉的正是它）。**检查 F 不过时的第一备选** |
| `jump_decode = "gain_corrected"` | $W_{gh}$ 的列除以当前环境的增益；要下游知道增益 |
| `jump_decode = "stored"` | v3.3 式的一组快突触存 $g$；用来在检查里把"读数变了"和"落点偏了"分开 |
| `content_query = "w_columns"` | 用第 2.8 节早期的按列竞争方法替换当前的反向 RLS |
| 每个细胞各自过一个门 | 线索干净时和 softmax 相同；softmax 比的是相对大小，线索有损时更好 |
| 点积 softmax；同样内容的细胞平分 | 落点偏 0.34、0.14 格 |
| 内容查询里加位置一路（$\lambda > 0$） | "跳到最近的那个"；默认 0 |

### 2.9 出口 1：位置读出 $r$

$$
r = P_r\,h,\qquad d_r = 16
$$

- 读 CA3 的 $h$，不带增益（agent 定），所以 $r$ 和 v3.3、v3.4 的数值相同。
- **主线 `x32`**（已定 11-16 / 11-18）：$P_r$（16 × 1156，没有偏置）在全部 3600 个格点上用岭回归从 $h$ 拟合（正则 = 1e-6 × $h$ 的平均平方 × 格点数）成固定格式
  $r \approx [\cos\tfrac{2\pi x}{32}, \sin\tfrac{2\pi x}{32}, \cos\tfrac{2\pi y}{64}, \sin\tfrac{2\pi y}{64}, \cos\tfrac{2\pi y}{32}, \sin\tfrac{2\pi y}{32}, \cos\tfrac{2\pi y}{16}, \sin\tfrac{2\pi y}{16}, 0, \dots, 0]$，之后固定。
  x 的周期 32 正好是训练区域和测试区域之间的平移，所以两个半场的 $r$ 相同：**搬得过去是构造使然**，也分不出左右半场。
- **对照**：学出来的 $P_r$（随机初始化后在整个场地上按两点位移预训练、冻结）。能不能搬到测试区域取决于 $P_r$ 的 seed（repo：10 个 seed 里位点题 0 个搬得过去）。
- 基础的 6 个任务不用 $r$；B1、B3、B4 用（第 5.5 节）。

**备选：** 读 CA1 的活动（`exit1_source = "ca1"`，带增益，会随环境变）；读 $\hat h$（`exit1_norm`）；其他周期格式（`x32_16` 等）。

### 2.10 PFC

$$
z_t = \mathrm{GRUCell}\big(u_t,\ z_{t-1}\big) + \sigma\,\varepsilon_t,\qquad
u_t = \big[\,\text{token}_t,\ R_p x_{\text{perc},t-1},\ R_r x_{\text{rec},t-1},\ r_{t-1},\ n_{t-1},\ a_{0,t-1},\ v_{\text{in},t-1},\ v_{\text{out},t-1}\,\big]
$$

- $N_z$ = 128，$z_0 = 0$，$\sigma$ = 0.05（训练和评估都加），$\varepsilon_t \sim \mathcal N(0, I)$。$R_p$、$R_r$：128 → 32，无偏置。
- 输入维数：token 14 + 32 + 32 + 16 + 1 + 1 + 2 + 2 = 100（B1、B3、B4 的 token 多 3 维；context 任务多 1 维范围标记；采用 $a_0^{\text{strict}}$ 时再多 1 维）。PFC 读的都是**上一步**的读数。
- **输出头：**

| 输出 | 形式 | 去向 |
| --- | --- | --- |
| 指令 | $W_{\text{cmd}}z$，6 类：+x、−x、+y、−y、停、跳到线索；straight-through one-hot | MEC |
| 线索 | $\beta_{\text{head}}\,E\,U_c z$（103 类，和本 episode 的 $E$ 绑定）；straight-through one-hot | LEC V 线索通道 → 恒等 → LEC 浅层 |
| 答案 | $\beta_{\text{head}}\,E\,U_y z$（103 类：物体、BEGIN、END、FLOOR = "没有"）；B1、B3、B4 另加 $W_y z$ 的 28 个 logit，分成 4 组各自做 softmax（第 5.5 节） | 损失 |
| 写门（默认关） | 2 类，straight-through | CA1（第 2.11 节） |

- $\beta_{\text{head}}$ = 1（$U$ 是训练的，只定尺度）。活动的代价 $10^{-4}\,\overline{\lVert z_t\rVert^2}$。
- 训练的参数：GRU、$R_p$、$R_r$、$W_{\text{cmd}}$、$U_c$、$U_y$、$W_y$。
- **不告诉 PFC 现在是哪个环境**（agent 定，v2.1）：它只能从读数里间接看出来。

**备选：** PFC → CA1 的 context 输入（让 PFC 指定从哪个环境检索；任务规格 v2.1 的候选 3，接法待用户设计）；PFC 输出读出的锐度；写门（第 2.11 节）。

### 2.11 写门（默认关，`pfc_write = False`）

- PFC 多一个输出头 $w_t$（不写 / 写，straight-through）。启用 `pfc_write` 后只允许在既无观测也无真实移动时写入。知觉写入仍由任务的 write 标志放行。
- $w_t = 1$ 时，把线索选出的 $x_{\text{cue}}$ 用第 2.6.3 节的规则写到 PFC 刚读过的那个 key（上一步的 $\hat a$），写完再移动。不写方向。
- 靠模仿脚本控制器学；目标是 $n \le 24$ 的 LBA（PFC 是有限控制器，HPC 是 $n$ 格的读写纸带；已定 11-18），一步跨一个 landmark，任务规格还没写。当前 GRU 可通过 `pfc_write=True` 启用写门。
- **由脚本控制器给写门时，指令集是图灵完备的（有界纸带）**：READ、WRITE、MOVE、读到空白、HALT 都在，纸带的一格是一个 landmark 位点。检查 K（第 8.1 节）用两台小图灵机确认这一点：v3.4 上全对，换成 RLS 以后要重跑。

---

## 3. 一个时间步

顺序：PFC 读上一步的读数、发指令 → LEC 知觉与线索中继 →（PFC 写）→ 离开方向 → MEC 候选中继与位置更新 → CA3 → CA1 按位置读 → 知觉写 → 出口 1。

```python
# One time step t of v3.5.1 (batch omitted). Task inputs: obs (item index, -1 = none), move (real move index,
# -1 = none; "stay" is a real move with v = 0), write (bool), env (environment id), token.
# State st: g, h, k (CA1 key), the readouts of step t-1, mem (stored keys and targets), z,
# new_key (index of the stored key that last step's percept write created, or None).
def step(st, inp):
    # 1. PFC reads last step's readouts and issues a command and a cue (straight-through one-hots)
    out = pfc(st, inp)
    cmd = st_onehot(out.cmd_logits)                        # +x, -x, +y, -y, stay, jump
    cue = st_onehot(out.cue_logits)                        # over the 103 rows of the episode's E

    # 2. LEC: independent percept and deep cue. The recall readout is not relayed.
    x_perc = E[obs] if obs >= 0 else zeros(N_S)
    cue_deep = E.T @ cue
    x_cue = lec_cue_relay(cue_deep)

    mem = st.mem
    # 2b. PFC's write (write gate; off by default): x_cue at the key it has just read, before the move
    if cfg.pfc_write and st_onehot(out.w_logits)[1] == 1 and obs < 0 and move < 0:
        mem, _ = mem.write(k=st.k, x=x_cue, v_in=None)    # no headings

    # 2c. departure heading of the memory created by last step's percept write
    if st.new_key is not None and move >= 0 and move != STAY and write:
        mem = mem.set_out_target(st.new_key, v_move[move])

    # 3. MEC: a real move overrides PFC's command
    if move >= 0:
        g = mec.shift(st.g, move)                          # rotate each pair by K . v (exact)
    else:
        g_move = mec.move(st.g, cmd[:5])                   # (sum_k p_k) R(sum_k p_k v_k) g
        a_x = mem.recall(x_cue, mode="reverse_rls", gain=gamma[env])
        candidate_deep = mec.jump(W_gh @ a_x[1:])          # pairwise normalization
        target = mec_target_relay(candidate_deep)
        g_jump = mec.jump((1 - a_x[0]) * target + a_x[0] * st.g)
        g = g_move + cmd[JUMP] * g_jump

    # 4. CA3; CA1 = R copies of each CA3 cell times the fixed gains of environment env
    h = relu(W_hg @ g - theta)
    a = repeat(h, R) * gamma[env]                          # gamma[env] = exp(m_e z - m_e**2 / 2); all 1 if context off
    k = unit(a)

    # 5. read by position (before this step's write: a first visit reads blank = novelty signal)
    x = x_perc if obs >= 0 else x_cue                      # comparison target
    x_hat = mem.read(k)                                    # = W k; dual form X inv(K^T K + lam I) K^T k
    s = norm(x_hat)
    b = sigmoid(beta_h * (s - tau_h))                      # blank from the raw strength
    if cfg.item_cleanup == "soft":
        q = softmax(beta_c * cos(E, x_hat))
        x_dir = unit(E.T @ q)
    else:
        x_dir = x_hat / (s + eps)
    x_rec = b * x_dir
    blank = 1 - b
    n = 1 - b * cos(x_dir, x)                              # mismatch after the clean-up
    v_in = (b / (s + eps)) * mem.read_in(k)
    v_out = (b / (s + eps)) * mem.read_out(k)

    # 6. percept write at the arrival place
    new_key = None
    if obs >= 0 and write:
        mem, created = mem.write(k=k, x=x_perc, v_in=v_move[move] if move >= 0 else zeros(2))
        if created:
            new_key = mem.n_keys - 1                       # index of the key just appended

    # 7. exit 1, read by PFC at t + 1: CA3's h, no gains
    r = P_r @ h
    return State(g, h, k, x_perc, x_rec, r, n, blank, v_in, v_out, mem, new_key, z=out.z), out.y


def write(mem, k, x, v_in):
    """Section 2.6.3. Returns the new memory and whether a key was created."""
    if norm(x - mem.read(k)) <= 1e-6:
        return mem, False                                  # 1. content already there
    if mem.novelty(k) >= tau_nu:                           # nu = 1 - k_s^T G^-1 k_s, k_s = K^T k
        v_in = v_in if v_in is not None else zeros(2)
        return mem.append(key=k, target=[x, v_in, zeros(2)]), True              # 2. new key
    j = argmax(cos(k, mem.keys))                           # 3. overwrite the closest stored key
    return mem.replace(j, key=k, content=x), False         # heading targets of j unchanged
```

- **初始状态**（$t = 0$ 时 PFC 读到的）：$g_0 = g(\text{起点})$，$h_0$、$k_0$ 按第 4 步算（环境取第 0 步的 $e$），记忆为空（$M$ = 0），$z_0 = 0$，`new_key = None`；$x_{\text{perc}} = 0$；其余读数按第 5 步的式子读空的记忆、比较目标取 0：$b = \sigma(-8) \approx 3.4\times10^{-4}$，$a_0 = 1 - b$，$x_{\text{rec}} = b\,\tilde x$（补全开着时是一个范数 3.4e-4 的向量，不是严格的 0），$n = 1$，方向 0；$r = P_r h_0$。
- 第 5 步在第 6 步之前，所以第一次到一个位点时读到的是空白，这就是新奇信号。
- 跳转的那一步 CA1 被查两次：先按内容（第 3 步），再按位置（第 5 步）。
- **PFC alone 的损伤**（`lesion = "pfc_alone"`）：查询期 PFC 读到的 $x_{\text{rec}}$、$r$、$n$、$a_0$、两个方向都置 0，指令不动 MEC。

伪代码展示了跳转分支的完整计算。在无需梯度、没有 JUMP 且未使用松弛指令时，实际实现可以跳过这一分支。

### 3.1 梯度

- v3.5.1 的两个中继在同一步返回输入，局部雅可比分别为 $I_{128}$ 和 $I_{30}$。没有新参数、随机数或 `detach`。门控、未命中、冻结的出口和原有的 `write_grad=False` 仍可使某些路径的梯度为零或不存在。
- 读数对位置的梯度走 $\hat x = W\hat a$，$\hat a$ 经固定的增益依赖 $h$，是位置核的导数；在 landmark 正上方为 0（峰顶）。repo（v3.4）：有限差分 = autograd；两个 landmark 之间梯度预测的变化和真走一格方向一致、大小比 0.16–4.0，**但正中间那一格方向相反**（余弦 −0.25）。
- 补全的 softmax（$\beta_c$ = 50）基本饱和；失配和 $x_{\text{rec}}$ 的梯度主要来自 $b$。
- 早期按列竞争时，softmax 饱和可使线索梯度接近 0。反向 RLS 下，线索可通过候选位置获得非零梯度。写入默认 detach。
- 在脚本控制器"读到下一个物体就跳过去对齐"的走法下，答案损失给指令和线索的梯度恰好是 0（repo，v3-M2）：对齐的跳转把指针放回 landmark，落点只由线索决定。

---

## 4. 默认值和 config

### 4.1 参数总表

字段名是建议的名字；v3.4 已有的沿用 repo 的名字。

| 量 | 默认 | config 字段 | 状态 |
| --- | --- | --- | --- |
| 场地 | 60 × 60，不绕回 | `phasor_side` | 已定 |
| grid 周期 | 16、22.6、32、45.2、64 | `phasor_periods` | 已定 11-13 |
| CA3：间距、平移、铺到场外、阈值 | 2、0.25、4、0.72 | `ca3_spacing`、`ca3_offset`、`ca3_margin`、`ca3_theta` | 已定 11-13 |
| $N_h$ | 1156（由上一行算出） | — | |
| context | `"gain"` | `context`：`"off"` / `"gain"` / `"paths"` | 已定 11-24 |
| 每个 CA3 细胞配几个 CA1 细胞 $R$ | 8 | `ca1_copies` | 已定 11-24 |
| 环境差别 $m_e$ | 0.5 | `context_gain_sd` | v3.5 与 v3.5.1 |
| 写入 | `"rls"` | `field_write`：`"delta"` / `"rls"` | 已定 11-24 |
| 新颖度门槛 $\tau_\nu$ | 0.15 | `rls_novelty_tau` | v3.5 与 v3.5.1 |
| 岭正则 $\lambda$ | 1e-10 | `rls_ridge` | agent 定（整理时从 1e-6 改，第 2.6.5 节） |
| 写入跳过的门槛 | 1e-6 | `field_skip_eps` | agent 定 |
| $\beta_h$、$\tau_h$ | 16、0.5 | `slot_beta_h`、`slot_tau_h` | agent 定（存东西的位置至少隔 8 格） |
| $\beta_x$、$\tau_x$ | 50、0.5 | `slot_beta_x`、`slot_tau_x` | |
| 读出的函数 | logistic | `field_readout`：`"logistic"` / `"divisive"` / `"raw"` | |
| 补全 | context 开时 `"soft"`，关时 `"off"` | `item_cleanup`：`"off"` / `"soft"` / `"argmax"` | 已定 11-24 |
| $\beta_c$ | 50 | `cleanup_beta` | agent 定 |
| 严格空白信号 | 关 | `blank_strict` | 按任务启用 |
| 回 MEC | `"centres"` | `jump_decode`：`"centres"` / `"stored"` / `"stored_rls"` / `"gain_corrected"` | |
| 内容查询与环境先验 | `"reverse_rls"`、`"prior"`、30 | `content_query`、`content_query_gain`、`content_query_gain_beta` | v3.5 与 v3.5.1 |
| LEC 线索、MEC 候选中继 | 均开 | `lec_cue_relay`、`mec_target_relay` | 仅 v3.5.1 预设开启 |
| 出口 1 读哪里 | CA3 的 $h$ | `exit1_source`：`"ca3"` / `"ca1"` | agent 定 |
| 出口 1 的 $P_r$ | `x32` | （run 里的 `exit1_x32.pt`） | 已定 11-16 / 11-18 |
| 方向 | 存在 landmark 上 | `heading = "landmark"` | 已定 11-13 |
| PFC 读 $a_0$ | 是 | `blank_to_pfc` | |
| 谁放行知觉写入 | 任务的 write 标志 | `write_permit = "task"` | 已定 11-21 |
| PFC 的写门 | 关 | `pfc_write` | |
| 写入的梯度 | detach | `write_grad = False` | |
| $N_s$、$V$、$d_r$ | 128、100、16 | `n_s`、`n_items`、`d_r` | |
| PFC：$N_z$、$d_{\text{read}}$、$\sigma$、活动代价、$\beta_{\text{head}}$ | 128、32、0.05、1e-4、1 | `n_z`、`d_read`、`noise_sigma`、`activity_cost`、`head_beta` | |
| 精度 | float64 | `dtype` | |

规模：神经元共 10 946（v3.4 是 2854，CA1 从 1156 变成 9248）。快突触按权重形式每个 CA1 细胞 128 + 4 个，共约 122 万；对偶形式实际只存几十个稀疏 key。

### 4.2 预设和开关

- **`"v3.4"`**：`mec = "phasor"`、`memory = "fields"`、`ca3_code = "lattice"`、`phasor_periods = (16, 22.6, 32, 45.2, 64)`，其余同 repo 的字段默认（context 关、`ca1_copies = 1`、`field_write = "delta"`、补全关）。
- **`"v3.5"`** = `"v3.4"` + `context = "gain"`、`ca1_copies = 8`、`context_gain_sd = 0.5`、`field_write = "rls"`、`rls_novelty_tau = 0.15`、`content_query = "reverse_rls"`、`content_query_gain = "prior"`、`item_cleanup = "soft"`、`exit1_source = "ca3"`。
- **`"v3.5.1"`** = `"v3.5"` + `lec_cue_relay=True`、`mec_target_relay=True`。两项只适用于 `memory="fields"`，分别关闭即可做单因素对照。旧配置保留原来的预设，旧 checkpoint 可严格加载。用 JSON 选择新模型时设置 `"preset": "v3.5.1"`。
- 一次只改一个变量：四处改动都能单独打开。`context = "off"` 且 `item_cleanup = "off"` 时，v3.5 的读数和 v3.4 相同（只有跳转后改写的那几步差到 1e-3，见检查 A）。
- 更早的版本（v3.3 槽层：`memory = "slots"`）仍是预设，逐位不变。

---

## 5. 任务

### 5.1 环境

- **位点**：坐标 $2 + 8i$，$i = 0 \dots 7$，两个轴都这样，共 8 × 8 = 64 个。相邻位点隔 8 格（CA3 野半径的两倍），所以 key 没有共同的细胞。**只在位点上存东西**（已定 11-13：landmark 稀疏）。
- **区域**：左半（$i_x$ = 0–3）训练，右半（$i_x$ = 4–7）测试，各 32 个位点。一个 episode 整条在一个区域里。
- **路线**：在区域里一条不自交的随机游走：起点在区域的位点里均匀抽；每一步在还没走过的上下左右相邻位点里均匀抽一个；走进死胡同就整条重抽。$L + 2$ 个位点依次放 BEGIN、$L$ 个不重复的物体（从 100 个物体里均匀抽）、END。路线可以绕回到自己旁边（不筛选）。限制在半场时约 45% 的线段沿 x，63–68% 的 landmark 是拐弯处。

### 5.2 一个 episode

| 阶段 | 发生什么 | MEC 由谁驱动 | 写入 |
| --- | --- | --- | --- |
| 学习期 | 第 0 步在第一个位点上（真实的"停"），看到 BEGIN；之后到每个下一个位点走 8 步（每步 1 格，方向不变），第 8 步到达、看到物体。位点之间没有观测 | 真实移动 | write 标志一直开着（只有观测会被写）。每个 landmark 写内容和进入方向；下一步写离开方向 |
| delay | $D$ 步真实的"停"，停在 END 上（END 没有离开方向）。B0 不用 $D$，改成：被带着走 1–3 段（B1、B3 是 0–3 段），每段从当前位点走到一个均匀抽的、区域内的相邻位点（可以走回去过的位点），8 步。停下的位点可能存着东西，也可能是空的 | 不动，或真实移动 | 关 |
| 查询期 | 规则和参数从查询期第一步起每一步都在 token 里。A2、B2 的物体 X 在第一步作为"只显示、不写入"的观测出现，这一步由任务按住（真实的"停"）。从下一步（记作 $t_{\text{act}}$）起 PFC 的指令驱动 MEC | PFC | 关 |

- 学习期共 $1 + 8(L + 1)$ 步（$L$ = 8 时 73 步）。**观测只在学习期到达位点时、和查询期显示 X（Y）的那一步有**；delay、查询期的其他步、被带着走到的位点上都没有观测（$o = -1$）。
- **token**（14 维）：[阶段 one-hot 3（学习、delay、查询）| 规则 one-hot 6（A1、A2、A3、A5、B0、B2）| $k/12$ | 方向 $d$ 的 one-hot 4（东 = +x、西 = −x、北 = +y、南 = −y）]；规则、$k$、$d$ 在查询期每一步都给，之前为 0。
- **答案**：103 类（物体、BEGIN、END、"没有" = FLOOR 的类别）。B0 停在 END、BEGIN 上时答案就是那个记号。
- **判分（按事件，只看 $t_{\text{act}}$ 起的步）**：回放类（A1、A5）取每次执行了跳转的**下一步**的答案，排成一列和目标逐个比（严格；多跳一次就算错；另报去掉紧挨着的重复以后的 `lenient`）；单个答案取 $t_{\text{act}}$ 起第一次执行"停"那一步的答案（任务按住的显示步不算）。
- **查询期长度** = 显示步数（A2、B2 为 1，其余 0）+ 脚本控制器的最坏步数 + 8；用完还没回答算错。最坏步数（hop = 8 − 2 + 1 = 7：走到离下一个 landmark 2 格处读到它，再跳一次）：A1、A5 是 $2 + 7(L + 1)$；A3 是 $2 + 7L$；A2 是 $2 + 7$；B0 是 1；B2 是 $8\cdot\text{span} - 2 + 3$，$\text{span} = \min(\max(1, L - 2), 7)$。

### 5.3 脚本控制器的基本动作

脚本控制器只读 PFC 也读得到的量：$x_{\text{perc}}$、$\mathrm{nearest}(x_{\text{rec}})$、$a_0$、$v_{\text{in}}$、$v_{\text{out}}$ 和自己执行过的指令（读不到 $g$、$h$、$r$、$n$）；能从任意状态给出下一步（训练的标签）。

1. **沿路线走到下一个 landmark**：站在 landmark 上读方向，顺着走用 $v_{\text{out}}$，倒着走用 $-v_{\text{in}}$，取四个方向里最接近的一个（$\lVert\cdot\rVert < 0.5$ 说明到头了）。朝它每步走 1 格，方向自己拿着。每步读一次：读到一个不是刚离开的那个 landmark 的物体（$a_0 < 0.5$）时，把它当线索发一次跳转，指针就对齐到下一个 landmark 上。每个 landmark 平均 6.5 步（朝 +x、+y 7 步，朝 −x、−y 6 步）。
2. **走丢了**：沿路线走时连续 6 步读不到东西，就把最后一个按计划到达的 landmark 当线索跳回去（还没到过就用规则的起点），重新读方向，计数不变。B2 要穿过空的位点，不用这条。增量规格里"下一步要走出场地时"这一条没有实现：控制器没有墙的信号，只有 CA1 的读数。
3. **偏离以后**：PFC 执行的移动或跳转和标签不同、指针被带偏时，下一个标签是跳回最后一个按计划到达的 landmark。训练用 `rejoin = "direct"`：执行的跳转的线索正是那个 landmark 时算作已经跳回；已经要求跳到下一个 landmark c、指针还读得到 c 时，一直要求"线索 c + 跳转"。
4. **回答**：回放类在每次跳转之后那一步报出；单个答案发"停"并报出。

### 5.4 六个基础任务（任务规格 v2.0；"跑通" = 学会这六个，已定 11-13）

| 编号 | 问题 | 查询输入 | 答案 | 脚本控制器 |
| --- | --- | --- | --- | --- |
| A1 | 从头顺着说一遍 | 规则 | BEGIN、$L$ 个物体、END | 线索 BEGIN + 跳转；沿 $v_{\text{out}}$ 一个一个走，每到一个报出；读到 END 停 |
| A5 | 倒着说一遍 | 规则 | END、物体倒序、BEGIN | 线索 END + 跳转；沿 $-v_{\text{in}}$ 走 |
| A2 | X 之后是什么 | 规则；X 作为观测 | 一个物体（X 是最后一个时答 END） | 线索 X + 跳转；沿 $v_{\text{out}}$ 走到下一个；停，报出 |
| A3 | 第 $k$ 个是什么 | 规则，$k$ | 一个物体 | 线索 BEGIN + 跳转；沿 $v_{\text{out}}$ 走 $k$ 个；停，报出 |
| B0 | 我现在的位置上是什么 | 规则 | 物体，或"没有" | 停；$a_0 > 0.5$ 答"没有"，否则报出读到的 |
| B2 | 从 X 往 $d$ 走，遇到的第一个是什么 | 规则，$d$；X 作为观测 | 一个物体 | 线索 X + 跳转；朝 $d$ 每步走 1 格，读到不是 X 的物体时跳过去；停，报出 |

- A1、A5、A2、A3 问路线上的顺序；B0、B2 问空间。路线拐弯以后两者不一样（X 往东遇到的第一个通常不是路线上 X 的下一个）。
- B2 出题的条件：X 是 $L$ 个物体之一；X 所在的行或列上，朝 $d$ 在区域内至少有一个存了东西的位点（BEGIN、END 也算，可以是答案）；一个 batch 里一半的题（$L \ge 3$）答案不是路线上和 X 相邻的那个（抽不到就重抽路线）。
- 构造上：HPC alone 只能做 B0（拐弯处要 PFC 发指令）；倒着说不比顺着说难（进入方向也存着）。

### 5.5 扩展：三个用位置读出的任务（B1、B3、B4；v3-M4，用户 11-16 确认）

| 编号 | 问题 | 答案 | 说明 |
| --- | --- | --- | --- |
| B1 | X 相对我在哪 | $(dx, dy)$ = X − 我（以位点计；$dx \in [-3, 3]$ 7 类，$dy \in [-7, 7]$ 15 类，两个头都对才算对） | "我" = delay 里被带着走 0–3 段以后停的位点，可能是空的，只有 $r$ 知道它在哪 |
| B3 | X 和 Y 谁离我近 | 2 类："X 近"、"Y 近"（曼哈顿距离，以位点计，只出不平局的题） | 同上 |
| B4 | X 在 Y 的哪边 | 东 / 西 / 北 / 南（X − Y 较大的那个轴；只出 $\lvert dx\rvert \ne \lvert dy\rvert$ 的题） | delay 是停在 END 上 $D$ 步 |

- 查询期先逐步出示 X（再出示 Y），每一步由任务按住；脚本控制器先跳 X（再跳 Y）然后停。答案标签用题目的正确答案（位移只在 $r$ 里，脚本算不出来）。
- 答案的 logit 接在 103 类后面，共 28 个，分成 4 组：近 2、方向 4、$dx$ 7、$dy$ 15。**每组各自做 softmax**：B3 的损失和判分只在"近"这组里；B4 只在"方向"组里；B1 是 $dx$ 组和 $dy$ 组的交叉熵之和，两组的 argmax 都对才算对。token 在 14 维后面加规则 (B1, B3, B4) 的 3 维 one-hot。
- X、Y 是路线上的物体（不是 BEGIN、END），X ≠ Y。判分取 $t_{\text{act}}$ 起第一次执行"停"那一步。
- 两种不用 $r$ 的捷径题（B3："路线上靠后的那个离我近"；B4："X、Y 在路线上相邻"）不筛，带标记分开报告。

### 5.6 第一个 context 任务：同一场地的两种颜色（任务规格 v2.1）

**设定（已定 11-24）。** 一个 episode 两个环境（"颜色 1 / 2"，下面写 E1、E2）。动物先在 E1 下走一条路线 $R_1$、存一批物体；到 END 时颜色变成 E2，从那里再走一条新路线 $R_2$、存另一批物体。位点不变，变的只有任务给 CA1 的环境编号。规则只用 A2、B0、B2；B0、B2 的问题多一位**范围标记**："只算这个环境"或"哪个环境都算"。

**环境编号**（agent 定）：训练用 0–15，测试用 16–31；每个 episode 从对应的一组里抽两个不同的编号。只有 HPC 知道编号；PFC 不被告知。换颜色时动物不动，MEC 的码和指针都不变，只有 CA1 的增益换了。

**时间轴**（相对第 5.2 节的改动）：

| 阶段 | 环境 | 发生什么 |
| --- | --- | --- |
| 学习期第一段 | E1 | 同第 5.2 节：$R_1$，BEGIN、$o_1 \dots o_L$、END |
| 学习期第二段 | E2 | 第一步原地不动、颜色换成 E2，看到 BEGIN；然后沿 $R_2$ 走，$p_1 \dots p_L$、END。$R_2$ 从 $R_1$ 的终点出发 |
| delay | 提问的环境 $e_q$ | 第一步把颜色设成 $e_q$（E1、E2 各一半）。其余同第 5.2 节 |
| 查询期 | $e_q$ | 规则、范围标记和参数每一步都在 token 里；A2、B2 在第一步显示 X；之后 PFC 发指令 |

- 学习期 $2(1 + 8(L + 1))$ 步。两个环境的物体不重复（共 $2L$ 个）。
- **没有 delay 步时**（$D$ = 0，A2、B2）：颜色在查询期第一步换成 $e_q$（整理时补）。
- token 多一位范围标记（15 维）：1 = "只算这个环境"，0 = "哪个环境都算"（A2 恒为 0；整理时补）。
- **第二条路线**（`overlap`，agent 定）：`"random"`（默认，从 $R_1$ 的终点再走一条不自交的随机路线，可以经过 $R_1$ 的位点，不能经过自己走过的；出题需要某类位点时重抽路线，最多 `max_redraw` = 100 次，默认值整理时补；仍抽不到就换一道题）、`"reverse"`（$R_2$ 是 $R_1$ 倒过来，最难的分开测试，没有沿用题）、`"disjoint"`（除起点外不经过 $R_1$ 的位点，对照）。
- **B0 的停点按类抽**（做法整理时补）：先在这个 episode 有的类里均匀抽一类，再重抽 delay 的随机走（1–3 段）直到停在这一类的位点上。

**位点的四类**（按提问的环境 $e_q$ 分）和 B0 的正确答案：

| 类 | 是什么 | "哪个环境都算" | "只算这个环境" |
| --- | --- | --- | --- |
| 共有 | 两个环境都存过 | $e_q$ 的那个 | 同左 |
| 本环境独有 | 只在 $e_q$ 存过 | 它 | 它 |
| 另一环境独有 | 只在另一个环境存过 | 另一个环境的那个（沿用） | "没有" |
| 空 | 都没存过 | "没有" | "没有" |

"哪个环境都算"的意思是先看当前环境，有就答当前的，没有再看另一个（agent 定）。

**三条规则**（所有的读都在 $e_q$ 下）：

| 规则 | 范围标记 | 出题的条件（agent 定） | 脚本控制器 |
| --- | --- | --- | --- |
| A2 | 不用 | X 是 $e_q$ 的物体，不是最后一个（答案不是 END） | 同 v2.0 |
| B0 | 有 | 停的位点四类各约四分之一（有的话） | "任意"：$a_0 < 0.5$ 报出读到的，否则"没有"。"只算这个"：用 $a_0^{\text{strict}}$，$< 0.5$ 报出，否则"没有" |
| B2 | 有 | X 是 $e_q$ 的物体；按范围往 $d$ 有答案，答案是物体（不是 BEGIN、END）；约一半的题两种范围的答案不同 | 线索 X + 跳转；朝 $d$ 每步走 1 格，读到不是 X、不是已跳过的物体时跳过去。"任意"：停，报出。"只算这个"：在那个位点看 $a_0^{\text{strict}}$，$< 0.5$ 停、报出，否则记成"已跳过"，继续走 |

- **为什么去掉用 BEGIN、END 作线索或答案的题（A1、A3、A5，A2 答 END，B2 答记号）**：记号在两个环境里都存过、通常在不同位点，拿它们按内容跳转会跳到两处的混合位置（第 2.8 节的限制）。
- **一个小例子**（$L$ = 3，位点写成 $(i, j)$）：$R_1$：(0,0) BEGIN → (1,0) $o_1$ → (1,1) $o_2$ → (1,2) $o_3$ → (2,2) END；$R_2$：(2,2) BEGIN → (2,1) $p_1$ → (1,1) $p_2$ → (0,1) $p_3$ → (0,2) END。(1,1)、(2,2) 共有。
  - 第 49 步在 E2 到达 (1,1)：读到 $o_2$ 沿用过来的约 $\rho$ 份；新颖度 $1 - \rho^2$ 高于门槛，**新建**一条，不是改写。
  - A2，$e_q$ = E1，"$o_1$ 之后是什么"：$o_2$。v3.4（没有 context）读到后写的 $p_2$，答错。
  - B0，$e_q$ = E2，停在 (1,2)："任意"答 $o_3$（沿用），"只算这个"答"没有"。

**要模型配合改的三处（任务规格 v2.1 的建议，待用户确认）：**

1. $m_e$ 取 0.5（不是 0.7）：沿用的强度全部高于 0.5，"任意"的题不受影响（$m_e$ = 0.7 时约 5% 的沿用位点 $s < 0.5$，会被读成"没有"）。伪逆的噪声敏感度和 0.7 差不多。
2. 严格的空白信号 $a_0^{\text{strict}}$（第 2.7 节）：按 $a_0$ 看，本环境写的和沿用的只差 0.0003 对 0.003–0.03，PFC 学不稳；按 $s$ 看两类分得很开（1 对 ≤ 0.89）。
3. $\tau_\nu$ 从 0.2 改成 0.1（第 2.6.3 节）。

**分两步打开**（agent 定）：先只出"哪个环境都算"的 A2、B0、B2（只要 v3.5 本身）；跑通以后再加"只算这个"的 B0、B2 和 $a_0^{\text{strict}}$。

**预期**（构造使然的标"是"）：

| 结果 | 构造使然？ |
| --- | --- |
| 脚本控制器在 v3.5 上全对 | 是（要在 repo 的 `step()` 里确认） |
| v3.4（无 context）在共有位点上问 E1 时答成 E2 的物体；"只算这个"的沿用题也错 | 是 |
| `"paths"`（正交通路）能分开，但"任意"的沿用题答"没有" | 是 |
| 训练好的 PFC 用起来和脚本控制器一样 | 不确定 |
| PFC alone 在负担大时失败（要记 $2L$ 个物体） | 不确定 |
| 推广到没见过的环境编号 | 大概是（PFC 不知道编号，读数统计上一样），要实测 |

【Claude 的看法，v2.1】这个任务的"发现"成分很少：它把 v3.5 的 HPC 一侧端到端跑通、定 $m_e$、把 v3.4、`"paths"`、v3.5 三种 CA1 在同一组题上的差别量出来，并给"PFC 指定从哪个环境检索"打底。

**推后的 context 任务**：PFC 经一条 PFC → CA1 的 context 输入指定从哪个环境检索（候选 3；mPFC → reuniens → CA1 ⚠️，接法待用户设计）；同一位点经过两次（splitter）；推断自己在哪个环境；一个 episode 三个以上的环境。

### 5.7 负担、切分与泛化

- 负担：$L \in \{2, 3, 4, 6, 8\}$ 训练，$L$ = 12 只作测试；$D \in \{0, 5, 20\}$；A3 训练时 $k \le 6$。
- 切分：每个 episode 新生成路线；物体每个 episode 重抽；长度（训练 $L \le 8$、测试 12）；区域（左半训练、右半测试）；A3 的 $k$（训练 ≤ 6、测试到 $L$）；context 任务另加环境编号（0–15 / 16–31），成绩按位点的四类分开报告。
- 每个（规则，负担）至少 500 题，3 个 seed。B0 分开报"有东西"和"没有"两种题；B2 单列"答案和 X 在路线上不相邻"的题。

---

## 6. 训练（概要；训练方法交给 agent 定）

- **训练的是 PFC**（GRU、$R_p$、$R_r$、输出头）；HPC 一侧和 $P_r$ 都不训练。
- **模仿脚本控制器**（DAgger 式）：前向执行 PFC 自己的选择，脚本控制器在第 $t$ 步之前、按 PFC 在第 $t$ 步读到的读数给标签，再记下实际执行的指令和线索（第 5.3 节）。每个 episode 等权：

$$
\mathcal L = \overline{\mathrm{CE}_{\text{ans}}} + \lambda_{\text{aux}}\big(\overline{\mathrm{CE}_{\text{cmd}}} + \overline{\mathrm{CE}_{\text{cue}}}\big) + 10^{-4}\,\overline{\lVert z\rVert^2},\qquad \lambda_{\text{aux}} = 1
$$

  - $\mathrm{CE}_{\text{cmd}}$：$t_{\text{act}}$ 起的每一步（学习期、delay、任务按住的显示步都没有指令标签）。
  - $\mathrm{CE}_{\text{cue}}$：只在标签是跳转的那些步（线索只在跳转时有用；其他步 PFC 的线索不受监督，它仍是没有观测时的比较目标，影响 $n$）。
  - $\mathrm{CE}_{\text{ans}}$：回放类在控制器要求的每次跳转之后那一步；单个答案在控制器停下的那一步，并在之后的步上保持同一个标签；B0 在查询期每一步（答这里读到的）。
- **模仿损失只经 PFC 回传**（经 HPC 回来的那部分比直接的大几十到上千倍，裁剪后会把直接的盖掉）。**答案损失**经 HPC 的梯度按开环算（闭环时第一次训练发散）。
- v3-M3 / M4 用过的设置（agent 定，可以换）：Adam，学习率 1e-3，前 500 步线性升，梯度裁剪 1.0，batch 64，（任务, $L$, $D$）均匀抽；课程：先 A1、A3，再加 A2、A5，再加 B0、B2，$L$ 从 {2, 3, 4} 逐级加；停止：训练半场每格 ≥ 0.9 连续 3 次以后再练 3000 步（上限 30000），之后学习率 × 0.1 再练 3000 步；"学会" = 每格 ≥ 0.98。
- **v3.5 的起点**：现有 checkpoint（v3-M3、M4 和其他几条线的）能不能直接用、要不要从头训，等检查 E。PFC 新增的输入维（范围标记、$a_0^{\text{strict}}$）的权重从 0 开始。
- context 任务的顺序：第 5.6 节的第 1 步（A2、B0、B2 一起，$L$ 从 {2, 3, 4} 逐级加），跑通以后第 2 步。

---

## 7. 对照：每个部件"没有它"会怎样

| 去掉或换掉 | 预期的失败 | 构造使然还是要量 |
| --- | --- | --- |
| 绕过任一或两个恒等中继 | 预期完全等价。另将线索错位或以旧位置替换候选，脚本中的命中应受损 | 等价由构造保证，扰动用于检验接线 |
| HPC（PFC alone：查询期读数置 0、指令不动指针，只训练答案） | repo（v3.3）：回放类在 $L$ = 4 是 0.01 / 0.27 / 0.65（GRU 128 / 256 / 512），$L \ge 8$ 是 0 | 要量（context 任务上重做） |
| PFC（HPC alone：不读规则的固定驱动） | 只能做 B0；拐弯处没人发指令 | 构造使然 |
| 增益（`context = "off"`，即 v3.4 的 CA1） | 同一个 landmark 只能存一样东西：后写的环境覆盖先写的 | 构造使然 |
| 增益换成 `"paths"` | 能分开，但不沿用，CA1 的 rate 不随环境变 | 构造使然；两者对 CA1 记录的预测不同 |
| RLS 换成 Hebbian / 一次 delta | 混入约 $\rho$ ≈ 0.6；delta 时旧的被新的盖过（份额 1.13） | 临时量过，要在 repo 重做 |
| 补全 | A 里存着苹果、混了一点梨时，补全之前显示部分失配 | 只报告（检查 H） |
| $R$ = 1 | 伪逆的噪声放大压不住（一半细胞沉默，最差 5% 6.1） | 临时量过 |
| 固定的 $W_{gh}$ 换成存下的 $g$（`"stored"`） | 落点精确：用来把"读数变了"和"落点偏了"分开 | 对照 |
| 出口 1 的 `x32` 换成学出来的 $P_r$ | 测试半场垮（repo：B1 0.42–0.66，旧任务 0.66–0.79） | 已量 |
| 方向（不存在 landmark 上） | 路线拐弯处 PFC 不知道往哪走 | 构造使然 |

---

## 8. 需要验证的部分

### 8.1 不训练的检查 v3.5-M0（建议，未定）

一次打开一样，按表的顺序。每项 3 个 seed，v3.4 的预设一起跑当对照。

| # | 检查 | 判据（建议） |
| --- | --- | --- |
| A | `field_write = "rls"`，其余同 v3.4：每一步的输出和 v3.4 比；再把 `ca1_copies` 调到 8（增益仍是 1）比一次 | 相同到 1e-6；只有跳转后改写的那几步允许差到 1e-3（RLS 整条替换；v3.4 的 delta 在偏 0.067 格的 key 上留约 3e-4 的旧内容） |
| B | RLS 写入：新建 / 内容一致 / 改写 / 随机改写 400 次；对偶形式对稠密的 `pinv` 参照 | 读回最新内容全对；其他 key 的读出不变到 1e-6；两种形式相同到 1e-6 |
| C | 合成的两个环境 episode，脚本控制器：同一条路线先在 A 写、再在 B 写不同的物体，回 A、B 各读一遍；只在 A 写的 landmark 在 B 里读；全新环境 C；同一环境同一 landmark 改写；A 写完以后在 B 写 400 次再回 A | 补全后读对 ≥ 0.99；报告份额、沿用强度、$b$、$a_0$、$n$，和第 2.6.6 节的表对照 |
| D | 新颖度门槛：指针偏 0–0.5 格、跳转后的 0.067 格偏移；$m_e$ = 0.3–1 时同一 landmark 的两个环境 | 前者全部判成同一个 key，后者在 $m_e \ge 0.5$ 时全部判成新 key；报告 $\nu$ 的分布 |
| E | 现有 checkpoint 不训练直接跑：(1) context 关；(2) 打开增益、单一环境 | (1) 和 v3.4-M0 的结果相同；(2) 只报告增益让位置 pattern 变形以后掉多少。**用来决定要不要重训** |
| F | 按内容跳转：$m_e$ = 0.5 / 0.7 / 1，$R$ = 1 / 8 / 32，一个 landmark 存一个或两个环境；`jump_decode` 的三种取值 | 落点离 landmark ≤ 0.1 格；报告选出的细胞偏向哪个环境、读回的环境对不对 |
| G | **噪声**：位置抖到 0.5 格；读时增益加 20% 的独立噪声；增益整体漂移（所有细胞同一个方向） | 命中、空白、物体判对 ≥ 0.95；整体漂移只报告（没量过） |
| H | 补全：沿路线走，PFC 的每个输入在补全前后比 | 只报告；预期 landmark 上相同，野的边上邻居的物体被压掉 |
| I | 梯度：有限差分 = autograd（读出对 $h$） | 方向一致 |
| J | 计算量：batch 64 的一步，时间和内存，对 v3.4 | 只报告 |
| K | **两台小图灵机**，脚本控制器给写门（第 2.11 节），纸带的一格 = 一个 landmark 位点（相隔 8 格），移动精确、没有噪声。(1) 8 bit 二进制计数器：从 0 加 1 到 255，最低位被改写 255 次，溢出时停机。(2) 回文判断（先标记再比较）：字母 a、b，BEGIN、符号、END 由学习期的知觉写入；从 BEGIN 往右找最左边没标记的符号，记在控制器的状态里，写标记 X；往右走到 END 或右边第一个 X，退一格比较；相同就写 X，回到 BEGIN 重复；读到 END 说明全部配对，读到刚写的 X 说明到了中间。先在 v3.5 预设（RLS + 增益，单一环境）下跑，再在 context 关、补全关时跑一次 | 计数器 255 / 255；回文 $L$ = 4 / 8 / 12 / 16 各 200 串（一半是回文）全对；报告每次改写时的 $\nu$（应全部 < $\tau_\nu$，走整条替换）。对照：v1.2 里不带改写分支的 RLS 在计数器第 1 次 +1 就错（同一个 key 写两次时最小二乘取平均）；v3.4 的 delta 写入全对 |

- 检查 A 不过，回来问用户，不要自己换默认。context 任务实现之前，检查 C 只能用合成的 episode 和脚本控制器。

### 8.2 context 任务的检查（v2.1-M0，在 v3.5-M0 之后，用 repo 的 `step()`）

| # | 检查 | 判据（建议） |
| --- | --- | --- |
| T-A | 生成器：三种 `overlap` 下四类位点的个数分布；每类题的出题率；$L$ = 12 能不能生成 | 报告；重抽次数不超过 `max_redraw` |
| T-B | 脚本控制器在 v3.5 上：三条规则、两种范围、四类位点、两组环境编号 | 全对；按类报告。不过就回来问用户 |
| T-C | 同一批题换成 v3.4、`"paths"`、context 关 | 和第 5.6 节的预期相符 |
| T-D | 站在位点上的 $s$、$a_0$、$a_0^{\text{strict}}$，按四类分 | 本环境的和沿用的不重叠 |
| T-E | $m_e$ 从 0.3 扫到 1.0，脚本控制器的正确率按类分 | $m_e$ = 0.5 附近两种范围都全对 |
| T-F | 第二段学习第一步（同一个位点、换了环境）的新颖度 | 全部高于 $\tau_\nu$，判成新建 |

### 8.3 已有的数（噪声和余量）

| 项目 | 数 | 来源 |
| --- | --- | --- |
| 位置抖到 0.5 格、grid 相位噪声到 0.2 rad：命中 / 空白 | 七个条件全部 1.00 / 1.00 | repo（v3.4，无增益） |
| 伪逆：存过的 key 上的混入 | 0 / 0（构造使然） | 临时 |
| 伪逆：偏 1 格读，最差 5% | 0.11（$R$ = 8），0.06（$R$ = 32），0.56（$R$ = 1） | 临时 |
| 伪逆：一半细胞沉默，最差 5% | 0.75（$m_e$ 0.7、$R$ 8），0.70（$m_e$ 0.5），1.09（$m_e$ 1），6.14（$R$ = 1） | 临时 |
| 读时增益加 20% 独立噪声（投影写） | $R$ = 8 时 2–8 个环境全部 1.00 | 临时（v3.4 §5.5） |
| 增益整体漂移 | **没量过** | — |
| 沿用强度（相对本环境） | 0.74（$m_e$ 0.5）、0.59（0.7）、0.40（1.0） | 临时 |
| 野的边上（离 landmark 3 格）"$a_0 < 0.5$"和槽层差一步的比例 | 41.5%（`"centres"`）、22.9%（`"stored"`） | repo |
| 位点变密：跳转落在半格以内 | 隔 6 / 4 / 3 格：0.76 / 0.08 / 0.01（`"centres"`） | repo |
| 旧 checkpoint 换到位置野层 | 正确率掉 0.4–1.6 个点；按"每格 ≥ 0.98"都不再通过 | repo（v3.4-M0 检查 E） |
| grid 的阈值余量 | 阈值比场地里最大的旁瓣只高 0.03 | 构造 |

---

## 9. 风险和待定（按影响从大到小）

1. **用户待定的三项**（第 5.6 节）：$m_e$ 0.5 还是 0.7、$a_0^{\text{strict}}$、$\tau_\nu$ 0.1 还是 0.2。确认以后第 4.1 节的默认值跟着改。
2. **需要 context 的任务刚起草。** v3.5 的改动在单一环境的任务上几乎不起作用，怎么评估、怎么训练都靠第 5.6 节的任务。
3. **跳转的落点被增益带偏。** 存下的位置 pattern 被扭歪，按野中心回 MEC 会偏。$m_e$ = 0.7、$R$ = 8 没量过（检查 F）。备选：grid 码也作为 RLS 的目标。
4. **RLS 的生物实现。** 非局部；局部的一次 delta 会让旧记忆被盖过；回放能收敛但来不及（第 2.6.6 节）。
5. **对噪声敏感。** 伪逆在两个环境之差的方向上放大噪声；$m_e$ 越大越敏感。增益的整体漂移没量过（检查 G）。补全兜住大部分。
6. **几乎重合但不完全相同的 key。** 新颖度刚好在 $\tau_\nu$ 之上的两条 key 都被精确拟合，噪声放大很大。任务里存的位置至少隔 8 格，应该不会出现。
7. **全新环境在两个环境都存过的地方**：读出是平均混合，$s \approx 0.53$ 正好在阈值附近，"空白还是读到"不稳；要看任务想要什么。
8. **同一个物体存在两处（或两个环境）时按内容跳转没有定义**：限制了 context 任务能用的规则（A1、A3、A5 推后）。
9. **同一个位置的容量**：能存的环境数不超过那里的活跃细胞数（$R$ = 8 时约 96），越接近越不稳。
10. **现有 checkpoint 带不带得过来**（检查 E）：换到位置野层已经掉 0.4–1.6 个点；打开增益以后会不会再掉，未知。
11. **出口 1 的迁移**：`x32` 搬得过去是构造使然；学出来的 $P_r$ 搬不过去。B3、B4 在 30000 步内没学会（卡在差 1 格的比较、少跳一步就答）。
12. **梯度在对齐的走法下为 0**，两个 landmark 正中间那一格方向相反；训练靠模仿损失。
13. **比槽层更依赖"存得稀"**：位点隔 4 格时跳转就坏了。
14. **生物上最弱的几处**：$K^x = V^x$ 是同一组突触；CA1 → EC 的突触一次可塑；补全用的是本 episode 的词表；每个 episode 清零。
15. **所有"临时"的数**只在单个 landmark、两个环境（landmark 至少隔 6 格，比任务的 8 格密）上用 numpy 重建量过，没经过 repo 的 `step()`。

---

## 10. 和之前各版的关系（一行一版）

| 版本 | 相对上一版 | 日期 |
| --- | --- | --- |
| v3.0 | MEC、CA3 照 v2.0（相位 grid）；CA1 换成 512 个细胞的槽层，一个细胞存一次绑定 | 11-12 |
| v3.1 | 两路输入（位置、内容）一条激活规则；写入由 CA1 自己的失配触发；页码、时钟（默认关） | 11-12 |
| v3.2 | CA3 换成位置细胞（间距 2、平移 0.25、阈值 0.72） | 11-13 |
| v3.3 | grid 周期 ×2（野半径 4）；稀疏的 landmark（β_h 16、τ_h 0.5）；路线方向存在 landmark 上；任务规格 v2.0 | 11-13 |
| v3.4 | CA1 一一复制 CA3 的位置野，一批细胞一起绑定（误差 × 活动）；按内容查用 softmax；context 一路（`"paths"`）和写门写进规格，默认关 | 11-21 / 22 |
| **v3.5** | CA1 ×8、环境增益（rate remapping）；RLS 写入；物体补全；出口 1 读 CA3 | 11-24 |
| **v3.5.1** | LEC V 线索与 MEC V 跳转候选各经一个同一步恒等中继送到浅层，计算与 v3.5 等价 | 12-12 |

### 10.1 整理时补或改的地方（agent 定，请用户过目）

增量规格和代码里都没写到、为了能复现不得不定的细节。都可以换：

1. 写入三种情况的判断顺序：先"内容一致"，再"新颖度"（第 2.6.3 节）。
2. CA1 的展平下标 $iR + r$；增益的随机流 `default_rng([seed, 1, e])`（第 2.5 节）。
3. 对偶形式的岭正则从 1e-6 改成 1e-10，否则和检查 B 的 1e-6 判据冲突（第 2.6.5 节）。
4. `item_cleanup` 是独立的字段；和 v3.4 比时要连同 context 一起关（第 2.7、4.2 节）。
5. 初始状态的读数按空的记忆算（第 3 节）。
6. context 任务：$D$ = 0 时颜色在查询期第一步换；范围标记 1 = "只算这个环境"；`max_redraw` = 100；B0 的停点先抽类、再重抽随机走（第 5.6 节）。
7. v3.5-M0 补了检查 K（两台小图灵机）：增量版没有从 v3.4 带过来，用户 11-24 同意补上（第 8.1 节）。

另外，增量规格里脚本控制器"下一步要走出场地时跳回"这一条在代码里没有实现（第 5.3 节），这里按代码写。

---

## 11. 来源和文件

- **v3.5.1**　[预设](../agent-lab/hpcpfc_lab/model/config.py) · [`_step_fields`](../agent-lab/hpcpfc_lab/model/step.py) · [中继与梯度测试](../agent-lab/tests/test_v35_step.py) · [逐步回放与反向检查](../agent-lab/handoffs/2026-12-12_v351_ec_relays.md)
- **规格笔记**（Obsidian `01_Research/Active_Projects/hpc-pfc-model/`）：模型规格 v3.1、v3.2、v3.3、v3.4、v3.5（增量版）；任务规格 v2.0、v2.1；附篇"模型规格 v3.0 附"。
- **代码起点**：repo 的 branch `lab/v3.4-m0`（`fb7a5b8`）：`agent-lab/hpcpfc_lab/model/`（`mec_phasor.py`、`ca3.py`、`ca1_fields.py`、`cortex.py`、`pfc.py`、`step.py`、`config.py`、`build.py`）、`tasks/route*.py`（环境、脚本控制器、训练），handoff `agent-lab/handoffs/2026-11-22_v34-m0-ca1-fields.md`。
- **临时检查**（不在 repo 里）：
  - `$HPC_PFC_RUNS/lab/20261124-011430_v35-rate-remapping-rls-scratch-checks/`：第 2.6.6 节的表、各种读法（`readout_variants.py <m_e> <R>`）。
  - `$HPC_PFC_RUNS/lab/20261124-013630_v21-context-task-scratch-checks/`：第 5.6 节的 $s$、$a_0$ 余量（`strict_margin.py <R>`）。
  - 用 `agent-lab/.venv/bin/python` 在各自目录里运行（脚本互相 import）。
- **Vector-HaSH 的伪逆**：`$HPC_PFC_EXTERNAL/vector_hash/MTT.py`（`Wsp = sbook @ pinv(pbook)`；在线形式 `pseudotrain_2d_iterative_step`）。
- **待读** ⚠️：Leutgeb 2005（rate remapping 的幅度，定 $m_e$）；Chandra 2025 / Vector-HaSH（伪逆的生物解释）；Kumaran 2016（交错回放）；Földiák 1990、BCM（局部规则能否算出 $u$）；Hasselmo 2005（context 依赖的检索）。

---

## 符号表

| 符号 | 含义 | 默认 |
| --- | --- | --- |
| $g$、$K$、$\varphi^0$、$\lambda_m$ | MEC 状态（15 对 cos / sin）、波矢、相位偏移、周期 | 30 维；16–64 格 |
| $k(d)$ | grid 码的核：相隔 $d$ 的两个位置的 $g$ 余弦 | $k(4, 0)$ = 0.722 |
| $p_i$、$W_{hg}$、$\theta$、$h$ | CA3 野中心、MEC → CA3 权重、阈值、CA3 活动 | 34 × 34；$g(p_i)/15$；0.72；1156 维 |
| $R$、$e$、$\gamma_{ir}(e)$、$z_{ire}$、$m_e$ | 每个 CA3 细胞的 CA1 复制数、环境编号、增益、它的随机数、增益对数的标准差 | 8；任务给；—；—；0.5 |
| $a$、$\hat a$ | CA1 活动 $h \otimes \gamma$ 和它的单位向量（位置的 key） | 9248 维 |
| $\rho$ | 同一位置两个环境的 key 的余弦 | ≈ $e^{-m_e^2}$ |
| $W$、$V^{\text{in}}$、$V^{\text{out}}$ | 内容读出突触、进入 / 离开方向突触 | 每个 episode 清零 |
| $\mathcal K$、$Y$、$X$、$G$、$\lambda$ | 存下的 key、目标、内容目标、Gram 矩阵 $\mathcal K^{\top}\mathcal K + \lambda I$、岭正则 | $\lambda$ = 1e-10 |
| $P$、$\nu$、$u$、$\tau_\nu$ | 到已存 key 的正交补的投影、新颖度 $\hat a^{\top}P\hat a$、写入时突触前那一项、新颖度门槛 | $\tau_\nu$ = 0.15 |
| $\hat x$、$s$、$b$ | 原始读出、它的强度、过阈值以后"有东西"的程度 | |
| $\beta_h$、$\tau_h$ | 按位置读的增益和阈值 | 16、0.5 |
| $q$、$\tilde x$、$\beta_c$ | 补全时在词表上的权重、补全以后的内容、补全的锐度 | 50 |
| $x_{\text{rec}}$、$a_0$、$n$、$v_{\text{in}}$、$v_{\text{out}}$ | 给 PFC 的读数：读回的内容、空白、失配、两个方向 | |
| $a_0^{\text{strict}}$ | 严格的空白信号 | 默认关闭 |
| $a^x$、$a^x_0$、$\rho_j$、$\beta_x$、$\tau_x$ | 按内容查的权重、"没找到"、细胞的绑定强度 $\lVert W[:, j]\rVert$、增益、空槽得分 | 50、0.5 |
| $q^V_t$、$d^V_t$ | LEC 深层线索、MEC 深层候选 | 128、30 维 |
| $W_{gh}$ | CA1 → MEC V 的固定权重，第 $(i, r)$ 列 $g(p_i)$ | |
| $r$、$P_r$ | 出口 1 和它的固定权重 | 16 维；`x32` |
| $E$、$x_{\text{perc}}$、$x_{\text{cue}}$ | 词表、看到的物体、PFC 选的线索 | 103 × 128 |
| $z$、$R_p$、$R_r$ | PFC 的 GRU 状态、读 LEC 知觉 / 回忆的低秩映射 | 128；秩 32 |
