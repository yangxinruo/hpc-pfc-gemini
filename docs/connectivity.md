# 模型连接的解剖对照与建议（2026-12-11）

> **这份文档是什么**
> - 2026-12-11 Claude 和用户讨论的记录：对照解剖文献，逐条检查 v3.5（加上 Gemini 提的两个改动）里每条连接，并给出修改建议。起因是顾问对连接的意见（第 1 节）。
> - **这不是规格。模型和代码都没有因此改动。** 规格仍以 `docs/model_spec_v3.5.md` 为准。
> - **已定（用户 2026-12-11 原则同意）**：PFC 线索的解剖对应定为 **PFC → LEC V**，经 LEC 层内的 Vb → II/III 投射到 CA1。暂不改模型；需要改时按第 6.5–6.6 节的最小改法做（计算不变）。
> - **其余都是建议，没有决定**：EC 分 2×2（第 7 节）、出口 1 改从 CA1 出的解剖理由（第 5 节）、把跳转解释为 MEC V 再进入的门控（第 7 节）、三档修改（第 7.2 节）。
> - 用户自己的论证版笔记（面向写 paper）：Obsidian `01_Research/Active_Projects/hpc-pfc-model/连接结构审计 - EC 的对称方案与 PFC 到 LEC V - 2026-12-11 {Opus 5.5}.md`。事实和状态以本文档为准。
>
> **核对程度的记号**：✅ 读过全文（或全文的相关部分）；📄 只读过摘要；🔁 只从综述转述；⚠️ 凭记忆或早先的记录，没有核对。

---

## 0. 一页总结

1. **系统层面的拓扑没有和解剖冲突。** 有三条通路是对的：PFC 经 EC 深层和 nucleus reuniens（RE）作用于 HPC；HPC 经 CA1/下托直接投到 PFC；HPC 经 EC 深层回报给 PFC。
2. **有两条连接放错了地方，都能在不改计算的前提下改掉。**
   - PFC 线索进 EC II/III：应改为进 LEC V（第 6 节）。
   - 出口 1 从 CA3 出：CA3 没有投到 PFC 的投射，应改从 CA1 出（第 5 节）。
3. **“MEC 只进 CA3、LEC 只进 CA1”是计算上的 key/value 分解，不是解剖。** 解剖上两条流都投到 DG/CA3 和 CA1，只是有拓扑偏好。它暴露的是 CA3 和 CA1 的区分很薄（CA3 没有循环，CA1 是 CA3 乘增益的拷贝）。paper 里应把 HPC 写成“地址来自 MEC、内容来自 LEC 的抽象 key-value 存储”，只在确有对应的地方使用亚区名。
4. **PFC → MEC 的移动/跳转指令是核心机制，要写成假设。** 解剖上有支持（IL/PL → MEC V，RE → EC），但还没有直接的功能证据。
5. **建议 EC 分成 2×2**（LEC / MEC × 浅层 II/III / 深层 V）。这样能同时回应顾问的“对称”和“PFC 投 LEC V”两条意见。大部分改动只是重新标注。

---

## 1. 起因：顾问的意见

顾问看了模型的连接图，提了六点（用户在对话里转述，这里只列要点）：

1. 参考 Lee et al. 2020（PMC8136469）里 MEC/LEC 两条平行流的对称图。
2. HPC 直接连到 PFC，这条可以保留。
3. 模型要对称：要么只有统一的 LEC（不要叫 “sensory cortex”）和统一的 MEC，要么 LEC 和 MEC 都分浅层和深层。
4. PFC 应投到 LEC5，而不是 LEC2/3。
5. 为什么 MEC 投 CA3 而不投 CA1，LEC 投 CA1 而不投 CA3？系统里应该是对称的。
6. Canto et al. 2008 Fig 3：扣带（含 ACC）和 PL/IL 投到 EC 第 V 层，不投 II/III。

用户自己的看法：模型本质上是 PFC、HPC、感觉三部分，感觉部分对 HPC 的作用简化成 EC，因为模型不依赖感觉皮层的具体结构。对这一点，本文档的回应见第 4.4 节。

---

## 2. 文献要点（只列和模型有关的部分）

| 文献 | 要点 | 和模型的关系 | 核对 |
|---|---|---|---|
| Canto, Wouterlood & Witter 2008 | ① LEC 和 MEC 的每个区都投到 DG、CA3、CA2、CA1、下托：II 层 → DG/CA3/CA2，III 层 → CA1/下托。② CA1 上有拓扑：LEC → 远端 CA1、近端下托；MEC → 近端 CA1、远端下托。③ CA1/下托回到 EC 深层，拓扑互逆。④ 大多数皮层输入落在 I–III 层；IL、PL、扣带、RSC 例外，偏向深层（Fig 3：这几个区和 CA1/下托一起落在 V 层）。这一条只引用了 Jones & Witter 2007。⑤ EC 投向皮层主要来自 V 层，EC → IL 也有来自 II/III 层的。⑥ 深层 → 浅层的连接强，浅层 → 深层的弱。⑦ 除第 II 层外，LEC 和 MEC 的内部线路相似。⑧ 提出开放问题：前额和扣带的深层输入是否调控 HPC 输出往外的传递。⑨ RE 是 EC 的主要丘脑输入 | 第 V 层同时收到 PFC 输入和 HPC 输出 | ✅ |
| Witter et al. 2017（综述） | IL、PL 投到 LEC 和 MEC 的 **V 层**，密度差不多；ACC 对 LEC V 更密；RSC 几乎只投 MEC V。OFC、嗅周、岛叶投 LEC 浅层。顶叶投 LEC/MEC 的 I 层和 V 层 | PFC → LEC V 的主要依据；也是 PFC → MEC V（跳转门控）的依据 | ✅ |
| Ohara et al. 2018 | V 层分 Vb 和 Va：Vb 接收 HPC 输出，投到 Va（向外输出）和 II、III 层（回到 HPC 的输入）。LEC 和 MEC 都是这样 | PFC 落在 V 层的输入能经 Vb → II/III 到达 CA1 | 📄 |
| Ohara et al. 2021 | Vb → Va 在 LEC 比 MEC 强 | 解释了为什么 EC → mPFC 主要来自 LEC（也就是 2026-11-07 不给 PFC 加 MEC 输入的理由） | ✅（eLife 页面） |
| Kloosterman et al. 2003 | 刺激下托先兴奋 EC 深层，随后浅层出现电流汇；阻断深层反应，浅层反应也消失。说明 HPC 输出能经深层 → 浅层“再进入” HPC | 中继 Vb → II/III 在功能上存在；也说明它会把 HPC 输出送回浅层（第 6.6 节约定 2） | 📄 |
| Lee, GoodSmith & Knierim 2020（= PMC8136469） | 两条平行环路：MEC → 近端 CA1 + 远端 CA3（空间语境、模式补全）；LEC → 远端 CA1 + DG/近端 CA3（内容、模式分离）。MEC 和 LEC 都投到 DG 和 CA3。注意：我们读原文时发现它 Fig 3 的图注把 CA1 的近端/远端写反了，正文、Fig 1 和 Canto 一致的是 MEC → 近端 CA1 | 顾问说的“对称”就是指这张图 | ✅ |
| Sigurdsson & Duvarci 2016（综述） | 直接的 HPC → mPFC 几乎只来自腹侧/中间段的 CA1 和下托，而且单向；返回走 RE 和 LEC。Rajasethupathy 2015 报告的 ACC → CA3/CA1 有争议。vHPC → mPFC 在空间工作记忆的编码期是必需的（Spellman 2015） | 出口 1 应从 CA1 出；没有直接的 PFC → HPC | ✅ |
| Dolleman-van der Weel et al. 2019（综述） | 没有直接的 mPFC → HC，RE 是主要的返回通路（HC → mPFC → RE → HC）。RE 只投 CA1 的 stratum lacunosum-moleculare 和下托，不投 DG/CA2/CA3，对腹侧 CA1 强约 10 倍。RE 和 EC III 输入落在同一段树突上，作用是阈下的调制，伴随前馈抑制。RE 也投 EC。Ito 2015：mPFC → RE → CA1 传递轨迹信息 | Gemini 提的 PFC → CA1 context 对应 mPFC → RE → CA1 | ✅ |
| Ito et al. 2015 | mPFC、RE、CA1 都有随轨迹变化的放电；损毁或沉默 RE 后 CA1 的这种放电大幅减少；不接收 RE 输入的 CA3 几乎没有 | 第 7.2 节第 3 档（PFC → RE → CA1） | 📄 |
| Grieves & Jeffery 2017（综述） | LEC 在空场地里空间调制弱，对物体有反应，有 object-trace 细胞（ACC 也有）。PL 一般不编码位置，编码 context 和目标（Hok 2005 🔁） | LEC 放内容、PFC 不直接读位置 | ✅ |
| Lu et al. 2013 | LEC 损伤削弱 CA3 的 rate remapping | rate remapping 不只发生在 CA1 | 📄 |
| Jay & Witter 1991 | HPC → 前额只投到 PL 和内侧眶区，只来自 CA1 和近端下托；最背侧的 CA1 不参与 | 出口 1 应从 CA1 出 | 📄 |
| Swanson & Köhler 1986 | LEC 投到整个皮层，包括密集地投 mPFC | LEC 深层 → PFC（R_r） | 📄 |
| Brun et al. 2002 | 切断 CA3 → CA1 后，CA1 仍有位置野，再认正常，回忆受损 | EC III → CA1 足以支持“比较/再认”，“回忆”需要 CA3 | 📄 |
| Bittner et al. 2017 | CA1 的位置野可以由一次性的 BTSP 产生 | 模型里一次性写入的位置（CA1 → EC 的快突触）不是已知一次性可塑性所在的地方 | 📄 |

PFC → EC 分层的专门文献见第 6.2–6.3 节。

---

## 3. v3.5 的逐条连接对照

状态的含义：
- **有依据**：解剖上存在，作用方向也对得上；
- **简化**：存在，但模型做了省略或合并，要写明；
- **假设**：模型依赖它，但解剖或功能证据不足，要写成假设并给出预测；
- **不对**：解剖上不存在或位置错了。

| # | 模型里的连接（代码） | 解剖对应 | 证据 | 状态 | 计算作用 |
|---|---|---|---|---|---|
| 1 | 观测 → S 浅层 `x_perc`（`cortex.perc`） | 感觉 → 嗅周 → LEC II/III | 嗅周 → EC 主要终止于 II、III 层（Burwell & Amaral 1998 📄） | 有依据（感觉皮层抽象掉） | 写入的内容、比较目标、R_p 读 |
| 2 | 环境编号 e → CA1 增益 `gamma[env]` | LEC III → 远端 CA1；LEC 也影响 CA3 的 rate remapping | Canto ✅；Lu 2013 📄 | 简化：来源应画成 LEC 浅层，而不是任务直接输入 CA1 | rate remapping |
| 3 | PFC 线索 → S 浅层 `x_cue = E^T cue` | PFC 投 EC 主要落在 V 层 | 第 6 节 | 不对（已原则同意改为 LEC V） | 按内容查、比较目标、PFC 写入的内容 |
| 4 | PFC 移动/跳转指令 → MEC（`cmd`、`mec.move`、jump） | IL/PL → MEC V（Witter 2017 ✅）；ACC/RSC → MEC V；RE → EC（Canto ✅、Dolleman ✅）。但 Jones & Witter 2007 的摘要说 IL/PL 主要投嗅周和 LEC（📄），两者有出入 | 只有解剖上的可能通路，没有功能证据 | 假设（核心机制） | 驱动想象中的路径积分和跳转 |
| 5 | MEC → CA3，`W_hg` 固定 | MEC II → DG/CA3 | Canto ✅ | 简化：省掉 DG；CA3 没有循环 | 地址 |
| 6 | CA3 → CA1，每个细胞复制 8 份乘增益 | Schaffer collateral | — | 简化：CA1 是 CA3 加增益的拷贝 | 环境相关的 key |
| 7 | S 浅层 → CA1 远端：比较目标 `x`、写入内容、按内容查 `mem.recall(x_cue)` | LEC III → 远端 CA1 | Canto ✅；Lee 2020 ✅；Brun 2002 📄 | 写入和比较：有依据。按内容查：简化（经典的“线索 → 地址”是 LEC II → DG/CA3 的模式补全，v1.2 走的是这条） | value 一侧 |
| 8 | CA1 → S 深层，快突触 `W`（RLS），`x_rec` | CA1/下托 → EC V | Canto ✅ | 连接有依据；可塑的位置是简化（一次性可塑性已知在 CA1 的输入一侧，Bittner 2017 📄） | 按位置读出内容 |
| 9 | CA1 → MEC，`W_gh` 固定（跳转目标） | CA1/下托 → MEC V → （Vb → II/III）→ MEC 浅层 | Canto ✅；Ohara 2018 📄；Kloosterman 2003 📄 | 有依据，但应画成两段 | 把回忆出的位置写回 grid |
| 10 | CA3 → PFC，出口 1 `r = P_r h` | 无：HPC → mPFC 只来自 CA1 和近端下托 | Jay & Witter 1991 📄；Sigurdsson ✅ | 不对：应改从 CA1 出（Gemini 的 `exit1_source="ca1"`） | 位置/位移摘要 |
| 11 | CA1 → PFC：`a0`（blank）、`n`、`v_in`、`v_out` | 腹侧/中间段 CA1、近端下托 → PL、内侧眶区 | Jay & Witter 1991 📄；Sigurdsson ✅ | 有依据。细节①：方向存在“CA1 → PFC 的快突触”上，等于可塑性在长程投射的末端；更干净的标法是 CA1 → 下托（快）+ 下托 → PFC（固定）。细节②：`n` 其实是在物体清理之后算的（第 6.7 节 A） | 熟悉度、失配、路线方向 |
| 12 | S 浅层 → PFC，`R_p x_perc` | 感觉/嗅周 → PFC；EC → IL 也有来自 II/III 层的 | Canto ✅ | 有依据（当作“感觉 → PFC”） | 看到了什么 |
| 13 | S 深层 → PFC，`R_r x_rec` | LEC V(a) → mPFC | Swanson & Köhler 1986 📄；Ohara 2021 ✅ | 有依据（最扎实的一条） | 想起了什么 |
| 14 | 没有 MEC → PFC（decisions 2026-11-07） | MEC 到 mPFC 的直接投射弱；Vb → Va 在 MEC 较弱 | Ohara 2021 ✅；Kerr 2007 ⚠️ | 有依据 | — |
| 15 | （Gemini 的提议，未进主线）PFC → CA1 的 context 输入 | mPFC → RE → CA1 lacunosum-moleculare | Dolleman ✅；Ito 2015 📄 | 有依据；RE 的作用是调制，乘法形式的增益比加法驱动更贴切 | 指定从哪个环境检索 |

**背侧/腹侧的不匹配（全局简化）**：直接的 HPC → mPFC 投射来自腹侧和中间段（位置野宽），出口 1 却给出精细的位置。可以接受为简化，但要写明。

---

## 4. 对顾问意见的回答

### 4.1 对称化：建议 LEC 和 MEC 都分浅层和深层（2×2）

理由有三：
- LEC 一侧本来就在用浅层和深层（S 浅层、S 深层）；
- “PFC 投 LEC V”需要分层才能表达；
- MEC 一侧已经有一个隐含的深层，就是 `W_gh` 的落点。

方案见第 7.1 节。

### 4.2 PFC 应投 LEC5：同意（用户已原则同意），见第 6 节

### 4.3 为什么 MEC → CA3、LEC → CA1

如实的回答：这是**计算上的 key/value 分解，不是解剖上的选择**。

- 地址（位置）从 MEC 经 CA3 来，内容从 LEC 经 EC III 进 CA1。这样“按位置读”和“按内容查”都是线性查表。
- 解剖上两条流都投到 DG/CA3 和 CA1，只有拓扑上的偏好：CA1 上 LEC → 远端、MEC → 近端；CA3 上 LEC → 近端、MEC → 远端（Canto、Lee 2020）。
- 历史上：v1.2 有 LEC → CA3（Vector-HaSH 的线索回忆，`h0 = ReLU(E s̃)` → scaffold 纠错）。v3.x 把按内容查挪到了 CA1（K^x = V^x），不对称就是从这里来的。
- 最便宜也最有意义的对称化，是把 **LEC II → CA3 作为线索回忆的通路**加回来，相当于规格里已有的备选 `content_query="reverse_rls"` 放到 CA3 上。代价有两个：
  - 要重跑跳转检查（检查 F）；
  - LEC → CA3 的输入只能在跳转那一步起作用，否则按位置读时 key 会被内容污染（类似 v1.2 的“补全开关”）。

  列为第 2 档（第 7.2 节）。

### 4.4 关于“PFC / HPC / 感觉三部分，感觉简化成 EC”

部分同意。**把感觉皮层抽象掉是合理的**：物体是随机向量，模型不依赖嗅周或视觉皮层的结构。

但 EC 在模型里不只是感觉的替身：
- MEC 是地址系统；
- EC 深层是 PFC 控制进入的地方，也是 HPC 输出离开的地方。

paper 的主题是 PFC 控制 HPC 检索，所以 EC 的接线是论点的一部分，不能当作外围简化。

### 4.5 HPC 直接投 PFC：保留

保留，但要从 CA1/下托出（第 3 节 #10、#11）。

---

## 5. Gemini 的两个改动（从连接的角度）

Gemini 的设计和结果见 `docs/review_gemini/05_stage3_and_ca1_readout_design.md` 和 branch `lab/v35-gemini-ca1` 上的 handoff `agent-lab/handoffs/2026-12-06_gemini_v35_ca1_and_raw_s.md`。

**改动 1：出口 1 从 CA3 改到 CA1（`exit1_source="ca1"`）**

- **单凭解剖就应该采用**：CA3 → PFC 不存在，CA1/下托 → PFC 存在。这个理由和性能结果无关。
  - Gemini 的 1000 步微调里，1B-d12 总分 84.6%，CA3 是 79.2%（3 个 seed）。
  - GPT 的交叉检查认为，提升主要来自 CA1 的增益结构，而不是出口的位置。
- **1B（`context_code="vector"`，d_c = 12）比 1A 更好解释**：
  - 1A 等于假设每个 CA1 细胞在每个环境里都收到一份独立的随机输入；
  - 1B 等于一群 12 维的 LEC context 细胞经固定权重投到 CA1。
- **构造使然的部分**：1B 里同一个 CA3 细胞的 8 份拷贝调谐之和为零（κ 零和）。可以解释为“换环境时局部总活动保持不变”（归一化），但要注明是构造。

**改动 2：连续强度 `raw_s` / `basis_s` 替换阈值读数 `a0`**

- 和连接基本无关：s = ‖W â‖ 可以看作 CA1 → LEC V 突触上的读出强度，或者嗅周/下托送给 PFC 的熟悉度信号。
- 它把阈值从 HPC 挪到了 PFC，手调参数更少。
- 用户 12-11 决定暂时搁置这一项。

---

## 6. PFC 线索 → LEC V

### 6.1 原设计的来历

- 线索放在“S 浅层（EC II/III）”，是 agent 在模型规格 v1.1（Obsidian，2026-11-01）里提出的默认值，用户读过规格后同意（`docs/decisions.md` 2026-11-01，“S 分浅层（知觉、线索）和深层（重激活）”）。
- 当时给 x_cue 的依据是：mPFC → 嗅周 / LEC → HPC，并引用了 Jayachandran et al. 2019（只读过摘要）。这篇的内容是：投到 RE 的 mPFC 细胞和投到嗅周的是两群不重叠的细胞，阻断后序列记忆的缺陷不同。
- **问题在于**：Jayachandran 2019 支持的是 **mPFC → 嗅周这条路线**，没有说 PFC 的投射落在 EC 哪一层。“EC II/III”这个标签来自计算上的理由：PFC 要分清看到的和想起来的；线索要进入 HPC；“浅层进、深层出”正好对应。实际上是把“PFC → 嗅周 → LEC 浅层”两步压成了一步，又没有写明。

### 6.2 支持“PFC 直接投射主要落在 EC 深层”的文献

| 文献 | 物种、方法 | 结论 | 核对 |
|---|---|---|---|
| Jones & Witter 2007 | 大鼠，PHA-L/BDA 顺行示踪 | 他们说的 “cingulate” 包括 IL、PL 和前扣带前部，这些区主要投到嗅周和 LEC；其余扣带投到 postrhinal、MEC、前下托和副下托；都不投海马结构本身。摘要说研究目的包括分层，但没写分层结果 | 📄（分层结论靠下两行的综述转述） |
| Canto et al. 2008 | 综述（Witter 是作者之一） | IL、PL、扣带、RSC 的输入明显偏向 EC 深层，其他大多数皮层输入在 I–III 层。只引用了 Jones & Witter 2007 | ✅ |
| Witter et al. 2017 | 综述 | IL、PL 投到 LEC 和 MEC 的 V 层，密度差不多；ACC 对 LEC V 更密；RSC 几乎只投 MEC V。引用 Wyss & Van Groen 1992、Vertes 2004、Jones & Witter 2007 | ✅ |
| Apergis-Schoute, Pinto & Paré 2006 | 豚鼠，PHA-L 加电镜 | mPFC 轴突在 **LEC 主要落在深层，在嗅周主要落在浅层**；全是非对称（兴奋性）突触，约 70% 在非 GABA 能的 spine 上 | 📄 |
| Insausti & Amaral 2008 | 猕猴，³H 氨基酸顺行示踪 | 多数皮层输入以浅层为主；以深层为主的例外是内侧额叶 area 25/14 和尾内侧 area 13（后者几乎全在 VI 层，部分在 V 层）。作者认为这类深层输入可能主要影响 HPC 向皮层的输出，而不是参与 perforant path 的输入 | ✅（部分全文；扣带和 RSC 的分层细节只有模型摘要，没核实） |
| Kinnavane et al. 2025（bioRxiv 预印本） | 大鼠，药理断连 + 光遗传抑制 mPFC → LEC 投射 | 直接的 mPFC → LEC 投射对联合再认记忆的编码和提取都是必需的（保持 1 h 时，5 min 时不需要）。搜索结果提到投射落在 L5/6，但没读到全文 | 📄（分层 ⚠️ 未核实） |

### 6.3 不同或修正的观点

| 文献 | 结论 | 和“只投 V 层”的差别 | 核对 |
|---|---|---|---|
| Hisey et al. 2023 | 小鼠 vmPFC（IL 前部和内侧眶区）→ LEC：在 **L2/3 和 L5 都记录到单突触的谷氨酸能电流**；激活这条通路会按环境双向调节恐惧反应的强度 | 功能上浅层也直接接收 PFC 输入；读到的部分没说哪层更强 | ✅（读了方法和前半部分结果） |
| Bunce et al. 2013 | 猕猴 area 32（ACC）→ area 28/35：**浅层 50.7%、深层 49.3%**；posterior OFC 类似（47% / 53%）。浅层主要接触 calretinin 中间神经元（去抑制，作者认为能帮信息进入海马）；深层主要接触 PV 中间神经元（作者认为是门控海马向皮层的输出） | 灵长类里 PFC 同时调控进入海马的输入和海马的输出 | ✅ |
| Kondo & Witter 2014 | 大鼠 OFC（MO、VO、VLO、LO）→ 海马旁区：上层（I–III）比深层密 | OFC 和 mPFC 的分层相反 | 📄 |
| Burwell & Amaral 1998；Sesack et al. 1989；Jayachandran et al. 2019 | 嗅周 → EC 主要终止于 II、III 层；PL 的主要投射目标包括嗅周；mPFC → 嗅周是序列记忆提取所必需的 | **间接通路 PFC → 嗅周 → LEC II/III 成立**，这是原设计实际依据的路线 | 📄 |
| Vertes 2004 | PL 的主要投射目标里有 RE，摘要没有把 EC 列为主要目标 | mPFC → EC 的投射强度不如 mPFC → RE | 📄 |
| Canto et al. 2008 的告诫 | EC 的线路很难当作“浅层、深层各自独立”来描述：深层经 Vb → II/III 回投浅层 | “输入落在深层”不等于“影响不到进入海马的输入” | ✅ |

### 6.4 结论：怎么表述

- **写**：大鼠 mPFC（PL、IL、ACC）直接投到 EC 时以第 V 层为主（Jones & Witter 2007；Apergis-Schoute 2006；Witter 2017），经 LEC 层内的 Vb → II/III 投射影响进入 CA1 的输入（Ohara 2018；Kloosterman 2003）。
- **同时写**：浅层也有直接输入（Hisey 2023；灵长类约一半，Bunce 2013）；还有一条经嗅周进浅层的间接通路（Apergis-Schoute 2006；Burwell & Amaral 1998；Jayachandran 2019）。
- **不写**：“PFC 不投 LEC II/III”。

### 6.5 最小改法（计算不变；目前没有实施）

**x_cue 在模型里只用在三处**（`agent-lab/hpcpfc_lab/model/step.py` 的 `_step_fields`，v3.5）：

| 用处 | 代码 | 需要线索到哪里 |
|---|---|---|
| 跳转时按内容查 | `a_jump = mem.recall(x_cue, ...)` | CA1 远端树突 |
| 没有观测时作比较目标 | `x = torch.where(seen, x_perc, x_cue)`（代码注释已写 "what EC3 carries"），然后 `x_rec, n = model._apply_cleanup(rd, x, ...)` | CA1 远端树突 |
| 写门打开时作为写入的内容 | `mem.write(prev_a, x_cue, ...)` | CA1 远端树突 |

PFC 自己不读 x_cue（`R_p` 只读 `x_perc`，`R_r` 只读 `x_rec`）。所以三处用处都要求线索到达 **LEC III → CA1 远端**。改成 PFC → LEC V 以后，问题只是“怎么从 LEC V 到 LEC III”。

**改法**：加一个固定的中继 Vb → III，取恒等。

```
现在：  PFC ──线索──▶ S 浅层 (EC II/III) ──▶ CA1 远端
改后：  PFC ──线索──▶ LEC V(b) ──Vb→III，固定、恒等──▶ LEC III ──▶ CA1 远端

x_cue^(III) = x_cue^(V) = E^T · cue
```

| 区域 | 输入 | 输出 |
|---|---|---|
| LEC II/III | 嗅周/感觉 → `x_perc`；LEC Vb → 中继过来的线索 | III → CA1 远端（比较目标、写入内容、按内容查）；`R_p` → PFC |
| LEC V | CA1 → `x_rec`（快突触 W）；**PFC → `x_cue`** | Va → PFC（`R_r`）；Vb → III（只转发线索） |

**中继为什么必须是恒等，不能是随机矩阵**：物体嵌入 E 每个 episode 重抽（`resample_items`）。LEC III 里的线索必须和知觉 `x_perc = E[o]` 用同一套编码，否则按内容查和比较都对不上。如果中继是随机正交矩阵 Q，Q Eᵀ·cue 和存进去的 E[o] 不在同一套编码里，PFC 也没法学着补偿，因为 E 每次都换。所以恒等的含义是：LEC V 和 LEC III 对同一个物体用同一种编码（或者说 Vb → III 的权重已经和物体编码对齐）。**这是一个要写明的假设。**

**时间**：中继在同一步内完成。模型的一步是行为尺度，突触延迟只有毫秒级。

**真要实施时需要改的地方**：
- 规格第 1.1 节的图；
- 第 2.10 节 PFC 输出表里线索的去向，从“S 浅层”改成“LEC V（经 Vb → III 到 CA1）”；
- 第 3 节伪代码注释 `# 2. S, superficial layer`；
- 代码只需改注释（`model/cortex.py`、`model/__init__.py` 里 "superficial (x_perc, x_cue)"），没有功能改动。

### 6.6 改了以后必须写明的三个约定

1. **LEC V 里 `x_rec` 和 `x_cue` 是两个分开的通道**（两群细胞或两个子空间）。如果叠加成一个向量，会出两个问题：
   - `R_r` 读到的是 x_rec + x_cue，PFC 会读回自己的线索，“想起来的”和“想找的”混在一起；
   - 中继会把 x_rec 也送回 CA1 当比较目标，失配 n 永远接近 0，变成自己和自己比。

   解剖上，Vb 接收 HPC 输出；PFC 输入落在 Va 还是 Vb 没查到；Canto Fig 3 画的是两者汇聚在同一层。所以“分开”是一个简化。
2. **中继只转发线索，不转发 `x_rec`。** 解剖上 Vb → II/III 也会把 HPC 输出送回浅层，形成 EC–HPC 的再进入回路（Kloosterman 2003 📄）。模型不包括这个回路，要写明是简化。它可以留作以后的变体，比如循环检索或回放。
3. **只在没有观测时，中继过来的线索才作为比较目标**（和现在的 `x = x_perc if obs else x_cue` 一样）。解释：有知觉输入时 LEC III 被知觉占着。

### 6.7 可选的进一步调整（会改变计算或解释；都没有决定）

- **A. 失配 n 标在哪里（只改标签，不改计算）。**
  - `n = 1 − b·cos(x_dir, x)` 是在物体清理之后算的，`x_dir` 就是 `x_rec` 的方向。所以以线索为目标时，n = 1 − ⟨x_rec, x_cue⟩ / ‖x_cue‖，完全是 LEC V 里两个向量的函数。现在图上把 n 画成 CA1 → PFC，本来就不太准确。
  - 两种标法：
    - (i) 维持现状，n 全部标为 CA1 输出；
    - (ii) “线索和回忆”的比较在 LEC V 本地完成、经 Va 送给 PFC（对应 Canto Fig 3 的第 V 层整合，也给 Canto 的开放问题一个计算角色）；“知觉和回忆”的比较留在 CA1，即 EC III 和 CA3 输入的比较器（浅层 → 深层投射弱，不适合把 x_perc 搬到 LEC V）。
  - Claude 倾向 (ii)；这是 paper 叙述上的选择，由用户定。
- **B. 线索同时直接进一点 LEC II/III**（依据 Hisey 2023、Bunce 2013）。计算上和中继完全重复，不建议加；文档里写“浅层也有直接输入”即可。
- **C. 中继走到 LEC II 再进 CA3。** 和第 7.2 节第 2 档的“LEC II → CA3 线索回忆”接得上，以后作为变体。
- **D. 中继加一步延迟。** PFC 得提前一步发线索，会改变训练出来的策略。不建议。

### 6.8 对现有工作的影响

最小改法（第 6.5–6.6 节）的影响：
- 不需要重训，现有 checkpoint 都有效；
- 规格第 8 节的不训练检查 A–K 结果不变；
- Gemini 的 CA1 出口实验和 raw_s 实验不受影响。

---

## 7. 建议：EC 分 2×2，以及三档修改（未决定）

### 7.1 2×2 方案

| 区域 | 输入 | 输出 | 模型里的量 |
|---|---|---|---|
| LEC II/III | 感觉（嗅周）、环境 context；LEC Vb → II/III 带来的 PFC 线索 | III → 远端 CA1；II → DG/CA3（可选） | `x_perc`、比较目标 `x`、context c(e) |
| LEC V | CA1/下托（快突触读回）；PFC（线索） | Va → PFC；Vb → II/III | `x_rec`、`x_cue` 从这里进入 |
| MEC II/III | 真实移动 | II → CA3；III → 近端 CA1（可选） | `g` |
| MEC V | CA1/下托（`W_gh`）；PFC（IL/PL → MEC V，Witter 2017；或经 ACC/RSC、RE）⚠️ | Vb → II/III，由 PFC 放行，即跳转 | `g_back` |
| CA3 | MEC II（LEC II 可选） | CA1 | `h` |
| CA1 | CA3、LEC III、MEC III（可选）、RE | LEC V（内容）、MEC V（位置）、PFC（直接） | `a`、`â` |

**跳转的新解释（假设）**：
- CA1 把“回忆出的位置”经 `W_gh` 放进 MEC V；
- PFC 的跳转指令决定要不要让它经 Vb → II 写进当前的 grid。

这给 Canto 的开放问题（PFC 的深层输入是否调控 HPC 输出的回传）一个具体的计算回答。可检验的预测：抑制 PFC → MEC 深层的输入，应专门损害需要“跳到某个记忆位置”的任务，而不影响顺着走。

### 7.2 三档修改

- **第 1 档：重新标注，计算不变。**
  - S 改名为 LEC，EC 分 2×2；
  - PFC 线索改进 LEC V（已原则同意）；
  - 跳转画成 CA1 → MEC V → MEC II，由 PFC 放行；
  - 出口 1 改从 CA1 出（需要按 Gemini 的实现切换，不是纯标注）；
  - PFC → CA1 的 context 标成 mPFC → RE → CA1。
- **第 2 档：写进文档作备选，需要时再实现。**
  - LEC II → CA3 作为线索回忆通路：真正的对称化，顺带去掉 K^x = V^x 这个弱点，要重跑检查 F；
  - MEC III → 近端 CA1：基本只是形式上的对称，对现有任务没有作用。
- **第 3 档：和科学问题相关。**
  - PFC → RE → CA1 和推迟的 splitter / T 迷宫交替任务配对（`decisions.md` 已把 T 迷宫交替和 Ito 2015 对上）；
  - 预测：在模型里切断这一路，应专门损害路线和序列类任务。

---

## 8. 对整体框架的判断

系统层面没有和解剖冲突的地方。风险有三个：

1. **对亚区说得太多。** 如果 paper 里出现“CA3 做 X、CA1 做 Y”，模型撑不住：CA3 没有循环也没有 DG，CA1 是拷贝，一次性可塑性放的位置也不是已知的地方。建议把 HPC 写成抽象的 key-value 存储，地址来自 MEC，内容来自 LEC。这和“新意在 PFC 控制”的定位一致。
2. **PFC → MEC 的指针通路**是核心机制，只有解剖上的可能通路。实验上 PFC 影响 HPC 的证据多是 CA1 的 rate 和轨迹调制（Ito 2015）。要明确写成假设并给出预测。
3. **背侧/腹侧的不匹配**（第 3 节末尾）。

---

## 9. 未核实或待查

- Jones & Witter 2007 原文的图：IL、PL 各自在 EC 的分层（目前靠同组的两篇综述转述）；和 Witter 2017 “IL/PL 投 LEC V 和 MEC V 密度差不多”的说法是否一致。
- Kinnavane et al. 2025：mPFC → LEC 的分层（只读过摘要）。
- Hisey et al. 2023：L2/3 和 L5 哪层输入更强（Fig. 4J，没看到）。
- PFC 输入落在 V 层的 Va 还是 Vb。
- Vertes 2004 全文里有没有 EC 的分层。
- Kerr et al. 2007（只核对了题目和出处）；Lavenex & Amaral 2000（模型规格 v1.1 引用，没核对）；Hok 2005（只从 Grieves & Jeffery 转述）。
- Lee et al. 2020 Fig 3 图注的近端/远端问题：是我们读原文时的判断，写 paper 时再确认一次。

---

## 10. 参考文献

- Apergis-Schoute J, Pinto A, Paré D (2006). Ultrastructural organization of medial prefrontal inputs to the rhinal cortices. *Eur J Neurosci* 24:135–144. https://doi.org/10.1111/j.1460-9568.2006.04894.x
- Bittner KC, Milstein AD, Grienberger C, Romani S, Magee JC (2017). Behavioral time scale synaptic plasticity underlies CA1 place fields. *Science* 357:1033–1036. https://doi.org/10.1126/science.aan3846
- Brun VH et al. (2002). Place cells and place recognition maintained by direct entorhinal-hippocampal circuitry. *Science* 296:2243–2246. https://doi.org/10.1126/science.1071089
- Bunce JG, Zikopoulos B, Feinberg M, Barbas H (2013). Parallel prefrontal pathways reach distinct excitatory and inhibitory systems in memory-related rhinal cortices. *J Comp Neurol* 521:4260–4283. https://doi.org/10.1002/cne.23413 （PMC3881238）
- Burwell RD, Amaral DG (1998). Perirhinal and postrhinal cortices of the rat: interconnectivity and connections with the entorhinal cortex. *J Comp Neurol* 391:293–321. https://pubmed.ncbi.nlm.nih.gov/9492202
- Canto CB, Wouterlood FG, Witter MP (2008). What does the anatomical organization of the entorhinal cortex tell us? *Neural Plast* 2008:381243. https://doi.org/10.1155/2008/381243 （PMC2526269）
- Dolleman-van der Weel MJ et al. (2019). The nucleus reuniens of the thalamus sits at the nexus of a hippocampus and medial prefrontal cortex circuit enabling memory and behavior. *Learn Mem* 26:191–205. https://doi.org/10.1101/lm.048389.118
- Grieves RM, Jeffery KJ (2017). The representation of space in the brain. *Behav Processes* 135:113–131. https://doi.org/10.1016/j.beproc.2016.12.012
- Hisey E, Purkey A, Gao Y, Hossain K, Soderling SH, Ressler KJ (2023). A ventromedial prefrontal-to-lateral entorhinal cortex pathway modulates the gain of behavioral responding during threat. *Biol Psychiatry* 94:239–248. https://doi.org/10.1016/j.biopsych.2023.01.009 （PMC10354215）
- Insausti R, Amaral DG (2008). Entorhinal cortex of the monkey: IV. Topographical and laminar organization of cortical afferents. *J Comp Neurol* 509:608–641. https://doi.org/10.1002/cne.21753 （PMC3313676）
- Ito HT, Zhang SJ, Witter MP, Moser EI, Moser MB (2015). A prefrontal-thalamo-hippocampal circuit for goal-directed spatial navigation. *Nature* 522:50–55. https://doi.org/10.1038/nature14396
- Jay TM, Witter MP (1991). Distribution of hippocampal CA1 and subicular efferents in the prefrontal cortex of the rat studied by means of anterograde transport of Phaseolus vulgaris-leucoagglutinin. *J Comp Neurol* 313:574–586. https://doi.org/10.1002/cne.903130404
- Jayachandran M et al. (2019). Prefrontal pathways provide top-down control of memory for sequences of events. *Cell Rep* 28:640–654. https://doi.org/10.1016/j.celrep.2019.06.053 （PMC6662648）
- Jones BF, Witter MP (2007). Cingulate cortex projections to the parahippocampal region and hippocampal formation in the rat. *Hippocampus* 17:957–976. https://doi.org/10.1002/hipo.20330
- Kerr KM, Agster KL, Furtak SC, Burwell RD (2007). Functional neuroanatomy of the parahippocampal region: the lateral and medial entorhinal areas. *Hippocampus* 17:697–708. https://doi.org/10.1002/hipo.20315
- Kinnavane L, Barker GR, Banks PJ, Bashir ZI, Warburton EC (2025). Medial prefrontal cortex input to lateral entorhinal cortex supports both encoding and retrieval of associative recognition memory. *bioRxiv*. https://doi.org/10.1101/2025.08.14.670409
- Kloosterman F, Van Haeften T, Witter MP, Lopes da Silva FH (2003). Electrophysiological characterization of interlaminar entorhinal connections: an essential link for re-entrance in the hippocampal-entorhinal system. *Eur J Neurosci* 18:3037–3052. https://doi.org/10.1111/j.1460-9568.2003.03046.x
- Kondo H, Witter MP (2014). Topographic organization of orbitofrontal projections to the parahippocampal region in rats. *J Comp Neurol* 522:772–793. https://doi.org/10.1002/cne.23442
- Lee H, GoodSmith D, Knierim JJ (2020). Parallel processing streams in the hippocampus. *Curr Opin Neurobiol* 64:127–134. https://doi.org/10.1016/j.conb.2020.03.004 （PMC8136469）
- Lu L et al. (2013). Impaired hippocampal rate coding after lesions of the lateral entorhinal cortex. *Nat Neurosci* 16:1085–1093. https://doi.org/10.1038/nn.3462
- Ohara S et al. (2018). Intrinsic projections of layer Vb neurons to layers Va, III, and II in the lateral and medial entorhinal cortex of the rat. *Cell Rep* 24:107–116. https://doi.org/10.1016/j.celrep.2018.06.014
- Ohara S et al. (2021). Local projections of layer Vb-to-Va are more prominent in lateral than in medial entorhinal cortex. *eLife* 10:e67262. https://elifesciences.org/articles/67262
- Rajasethupathy P et al. (2015). Projections from neocortex mediate top-down control of memory retrieval. *Nature* 526:653–659. https://doi.org/10.1038/nature15389
- Sesack SR, Deutch AY, Roth RH, Bunney BS (1989). Topographical organization of the efferent projections of the medial prefrontal cortex in the rat. *J Comp Neurol* 290:213–242. https://doi.org/10.1002/cne.902900205
- Sigurdsson T, Duvarci S (2016). Hippocampal-prefrontal interactions in cognition, behavior and psychiatric disease. *Front Syst Neurosci* 9:190. https://doi.org/10.3389/fnsys.2015.00190
- Spellman T et al. (2015). Hippocampal-prefrontal input supports spatial encoding in working memory. *Nature* 522:309–314. https://doi.org/10.1038/nature14445
- Swanson LW, Köhler C (1986). Anatomical evidence for direct projections from the entorhinal area to the entire cortical mantle in the rat. *J Neurosci* 6:3010–3023. https://doi.org/10.1523/JNEUROSCI.06-10-03010.1986
- Vertes RP (2004). Differential projections of the infralimbic and prelimbic cortex in the rat. *Synapse* 51:32–58. https://pubmed.ncbi.nlm.nih.gov/14579424
- Witter MP, Doan TP, Jacobsen B, Nilssen ES, Ohara S (2017). Architecture of the entorhinal cortex: a review of entorhinal anatomy in rodents with some comparative notes. *Front Syst Neurosci* 11:46. https://doi.org/10.3389/fnsys.2017.00046 （PMC5488372）
