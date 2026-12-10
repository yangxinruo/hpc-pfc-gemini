# v3.5 阶段 III 规划与 CA1→PFC 接口补全设计（2026-12-03）

> **说明**：记录 2026-12-03 基于 `main @ 6b03e11`（阶段 II 全部四个核心模块已验证合入）对齐的阶段 III 科学收口优先级、并行切分策略，以及并行模型接口补全设计（CA1 空间+语境双通道出口、去人为双阈值的熟悉度与失配读出）。
> 对应个人 Obsidian 笔记（已拆为两篇）：
> - `阶段III规划与推进策略 - 科学收口优先级与并行切分 - 2026-12-03 {Gemini}.md`
> - `v3.5模型接口补全设计 - CA1双通道输出与熟悉度读出 - 2026-12-03 {Gemini}.md`

---

## 第一部分：阶段 III 科学收口优先级与并行切分

### 1. 当前 `main @ 6b03e11` 基线与 S1–S6 剩余缺口

阶段 I–II 已完成 `v3.5` 闭环 M0 检查（A–G + K）、双环境 context 3-seed（`agent-lab/handoffs/2026-11-30_gemini_v35_stage2a.md`）、PFC→CA1 主动选 context（`2026-11-30_gemini_v35_active_ctx.md`）、GRU 二分类写门（`2026-11-30_gemini_v35_write_gate.md`）以及 `content_query_gain="prior"` 默认化与双环境阶段 A/B 解锁（`2026-11-30_gemini_v35_dual_ab.md`；长回放 `A1/A5/A3 L=8` 的 Hoffman2 扩大预算攻关在独立窗口并行推进）。

对照 [02_scientific_evaluation.md](./02_scientific_evaluation.md) 的可行性框架 6 条标准（S1–S6），当前四个核心短板为：
1. **DAgger 模仿依赖（S1/S3）**：除 `active-ctx` 100 步 `lambda_ctx=0` 保持测试外，模型全程依赖 `lambda_aux=1.0`。
2. **外部基线不公平与中间消融缺失（S3）**：既有 Transformer / DNC 对比（`2026-11-19_v3-baselines.md`）存在监督不对称，且缺少最关键的中间对照——**同款 128 维 `GRUPFC` + 无几何拓扑的标准 Slot KV 记忆**。
3. **主线碎片化（S1）**：`dual-env 9 任务`（18 维 token）、`active-ctx`（17 维）与 `write-gate`（15 维）各自独立，需收口为 1–2 个干净核心命题（不强塞进同一个 128 维 GRU）。
4. **空间作弊与可证伪预测（S4/S6）**：`B1/B3/B4` 仍依赖周期 32 构造的 `x32`；训练后 `v3.5 (gain+RLS)` vs `paths`/`delta` 的表征分析与神经预测尚未补齐。

### 2. 阶段 III 候选方向优先级（P0–P5）

| 优先级 | 方向 | 回答的核心科学问题 | 预期代价 | 最小第一步（先不训练/轻量诊断） |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **锁定 Paper 1 主线焦点（做减法）** | 主推 **路线 B（双环境分离/沿用 + PFC 主动 context + 非几何 KV 对照，`write-gate` 分立展示）** 还是 **路线 A（通用可读写写门 + MEC 空间演算）**？ | 0 代码成本 | 对齐主次边界，决定 P3/P4 深度。 |
| **P1** | **撤掉/弱化 DAgger 模仿监督的训练信号探索** | 撤掉 `lambda_aux -> 0` 后指针策略与控制表征能否保持？无每步动作监督下（纯答案 / `align="none"` / REINFORCE）自发习得边界在哪？ | 诊断：本机 1–2 天；<br>从零 RL：Hoffman2 中等 | `v3-M3` / `active-ctx` 上跑 `lambda_aux: 1 -> 0` 退火保持度（复用 `tasks/reinforce.py`）；`B0+A2` + `active-ctx` 极简纯答案/RL 从零探针。 |
| **P2** | **公平的非几何 KV 记忆 + Transformer / DNC 对照** | HPC 优势究竟来自 2D 连续几何支架，还是仅来自“外挂槽位”？拉平监督并收敛后基线能否在长度外推、`B2` 空间检索与双环境沿用上追平？ | 代码：1–2 天；<br>3-seed：Hoffman2 12–24 作业 | 实现参数对齐的 `GRUPFC + UnstructuredKVMemory`，本机过拟合 + 1-seed 对称监督初检。 |
| **P3** | **`active-ctx` + `dual-env` 主线核心整合** | 不告知 PFC 环境编号且允许跨环境重名时，单个闭环系统能否靠 `PFC->CA1` + `gain+RLS` 同时完成分离与沿用并胜出 `paths`/`v3.4`？ | M0：本机 < 2h；<br>3-seed：Hoffman2 6–9 作业 | 不训练 M0：`context_source="pfc"` 接入 `route_context.py` 全 6 条 Stage A 规则 + `shared_items=2` + `prior`；验证 `Step 1 -> Step 2` 两段热启动修 `B2(this)`。 |
| **P4** | **MEC 相位差替代 `x32`（`B1/B3/B4` 去作弊）** | 撤掉手造 `x32` 后能否靠全局不变的 MEC 相位差自然跨半场迁移并消除 `B4` 边缘行早停？ | 探针：本机半天；<br>重训：Hoffman2 中等 | 扩展 `scripts/v35_exit1_mec_probe.py`，本机测 `B1/B4` 锁存 `rel_phase(g_t, g_me)` vs 原始 `g_t` 双线性读入。 |
| **P5** | **S6 可证伪神经预测 + 训练后表征/去拐杖分析** | 训练后 `v3.5 (gain+RLS)` vs `paths` 的 CA1/PFC 表征、mPFC/Re 失活效应与去拐杖消融给出哪些可检验预测？ | 极低（全本机分析） | 延后至 P1/P3 最终模型上做；复用 `analysis/record.py`。 |

### 3. 平行推进 vs. 先调模型的依赖切分（零返工护栏）

| 工作项 | 是否受 `CA1 exit1` / 连续 `s` 影响？ | 建议节奏 |
| :--- | :---: | :--- |
| **支线 M（模型接口补全 M0）**：`exit1_source="ca1"`（方案 1A / 1B）+ `raw_s` / `basis_s` | 本身是改动对象 | **立刻本机做不训练 M0 探针（1 天定案）**，先不跑重型训练。 |
| **支线 S-1（P1 去/弱化 DAgger 诊断）** | **基本无关**（信用分配机理通用，且 `A1–A5/B0/B2` 不用 `exit1`） | **立刻并行本机推进**，零返工。 |
| **支线 S-2（P2 无几何 KV 基线实现）** | **完全无关**（基线不经 HPC） | **可随时并行推进**，结果 100% 复用。 |
| **支线 S-3（P3 主线 3-seed 定稿整合）& P5 最终表征分析** | **强相关**（论文全篇需统一最终架构） | **等支线 M 与 P1 出定论后一次性上 Hoffman2**。 |

---

## 第二部分：模型接口补全设计（`CA1 → PFC` 双通道 + 熟悉度/失配读出）

### 1. `CA1 → PFC` 出口 1（`exit1_source = "ca1"`）：空间通道 + 语境/联合通道

解剖上 CA3 不直接投射到 mPFC，改为 CA1 出口可使拓扑严格闭合为 `MEC → CA3 → CA1 ↔ PFC/EC`（`config.py` 已预留 `exit1_source="ca1"` 与 `context_code="vector"`）。

每个 CA3 细胞 $i$ 的 $R=8$ 个 CA1 拷贝 $a_{i,r}(x,e) = h_i(x)\gamma_{i,r}(e)$ 天然正交分解为：
- **拷贝均值（1 维 / 位点）**：$\bar{a}_i = \tfrac{1}{R}\sum_r a_{i,r} = h_i(x)\bar{\gamma}_i(e)$；
- **拷贝内零均值对比（7 维 / 位点）**：$\tilde{a}_{i,r} = a_{i,r} - \bar{a}_i$（$\sum_r \tilde{a}_{i,r} = 0$）。

#### 空间通道 $r_{\text{pos}}$（方案 1A / 1B 共用）
- 令 $P_r^{\text{pos}}$ 在同一 CA3 细胞的 8 个拷贝上等权池化（归一化去掉整体幅值缩放）：$r_{\text{pos}} = P_r^{\text{pos}} a = P_{\text{pos}}\bar{a}$。
- $m_e=0.5, R=8$ 时单细胞拷贝均值相对标准差 $\sqrt{(e^{0.25}-1)/8} \approx 19\%$，跨 ~12 个活跃位置细胞平均后仅引入约 5–8% 环境抖动，对双环境/跨环境空间任务高度稳健（注：更换为 CA1 不解决 `x32` 的跨半场构造捷径，与 P4 正交）。

#### 语境 / 联合通道：方案 1A vs. 方案 1B
- **方案 1A（保持独立 $\gamma_{i,r}(e)$，纯联合 `place × context` 通道）**：
  - 对 $\tilde{a}$ 乘固定随机低秩矩阵 $P_r^{\text{conj}} \in \mathbb{R}^{d_c \times N_a}$。
  - 优点：零改动 CA1 增益生成，原地切环境时 $r_{\text{conj}}$ 正交跳变；
  - 局限：因各 CA3 位点增益独立，相隔 $\ge 8$ 格的两个位点哪怕在**同一环境**下 $r_{\text{conj}}$ 也几乎正交（$\cos \approx 0$），无法给出跨位置不变的房间语境。
- **方案 1B（推荐尝试：`context_code = "vector"`，共享低维语境潜码的 Rate Remapping）**：
  - 每个环境 $e$ 由单位向量 $c(e) \in \mathbb{R}^{d_c}$（$d_c \approx 8\text{–}16$，未见环境 `16..31` 抽全新未见单位向量）表示；
  - 每个 CA1 细胞 $(i,r)$ 持固定零均值调谐向量 $\kappa_{i,r} \in \mathbb{R}^{d_c}$，增益 $\gamma_{i,r}(e) = \exp(m_e \kappa_{i,r}^\top c(e) - m_e^2/2)$；
  - 固定线性读出 $P_r^{\text{ctx}}[:, (i,r)] \propto \kappa_{i,r}$ 按位置总活动归一化：
    $$r_{\text{ctx}}(x, e) = \frac{1}{\sum_i h_i(x)} \sum_{i=1}^{N_h} h_i(x) \sum_{r=0}^{R-1} \kappa_{i, r}\, a_{i, r}(x, e) \approx \text{const}\cdot m_e\, c(e)$$
  - **核心优势**：
    1. 跨位置不变且未见环境零样本泛化：活跃 ~96 个 CA1 细胞（有效 $N_{\text{eff}} \approx 60$）下，同环境不同位点余弦 $\approx 1/(1 + d_c/N_{\text{eff}})$（$d_c=8$ 约 `0.88`，$d_c=16$ 约 `0.79`，位点内正交帧 $d_c\le 7$ 可达 `>0.98`），正交环境间 $\approx 0.00$；
    2. 保持精确 log-normal rate remapping 与 RLS 分离/沿用性质；
    3. 提供连续环境相似度旋钮 $\cos(c(E_1), c(E_2))$（对接渐变形变实验），并为未来 `PFC → CA1` 直接回传连续 $\hat{c}$ 告别离散 `env_bank` 铺路。
  - **M0 核查项**：验证 $d_c \in \{8, 12, 16\}$ 下的跨位置余弦、$\nu$ 分布、分离/沿用与 `content_query_gain="prior"` 跳转落点。

---

### 2. 熟悉度与失配读出：替代 `n`, `a_0`, `a_0^{strict}` 的折中方案

#### 两条硬数学边界
1. 当前 `v3.5` 的 CA1 活动 $a = (h \otimes \mathbf{1}_R)\odot \gamma(e)$ **不含快突触 $W$ 的读出**，因此无法直接从 `a` 线性映射出 `a_0 / a_0^{strict} / n`（除非重写 CA1 神经元动力学为整合近远端输入的比较器群体，阶段 III 前风险过高）。
2. 若把未归一化读出 $\hat{x} = W\hat{a}$ 经 32 维低秩投影 $R_r \hat{x}$ 送入 GRU，随机物体方向下投影模长存在 $1/\sqrt{2 \times 32} = 12.5\%$ 相对标准差，会把 `other_only (s ≈ 0.79)` 与 `own_only (s = 1.00)` 混叠，导致 `B0(this)/B2(this)` 失效。

#### 推荐折中方案（不改动 RLS 内核，把阈值判断还给 PFC）
- **替换 `{a_0, a_0^{strict}}`**（去掉硬切 `0.5` 与 `0.95` 的任务特制双 sigmoid），新增兼容开关 `familiarity_readout` 并对比两档：
  1. `raw_s`（1 维连续标量 $s = \|\hat{x}\|_2$）：零超参，检验带噪 GRU 能否在 1 维轴上按规则切换边界；
  2. `basis_s`（**推荐**，$K=6$ 维任务无关均匀熟悉度调谐群体）：
     $$\phi_k(s) = \exp\!\left(-\frac{(s - \mu_k)^2}{2\sigma_s^2}\right), \qquad \mu_k \in \{0.00,\ 0.24,\ 0.48,\ 0.72,\ 0.96,\ 1.20\},\ \sigma_s \approx 0.20$$
     - 与 $m_e$ 和任务规则无关，对任意规则阈值均线性可分且抗 `noise_sigma=0.05`，同时有望缓解硬阈值 `0.95` 在 `B2(this)` 上窗口过窄的问题；对应 CA1/下托异质阈值熟悉度细胞群体。
- **失配 `n`**：主线默认保留连续余弦失配标量 $n$（或对称基函数 `basis_n`），生理对应 CA1 匹配–失配比较器细胞；可选补一组低秩误差向量投影 $R_e(x - x_{\text{rec}}) \in \mathbb{R}^{32}$ 消融（因匹配 $\|e\|\approx 0$ vs 失配 $\|e\|\approx 1.0\text{–}1.41$ 间距远大于 12.5% 波动，对 `n` 在数学上可行）。
- **向后兼容**：默认保留 `exit1_source="ca3"` 与 `familiarity_readout="blank"`，不破坏既有 1,151 条回归测试。
