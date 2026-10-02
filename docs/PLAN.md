# PLAN

> **草稿（2026-10-02），待用户审核。** 从用户的 Obsidian 核心笔记摘出执行需要的部分：
> `_Core Note v4.0 - PFC对海马检索的控制形式 - 2026-09-29`。两者不一致时，以核心笔记为准，并提醒用户更新这里。

## 当前阶段

**阶段 0（文献收尾）进行中；下一步是阶段 1：搭 HPC 底座。** 具体做哪一步以用户的指令为准。

## 核心问题

PFC 对海马检索的控制是什么形式？三个候选，各对应一个已发表的模型族：

1. **高维内容 query**：PFC 学出 query，匹配海马里按内容存的 key（Zheng et al. 2025）。
2. **不需要 PFC 控制**：海马内部的时间 context 选出正确的经历（Hasselmo & Eichenbaum 2005）。
3. **向有 scaffold 的海马–内嗅记忆发出低维指令**：想象速度、context、内容线索、读 / 写模式。**主假设。**

## 模型

**HPC（底座：Vector-HaSH）**

| 区域 | 实现 | 来源 |
|---|---|---|
| MEC | 多周期 grid modules，由速度驱动（真实速度或 PFC 的想象速度） | Vector-HaSH |
| LEC | 内容嵌入；缓慢漂移的时间 context（只在 I-internal 对照里用） | Tsao 2018；Hasselmo 2005 |
| DG | 固定随机投影 + 稀疏化 | Vector-HaSH |
| CA3 | 与 grid 成环的吸引子，一次性绑定 | Vector-HaSH |
| CA1 | retrieval 时输出取回的内容，encoding 时输出 mismatch | Chen et al. 2024 |

grid modules 和 DG 投影固定；绑定一次性写入（同 Vector-HaSH）。

**PFC**：rate RNN（GRU 或 vanilla），不用 DNC。先用监督训练。

**接口条件（自变量）**

| 条件 | 内容 | 对应已有工作 |
|---|---|---|
| I-bottom-up | 只有 HPC → PFC | Xie et al. 2025 |
| I-internal | 没有自上而下通道，靠 HPC 内部时间 context | Hasselmo & Eichenbaum 2005 |
| I-query | PFC 学 query → softmax 取回 → 送回 PFC | Zheng et al. 2025 |
| I-command | PFC → {想象速度 → MEC，context → CA1，线索 → LEC，模式}；HPC → PFC 低秩读回 | 主假设 |
| I-command + I-query | 两者都有 | — |

每个通道扫秩（1、2、4、8……）。各条件的参数量、训练量要匹配。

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
| 1 搭底座 | 跑通 Vector-HaSH（先 1D 后 2D），复现路径积分与回忆；加 CA1 比较层 | T0 通过 |
| 2 T1 与接口比较 | 先手工连一个 PFC 得到 ceiling，再换训练出来的 RNN；比较 I-command 与 I-query；扫秩；测 OOD | H1 是否成立 |
| 3 T2 | T2a、T2b；模型内 Re 失活；Hasselmo 式内部 context 作对照 | H2 的结果 |
| 4 验证与写作 | T3、读回子空间分析；有余力做 T4 | 短文 |

## 待定的设计选择（遇到时问用户）

- PFC 训练：先监督还是直接 RL（倾向先监督）。
- 绑定的实现：沿用 Vector-HaSH 的 pseudo-inverse / Hebbian，还是其他。
- 什么时候从 1D 上 2D（T1 的 shortcut 需要 2D）。
- 接口秩的扫描范围。
- T2a 怎样把回溯性编码和前瞻性编码分开。
