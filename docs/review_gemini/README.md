# v3.5 独立审阅总览（Gemini）

> **说明**：2026-11-27 基于 [model_spec_v3.5.md](../model_spec_v3.5.md)（完整版）及 v3.3 / v3.4 已有实验结果进行的四轮独立审阅与可行性路线整理。
> 本目录面向项目开发与 agent 参考（不含 Obsidian YAML 与双链）；对应的个人备份笔记位于 Obsidian 的 `01_Research/Active_Projects/hpc-pfc-model/`。
>
> **标注约定**：
> - 涉及规格的节号均指向 `docs/model_spec_v3.5.md`。
> - 每条关键判断均标注把握度（`把握：高 / 中 / 低`）。
> - 未逐字核对原文的文献标注 `⚠️`。

---

## 目录导航

| 文件 | 内容 | 对应讨论阶段 |
| --- | --- | --- |
| [01_spec_audit.md](./01_spec_audit.md) | v3.5 十句复述、对核心问题的理论回答与缺口、规格中 10 处矛盾/模糊点清单 | 第 1 轮（先读规格、不做评价） |
| [02_scientific_evaluation.md](./02_scientific_evaluation.md) | 核心问题 6 子问题拆解、可行性框架 6 条标准打分、优缺点分类、与已有工作对比、当前“能说 vs 不能说”边界 | 第 2 轮（结合已有结果的全面科学评估） |
| [03_roadmap_and_recommendations.md](./03_roadmap_and_recommendations.md) | 是否沿 v3.5 推进的战略判断、最能提升科学价值的 5 件事、乐观/悲观信号、暂缓事项，以及贴合当前“可行性验证优先”定位的三阶段执行路线图 | 第 3–4 轮（advisor 建议与可行性落地计划） |
| [04_content_query_gain_and_dual_ab.md](./04_content_query_gain_and_dual_ab.md) | `content_query_gain = "prior"` 设为 `v3.5` 默认值的数学与 M0 对比依据，以及双环境完整阶段 A（A1/A3/A5 + 重名物体）与阶段 B（B1/B3/B4 同/跨环境）解锁分析 | 阶段 II 延展（`gemini/v35-dual-ab`） |
| [05_stage3_and_ca1_readout_design.md](./05_stage3_and_ca1_readout_design.md) | 阶段 III 科学收口优先级（P0–P5）与零返工并行切分，以及 `CA1 → PFC` 双通道出口（方案 1A vs 1B `context_code="vector"`）与去双阈值熟悉度/失配读出设计 | 阶段 III 规划与接口设计（2026-12-03） |

---

## 一页核心结论

1. **框架定位与最大亮点**（把握：高）：
   - v3.5 的核心直觉是把 **Vector-HaSH 式的海马几何认知地图**改造成 **NTM/DNC 式受 PFC 低维指针操控的外部计算基底**，并用 **CA1 rate remapping + RLS 在线伪逆**在数学上解耦了“上下文分离”与“跨环境沿用”（[02_scientific_evaluation.md](./02_scientific_evaluation.md)）。
   - 已有结果中最扎实的非平凡证据是**长度外推（$L=8\to 24 \ge 0.93$）**和**因子化规则的零样本组合（6/9 格 $\ge 0.89$）**。
2. **当前作为发表级“可行性框架”的四个主要缺口**（把握：高）：
   - 全步骤 DAgger 脚本模仿（$\lambda_{\text{aux}}=1$）导致与 Transformer / DNC / PFC alone 的对比监督不公平，也混淆了表征分工的因果归因；
   - PFC 缺少主动控制权（写入由任务 `write` 放行，context 由任务 `env` 直接灌给 CA1）；
   - 需要多次取数后在 PFC 内做关系计算的 B3/B4 尚未学会，且空间迁移依赖手造周期出口 `x32`；
   - v3.5 新增四处核心机制（增益、CA1 ×8、RLS、软补全）尚未进 repo 跑闭环检查。
3. **规格中需立即修复/核对的技术问题**（[01_spec_audit.md](./01_spec_audit.md)）：
   - §5.6 中 B2“只算这个环境”在途经他环境独有的 BEGIN/END 时会触发 §2.8 的非法混合跳转；
   - 岭正则 $\lambda$ 在正文（`1e-10`）与符号表（`1e-6`）不一致；符号 $\rho$ 复用；方向读出除以内容强度 $s$ 的多环境行为未说明等。
4. **近期执行节奏（可行性验证优先 → 之后为 paper 聚焦）**（[03_roadmap_and_recommendations.md](./03_roadmap_and_recommendations.md)）：
   - **阶段 I（全不训练）**：先跑 v3.5 的关键闭环检查（A/B/C/D/E/F/G + 检查 K 两台小图灵机），顺手做“去本局未见物体词表补全”对照和“出口 1 改读 MEC 相位”不训练探针；
   - **阶段 II（轻量训练）**：(a) 跑通 v3.5 context 任务（并在顺畅时尝试极简 PFC→CA1 主动选 context）；(b) 给 GRU 加写门头，在极短“读–改–写”或短回文上验证写门可行性（限时探索，避免陷进长序列调参）；基础任务若检查 E 不掉分则不必从头重训；
   - **阶段 III（聚焦 paper）**：可行性门控通过后，强制停止堆功能，收口到 1–2 个核心科学点，集中补齐去模仿监督/公平基线与神经实验对照。
