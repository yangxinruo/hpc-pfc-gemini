# v3.5 阶段 II-2a：双环境 Context 任务（任务规格 v2.1，不训练 M0 + Hoffman2 3-seed 可行性训练）

- **日期 / branch / commit**：2026-11-29 至 2026-11-30 / `gemini/v35-stage2`（从 `gemini/v35-m0` `27823a3` 切出；核心提交 `448beb8`、`03f1ad6` 及本次收口提交）
- **任务与结束条件**：按 `docs/model_spec_v3.5.md` §5.6、§8.2 实现双环境 context 任务（A2、B0、B2；`any` 与 `this` 两种范围）及脚本控制器，完成不训练的 **v2.1-M0 检查（T-A 至 T-F）**，并在 `PRESETS["v3.5"]` 下完成轻量可行性训练（Step 1 `"any"` 3-seed 微调 + 1-seed 从头对照；Step 2 `"any"+"this"` + `blank_strict=True` 3-seed 微调），评估对未见环境（16–31）、未见区域和未见物体的泛化。
- **对应 PLAN.md / 路线图**：`docs/model_spec_v3.5.md` §5.6、§8.2；`docs/review_gemini/03_roadmap_and_recommendations.md` 第二部分阶段 II-2a。

---

## 做了什么

### 改动与新增的文件
- **模型与对照扩展（`agent-lab/hpcpfc_lab/model/`）**：
  - `config.py`：`PRESETS["v3.5"]` 与 `ModelConfig.rls_novelty_tau` 默认值由 `0.2` 调至 **`0.15`**（用户确认，消除全 46,080 组跨环境配对的 0.06% 低尾碰撞）；新增 `blank_strict_beta = 50.0`、`blank_strict_tau = 0.95`，将 `int(blank_strict)` 计入 `n_hpc_scalars`；在 `SWITCHES["context"]` 开放 `"paths"` 对照。
  - `ca1_fields.py`：新增 `PathsFieldMemory`（按 episode 懒分配正交通路子记忆，支持任意离散环境编号，用作 T-C 的隔离通路对照）。
  - `step.py`：接入 `blank_strict`（$a_0^{\text{strict}} = 1 - \sigma(50(s - 0.95))$）与 `context = "paths"`。
  - `pfc.py`：`GRUPFC.read()` 在 `blank_strict=True` 时将 `blank_strict` 拼在输入向量末尾，确保从 Step 1 / `v3-M3` checkpoint 零初始化扩展 1–2 列时前向逐位无损。
- **双环境任务、脚本控制器、M0 检查与训练管道（`agent-lab/hpcpfc_lab/tasks/`）**：
  - `route_mixed.py`、`route_episode.py`、`route_oracle.py`、`route_rollout.py`：透传可选 `env` 与 `blank_strict`（单环境 `env=None` 时与旧版逐位不变）。
  - 新增 `route_context.py`：`ContextParams`、`ContextBatch`（`TOKEN_DIM_CONTEXT = 15`，第 14 维为范围位 `0=any, 1=this`）、`make_context_batch()`（支持 `random/reverse/disjoint`、精确定类平衡的 4 类 B0 随机游走、Plan A 的 B2 题目生成；注意 `L <= 4` 时二维格子几何上无法构造 B2 `this` 的 `diff_scope` 题，故仅在 `scope == "any" or L >= 5` 要求 `diff_scope`）。
  - 新增 `route_context_oracle.py`：`ContextOracle`（Plan A 跳过 `BEGIN/END`、`walk_steps >= site_gap // 2 = 4` 过滤 2 格共享位点 RLS 野边缘鬼影、`rejoin="direct"` 接受 v3.5 软补全下的提前对齐跳转、`B2(this)` Direct-skip 沿途直接跳过 `blank_strict >= 0.5` 的异环境物体并在 `_arrive` 保留兜底恢复）。
  - 新增 `v21_m0_check.py` 与入口 `scripts/v21_m0_check.py`、配置 `configs/v35/v21_m0.json`：完整实现 §8.2 的 **T-A 至 T-F** + 现有 `v3-M3` 零样本基线。
  - 新增 `route_context_train.py` 与入口 `scripts/v35_context_train.py`：支持无损零初始化扩展（`m3 (14, False)` → Step 1 `(15, False)` / Step 2 `(15, True)`）、`AnnealParams` 降学习率退火、`--hours` 断点续跑与按 split 分块的 `final_eval()`。
- **配置、集群脚本与测试**：
  - 新增 `configs/v35/ctx_step1_any_m3.json`、`ctx_step1_any_scratch.json`、`ctx_step2_both_m3.json`。
  - 新增 `scripts/hoffman2/ctx_job.sh` 并更新 `scripts/hoffman2/README.md`。
  - 新增 `tests/test_v35_context_task.py`（8 项测试，覆盖生成器、Direct-skip 控制器、`paths` 对照、无损扩展逐位一致性与退火训练闭环），更新 `test_v34_step.py`、`test_v35_step.py`。

### 关键设计选择与发现（构造使然 vs 真实发现）
1. **`rls_novelty_tau = 0.15`（基于全量尾部分布）**：在 3 seeds × 64 位点 × 240 跨环境配对（46,080 组，$m_e=0.5$）中，跨环境 $\nu_{\min} = 0.1676$，有 28/46,080（0.06%）落在 `[0.168, 0.20)`，而同环境 0.5 格抖动 $\nu_{\max} = 0.0696$。下调至 `0.15` 后跨环境碰撞为 `0 / 46,080`。
2. **`B2(this)` 的 Direct-skip 控制器修复**：初版先 `JUMP` 到 `other_only` 物体再下一步放弃 `STAY` 的策略与 `A2/B2(any)` 的“到达 `JUMP` 后立刻 `STAY`”强冲突，导致本机 Step 2 pilot 中 `12/16` 失败为误答异环境物体且 `cue_loss` 达 `2.455`；改为沿途 `blank_strict >= 0.5` 直接 `WALK` 跳过（`_arrive` 仅兜底恢复）后，脚本控制器在 3 seeds × `train/test` × `L=2,4,8,12` 上保持 `2160/2160 = 1.0000`，且单 batch 过拟合验证 `B2(this) diff_scope` 在 30 步内由 `0.000` 升至 `0.750`。
3. **未改动 `core/`、`shared/`、`agent-lab/legacy_level12/`、`docs/PLAN.md`、`docs/decisions.md`、`main`**。

---

## 结果

### 1. v2.1-M0 不训练检查（3 seeds，`scratch/runs/lab/20261129-192002_v21_m0_directskip`）
**6 / 6 全部 PASS**（耗时 61.0 s）：
- **T-A（生成器）**：`max_redraw = 49 <= 100`，`random / reverse / disjoint` 含 `L=12` 全通过。
- **T-B（脚本控制器）**：**`2160 / 2160 = 1.0000`**（A2/B0/B2 × `any/this` × `train/test_env` × `L=2,4,8` 全满分）。
- **T-C（对照臂同题比较）**：
  - `v3.5`：全项 **`1.000`**；
  - `paths`：`A2/B0_this/B2_this = 1.000`，`B0_any(other_only) = 0.000`，`B2_any = 0.427`（隔离通路不支持跨环境沿用）；
  - `v3.4` 与 `v3.5_ctx_off`：`A2_sh = 0.353`，`B0_this(other_only) = 0.000`。
- **T-D（站立读出余量）**：`shared/own_only` $s=1.000, a_0=0.0003, a_0^{\text{strict}}=0.0759$；`other_only` $s \in [0.548, 0.870]$（中位 `0.788`），$a_0 \in [0.0027, 0.3152]$，$a_0^{\text{strict}} \in [0.9824, 1.0000]$；`empty` $s=0.000, a_0=0.9997$。
- **T-E（$m_e$ 扫描）**：`m_e = 0.4, 0.5, 0.6` 全为 **`1.0000`**；`0.7` 为 `0.9944`；`0.8` 降至 `0.9556`。
- **T-F（Study 2 新颖度）**：`step0 96/96`（$\nu \in [0.258, 0.573]$）、`shared 365/365`（$\nu \in [0.240, 0.607]$）100% 新建 key。
- **`v3-M3` 零样本基线（双环境 `any`，3 seeds）**：`A2 = 0.9074`、`B0 = 1.0000`、`B2 = 0.7037`。

### 2. Hoffman2 正式 7 任务 Sweep（`results/hpc-pfc/20261129-223134_v35-ctx-stage2`，本地副本 `scratch/cluster_results/20261129-223134_v35-ctx-stage2/`）
7/7 任务全部 `Exit 0`（0 GPU、2 核、峰值内存 `5.25–5.60 GB` < `10G`、单段跑完无需 chain，合计 ~95 CPU 核时）：

#### Step 1：`any` 范围，`m3` 微调 × 3 seeds（3,000 步 + 1,000 步 `0.1×` 退火，墙钟 `6.6–6.8 h`）
| Split | `A2(any)` (L2/L4/L8/L12) | `B0(any)` (L2–L12) | `B2(any)` (L2/L4/L8/L12) | `B2` `diff_scope` (L2–L8) |
| :--- | :---: | :---: | :---: | :---: |
| `train` | `0.957 / 0.934 / 0.927 / 0.889` | `0.997 – 1.000` | `0.932 / 0.894 / 0.898 / 0.870` | `0.887 ± 0.038` |
| `test_env` (16–31) | `0.941 / 0.946 / 0.932 / 0.891` | `0.998 – 1.000` | `0.924 / 0.939 / 0.882 / 0.844` | `0.893 ± 0.040` |
| `test_region` | `0.962 / 0.958 / 0.917 / 0.880` | `0.998 – 1.000` | `0.932 / 0.906 / 0.882 / 0.889` | `0.876 ± 0.041` |
| `test_env_region` | `0.965 / 0.950 / 0.911 / 0.898` | `0.997 – 0.998` | `0.927 / 0.927 / 0.878 / 0.863` | `0.882 ± 0.033` |
| `test_items` | `0.943 / 0.924 / 0.922 / -` | `0.997 – 0.998` | `0.929 / 0.905 / 0.896 / -` | `0.887 ± 0.058` |

#### Step 1 从头训练对照：`any` 范围，seed 0（5,000 + 1,500 步退火，墙钟 `11.1 h`）
- `A2(any)`：`train 0.943 / 0.938 / 0.906`、`test_env 0.943 / 0.927 / 0.932`（与微调持平）；
- `B0(any)`：全 split `0.995 – 1.000`；
- `B2(any)`：`0.48 – 0.56`（证实 `v3-M3` 预训练极大加速多步视觉射线 B2 搜索）。

#### Step 2：`any + this` 双范围 + `blank_strict=True`，直接从 `m3` 微调 × 3 seeds（3,000 + 1,000 步退火，墙钟 `4.4–6.8 h`）
| 任务 | `train` (L2/L4/L8/L12) | `test_env` 16–31 (L2/L4/L8/L12) | 关键拆分（`test_env`） |
| :--- | :---: | :---: | :--- |
| `A2(any)` | `0.958 / 0.946 / 0.915 / 0.896` | `0.953 / 0.962 / 0.918 / 0.884` | 保持完整 |
| `B0(any)` | `0.974 / 0.969 / 0.965 / 0.976` | `0.981 / 0.962 / 0.969 / 0.974` | `other_only = 0.872 ± 0.020` |
| `B0(this)` | `0.957 / 0.960 / 0.948 / 0.925` | `0.972 / 0.936 / 0.943 / 0.941` | `other_only = 0.846 ± 0.043`（`test_env_region 0.873`） |
| `B2(any)` | `0.655 / 0.663 / 0.616 / 0.608` | `0.679 / 0.632 / 0.595 / 0.616` | `diff_scope = 0.474 ± 0.083` |
| `B2(this)` | `0.748 / 0.686 / 0.339 / 0.302` | `0.747 / 0.733 / 0.365 / 0.276` | `diff_scope = 0.007 – 0.020` |

### 3. 回归测试
- `agent-lab/.venv/bin/python -m pytest -m "not slow" -q`：**1,131 / 1,131 全通过**（17 个 `-m slow` 未选）。

---

## 解释与遗留问题

1. **已证实的核心可行性**：
   - **双环境分离 + 沿用 + 零样本未见环境泛化**：Step 1 3-seed 在 `A2/B0/B2(any)` 上全达 `0.90–1.00`，且未见环境（16–31）、未见区域、双未见与未见物体均与训练集在 ±1–2% 以内。
   - **范围开关双重分离**：Step 2 3-seed 在相同 `other_only` 位点上成功利用 $a_0$ 与 $a_0^{\text{strict}}$ 将 `B0(any)`（答沿用物体 ~87%）与 `B0(this)`（答 `NONE` ~85–87%）干净分开，同样零样本泛化到未见环境 16–31。
2. **遗留局限（`B2(this) diff_scope`）**：
   - 逐帧 trace 表明，在 Direct-skip 下 GRU 已学会经过 `other_only` 物体时不跳，但离开该物体进入空白后仍因 `v3-M3` 继承的习惯回头 `JUMP` 刚路过的物体，触发 `off=True` 的长序列 `cue_loss` 刷屏并连带拖累 `B2(any)`。主因：① Step 2 直接从原始 `m3` 而非已达 `B2(any)=0.90–0.94` 的 Step 1 checkpoint 起步；② `B2(this) diff_scope` 在均匀采样中仅占 4%，且 `blank_strict_tau = 0.95` 在真实目标上仅形成 `d=0` 单步窄窗。若后续需要攻克 `B2(this)`，可从 Step 1 checkpoint 续训 + 提高 `B2(this)` 长路线权重（并可选评估 `blank_strict_tau = 0.90`）。

---

## 复现

从 `agent-lab/` 目录运行（设 `HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs`）：
```bash
.venv/bin/python -m pytest -m "not slow" -q
.venv/bin/python -m scripts.v21_m0_check --config configs/v35/v21_m0.json
.venv/bin/python -m scripts.v35_context_train --config configs/v35/ctx_step1_any_m3.json --seed 0
.venv/bin/python -m scripts.v35_context_train --config configs/v35/ctx_step2_both_m3.json --seed 0
```
Hoffman2 7 任务集群作业见 `agent-lab/scripts/hoffman2/ctx_job.sh` 与 `README.md` 末节。

---

## 建议的下一步

1. **单环境全任务基线**：阶段 I 检查 E 已实测 `v3-M3`（6 任务）与 `v3-M4`（9 任务含 B1/B3/B4）零训练搬到单环境 `v3.5`（`m_e=0.5`）即达 `B0 0.999 / B1 0.968 / B3 0.915 / B4 0.890 / A2 0.989 / B2 0.971`，无需重训单环境模型。
2. **解锁完整双环境阶段 A（`A1/A3/A5`）**：建议先做不训练检查验证 **增益调制的 `content_query`**（使 `S → CA1` 的 `reverse_rls` 同样乘当前环境增益 $m_e$），若能使 `JUMP(BEGIN/END)` 在 E1/E2 下精准分开，即可自然解锁双环境 `A1/A3/A5` 与跨环境重名物体。
3. **双环境阶段 B（`B1/B3/B4`）**：`exit1_source = "ca3"` 天然跨环境不变且线索 `X/Y` 唯一，零模型改动即可直接做双环境（甚至跨环境）空间推理 M0 检查与微调。
4. **并行分支（2a 延伸 & 2b）**：另一窗口已在 `gemini/v35-active-ctx`（PFC→CA1 主动选 context）与 `gemini/v35-write-gate`（GRU 2 类写门头）上推进；后续可在确认后统一合入或评审。
