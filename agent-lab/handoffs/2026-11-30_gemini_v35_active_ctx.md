# 阶段 II-2a 延伸：极简 PFC→CA1 主动选 context（无训练检查与小验证）

- **日期 / branch / 基线**：2026-11-30 / `gemini/v35-active-ctx`（切自 `gemini/v35-stage2` `03f1ad6`）
- **任务与结束条件**：在 query 阶段不再由任务把 `e_q` 直接喂给 CA1，改为由 `GRUPFC` 根据规则输出 2 类 `ctx_logits`（直通 one-hot）从局内增益库 `env_bank = [E1, E2]` 主动选择 CA1 环境增益；完成单元测试、全量非慢回归测试、3-seed 脚本控制器 ceiling、因果翻转/冻结对照、纯答案梯度诊断及小验证。
- **对应文档**：`docs/model_spec_v3.5.md` §2.5、§2.10、§5.6；`docs/review_gemini/03_roadmap_and_recommendations.md` 优先级 3a / 阶段 II-2a。

---

## 做了什么

### 改动与新增文件
- **模型核心（默认 `context_source="task"`，向后完全兼容）**：
  - `agent-lab/hpcpfc_lab/model/config.py`：新增 `context_source: str = "task"`（支持 `"task"` / `"pfc"`），开启 `"pfc"` 时校验 `memory == "fields"` 且 `context in ("gain", "paths")`。
  - `agent-lab/hpcpfc_lab/model/pfc.py`：`PFCOut` 新增可选 `ctx_logits` / `imit_ctx_logits`；`StubPFC` 支持 `ctx_logits`；`GRUPFC` 在 `context_source == "pfc"` 时新增 2 类线性头 `W_ctx`。
  - `agent-lab/hpcpfc_lab/model/step.py`：`StepInput` 新增可选 `env_bank`（`(B, 2)` 局内 `[E1, E2]`）；`StepOut` 新增可选 `ctx`；`_step_fields()` 在 query 步按 $\gamma_{\text{eff}} = c_0\,\gamma(E_1) + c_1\,\gamma(E_2)$ 混合局内增益（`context="paths"` 则按硬选切换路径；`pfc_alone` 损伤下 `ctx` 失效）。
- **Rollout 与标签（向后兼容）**：
  - `agent-lab/hpcpfc_lab/tasks/oracle.py`、`route_oracle.py`、`route_mixed.py`、`route_rollout.py`：支持可选 `Labels.ctx`、`RouteMixedBatch.env_bank`、`SplitGradPFC` / `ForcedPFC` / `RouteMixedOraclePFC`、`losses(..., lambda_ctx=...)` 及 `score()["ctx_agree"]`。
- **新任务模块、检查脚本与测试（未改动现有 `route_context.py` / `route_context_oracle.py` / `route_context_train.py`）**：
  - 新增 `agent-lab/hpcpfc_lab/tasks/route_active_context.py`：`ActiveContextBatch`（`TOKEN_DIM_ACTIVE_CTX = 17`，末尾追加 2 维 `[req_E1, req_E2]`；delay 与 query 期间 `StepInput.env` 恒停留在 `E2`，零 `e_q` 泄漏；`t_query` 统一 `STAY` 按住 1 步使 `t_act = t_query + 1`）、`ActiveContextOracle`、`OverrideCtxPFC`（`fixed_e1` / `fixed_e2` / `flip` 因果对照包装器）、`init_active_ctx_from_checkpoint()`（支持从 `v3-M3` 14 维 / context 15 维权重拓宽，可选 `ctx_col_std` 破除零初始化对称性）。
  - 新增 `agent-lab/scripts/v35_active_ctx_check.py` 与 `agent-lab/tests/test_v35_active_context.py`。
  - 新增 `agent-lab/scripts/v35_active_ctx_train.py` 与 `agent-lab/configs/v35/active_ctx_light.json`（阶段 II-2a 延伸轻训练与因果消融/零监督保持度脚本）。

---

## 结果

所有运行输出均写入 `scratch/runs/lab/`（`HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs`）：

1. **回归与单元测试**：
   - `pytest tests/test_v35_active_context.py tests/test_v35_context_task.py`：**14/14 通过**。
   - `pytest -q`（全量非慢回归）：**1,136/1,136 通过**（17 个 `-m slow` 未选，之后补入 1 个 widening 单测共 1,137）。
2. **脚本控制器 Ceiling（3 seeds × $L \in \{2, 4, 8\}$ × `train`/`test_env (16..31)` × 5 规则范围，共 1,440 题，`20261130-001916_v35_active_ctx_check`）**：
   - `v3.5_gain`（`context_source="pfc"`, `blank_strict=True`）：**全部 10 组条件均 1.0000（min = 1.0000，0 stuck）**，包含未见测试环境 `16..31`。
   - `paths_ctrl` 对照：`A2(any)=1.000`、`B0(this)=1.000`、`B2(this)=1.000`，而 `B0(any)=0.722`、`B2(any)=0.375–0.389`（正交通路无沿用，与理论预期一致）。
3. **因果对照（3 seeds，$L=4$，`v3.5_gain`）**：
   - `fixed_e2`（忽略主动控制、停在第二段学习环境 `E2`）：总体 `0.746`，`E2=1.000`，`E1=0.463`，**`E1_shared=0.000`**。
   - `flip`（翻转 `E1 ↔ E2`）：总体 `0.465`，`E1=0.463`，`E2=0.470`，**`E1_shared=0.000`**。
4. **纯答案梯度诊断（`answer -> gamma_eff -> ctx_logits`，`B0` reverse-overlap shared 位点，`n=17`）**：
   - `|grad| = 2e-4`，负梯度方向选对目标环境比例 **`1.000`（`E1=1.000`, `E2=1.000`）**。
5. **小验证与初始化诊断**：
   - 从头训练小 batch 过拟合（120 步）：`with_ctx_imit` 下 `ctx_agree` 60 步内升至 **`1.000`**（`ctx_loss: 0.699 → 0.006`）；即使 `lambda_ctx=0.0`（完全无 `ctx` 模仿监督），仅靠答案经 $\gamma_{\text{eff}}$ 回传的梯度也能把 `ctx_agree` 从 `0.489` 推升至 `0.698`。
   - 从 `v3-M3` 热启动诊断（`||W_ih|| = 68.3`, `||z||^2 = 27.0`）：若新拓宽的 `[req_E1, req_E2]` 输入列严格全 0 初始化，在 `lr=5e-4` 下前 200 步处于慢逃逸鞍点（`ctx_agree = 0.45`）；对这两列加小随机破对称（`ctx_col_std=0.2`）后 150 步即稳步爬升至 `ctx_agree = 0.852`，未见 `test_env` 准确率 `0.750` 且翻转 `ctx` 后 `E1_shared` 从 `0.455` 掉至 `0.091`。

6. **Seed 0 轻训练验证（`20261130-013005_v35_active_ctx_light_s0`，`v3-M3 s0` 热启动 + `ctx_col_std=0.2`，`batch=24`，`L∈{2,4,6}`，`1500+300` 步，37.5 min）**：
   - **主动 context 选择跨环境零样本泛化**：`ctx_agree` 在 `train = 0.999`、未见 **`test_env (16..31) = 0.999`**、`test_region = 0.999`、`test_items = 1.000`。
   - **未见测试环境 `test_env (16..31)` 各任务最终准确率**（`final_n=48`/格）：
     - `A2(any)`：`L2=0.917`, `L4=0.948`, `L6=0.927`, `L8(外推)=0.844`
     - `B0(any)`：`L2=0.948`, `L4=0.948`, `L6=1.000`, `L8(外推)=0.969`
     - `B0(this)`：`L2=0.885`, `L4=0.854`, `L6=0.792`, `L8(外推)=0.875`
     - `B2(any)`：`0.354–0.490`；`B2(this)`：`0.250–0.552`（短程 1,500 步 + 600 步 `force` 下 Plan-A 跳过规则尚未训满，与 `train` 表现 `0.281–0.531` 一致）。
     - 跨切分总准确率：`train=0.717`、`test_env=0.709`、`test_region=0.726`、`test_items=0.691`（跨未见环境与未见半场几乎零泛化落差）。
   - **未见 `test_env`（$L=4,6$）因果对照**：
     - `normal`：总体 `0.707`，`E1=0.672`，`E2=0.744`，**`E1_shared=0.579`**
     - `fixed_e2`（停在 `E2`）：总体 `0.590`，`E2=0.748`，`E1=0.436`，**`E1_shared=0.000`**
     - `flip`（翻转 `E1↔E2`）：总体 `0.424`，`E1=0.439`，`E2=0.409`，**`E1_shared=0.008`**
   - **撤除 `ctx` 模仿监督保持度（`lambda_ctx=0.0` 再跑 100 步，仅靠答案经 $\gamma_{\text{eff}}$ 回传梯度）**：
     - `test_env` 总体 **`0.706`**（原 `0.707`）、**`ctx_agree=0.999`**、`E1_shared=0.570`（原 `0.579`）——完全无退化。

---

## 复现命令
从 `agent-lab/` 运行（设 `HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs`）：
```bash
.venv/bin/python -m pytest tests/test_v35_active_context.py -v
.venv/bin/python -m scripts.v35_active_ctx_check --seeds 0 1 2 --n-per 16
.venv/bin/python -m scripts.v35_active_ctx_train --config configs/v35/active_ctx_light.json --seed 0
```

## 后续建议
- 如需正式训练主动选 context 模型，可基于 `route_active_context.py` 与 `init_active_ctx_from_checkpoint(..., ctx_col_std=0.2)` 跑 `A2/B0/B2 (any+this)` 轻训练（可对比 `lambda_ctx=1.0` 与退火到 `lambda_ctx=0.0`），并评估未见测试环境 `16..31` 与 `flip` / `fixed_e2` 因果对照。
