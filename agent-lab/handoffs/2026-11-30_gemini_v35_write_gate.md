# 阶段 II-2b（限时小实验）：`GRUPFC` 2 类写门头与 $L=4$ 读–改–写后回放

- **日期 / branch / 基线**：2026-11-30 / `gemini/v35-write-gate`（切自 `gemini/v35-stage2` `03f1ad6`）
- **任务与结束条件**：按 `docs/model_spec_v3.5.md` §2.11 为 `GRUPFC` 实现 2 类写门头（`pfc_write=True`），构建 $L=4$（可扩展至 $L=6, 8$）极短**读–改–写后回放（RMW-Replace-Replay）**任务、脚本控制器与因果关写门消融（`NoWritePFC`），完成单元测试、v3.3 逐位回归与全量非慢回归、3-seed 无训练 ceiling/RLS 遥测/消融检查及带噪 `GRUPFC` 小 batch 过拟合可行性验证。
- **对应文档**：`docs/model_spec_v3.5.md` §2.11、§3；`docs/review_gemini/03_roadmap_and_recommendations.md` 优先级 3b / 阶段 II-2b。

---

## 做了什么

### 改动与新增文件
- **模型核心（默认 `pfc_write=False`，v3.3/v3.4/检查 K 逐位不变）**：
  - `agent-lab/hpcpfc_lab/model/config.py`：在 `SWITCHES` 中开放 `pfc_write=True`（校验 `memory in ("slots", "fields")`）。
  - `agent-lab/hpcpfc_lab/model/pfc.py`：`PFCOut` 新增可选 `imit_w_logits`；`GRUPFC` 在 `pfc_write=True` 时新增 2 类线性写门头 `W_write`。
  - `agent-lab/hpcpfc_lab/model/step.py`：`StepOut` 新增可选 `wrote`（`(B,)` bool）；`_step_slots()` / `_step_fields()` 第 2b 步在 `cfg.pfc_write=True` 时走 `choose(out.w_logits, ...)` 且仅在 `~seen & ~has_move`（非观测、非被动移动步）放行写门，防止学习期路标间隙被误写；`cfg.pfc_write=False` 时保留 `argmax == 1 & ~seen` 逐位逻辑（通过 `test_slots_step_bit_identical_to_v33`）。
- **Rollout 与损失**：
  - `agent-lab/hpcpfc_lab/tasks/oracle.py`、`route_oracle.py`、`route_rollout.py`：支持可选 `Labels.w`、`SplitGradPFC` / `ForcedPFC` / `RouteMixedOraclePFC`、`RouteRollout.w_logits` / `wrote` / `lab_w`、`g.score_run` 钩子、`w_agree` / `w_recall` / `false_write_rate` 指标，以及长度无关的**正负类平衡写门交叉熵**（`0.5 * CE(w=1) + 0.5 * CE(w=0)`，避免 1:40 类别不平衡导致 `W_write` 塌缩到恒不写）。
- **新任务模块、检查脚本与测试**：
  - 新增 `agent-lab/hpcpfc_lab/tasks/route_write.py`：`WriteBatch`（`TOKEN_DIM_WRITE = 15`，兼容 `v3-M3` 14 维拓宽；`resample_items`；query 连续两步出示 $X$ 与新物体 $Y$，之后 PFC 跳到 $X$、发 `w=1, cue=Y, cmd=STAY` 覆写该 landmark、再跳到 `BEGIN` 完整回放修改后的序列）、`WriteOracle`、`score_write()`（分报整局严格正确率、改写槽位准确率 `edit_slot_acc`、报旧值率 `edit_slot_old_rate` 与其余槽位准确率）、`NoWritePFC`（测试期强制 `w=0` 因果消融）、`run_write_and_score()`（记录每次 PFC 写入的 RLS 新颖度 $\nu$ 与最终 `n_keys`）、`init_write_pfc_from_checkpoint()`。
  - 新增 `agent-lab/scripts/v35_write_check.py` 与 `agent-lab/tests/test_v35_write_gate.py`。
  - 新增 `agent-lab/scripts/v35_write_train.py` 与 `agent-lab/configs/v35/write_rmw_light.json`（阶段 II-2b `L=4` RMW-Replace-Replay 轻训练、长度外推与 `NoWritePFC` 因果消融脚本）。
  - 修改 `agent-lab/tests/test_v34_step.py`：移除已实现的 `pfc_write=True` 未实现断言。

---

## 结果

所有运行输出均写入 `scratch/runs/lab/`（`HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs`）：

1. **回归与单元测试**：
   - `pytest tests/test_v35_write_gate.py tests/test_v34_slots_unchanged.py`：**6/6 通过**（v3.3 槽层逐位回归通过）。
   - `pytest -q`（全量非慢回归）：**1,136/1,136 通过**（17 个 `-m slow` 未选）。
2. **脚本控制器 Ceiling 与 RLS 改写遥测（3 seeds × `train`/`test` 半场 × 24 题 × $L \in \{4, 6, 8\}$，共 432 题，`20261130-004910_v35_write_check_final`）**：
   - $L=4, 6, 8$ 全部 **`acc = 1.0000`**、**`edit_acc = 1.0000`**、`stuck = 0`。
   - 每次写门覆写 $\nu_{\max} = 0.01470 \ll \tau_\nu = 0.15$，100% 走 RLS 替换分支；最终 `n_keys` 严格等于 $L + 2$（`6/6`、`8/8`、`10/10`），`v_in`/`v_out` 方向保留完好。
3. **脚本控制器因果消融（$L=4$，`NoWritePFC` 强制 `w=0`）**：
   - `acc = 0.0000`，`edit_acc = 0.0000`，**`edit_old = 1.0000`**，`other_acc = 1.0000`，`writes = 0`。
4. **带噪 `GRUPFC`（`noise_sigma=0.05`）小 batch 过拟合与因果消融（8 题 $L=4$，150 步，46.0 s，`20261130-004910_v35_write_check_final`）**：
   - 评估：**`acc = 1.000`**、**`edit_acc = 1.000`**、`other = 1.000`、**`w_recall = 1.000`**、**`false_write_rate = 0.0000`**（精确执行 **`8/8`** 次写门，约 320 个非写步零误写）、`nu_max = 0.01470`、`n_keys = 6/6`。
   - 测试期关写门消融（`NoWritePFC`）：**`acc = 1.000 → 0.000`**、**`edit_acc = 1.000 → 0.125`**、**`edit_old = 0.000 → 0.750`**——证明 `GRUPFC` 确实通过写门把修改卸载进 CA1 快权重，而非在隐状态里硬替换。
5. **在线新鲜局探索诊断（`20261130-004221_v35_write_probe350` 与 `20261130-004534_v35_write_balanced_probe`）**：
   - 发现两处关键现象：(a) 未平衡写门 CE 会因 1:40 类别不平衡迅速塌缩到 `w_rec = 0`，进而触发 `EDIT_WRITE` 阶段 DAgger 死循环；改用正负类平衡写门损失后消除塌缩；(b) 在 `resample_items` 下，从 `v3-M3` 学会通过 32 维 `R_p` 同时在隐状态保持**两个**连续出示的新随机物体 $(X, Y)$ 并在 `t_act` / `t_act+1` 依次 cue 出，250 步在线新鲜局尚不足以收敛（`cue` 损失停在 `~2.8`），正式可行性轻训练需要约 1,500–2,500 步（先保持 `force=1.0` 至 `(X, Y)` cue 学会再线性退火 `force`）。

6. **Seed 0 轻训练验证与不可逆写入 DAgger 发现（`20261130-021417_v35_write_rmw_light_s0`，`v3-M3 s0` 热启动，`batch=24`，`L=4` `resample_items`，2,100 步，14.2 min）**：
   - **前 600 步干净轨迹阶段（`pf = 1.00`）**：自主评估（无 teacher forcing）一路单调攀升：
     - `step 0`：`L4_tr = 0.000`, `edit = 0.000`, `fwr = 0.2953`, `w/ep = 13.28`
     - `step 200`：`L4_tr = 0.062`, `edit = 0.062`, `fwr = 0.0207`, `w/ep = 1.44`, `NoWritePFC old = 0.750`
     - `step 400`：`L4_tr = 0.219`, `edit = 0.281`, `fwr = 0.0110`, `w/ep = 1.06`, `L4_rg = 0.219 (edit=0.344)`, `NoWritePFC old = 0.719`
     - **`step 600`（峰值）**：**`L4_tr = 0.344`**（**`edit = 0.469`**）、**`L4_rg = 0.344`（`edit = 0.406`，测试半场零落差）**、**`fwr = 0.0035`**、**`w/ep = 1.06`**（接近精确 1 次/局），且 `NoWritePFC` 消融下 **`edit: 0.469 → 0.000`**、**`old = 0.875`**（明确证明模型把改写卸载进了 CA1 快权重）。此时 `cue` 损失仍在平稳下降（`5.21 → 0.227`）。
   - **第 600 步开始退火 `pf: 1.00 → 0.00` 后发生塌缩（重要发现）**：
     - 自主 `L4_tr` 从 `0.344` 跌至 `step 800: 0.188` → `step 1000: 0.000`，`fwr` 暴涨近 10 倍（`0.0035 → 0.030`），`w/ep` 升至 `2.2–2.7`，且在路标间隙触发伪写入（`nu_max = 0.826`, `n_keys = 7/6`、`12/10`）。
     - **原因机制（不可逆写入与 DAgger 的冲突）**：与只读导航不同，写门会不可逆地修改 CA1 快权重。在 `step 600` 尚有约 53% 自主局 `cue != Y` 时，一旦进入无强迫局，PFC 写出错误物体后自身隐状态已切入回放阶段，而 `WriteOracle` 停留在 `EDIT_WRITE` 连续 35 步反复要求 `JUMP + w=1`，导致大量冲突的 `w=1` 标签反向污染了已学好的门控与回放策略。
   - **单变量纯净轨迹对照验证（`20261130-095559_v35_write_rmw_cleantf_s0`，`--force-hold 1600 --force-decay 0 --max-steps 1400 --anneal-steps 200`，11.0 min，评估全程 100% 自主无强迫）**：
     - 自主 `L4_train` 随步数一路单调攀升（`step 200: 0.062 → 400: 0.219 → 600: 0.344 → 1200: 0.594 → 1400: 0.750 → 1600: 0.812`），彻底消除 DAgger 误写塌缩。
     - **最终 64 题/切分完全自主评估 + `NoWritePFC` 因果消融**（`noise_sigma = 0.05`）：
       - `L4_train`：**`acc = 0.719`（`len = 0.766`）**、**`edit = 0.812`**（`old = 0.062`）、`other = 0.841`、`w_rec = 0.858`、**`fwr = 0.0031`**、**`w/ep = 1.05`**、`nu_max = 0.01470`、`n_keys = 6/6`；`NoWritePFC` → **`acc = 0.000`、`edit = 0.000`、`old = 0.922`**、`other = 0.894`。
       - `L4_test_region`：**`acc = 0.688`（`len = 0.734`）**、**`edit = 0.750`**、`fwr = 0.0027`、`w/ep = 1.03`；`NoWritePFC` → **`acc = 0.000`、`edit = 0.000`、`old = 0.859`**。
       - `L4_test_items`（未见固定物体 80..99）：`acc = 0.578`（`len = 0.594`）、**`edit = 0.609`**、`fwr = 0.0058`、`n_keys = 6/6`；`NoWritePFC` → **`acc = 0.000`、`edit = 0.000`、`old = 0.859`**。
       - **`L6_extrap`**（未训长度）：**`acc = 0.641`（`len = 0.672`）**、**`edit = 0.703`**、`fwr = 0.0029`、`w/ep = 1.06`、`nu_max = 0.01470`、`n_keys = 8/8`；`NoWritePFC` → **`acc = 0.000`、`edit = 0.000`、`old = 0.828`**。
       - **`L8_extrap`**（2 倍长度、10 路标）：**`acc = 0.656`（`len = 0.734`）**、**`edit = 0.812`**、**`fwr = 0.0004`**、**`w/ep = 1.02`**、`nu_max = 0.01470`、**`n_keys = 10/10`**（64 局零伪键）；`NoWritePFC` → **`acc = 0.000`、`edit = 0.000`、`old = 0.828`**。
     - 结论：带噪 128 维 `GRUPFC`（`pfc_write=True`）确实能够将 CA1 的 RLS 快权重作为外部可读写草稿纸使用，跨未见空间半场、未见物体与 2 倍序列长度稳定泛化，且 5 个切分 320/320 局在关闭写门后改写槽位全部归零（`0.000`）、忠实读回旧值（`0.828–0.922`）。

---

## 复现命令
从 `agent-lab/` 运行（设 `HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs`）：
```bash
.venv/bin/python -m pytest tests/test_v35_write_gate.py tests/test_v34_slots_unchanged.py -v
.venv/bin/python -m scripts.v35_write_check --seeds 0 1 2 --n-per 24 --overfit-steps 150
.venv/bin/python -m scripts.v35_write_train --config configs/v35/write_rmw_light.json --seed 0 --force-hold 1600 --force-decay 0 --max-steps 1400 --anneal-steps 200 --tag v35_write_rmw_cleantf
```

## 后续建议
- 若决定跑阶段 II-2b 正式轻训练验证，可在 $L=4$ 在线新鲜局上跑 ~2,000 步（先 `force=1.0` 直到 `cue < 0.5` 再退火，batch 32，约 15–20 分钟 CPU 或交 Hoffman2），评估未见测试半场、`L=6, 8` 长度外推、误写率以及 `NoWritePFC` 因果消融。
