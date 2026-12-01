# v3.5 双环境完整阶段 A（A1/A3/A5 + 重名物体）与阶段 B（B1/B3/B4）无训练解锁

- **日期 / branch**：2026-11-30 / `gemini/v35-dual-ab`（基于已合入 `gemini/v35-stage2`、`gemini/v35-active-ctx`、`gemini/v35-write-gate` 的 `main` `32137a8` 切出）
- **任务与结束条件**：
  1. 不重训复核单环境阶段 A & B 在当前 `PRESETS["v3.5"]`（`m_e=0.5, rls_novelty_tau=0.15`）下的基线表现与 `content_query_gain` 零退化；
  2. 实现并对比增益调制按内容查询（`content_query_gain`），解锁双环境完整阶段 A（`A1/A3/A5` 及可控跨环境重名物体），并将最优模式 `prior` 设为 `PRESETS["v3.5"]` 默认值并文档化理由；
  3. 利用 `exit1_source = "ca3"` 跨环境不变性，实现并验证双环境阶段 B（`B1/B3/B4`，含 `same_env` 与 `cross_env` X/Y 配对）的无训练控制器、MLP 读出上限与 `v3-M4` 零样本迁移。
- **对应规格与分析文档**：`docs/model_spec_v3.5.md` §2.8、§2.9、§5.4–5.6；设计理由详述见 `docs/review_gemini/04_content_query_gain_and_dual_ab.md`。

---

## 做了什么

### 改动与新增的文件
- **模型核心（`agent-lab/hpcpfc_lab/model/`）**：
  - `config.py`：新增独立开关 `SWITCHES["content_query_gain"] = (("off", "prior", "ca3_gate", "ca3_pool", "mult"), ())` 与 `content_query_gain_beta = 30.0`；将 `content_query_gain = "prior"` 设为 `PRESETS["v3.5"]` 默认值（保持 `ModelConfig.content_query_gain = "off"` 以兼容旧版本与 `w_columns`）；增加合法性校验（非 `off` 需配合 `content_query == "reverse_rls"` 且 `beta > 0`）。
  - `ca1_rls.py`：在 `RLSFieldParams` 与 `RLSFieldMemory` 中实现 `_key_gain_alignment()`（$\rho^{\text{env}}_m = \|P_\gamma k_m\|_2$）及 `prior` / `ca3_gate` / `ca3_pool` / `mult` 四种增益调制 `reverse_rls` 召回。
  - `ca1_fields.py`：`PathsFieldMemory.recall()` 透传可选 `gain`、`ca3_nbr` 参数保持接口一致。
  - `step.py`：新增 `HPCModel.ca3_nbr()` 懒缓存固定 CA3 邻域核；在 `_step_fields()` 中将当前生效环境增益 `cur_gain`（同时兼容任务 `env` 与 `active-ctx` 的 `gain_override`）送入 `recall()`。
  - `v35_m0_check.py`：为 `check_F` 的 `w_columns` 对照臂及 `delta+gain` 对照臂显式传入 `content_query="w_columns", content_query_gain="off"`，以适配 `PRESETS["v3.5"]` 新默认。
- **双环境任务、控制器与统一词表布局（`agent-lab/hpcpfc_lab/tasks/`）**：
  - `route_context.py`：扩展支持全部 6 条阶段 A 规则（`ALL_CONTEXT_RULES = ("A1", "A2", "A3", "A5", "B0", "B2")`）；新增 `ContextParams.shared_items: int = 0` 可控跨环境重名物体及 `_draw_two_env_objects()`；`ContextBatch` 补充 `replay`、`k` 与变长答案张量，保留 `CONTEXT_RULES = ("A2", "B0", "B2")` 兼容阶段 II-2a。
  - `route_context_oracle.py`：扩展 `ContextOracle` 支持 `A1/A3/A5`（含 `BEGIN`/`END` 起跳、`A5` 反向朝向 `-v_in`、步数计数与 `rejoin="direct"` 提前对齐）。
  - 新增 `route_context_space.py`：实现双环境阶段 B（`B1/B3/B4`、`PAIRINGS = ("same_env", "cross_env", "mixed")`），定义统一 18 维词元布局 `TOKEN_DIM_DUAL = 18`（`[TOKEN_DIM(14) | B1,B3,B4(3) | scope(1)]`，前 17 维与 `v3-M4` 的 `TOKEN_DIM_SPACE = 17` 逐位对齐），提供 `to_dual_token()` 与支持 `14 / 15 / 17 / 18` 维（及可选 `blank_strict`）的无损零初始化加载器 `load_dual_widened()`；跨环境配对约束异环境线索取自 `other_only` 非共享位点以保证固定查询环境下的沿用读出。
  - `route_space_oracle.py` 与 `route_rollout.py`：`SpaceOracle.run()` 将 `env0` 透传至 `model.init_state()`；`route_rollout.py` 增加 `_is_space(g)` 识别 `ContextSpaceBatch`。
- **无训练 M0 检查套件、双环境 9 任务统一训练管线、测试与文档**：
  - 新增 `agent-lab/hpcpfc_lab/tasks/v35_dual_ab_m0.py`、`agent-lab/scripts/v35_dual_ab_m0.py`、`agent-lab/configs/v35/dual_ab_m0.json`。
  - 新增统一 9 任务双环境训练管线 `agent-lab/hpcpfc_lab/tasks/route_dual_train.py`、`agent-lab/scripts/v35_dual_train.py`、`agent-lab/configs/v35/dual_9task_m4_light.json`；扩展 `route_oracle.py`（`ControllerParams.walk_blank_threshold` 可选字段）与 `route_context_oracle.py`（精确记录 `off_trace` 与 `early_trace`，供 `dual_train_step()` 仅屏蔽 `ContextOracle` 的脱轨刷屏与 `blank < 0.05` 中心重跳监督，绝不触碰 `SpaceOracle` 的 `B1/B3/B4`）。
  - 新增 `agent-lab/tests/test_v35_dual_ab.py`（覆盖开关校验、`prior` 重名/沿用/未存三性、双环境 `A1/A3/A5` 含 `shared_items=2`、`B1/B3/B4` 三种配对、`TOKEN_DIM_DUAL=18` 无损加载与梯度前向、统一 9 任务训练/退火/探针闭环与 `SpaceOracle` 无掩码断言）；更新 `agent-lab/tests/test_v35_step.py`。
  - 新增设计分析文档 `docs/review_gemini/04_content_query_gain_and_dual_ab.md` 并更新 `docs/review_gemini/README.md`。
- **未改动**：`core/`、`shared/`、`agent-lab/legacy_level12/`、`docs/PLAN.md`、`docs/decisions.md`、`docs/model_spec_v3.5.md`、`main` 及平行分支。

---

## 关键设计选择与发现

1. **为什么将 `content_query_gain = "prior"`（`beta = 30.0`）设为 `PRESETS["v3.5"]` 默认值**（详述见 `docs/review_gemini/04_content_query_gain_and_dual_ab.md`）：
   - `prior` 先按内容匹配过滤候选键，再在已命中内容的候选键集合内按环境对齐度 $\rho^{\text{env}}_m = \|P_\gamma k_m\|_2$ 做相对软竞争 $\exp(\beta_g (\rho^{\text{env}}_m - \rho_{\max}))$。
   - **重名（双命中）**：当前环境 $\rho^{\text{env}}=1.0$ vs 异环境 $\approx 0.78$，压制比 $>700\times$，落点误差压至 `0.148` 格（最大 `0.235` 格，读回 `100%`）；
   - **唯一跨环境沿用（单命中）**：$\rho^{\text{env}} - \rho_{\max} = 0$，缩放恒为 `1`，完整保留沿用地标的空间轮廓（`carry_max = 0.223` 格，读回 `100%`）；
   - 相比之下，`ca3_gate` 与 `ca3_pool` 因单个沿用地标的 12 个 CA3 位点各自仅有 $R=8$ 个拷贝，随机方差在跨位点竞争中引发单地标内部赢者通吃，导致沿用崩坏（`carry_max = 50.67 / 35.75` 格，`read = 0.542 / 0.917`）；`mult` 因线性增益比 $e^{m_e^2} \approx 1.28$ 残留 ~44% 异环境泄漏（`dup_mean = 1.373` 格）。
   - 超参平台宽阔（$\beta_g \in [20, 50]$ 几乎无变化），且在单环境 `v3-M4` 上与 `off` 逐任务完全一致。
2. **双环境 `random` / `reverse` 重叠下 `0.3–1.0%` 残余误差的真实机理**：
   - 在 `A_ORACLE` 中，`disjoint` 全 6 任务（含 `shared_items=2`）均达 **`288/288 = 1.0000`**，而 `random`/`reverse` 偶尔出现 `2–4 / 288` 失误（`0.986–0.997`）。
   - 逐帧 trace 证实并非跳转或控制器 bug：当路线经过共享位点外围 `d = 2` 格时，两条共享绑定键在 RLS 场边缘偶发极微小反转（$s \approx 0.54 > 0.5$ 且短暂偏向异环境物体），下一格 `d = 1` 立刻恢复 3:1 当前环境主导；这是 RLS 连续场重叠的真实物理特性。
3. **`B_CEILING` 样本均衡修正**：
   - 初次 M0 运行中 `B4` 仅抽了 `192` 条训练轨迹（`B1/B3` 为 `768` 条），导致 `B4 via_disp` 欠拟合（`0.604 / 0.740`）；按 `len(sp.me_segments)` 均衡 `B4` 样本量至 `N_tr = 3072`（`steps = 4000`）后，`B4 via_disp` 在未见 `test_same / test_cross` 上立刻达 **`0.999 / 0.986`**（`ALL PASS`）。

---

## 结果

全量 3-seed 无训练 M0 运行目录：
- 完整 7 项检查：`scratch/runs/lab/20261130-170942_v35_dual_ab_m0/report.txt`（302.5 s）
- 均衡 `B_CEILING` 复跑：`scratch/runs/lab/20261130-171705_v35_dual_ab_m0_bceil/report.txt`（62.5 s，`ALL PASS`）

### 1. S1：单环境基线核对（`PRESETS["v3.5"]`，`m_e=0.5, tau_nu=0.15`，3 seeds）
- `centres`：`RouteOracle = 432/432`，`SpaceOracle = 216/216`（`cells = 216/216`, `steps = 216/216`），`h_dev_max = 0.03103`，`r_cos_min = 0.99940`，`r_l2_max = 0.1388`；
- `stored_rls`：全满分，`h_dev_max = 1.454e-11`，`r_cos_min = 1.00000`；
- `tau_nu = 0.15` vs `0.2` 在单环境 `v3-M3`（`0.9064`）与 `v3-M4`（`0.9310`）上逐位一致；
- 单环境 `v3-M4`（3 seeds）在 `gain=off` 与 `gain=prior` 下**完全一致**：`A1=0.861, A2=1.000, A3=0.889, A5=0.792, B0=1.000, B1=0.972, B2=0.986, B3=0.931, B4=0.861`。

### 2. A_JUMP：增益调制 `content_query` 对比（3 seeds，`m_e=0.5`，`centres`）
| 模式 | `dup_mean` | `dup_max / adj_max` | `dup_read` | `sh_mean` | `carry_max` | `carry_read` | `unbound` 误动 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `off` | `13.546` | `56.317 / 6.604` | `0.458` | `0.131` | `0.223` | `1.000` | `0/48` |
| **`prior` (`beta=30`)** | **`0.148`** | **`0.235 / 0.214`** | **`1.000`** | **`0.131`** | **`0.223`** | **`1.000`** | **`0/48`** |
| `ca3_gate` | `0.162` | `0.293 / 0.265` | `1.000` | `0.131` | `50.669` | `0.542` | `0/48` |
| `ca3_pool` | `0.161` | `0.283 / 0.283` | `1.000` | `0.131` | `35.753` | `0.917` | `0/48` |
| `mult` | `1.373` | `3.052 / 3.052` | `0.958` | `0.254` | `0.258` | `1.000` | `0/48` |

### 3. A_ORACLE & A_ZEROSHOT：双环境完整阶段 A（3 seeds，`L=2,4,8,12`）
- **脚本控制器 `ContextOracle`（每格 288 局）**：
  - `gain=off`（`random`, `sh=0`）：`A1 = 0.0069`, `A3 = 0.0729`, `A5 = 0.0278`（`A2/B0/B2 = 1.0000`）；
  - `gain=prior`（`sh=0`）：`disjoint` 全 6 任务 **`1.0000`**；`random` `A1 0.9931, A2 1.0000, A3 1.0000, A5 0.9896, B0 1.0000, B2 1.0000`；`reverse` `0.9896–1.0000`；
  - `gain=prior`（`sh=2` 跨环境重名物体）：`disjoint` 全 6 任务含 `B2(this)` **`1.0000`**；`random` `A1/A2/A3/B0/B2(this) = 1.0000, A5 = 0.9931`；`reverse` `A1/A2/A5/B0 = 1.0000, A3 = 0.9861`。
- **现有 checkpoint 零样本对比（`prior`, `L=2,4,8`）**：
  - `v3-M3`：`A1=0.486, A2=0.931, A3=0.774, A5=0.514, B0=1.000, B2=0.733`；
  - `v3-M4`：`A1=0.587, A2=0.972, A3=0.740, A5=0.479, B0=0.997, B2=0.712`；
  - 阶段 II-2a Step 1（仅在 `A2/B0/B2` 微调）：`A1=0.003, A2=0.931, A3=0.469, A5=0.007, B0=1.000, B2=0.903`（仅微调子集时遗忘了 `A1/A5`）。

### 4. B_ORACLE、B_CEILING & B_ZEROSHOT：双环境阶段 B（3 seeds）
- **`B_ORACLE`（`SpaceOracle`）**：全部 12 组 `(centres, stored_rls) × (same_env, cross_env) × (B1, B3, B4)` 均达 **`384 / 384 = 1.0000`**（共 `4,608 / 4,608`），`cells` 与 `steps` 100% 精确，`centres` 下 `r_cos_min >= 0.99752`。
- **`B_CEILING`（MLP 读出上限，仅在 `train` 区域 + `train` 环境 + `same_env` 真实落点 `r` 训练，`N_tr=3072`）**：
  | 任务 & 读出 | `train_same` | `train_cross` | `test_same` | `test_cross` |
  | :--- | :---: | :---: | :---: | :---: |
  | `B1 direct` | `1.000` | `1.000` | `1.000` | `1.000` |
  | `B3 direct` | `0.978` | `0.960` | `0.984` | `0.966` |
  | `B3 via_disp` | `0.999` | `0.988` | `0.999` | `0.993` |
  | `B4 direct` | `0.993` | `0.983` | `0.999` | `0.988` |
  | `B4 via_disp` | `1.000` | `0.983` | `0.999` | `0.986` |
- **`B_ZEROSHOT`（单环境 `v3-M4` 3 seeds 零样本迁移至双环境，无任何双环境训练）**：
  | 任务 & 配对 | `mean (L=2,4,8)` | `no_short` | `L=12` | `train` | `test_env` | `test_region` | `test_env_region` |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `B1 same_env` | `0.951` | `0.951` | `0.851` | `0.963` | `0.931` | `0.972` | `0.940` |
  | `B1 cross_env` | `0.947` | `0.947` | `0.847` | `0.949` | `0.944` | `0.940` | `0.954` |
  | `B3 same_env` | `0.876` | `0.876` | `0.906` | `0.884` | `0.889` | `0.870` | `0.861` |
  | `B3 cross_env` | `0.885` | `0.885` | `0.858` | `0.889` | `0.866` | `0.884` | `0.903` |
  | `B4 same_env` | `0.843` | `0.828` | `0.781` | `0.815` | `0.852` | `0.847` | `0.856` |
  | `B4 cross_env` | `0.834` | `0.834` | `0.788` | `0.838` | `0.824` | `0.861` | `0.815` |

### 5. 1-seed 轻量双环境全 9 任务微调验证（`v3-M4` seed 0 起步，`2,000 + 500` 步退火，`batch=24`）

为验证单个 128 维 GRU 能否同时承载双环境全部 9 个任务（`A1/A2/A3/A5/B0/B2` + `B1/B3/B4 mixed`），我们按 `v1 → v2 → v3` 完成了三轮对照微调与机理定位（单次本机 4 线程耗时 ~50 分钟，峰值内存 ~3.8 GB）：

- **根因定位（单靠无训练检查发现不了的 DAgger 交互缺陷）**：
  1. **`v1`（`20261130-231311_v35_dual_9task_m4_light_s0`）**：`A2/B0/B1/B3/B4` 全部收敛至 `0.86–1.00`，但 `A1/A5` 反由零样本 `0.61/0.72` 崩塌至 `0.26/0.31`（连单环境 `A1` 都被破坏到 `0.167`，出现 `19/24` 地标连跳）。逐项消融证明：`v3.5` 的 `context="gain"`（$m_e=0.5, R=8$）导致 $d=3$ 边缘 `blank` 在 `[0.15, 0.75]` 波动，跨越硬阈值 `0.5`，引发 `ContextOracle` 频繁进入 `off=True` 并连续 20–50 步刷屏 `lab=(JUMP, anchor)`，把 GRU 训成站地标强迫连跳（即使单环境 `v3.5` 也会复现，关掉 `context="gain"` 立刻消失）。
  2. **`v2`（`20261201-015238_v35_dual_9task_m4_v2_s0`）**：引入 `walk_blank_threshold=0.15` + 截断连续 `JUMP` 刷屏后，`A1/A5 lenient` 暴涨至 `0.833 / 0.792`（单环境 `A1 lenient = 0.958`）、`A3 L2/L4 = 0.94–0.99`、`B2 = 0.83–0.94`；但暴露出两处副作用：① `walk_thr=0.15` 把起跳压到 $d=2$（`blank≈0.02`）与落点 $d=0$（`blank=0.00`）难以区分，仍存地标双跳；② 按连续 `JUMP` 计数误掩码了 `B3/B4` 正常的第 2 跳 `JUMP X → JUMP Y`。
  3. **`v3`（`20261201-120923_v35_dual_9task_m4_v3_s0`，最终方案）**：改用 `ContextOracle.off_trace`（`max_off_jump_run=0`）与 `early_trace`（`mask_early_jump=True`）精确掩码（完全不触碰 `SpaceOracle` `B1/B3/B4`），恢复标准 `blank_threshold=0.50`，并新增 `min_jump_blank=0.05` 禁止 `pending` 在地标中心（`blank < 0.05`）继续监督 `JUMP`。

- **`v3` 最终评估汇总（`step 2500`，`final_n = 24/delay`）**：
  | 任务 | `train` (L2/L4/L8/L12) | `test_env` 16–31 (L2/L4/L8/L12) | `test_env_region` (L2/L4/L8/L12) | `shared_items=2` 零样本探针 (`test_env` L2/L4/L8) |
  | :--- | :---: | :---: | :---: | :---: |
  | **`A2`** | `0.958 / 0.986 / 0.972 / 1.000` | `1.000 / 1.000 / 0.972 / 0.972` | `1.000 / 1.000 / 0.972 / 0.958` | `1.000 / 0.972 / 0.958` |
  | **`B0`** | `1.000 / 1.000 / 1.000 / 1.000` | `1.000 / 0.986 / 1.000 / 1.000` | `1.000 / 1.000 / 0.986 / 1.000` | `1.000 / 1.000 / 1.000` |
  | **`A3`** | `1.000 / 0.986 / 0.597 / 0.389` | `0.972 / 0.917 / 0.639 / 0.472` | `1.000 / 0.931 / 0.667 / 0.444` | `0.986 / 0.931 / 0.611` |
  | **`B2`** | `0.806 / 0.889 / 0.819 / 0.861` | `0.819 / 0.833 / 0.903 / 0.931` | `0.819 / 0.833 / 0.917 / 0.903` | `0.806 / 0.819 / 0.889` |
  | **`B1 same/cross`** | `0.97–0.99` / `0.96–1.00` | `0.99–1.00` / `0.98–1.00` | `0.97–1.00` / `0.96–1.00` | — |
  | **`B3 same/cross`** | `0.91–0.93` / `0.82–0.93` | `0.83–0.96` / `0.85–0.96` | `0.87–0.92` / `0.89–0.91` | — |
  | **`B4 same/cross`** | `0.82–0.96` / `0.86–0.96` | `0.86–0.89` / `0.89–0.93` | `0.88–0.94` / `0.89–0.94` | — |
  | **`A1` strict (`lenient`)** | `0.81(0.92) / 0.53(0.76) / 0.38(0.72)` | `0.65(0.81) / 0.53(0.86) / 0.35(0.60)` | `0.78(0.86) / 0.65(0.88) / 0.38(0.58)` | `0.69 / 0.58 / 0.35` |
  | **`A5` strict (`lenient`)** | `0.61(0.79) / 0.49(0.68) / 0.24(0.47)` | `0.56(0.76) / 0.47(0.69) / 0.31(0.53)` | `0.68(0.82) / 0.51(0.75) / 0.21(0.49)` | `0.65 / 0.39 / 0.36` |
  - 全部 `B1/B3/B4` 彻底恢复至 `0.86–1.00`（双未见无落差），`A2/B0/B2/A3(L2,L4)` 均达 `0.82–1.00`，单环境 `A1` 连跳率由 `v1` 的 `19/24` 压至 `4/24`；`A1/A5` 残余长序列（`L=8`）严格精度缺口主要来自本轻量验证仅 ~5,300 局/任务的预算（远小于 `v3-M3` 的 330,000 局/任务）及 `v3.5` 下部分中点 `blank < 0.4` 导致的半置信度过渡跳（后续若需在长回放上进一步冲刺 `0.95+`，可在集群加大步数/batch 或把上一步执行命令 `cmd_{t-1}` 喂回 GRU）。

### 6. 回归测试
- 全量非慢测试（`pytest -m "not slow" -q`）：**1,151 / 1,151 全通过**（17 个 `-m slow` 未选，含新增的 `test_dual_9task_train_anneal_and_eval` 与 `SpaceOracle` 无掩码验证）。

---

## 复现命令

在 `agent-lab/` 目录下执行（设置 `HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs`）：
```bash
.venv/bin/python -m pytest -m "not slow" -q
.venv/bin/python -m scripts.v35_dual_ab_m0 --config configs/v35/dual_ab_m0.json
.venv/bin/python -m scripts.v35_dual_ab_m0 --config configs/v35/dual_ab_m0.json --only B_CEILING
OMP_NUM_THREADS=4 .venv/bin/python -m scripts.v35_dual_train --config configs/v35/dual_9task_m4_light.json --seed 0 --threads 4 --tag v35_dual_9task_m4_v3
```
