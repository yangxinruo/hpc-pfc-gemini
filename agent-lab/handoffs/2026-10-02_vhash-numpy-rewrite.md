# 用 numpy 重写最小的 Vector-HaSH，并对基线做回归

- 日期 / branch / 最后一个 commit：2026-10-02 / `lab/vhash-numpy-rewrite`（指到 `lab/vhash-path-integration` 之上）/ 本 handoff 所在的 commit
- 任务和结束条件：在 `agent-lab/hpcpfc_lab/hpc/` 里用 numpy 重写最小的 Vector-HaSH（grid code、置换式路径积分、scaffold、sensory 绑定；
  1D 环和 2D 用同一套代码），用前几份 handoff 的基线数字写回归测试。路径积分的噪声这次不做。
- 对应 PLAN.md：阶段 1"搭底座"，`当前阶段` 里写的"在 agent-lab 里用 numpy 重写最小的 Vector-HaSH……用基线数字做回归测试"。

## 做了什么

- 改动的文件（都在 `agent-lab/` 下，另有 `docs/external.md`）：
  - `hpcpfc_lab/hpc/config.py`：`HPCConfig`（periods、dim、n_place、conn_prob、theta、n_iter、n_sensory、mask）和 `load_config`。
  - `hpcpfc_lab/hpc/grid.py`：`GridCode`，包括 codebook、`encode` / `decode`、CAN 纠错（模块内 argmax）。1D 和 2D 的区别只在模块维度。
  - `hpcpfc_lab/hpc/path_integration.py`：`shift(grid, g, v)` 在每个模块内做置换（`np.roll`）；`shift_matrix` 给出显式的 `W_gg`；`integrate` 沿速度序列积分。
  - `hpcpfc_lab/hpc/scaffold.py`：`random_W_pg`、`sparse_mask`、`hebbian_W_gp`、`Scaffold`（place、train_hebbian、iterate）。
  - `hpcpfc_lab/hpc/sensory.py`：`SensoryBinding`（`W_ps = P S⁺`、`W_sp = S P⁺`）、`recall_from_cue`、`recall_from_grid`。
  - `hpcpfc_lab/hpc/vhash_replay.py`：用上面这些模块重放 notebook 的实验（Fig. 2 cell 3、6；Fig. 3 cell 1、2、6、4；11Rooms cell 2–20），随机数按 notebook 的顺序抽。
  - `configs/hpc/fig23_ring1d.json`、`configs/hpc/rooms11_2d.json`。
  - `scripts/extract_vhash_reference.py`：从 `$HPC_PFC_RUNS/lab/` 的基线 dump 抽出逐 seed 的数字，写成 `tests/data/vhash_reference.json`（27 KB）。
  - `scripts/vhash_regression.py`：逐 seed 打印"我们的 vs 基线"的最大偏差，并写 run 目录（`run_meta.json`、`report.txt`、`summary.json`、`outputs_seed<s>.npz`）。
  - `tests/test_hpc_{grid,path_integration,scaffold,sensory,regression}.py`；`tests/vhash_original.py` 是 Vector-HaSH 函数的原样副本，只给测试做对照。
  - `pyproject.toml`：pytest 加 `slow` 标记，默认跳过（`addopts = "-m 'not slow'"`）。
  - `docs/external.md`："借鉴了什么"一节。
- repo 外：
  - 在本 worktree 建了 `agent-lab/.venv`（按 `requirements.lock`，没有新包）。
  - 删掉了本 worktree 的 `config.worktree` 里的 `core.hooksPath`，它指向不存在的 `agent-lab/tools/hooks`，导致 pre-commit hook 不运行。
    这和 `2026-10-02_vhash-baseline.md` 记录的是同一个问题。删掉后继承主配置的 `tools/hooks`，hook 会运行。
  - branch 从自动生成的 `claude/vector-hash-numpy-rewrite-b1b114`（基于 main，没有自己的 commit）reset 到 `lab/vhash-path-integration`，并改名。用户已同意。
- 和用户确认过的选择：
  - 指向 `lab/vhash-path-integration` 的 branch 方案。
  - `W_pg` 的 mask 原样复现 Vector-HaSH 的"有放回地剪枝"（`mask="vhash"`，见"解释"）。暂不实现严格按概率 c 连接的变体。
  - 1D 回归用周期 (9, 16, 25)。T0 用什么周期之后再定。
  - 代码沿用 Vector-HaSH 的权重名（`W_pg`、`W_gp`、`W_ps`、`W_sp`），在 docstring 里写明对应 PLAN 的 A、B、E、D。
- 我做的其他选择：
  - 数组约定为细胞在第 0 轴、样本在第 1 轴；去掉了 notebook 的 `nruns` 轴（基线都是 `nruns = 1`）。
  - `GridCode` 要求周期两两互素，否则报错（不互素时状态会重复）。
  - CAN 的平局取下标最小的那个，和 `gridCAN_2d` 的 `np.argmax` 相同。
  - 11Rooms 的回放用**真实动作**代替 MLP 的预测。基线里 MLP 的训练正确率都是 1.0，所以两者给出的动作相同。MLP 属于"谁来给出速度"，以后是 PFC 的位置，不属于 HPC 底座。
  - 重放只支持基线用的 `pflip = 0`（其他值会报错）。
  - 没有重放的部分：Hopfield 基线、Fig. 3 的新奇检测（cell 5）、Fig. 2 的打乱 / 随机稀疏 p 变体、11Rooms 的 cell 22 以后。

## 结果

**测试**：默认 77 个通过（9 秒）；`-m slow` 的 7 个通过（5 分 22 秒）。

**第一层：同一条随机数流，逐 seed 对照**（seed 0、1、2，`np.random.RandomState(seed)`）

| 实验 | 结果 |
|---|---|
| Fig. 2 容量（Np 25 / 350，Niter 2，36 个 Npatts） | `num_correct`（训练过的位置和全部 3600 个位置）**完全相同**；容量 1 / 3600 相同；`err_gcpc` 最大偏差 5.6e-17 |
| Fig. 2 泛化 | 和容量部分用同一条随机数流，同一次计算得到，不动点数完全相同 |
| Fig. 2 scaffold 吸引域（100 次 × 21 个噪声） | p(correct) 曲线**完全相同**（偏差 0）；零噪声下不是不动点的位置相同：seed 0 为 863、3599；seed 1 为 357、933、978、1221、2130；seed 2 为 1123 |
| Fig. 3 cue 回忆（Npatts 1–3401） | s 的错误 bit 比例**完全相同**（偏差 0）；place 误差最大偏差 7e-18，包括 seed 1 在 1801 和 2401 处的两次跳变（0.027126、0.038577） |
| Fig. 3 cue 吸引域（Npatts 600，翻转 0–50%） | 最大偏差 2.2e-16 |
| 11Rooms 路径积分回放（2D，λ = 3,4,5,7） | g 误差 0、s 误差 0、p 误差约 4e-18（基线约 3–5e-18），解码出的路线等于真实路线 |

**第二层：新的随机数流**（`np.random.default_rng`；下面是试跑的 seed 1000–1002，慢测试里用的是 seed 2026，同样通过）

- 容量 1 / 3600；Np = 350、k ≥ 501 时，3600 个位置中不是不动点的有 0–7 个（基线 0–10）。
- scaffold 吸引域在噪声 1.0 / 2.0 / 3.0 时为 0.993–0.998 / 0.85–0.89 / 0.53–0.57（基线 0.984–0.994 / 0.83–0.86 / 0.52–0.54）。
- s 错误比例在 601 / 3401 时为 0.079–0.080 / 0.358（和基线相同）。
- cue 吸引域：3 个新流 seed 最初看起来比基线略高（翻转 30% 时约 0.71，基线 0.65–0.70）。
  又各跑了 8 个 `RandomState` seed（3–10）和 8 个 `Generator` seed（0–7），两种流的分布相同：翻转 20% 时都在 0.91–0.97，30% 时在 0.61–0.72。
  所以那点差别是 seed 之间的波动（主要来自 `W_pg` 和 item 的抽样），不是流的类型造成的。慢测试的带宽按这个分布定。

**运行时间**（M4 Pro）：每个 seed 的 Fig. 2 全部约 38 s，Fig. 3 全部约 45–62 s，11Rooms 0.2 s。

**run 目录**：`~/Dev/runs/hpc_pfc/lab/20261002-164353_vhash_numpy_regression`（commit `1a440cb`，`dirty = false`，seed 0、1、2，约 4 分钟）。
`report.txt` 是上面第一层的完整对照表，`summary.json` 里 `all_match = true`。
起初读 `paths.py` 被权限分类器拦了（理由是 "Security Weaken"），我没有绕过；用户同意之后才读，补上了写 run 目录的部分。

## 解释（agent 的看法，需要用户判断）

- **构造使然 vs 发现**：这次的结论只是"重写的代码和原代码算的是同一个东西"，没有新的科学结果。数字本身的解释（伪逆使 Npatts ≤ Np 时精确、置换使路径积分零误差等）见前几份 handoff。
- **为什么能逐 seed 对上**：numpy 2 的 `RandomState` 仍然产生旧的 MT19937 序列。我核对过：`randint`、`uniform` 和 numpy 1.26 完全相同；
  `randn` 约 14% 的值在 1e-14 量级上不同（可能是 libm 的差别），但 `sign(randn)` 完全相同、消耗的随机数个数也相同。
  阈值和 argmax 离这种量级的扰动足够远，所以离散量完全相同，连续量只差舍入误差。
- **Fig. 2–3 就是 1D 环**：`gen_gbook([9,16,25])` 按 x mod 9、16、25 编码，相邻的 x 在每个模块里都只差一格，所以它就是周期 9、16、25 的 1D 环。
  之前 handoff 说"没有空间相邻关系"，是把模块读成 3×3、4×4、5×5 的 2D 网格。两种读法下状态集合相同（测试 `test_ring_and_torus_with_squared_periods_have_same_states`），
  scaffold 和回忆的数字两者都适用，区别只在路径积分怎么走。
- **`W_pg` 的实际连接概率不是 c**：剪枝的位置是有放回地抽的，保留的比例约为 `exp(−(1−c))`。Fig. 2–3 名义 0.6、实际约 0.67；11Rooms 名义 0.1、实际约 0.41。
  这次按用户的决定原样复现（测试 `test_mask_keeps_exp_minus_pruned_fraction` 记录了这个事实）。
  如果之后改成严格按概率 c 连接，place 层的稀疏度会变，基线数字就不再适用。
- **建议更新的结论 / 决策**（用户已确认，同日在本 branch 上更新了下面三处文档）：
  - `docs/PLAN.md` 的"当前阶段"：numpy 重写和回归已完成，下一步是 T0 式的不训练检查。
  - `docs/decisions.md` 可以记下今天确认的两条："`W_pg` 的 mask 先原样复现"和"1D 回归用周期 (9,16,25)"。
  - `agent-lab/AGENTS.md`：结构里的 `hpc/` 已经建了；"环境"一节可以加上 `pytest -m slow`。

## 复现

```bash
cd agent-lab
.venv/bin/python -m pytest                          # 快测试（约 10 s）
.venv/bin/python -m pytest -m slow                  # 完整回归（约 5–7 分钟）
.venv/bin/python -m scripts.vhash_regression        # 逐 seed 对照表 + run 目录（约 4 分钟）
.venv/bin/python -m scripts.extract_vhash_reference # 重新生成 fixture（需要 $HPC_PFC_RUNS 里的基线 run）
```

run 目录：`~/Dev/runs/hpc_pfc/lab/20261002-164353_vhash_numpy_regression`。

## 建议的下一步

1. **T0 式的不训练检查**：把路径积分和 cue 回忆接成一个流程（1D 环上走一圈、每个位置绑定一个 item；位置 → item、item → 位置），先 1D 后 2D。
   需要先定 T0 的 1D 周期和 Np（Npatts ≤ Np 时读出按构造精确，建议同时扫 Npatts / Np）。
2. **CA1 比较层**：需要先和用户定路径积分的噪声模型（PLAN 的"待定的设计选择"）。
3. 合并：用户同意后，把 `lab/vhash-baseline` → `lab/agent-lab-setup` → `lab/vhash-grid-place-tuning` → `lab/vhash-path-integration` → `lab/vhash-numpy-rewrite`
   以 fast-forward 合进了本地 `main`（它们是一条线性的历史）。push 和删除 branch / worktree 由用户决定。合并后，主目录要建自己的 `agent-lab/.venv`。
