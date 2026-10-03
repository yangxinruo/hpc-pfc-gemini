# T0 式的不训练检查：路径积分 + cue 回忆接成一个流程（1D、2D）

- 日期 / branch / 最后一个 commit：2026-10-02 / `lab/t0-walk-recall`（从 `main` 的 `97615e1` 分出）/ 本 handoff 所在的 commit
- 任务和结束条件：用 `hpcpfc_lab/hpc/` 把路径积分和 cue 回忆接成一个流程：沿路线走一遍，每个位置绑定一个 item，然后从两个方向查询（位置 → item、item → 位置）。先 1D 后 2D；不训练，不加路径积分噪声。
  结束条件：A 类标准（构造上必须精确）和 B 类标准（基线范围）在 1D、2D 上都通过，并把结果和解释交给用户。
- 对应 PLAN.md：阶段 1"搭底座"的下一步，"T0 式的不训练检查"；任务表里的 T0（只检查 HPC 底座，不含接口条件）。

## 做了什么

- 改动的文件（都在 `agent-lab/` 下）：
  - `hpcpfc_lab/hpc/routes.py`：`Box`（1D 的一段 / 2D 的方形房间，嵌在 grid 范围里）、`track_1d`、`snake_2d`（和 11Rooms 的蛇形路线相同）、`velocities` / `positions_from_velocities`、`random_walk`（只走单位步、不出房间）。
  - `hpcpfc_lab/hpc/episode.py`：`EpisodeMemory.encode_walk`：从起点做路径积分，把 item 绑定到**路径积分得到的** place 状态（伪逆）。
    查询：`predict_items`（位置 → item）、`recall`（item → 位置，经过 scaffold）、`recall_without_scaffold`（对照）、`walk_from_recall`（回忆出位置后走 v 步再读出）、`nearest_item`。
    另有 `scaffold_fixed_points`、`ring_distance`。
  - `hpcpfc_lab/hpc/t0_check.py`：`T0Params`、`T0Criteria`、`load_t0_config`、`run_t0`（一个 seed 的全部扫描）、`evaluate`（A / B 标准）。
  - `hpcpfc_lab/hpc/__init__.py`：docstring 加上新模块。
  - `configs/t0/ring1d.json`、`configs/t0/torus2d.json`。
  - `scripts/t0_walk_recall.py`（跑 + 打印 + 写 run 目录）、`scripts/plot_t0_walk_recall.py`（只读 `summary.json` 画图）。
  - `tests/test_hpc_routes.py`、`tests/test_hpc_episode.py`、`tests/test_t0_check.py`（53 个快测试）。
  - 现有的 `hpc/` 模块（grid、path_integration、scaffold、sensory、vhash_replay）**没有改**。
- repo 外：
  - 在本 worktree 建了 `agent-lab/.venv`（按 `requirements.lock`，没有新包）。
  - branch 从 `claude/phase1-path-integral-cue-recall-42475a` 改名为 `lab/t0-walk-recall`（用户同意）。
  - **没能修好 hooksPath**：本 worktree 的 `config.worktree` 里有 `core.hooksPath = /Users/yangxinruo/Dev/projects/hpc_pfc/agent-lab/tools/hooks`（不存在），pre-commit hook 因此不会自动运行。
    我想删掉这一行（用户同意了），但被权限分类器拦下（理由 "Logging/Audit Tampering"），我没有绕过。
    作为替代，每次 commit 前我都手动运行了 `tools/hooks/pre-commit`，全部通过。
    **之后用户自己执行了 `git config --worktree --unset core.hooksPath`**，现在继承主配置的 `tools/hooks`；本 handoff 的最后一次 commit 由 hook 自动检查。
    原因：主配置里是相对路径 `tools/hooks`（正确）；session 从 `agent-lab/` 启动、自动建 worktree 时，有东西把它按 `agent-lab/` 解析成绝对路径写进了 `config.worktree`。这是第三次遇到。
- 和用户确认过的选择：
  - 周期和 Np：沿用 Fig. 2–3 的 scaffold。1D 周期 (9, 16, 25)，2D 周期 (3, 4, 5)，两者的 grid 状态集合相同；Np = 400，c = 0.6，θ = 0.5，Ns = 3600，n_iter = 1。
  - 环境 = grid 范围里的一段（1D）/一个房间（2D）。scaffold 固定，扫环境大小 L：1D 取 100、200、400、600、1000、3600；2D 取边长 10、14、20、24、32、60。
  - T0 的代码先放在 agent-lab，不放 `shared/`；aliasing 推迟；不加路径积分噪声。
- 我做的其他选择：
  - `W_gp` 用整个 grid 范围的全部位置做 Hebbian（同 Fig. 3：scaffold 事先建好，与环境无关）。
  - item 按 grid 位置一次抽好（每个位置一个，flat 顺序）。所以不同大小的环境是嵌套的，共用同样的 item。1D 从 x = 0 开始的一段就是 Fig. 3 的"前 L 个模式"。
  - 随机数顺序：`W_pg` 和它的 mask → item → 每个环境的随机游走和带噪 cue。1D 和 2D 用同一个 seed 时，`W_pg` 完全相同。seed 用 `np.random.default_rng(0, 1, 2)`。
  - "不动点"按 grid 定义：`CAN(W_gp ReLU(W_pg g − θ)) = g`。n_iter = 1 时，干净 cue 回忆错的位置**恰好**就是非不动点（A3 检查的是相等，不只是包含）。
  - A4 的条件比计划里写的更窄：只要求**起点**是不动点。终点的读出不经过 scaffold，所以不需要终点也是不动点。
  - 带噪 cue 的做法同 Vector-HaSH：`s̃ = s · sign(u − f)`，u 服从 [0, 1] 上的均匀分布。每个 item、每个 f 抽 20 次。
  - "nearest item"（离读出最近的已存 item 是否正确）是一个**理想解码器**：它需要访问所有已存的 item，**不是模型的一部分**，只用来回答"信息还在不在"。
  - B 类标准的范围只写进 1D 的 config（基线只适用于 1D）。2D 和 1D 直接比较。
  - 为了回答"错到哪里"，中途加了几个指标（带噪 cue 错误的距离、是否落在环境里、错了几个模块；walk 查询的 nearest-item 正确率），每次都 commit 后重跑。
    前两次 1D run 被取代，目录名加了 `_superseded`，数字和最终 run 相同，只是指标更少。

## 结果

run 目录（都在 `~/Dev/runs/hpc_pfc/lab/`，commit `f3835cb`，`dirty = false`，seed 0、1、2，每个 seed 约 17 s）：
- 1D：`20261002-175037_t0_walk_recall_ring1d`（`report.txt` 是完整表格；图在 `figures/`，由 `0216905` 的画图脚本生成，1D 和 2D 画在一起）
- 2D：`20261002-175152_t0_walk_recall_torus2d`
- 被取代的：`20261002-174704_…_ring1d_superseded`、`20261002-174902_…_ring1d_superseded`

**测试**：快测试 130 个通过（约 11 s）；`-m slow` 的 7 个回归通过（6 分钟），现有模块的行为没有变。

**标准**：A1–A4、B1–B3（1D）、B2（2D）在 3 个 seed 上**全部通过**。

**位置 → item 和 item → 位置（干净 cue）**（3 个 seed 的均值；整数列出每个 seed 的值）

| L / Np | 0.25 | 0.5 | 1 | 1.5 | 2.5 | 9 |
|---|---|---|---|---|---|---|
| 1D：L | 100 | 200 | 400 | 600 | 1000 | 3600 |
| place 矩阵的秩 | 100 | 200 | 400 | 400 | 400 | 400 |
| 最小奇异值 | 3.49 | 1.87 | **0.009** | 0.96 | 1.95 | 4.57 |
| 位置 → item 错误 bit 比例 | 0 | 0 | 0 | 0.079 | 0.208 | 0.362 |
| 位置 → item 的 nearest item 正确率 | 1 | 1 | 1 | 1 | 1 | 1 |
| item → 位置 错的个数（= 非不动点个数） | 0 | 0 | 0 | 0 | 1/0/0 | 1/1/0 |
| 2D：L | 100 | 196 | 400 | 576 | 1024 | 3600 |
| 2D：位置 → item 错误 bit 比例 | 0 | 0 | 0 | 0.067 | 0.212 | 0.362 |
| 2D：item → 位置 错的个数 | 0 | 0 | 0 | 0 | 1/0/0 | 1/1/0 |

- 整个 grid 范围（3600 个位置）的非不动点：1D 和 2D 都是 1/1/0（scaffold 相同，按构造应当相同）。
- 沿新的随机游走读出（walk_exact）和沿编码路线读出逐位相同；走满一圈回到起点。
- item → 走 v 步 → item：L ≤ Np 时全部正确（1D：v = 1、10、−10；2D：(1,0)、(0,1)、(3,−2)）。L > Np 时没有一个是逐位正确的（因为读出本身有错误 bit），但 nearest item 正确率 ≥ 0.9996。
- **对照：只改 Ns**（L = 400 = Np；Ns 从 3600 改成 200，用同样的 item 只取前 200 位）：位置 → item 仍然一位不差；item → 位置从 1 降到 0.707（1D）/ 0.708（2D）；`ReLU(W_ps s)` 和真 place 状态的最大偏差从 4e-14 变成约 4。

**带噪 cue**（完整模型 vs 去掉 scaffold 的对照；1D，2D 的数字几乎相同）

| L | 翻转比例 | 完整模型：输出 = 干净 cue 的输出 | 完整模型：位置正确 | 完整模型：nearest item | 无 scaffold：输出 = 干净 cue 的输出 | 无 scaffold：nearest item |
|---|---|---|---|---|---|---|
| 200 | 0.1 | 0.9998 | 0.9998 | 0.9998 | 0.996 | 1 |
| 200 | 0.2 | 0.998 | 0.998 | 0.999 | 0.19 | 1 |
| 200 | 0.3 | 0.972 | 0.972 | 0.984 | 0 | 1 |
| 200 | 0.4 | 0.566 | 0.566 | 0.718 | 0 | 1 |
| 600 | 0.2 | 0.956 | 0.956 | 0.963 | 0 | 1 |
| 600 | 0.3 | 0.689 | 0.689 | 0.743 | 0 | 0.9999 |
| 600 | 0.4 | 0.118 | 0.118 | 0.178 | 0 | 0.846 |

- L = 600 时，无 scaffold 的输出在任何翻转比例下都不等于干净 cue 的输出，因为 L > Np，读出本身就有错误 bit。

**带噪 cue 时，错误的回忆错到哪里**（完整模型）

- 翻转比例 ≤ 0.3 时，85–100% 的错误**只错一个 grid 模块**（1D 和 2D 一样）；翻转 0.4 时，这个比例降到 0.38–0.79。
- 和真实位置的距离：1D 的中位数约 900，2D（L1 距离）约 30，正好等于在环 / 环面上均匀随机取一个位置时的期望值。
  距离 ≤ 2 的比例约为 0。
- 落在环境里的比例低于随机水平：L = 600 时是 0.09–0.15（随机水平 0.17）；L = 200 时是 0–0.018（随机水平 0.056）。

## 解释（agent 的看法，需要用户判断）

- **构造使然（不是发现）**：
  - A1–A4 全部按构造成立：路径积分是精确的置换；L ≤ Np 时 place 矩阵列满秩，所以 `W_sp P = S`；L ≤ Ns 时 `W_ps S = P`。
    这次真正检查的是**接口**：流程用的是路径积分走出来的 g，而不是 codebook；1D / 2D 的下标约定；绕回边界；路线和速度的往返转换。测试里有逐位的交叉检查。
  - **两个方向受不同的量限制**，这也是构造决定的：位置 → item 受 Np 限制（`W_sp` 的伪逆）；item → 位置受 Ns（`W_ps` 的伪逆）和 scaffold 的不动点限制，**不受 Np 限制**。
    数值上确认了：L = 3600 时 item → 位置只错了非不动点；只改 Ns 的对照则正好相反。
  - **只错一个模块 ⇒ 错到很远**是 CRT 决定的。1D 里错了周期 9 的模块，位置就差 400 的倍数；周期 16 → 225 的倍数；周期 25 → 144 的倍数。所以单模块错误最近也差 144，永远不是局部的。
    2D (3,4,5) 的对应位移是每个轴 20、15、12 的倍数。"落在环境里的比例低于随机水平"也应当来自这个结构（小环境放不下这些位移）。
  - 2D 和 1D 的数字只在"环境里包含哪些 grid 状态"上有差别，几何本身不起作用。这在路径积分精确时是预期的：几何的作用要等加了噪声或到了 T1 的捷径才会出现。
- **对之后的含义（推测）**：
  - **L = Np 时读出很脆**：place 矩阵满秩但最小奇异值约 0.006–0.009，`W_sp` 的范数会很大。现在读出精确，只是因为路径积分没有误差。
    加噪声做 CA1 比较层时，建议环境大小留在 L/Np ≤ 0.5（最小奇异值约 1.9），否则 CA1 的误差 e 会被病态的读出放大，和"漂移"混在一起。
  - **scaffold 的作用是"把输出钉到某个存过的模式上"，不是"更好地认出 item"**：
    - 翻转 20% 时，scaffold 让输出完全等于干净 cue 的输出（0.998 对 0.19）。
    - 但如果允许用一个能访问全部已存 item 的理想解码器（nearest item），去掉 scaffold 的线性通路反而更稳：L = 600、翻转 40% 时是 0.85 对 0.18。
    - 一旦 scaffold 钉错，就钉到一个错了一个模块、空间上很远的状态。这个状态的 place 输入和真位置共享 2/3 的模块，所以读出仍和正确的 item 有些相关：这解释了 nearest 比位置正确率略高（0.74 对 0.69）。
    - 和阶段 2 的关系：nearest item 相当于 I-query 式的内容寻址。PFC 经低秩投影给出的 s̃ 会是带噪的，scaffold 通路在噪声大时可能不如内容寻址。比较 I-command 和 I-query 时，要看 cue 噪声落在哪个区间。
  - **带噪 cue 的鲁棒性随 L 下降**（翻转 30% 时 L = 200 为 0.97，L = 600 为 0.69），虽然干净 cue 的 item → 位置不受 L 影响。我的推测：L 越大，`W_ps = P S⁺` 把越多的噪声投影进 item 张成的子空间。
    这次只扫了 L，没有把"L 相对 Np"和"L 相对 Ns"分开，**没有验证**。
- **建议更新的结论 / 决策**（由用户确认）：
  - `docs/PLAN.md` 的"当前阶段"：T0 式的不训练检查（只检查 HPC 底座）在 1D、2D 上通过，见本 handoff；下一步是 aliasing 的记录，或者先定路径积分的噪声模型（CA1）。
    "待定的设计选择"里"T0 用的 grid 周期和 Np"可以划掉。
  - `docs/decisions.md` 可以记下今天确认的几条：
    - T0 沿用 Fig. 2–3 的 scaffold（1D (9,16,25) / 2D (3,4,5)，Np = 400，Ns = 3600），环境是 grid 范围里的一段 / 一个房间，扫 L；
    - T0 的代码在探索阶段先放 agent-lab，接入接口条件时再进 `shared/`；
    - aliasing 推迟到下一个小任务。

## 复现

```bash
cd agent-lab
.venv/bin/python -m pytest                                                   # 快测试（约 11 s）
.venv/bin/python -m pytest -m slow                                           # 回归（约 6 分钟）
.venv/bin/python -m scripts.t0_walk_recall --config configs/t0/ring1d.json   # 约 1 分钟
.venv/bin/python -m scripts.t0_walk_recall --config configs/t0/torus2d.json  # 约 1 分钟
.venv/bin/python -m scripts.plot_t0_walk_recall --run-dirs <1D run 目录> <2D run 目录>
```

run 目录：`~/Dev/runs/hpc_pfc/lab/20261002-175037_t0_walk_recall_ring1d`、`~/Dev/runs/hpc_pfc/lab/20261002-175152_t0_walk_recall_torus2d`。

## 建议的下一步

1. hooksPath 已由用户修好（见"做了什么"）。长期的办法：session 从 repo 根目录启动；
   或者查清楚是哪一步把相对路径按 `agent-lab/` 解析成了绝对路径（三个 worktree 都遇到了）。
2. **aliasing**（PLAN 里要求阶段 1 记录）：同一个 item 绑定到多个位置时，`ReLU(W_ps s)` 是几个 place 状态的混合，看 scaffold 纠错落到哪里。可以直接在 `EpisodeMemory` 上做：item 允许重复，位置不允许重复。
3. **路径积分的噪声模型**（需要用户先定），然后做 CA1 比较层。建议环境大小取 L/Np ≤ 0.5（见"解释"）。
4. 可选：把带噪 cue 的鲁棒性在 Np 和 Ns 两个方向上分开扫（固定 L，只改 Ns；或者只改 Np），验证上面的推测。
5. 合并：本 branch 基于 `main` 的 `97615e1`，可以 fast-forward 合进 `main`。合并、push、删除 branch / worktree 由用户决定。
