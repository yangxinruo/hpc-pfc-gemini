# Vector-HaSH：原样跑通 11Rooms 的路径积分部分

- 日期 / branch / 最后一个 commit：2026-10-02 / `lab/vhash-path-integration`（从 `lab/vhash-grid-place-tuning` 分出）/ 本 handoff 所在的 commit
- 任务和结束条件：在 vector_hash 的 venv 里装 scikit-learn，原样跑通 `11Rooms_11Maps_Fig_4.ipynb` 的路径积分部分，记下结果，写 handoff。
- 对应 PLAN.md：阶段 1"原样跑通 Vector-HaSH，复现路径积分与 cue 回忆"中的**路径积分**。

## 做了什么

- repo 外：在 `~/Dev/external/vector_hash/.venv` 里装了 `scikit-learn` 1.6.1（Python 3.9 能用的最后一版；连带 joblib 1.5.3、threadpoolctl 3.7.0）。
- `agent-lab/configs/vhash_baseline/11rooms_path_integration.json`：按文档顺序跑 cell 0–21（跳过 markdown），不改任何 cell。
  cell 9（随机摆放房间）和 cell 10（固定摆放）都会执行，cell 10 覆盖 cell 9。
  作者自己的执行顺序里，路径积分那几个 cell 是在 cell 10 之前跑的（用的是随机摆放的房间 0），所以房间 0 的位置和作者的图不同；
  路径积分本身和房间位置无关。cell 22–65（六边形作图、Fig. 4 的重映射统计）没跑。
- `agent-lab/scripts/external/run_external_notebook.py`：
  - 运行前后比较 clone 里的未跟踪文件，把 notebook 写进 clone 的文件挪到 run 目录的 `notebook_outputs/`。
    起因：上一个任务里 `Grid_place_tuning` 的 cell 19 用 `plt.savefig` 在 clone 里留下了一个 PDF。
    这个 PDF 已经挪到 `20261002-043955_vhash_grid_place_tuning_seed2/notebook_outputs/`，并在那个 run 的 `run_meta.json` 里注明；clone 现在只多了 `.venv/`。
  - `dump_after` 可以存表达式的值（例如 `model.score(X, y)`），不只是变量。
- `agent-lab/scripts/external/summarize_vhash_baseline.py`：加了这一节。
- `docs/external.md`：scikit-learn、运行情况、notebook 往 clone 里写文件的坑。

## 这一段 notebook 做了什么（事实）

1. 2D scaffold：λ = [3,4,5,7]（Ng = 99），420 × 420 个位置，Np = 342，`W_pg` 稀疏随机（c = 0.1），place = ReLU(W_pg g − 2.0)。
   cell 4 用 Hebbian 训练了 `W_gp`，但路径积分这一段**没有用到它**（也没有 CAN 纠错）。
2. 一条 100 步的蛇形路线，覆盖一个 10 × 10 的房间（房间 0）；每个位置绑定一个随机 ±1 的 sensory 模式（Ns = 100），`W_sp` 用伪逆。
3. 训练 sklearn 的 `MLPClassifier`（一层 250 个 ReLU），输入是 place 状态，输出是下一步动作（6 种方向，最后一步是"停"）。
4. 回放：从起点的 grid 状态出发，每一步算 p = ReLU(W_pg g − θ)、s = sign(W_sp p)，用 MLP 从 p 预测动作，
   再做 `g ← W_gg g`。`W_gg`（`path_integration_Wgg_2d`）是每个模块内的**置换矩阵**，把 one-hot 的 grid 状态精确平移一格。

## 结果

汇总：`~/Dev/runs/hpc_pfc/lab/20261002-141102_vhash_baseline_summary/summary.md`。

| seed | MLP 训练正确率 | MLP 迭代次数 | g 最大误差 | p 最大误差 | s 最大误差 | 解码出的位置在真实路线上的比例 |
|---|---|---|---|---|---|---|
| 0 | 1.000 | 140 | 0 | 4.5e-18 | 0 | 1.00 |
| 1 | 1.000 | 132 | 0 | 3.3e-18 | 0 | 1.00 |
| 2 | 1.000 | 147 | 0 | 3.3e-18 | 0 | 1.00 |

- 和作者存在 notebook 里的输出一致（正确率 1.0；g 误差 0，p 误差约 4e-18，s 误差 0）。
- 每个 seed 十几秒。同一个 seed 跑两次，dump 逐位相同。
- run 目录：`20261002-140949_…_seed0`、`20261002-141028_…_seed1`、`20261002-141037_…_seed2`（`vhash_11rooms_path_integration`），都是干净的 commit。
  另有两个 `_superseded` 目录：第一次跑 seed 1、2 时汇总脚本有未提交的修改（实际上只有 seed 2 被记成 dirty），在干净的 commit 上重跑过，结果相同。

## 解释（agent 的看法，需要用户判断）

- **这些"零误差"都是构造使然，不是发现**：
  - g 误差为 0：路径积分是对 one-hot grid 状态做置换，平移是精确的；没有速度噪声，也没有漂移。
  - p 误差为 0：p 是 g 的确定函数。
  - s 误差为 0：只存了 100 个模式，少于 Np = 342，伪逆的读出是精确的（同 Fig. 3 的分析）。
  - MLP 正确率 1.0：它是在自己的训练路线上评估的，100 个不同的 place 状态各对应一个动作，相当于记住一张表。没有测泛化。
- **对 PLAN 的含义**：
  - Vector-HaSH 自带的路径积分没有误差来源，所以"路径积分误差"在它这里没有可比的基线。
  - PLAN 里 CA1 比较层的 sanity check 需要"path integration 加噪声后误差随漂移增大"。**噪声怎么加，是一个需要用户决定的建模选择**。几种可能：
    - 速度 / 动作带噪声（偶尔走错一步）；
    - 在 grid 状态上加连续噪声，再用 CAN（module-wise argmax）纠错；
    - 用连续相位的 grid code 代替 one-hot。

    这会影响 CA1 误差 e 的意义。
  - 论文 markdown 说 Fig. 4 本身是"直接给速度"做路径积分；这里额外用 MLP 学了动作序列，对应 Fig. 5 的序列学习。
    PLAN 里 PFC 给出"想象速度"的位置，正是这个 MLP 所在的位置。

## 建议的下一步

1. 在 `hpcpfc_lab` 里重写最小的 Vector-HaSH（2D grid code、`W_gg` 路径积分、scaffold、sensory 绑定），
   用这几次的数字做回归测试（Fig. 2–3 的容量、吸引域、cue 回忆；这里的零误差回放）。
2. 和用户讨论路径积分的噪声模型，再做 CA1 比较层的 sanity check。
3. 可选：跑 11Rooms 的其余部分（Fig. 4 的重映射统计；注意 cell 46、60 用了不带 seed 的 `np.random.default_rng()`，结果不可复现）。
4. 合并顺序：`lab/vhash-baseline` → `lab/agent-lab-setup` → `lab/vhash-grid-place-tuning` → `lab/vhash-path-integration`。

## 复现

```bash
cd agent-lab
PY=~/Dev/external/vector_hash/.venv/bin/python
for s in 0 1 2; do $PY scripts/external/run_external_notebook.py --config configs/vhash_baseline/11rooms_path_integration.json --seed $s; done
$PY scripts/external/summarize_vhash_baseline.py <上面 3 个 run 目录>
```
