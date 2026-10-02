# Vector-HaSH：原样跑通 Grid_place_tuning（Fig. 1 / 4 / 6）

- 日期 / branch / 最后一个 commit：2026-10-02 / `lab/vhash-grid-place-tuning`（从 `lab/agent-lab-setup` 分出）/ 本 handoff 所在的 commit
- 任务和结束条件：用户提议"从相对简单直观的开始"，原样跑通 `Grid_place_tuning_curves_and_additional_expts_Fig1_4_6.ipynb`，记下结果，写 handoff。
- 对应 PLAN.md：阶段 1"原样跑通 Vector-HaSH（先 1D 后 2D）"中的 2D 部分。**这个 notebook 不含路径积分**（见下）。

## 做了什么

- `agent-lab/configs/vhash_baseline/grid_place_tuning.json`：按文档顺序执行全部 28 个代码 cell，不改任何 cell；
  在 cell 2、3、6、22、23 后存下参数和 Fig. 6 的统计量；`OPENBLAS_NUM_THREADS=4`（同上一个任务）。
- `agent-lab/scripts/external/summarize_vhash_baseline.py`：加了这个 notebook 的一节（共激活比例 vs 打乱对照）。
- `docs/external.md`：记录这个 notebook 的情况、`np.product` 的问题，以及路径积分实际在哪些 notebook 里。
- seed 0、1、2 各跑一次（notebook 不设 seed，开头注入，同上一个任务）。

## 这个 notebook 是什么、不是什么（事实）

- **用到的只有前馈的 grid → place**：`gen_gbook_2d` 生成真正的 2D grid code（λ = [3,4,5,7]，Ng = 99，420 × 420 个位置），
  `W_pg` 是稀疏随机矩阵（连接概率 0.1），place = ReLU(W_pg g − 2.75)。
  `train_gcpc`、`path_integration_Wgg_2d`、`module_wise_NN_2d` 只出现在 import 里，没有被调用；没有 place → grid、CAN 纠错、sensory、回忆。
- **没有路径积分**：cell 6 里的随机游走轨迹，grid 状态是按真实位置直接查 codebook（`gbook_loc = path_loc`；
  本来让它偏移的循环写成了 `for t in []`）。
- 内容（都是图，存在各 run 的 `figures/` 下）：
  - cell 6、7、29：grid cell 在 10 × 10 六边形房间里的调谐曲线（Fig. 1）。
  - cell 9、10：420 × 420 grid 空间里随机取的 9 个"房间"，及其中的场。
  - cell 15、19：两个 grid cell / 两个 place cell 在两个房间里的调谐曲线和互相关（Fig. 4）。
    grid cell 的格局在房间之间整体平移、互相关形状不变；place cell 重映射（场的位置和有无都变了）。
  - cell 21–24：Fig. 6 的统计量（下面的数字）。

## 结果

汇总：`~/Dev/runs/hpc_pfc/lab/20261002-044234_vhash_baseline_summary/summary.md`。

**grid–place 共激活（Fig. 6）**：在两个 10 × 10 房间里都有峰值（≥ 0.2）的 place cell，与每个 grid cell 配对，
统计"grid cell 在 place cell 的峰值位置上，两个房间都放电"的比例；对照是把 place 场打乱 100 次。

| seed | 真实比例 | 打乱对照（均值 ± 标准差） | 打乱 ≥ 真实的比例 |
|---|---|---|---|
| 0 | 0.0110 | 0.0024 ± 0.0003 | 0 / 100 |
| 1 | 0.0108 | 0.0024 ± 0.0003 | 0 / 100 |
| 2 | 0.0101 | 0.0024 ± 0.0003 | 0 / 100 |

- 作者存在 notebook 里的输出是 0.0114，一致。图和作者的图在定性上一致。
- 运行：每个 seed 约 2.5 分钟（打乱那一步 127 s，作者那边 7.5 分钟），kernel 内存约 4.6 GB。
- run 目录：`20261002-043643_…_seed0`、`20261002-043718_…_seed1`、`20261002-043955_…_seed2`（`vhash_grid_place_tuning`），都是干净的 commit。

## 解释（agent 的看法，需要用户判断）

- **共激活高于对照，很大程度上是构造使然**（推测）：place cell 就是 grid cell 的稀疏随机投影加阈值，
  它的峰值自然落在它的输入 grid cell 都在放电的位置。所以打乱 place 场的对照说明的是"place 场和 grid 输入有关"，
  不是一个独立的发现。论文用它和实验数据对比，属于"模型和数据一致"，不能拿来区分不同的模型。
- **和 PLAN 的关系**：
  - 这里的"房间"就是 420 × 420 grid 空间里不同的 10 × 10 区域；不同房间 = scaffold 的不同区域，place cell 因此重映射。
    这正是 PLAN 里 context 入口 ①`map`（"context 决定使用 scaffold 的哪一块区域"）的机制，
    这个 notebook 是手动指定区域，没有回答"连续的 context 怎么选区域"。
  - T1 需要的 2D grid code（`gen_gbook_2d`）和它的形状、规模（Ng = 99，420² 个状态）在这里看得最清楚。
- **对"是不是更简单"的回答**：代码上最简单（没有学习、只有前馈），图很直观；但它只展示表征，
  不测存取，也不测路径积分。

## 建议的下一步

1. **路径积分基线**：`11Rooms_11Maps_Fig_4` 的 cell 20 一带（`SplitterCells`、`VectorHASH_minimal_MLP_seq_Fig_5` 里是同一套代码）。
   那里的路径积分是 `g ← W_gg g`，`W_gg` 是每个模块内的置换矩阵，所以平移**按构造是精确的**；
   真正学出来的是"place 状态 → 下一步动作"的 sklearn `MLPClassifier`（序列学习）。需要在 vector_hash 的 venv 里装 scikit-learn。
2. 之后在 `hpcpfc_lab` 里重写最小的 Vector-HaSH，用这几次的数字做回归测试。
3. 合并顺序：`lab/vhash-baseline` → `lab/agent-lab-setup` → `lab/vhash-grid-place-tuning`。

## 复现

```bash
cd agent-lab
PY=~/Dev/external/vector_hash/.venv/bin/python
for s in 0 1 2; do $PY scripts/external/run_external_notebook.py --config configs/vhash_baseline/grid_place_tuning.json --seed $s; done
$PY scripts/external/summarize_vhash_baseline.py <上面 3 个 run 目录>
```
