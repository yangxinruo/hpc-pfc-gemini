# 组合任务组：字段网格（同一条指令内部的组合）

- 日期 / branch / 最后一个 commit：2026-11-18 至 2026-11-19 / `lab/v3-compose`（从 `lab/v3-base` 的 `f9d6ef2` 开出）/ 代码的最后一个 commit 是 `7ca74d5`
  （这份 handoff 在它之后的 commit 里；没有 push，没有合并）。cluster 上训练用的代码是 `c32f935`。
- 任务（一句话）和结束条件：把规则 token 拆成"起点 / 方向 / 走多远"三个字段，在 12 个格子里训练 9 个，看没训练过的 3 个格子能不能零样本做对。
  结束条件：实现和测试；不训练的上限（用户看过）；cluster 上 18 个 run 跑完、结果取回；图给用户看过；这份 handoff。
- 对应 PLAN.md 的哪一部分：v3.x 探索线，"下一步（2026-11-18）"第 2 点（组合任务组 (b)）；设计见 `docs/decisions.md` 2026-11-18 "组合任务组：先做字段网格"。

## 结果一览（2026-11-19，写在最前面）

18 个 run 都跑完并取回了（cluster run `20261118-160635_v3-grid-train`，`~/ClusterResults/hpc-pfc/20261118-160635_v3-grid-train/SUMMARY.md`）。
图在 `$HPC_PFC_RUNS/lab/20261119_v3_grid_figures/`（不进 repo），已发给用户。

1. **字段码让留出的格子大部分能零样本做对；one-hot 和随机码做不到。** 主切分（留出 END-k、X+all、X-1）用字段码：0.94 / 0.95 / 0.98；
   同样的留法用 one-hot：0.18 / 0.09 / 0.35，用随机码：0.00 / 0.25 / 0.26。
2. **但不是每个格子都行。** 9 个留出的格子里，6 个 ≥ 0.89（三个 seed 的平均；其中 X-all 有一个 seed 只有 0.77），3 个明显不行：X+k 0.75、X-k 0.61、
   BEGIN+all 0.69（而且随 L 变长掉到 L = 8 的 0.27、L = 12 的 0.14）。seed 之间差得多：X-k 是 0.82 / 0.58 / 0.44。
3. **答错时，起点和方向几乎总是对的，错在"走多远"。** 例如 X-k 答错的 3497 题（三个 seed 合计）里，起点是 X 的占 99.6%，方向是倒着的占 98%；错的是走了几步。
   BEGIN+all 答错时都从 BEGIN 顺着走，但没走到 END 就停了。
4. **要扣掉一部分"白给"的题。** 有些题上，一个训练过的格子的脚本恰好走出同样的跳转，答案也一样（例如 X 是最后一个物体时，X+all 就是 X+1）。
   随机码在 X+all、X-1 上的 0.25 全来自这种题，扣掉以后是 0.00。字段码扣掉以后：END-k 0.91、X+all 0.97、X-1 0.98、X+k 0.67、X-all 0.99、X-k 0.46。
   这个扣法是这次加的（`tasks.route_grid.same_script`，`7ca74d5`），下面主表括号里的就是。
5. **我之前的预期一半错了。** decisions 里写的 agent 预期是"从 X 起顺着说最容易，倒数第 k 个最难"。前一半对（X+all 0.95），后一半错：END-k 是 0.94，
   最难的是 X 行的 k 列（X+k、X-k）和 BEGIN 行的"到头"（BEGIN+all）。

主表（严格正确率；训练半场、训练用的 L 2 – 8、物体每个 episode 重抽；三个 seed 的平均（最低 – 最高）；括号里是扣掉"训练过的格子的脚本也答得对"的题以后的平均；
每个格子每个 seed 3000 题 = 200 × 5 个 L × 3 个延迟）：

| 切分 | 留出的格子 | 字段码 | one-hot | 随机码 | 白给的题占 |
|---|---|---|---|---|---|
| main | END-k（倒数第 k 个） | 0.94（0.90 – 0.98）（0.91） | 0.18（0.12） | 0.00（0.00） | 29% |
| main | X+all（从 X 起顺着说） | 0.95（0.92 – 0.96）（0.97） | 0.09（0.00） | 0.25（0.00） | 27% |
| main | X-1（X 之前是什么） | 0.98（0.96 – 0.99）（0.98） | 0.35（0.36） | 0.26（0.00） | 28% |
| split2 | BEGIN+1（第一个） | 1.00 | – | – | 0% |
| split2 | X+k（X 之后第 k 个） | 0.75（0.62 – 0.87）（0.67） | – | – | 68% |
| split2 | X-all（从 X 起倒着说） | 0.89（0.77 – 0.99）（0.99） | – | – | 27% |
| split3 | END-1（最后一个） | 1.00 | – | – | 0% |
| split3 | X-k（X 之前第 k 个） | 0.61（0.44 – 0.82）（0.46） | – | – | 69% |
| split3 | BEGIN+all（= A1） | 0.69（0.57 – 0.86） | – | – | 0% |

- 测试半场和训练半场一样（每个留出的格子相差不超过 0.013）。
- L = 12（没训练过）：字段码的留出格子 END-k 0.89、X+all 0.87、X-1 0.97、X+k 0.74、X-all 0.90、X-k 0.56、BEGIN+all 0.14、BEGIN+1 和 END-1 1.00。
- 训练过的格子：每个 run 在每个（格子，L ≤ 8）上都 ≥ 0.96；L = 12 每个条件的最低是 0.97 – 0.99，测试半场最低 0.99。"学会"（每个训练过的（格子，L）≥ 0.98）
  18 个里 13 个满足；没满足的 5 个都只差一两个（格子，L），在 0.960 – 0.977。
- 12 个格子都训练（full）：每个格子 ≥ 0.995。这说明 12 个格子一起学没有困难，留出格子的低分不是"这个格子本身难学"。

## 做了什么

- 改动的文件（全在 `agent-lab/`）：
  - 新：`hpcpfc_lab/tasks/route_grid.py`（格子、切分、三种 token、答案、`GridBatch`、`make_grid_batch`、脚本控制器 `GridOracle`、错误分类用的
    `visit_slots` / `trajectory` / `field_use` / `follows` / `same_script`）；`hpcpfc_lab/tasks/v3_grid_check.py` + `scripts/v3_grid_check.py`（不训练的上限）；
    `hpcpfc_lab/tasks/route_grid_train.py` + `scripts/v3_grid_train.py`（训练）；`scripts/v3_grid_overfit.py`（短的管道检查）；`scripts/v3_plot_grid.py`（图）；
    `configs/v3/grid_check.json`、`configs/v3/grid_train.json`；`scripts/hoffman2/grid_job.sh` 和 README 一节；测试 `tests/test_v3_route_grid.py`、
    `tests/test_v3_route_grid_train.py`（99 个，全过；之前全套 977 个通过）。
  - 在已有任务代码里加了三个很小的钩子，默认行为不变（测试确认现有规则的 episode 和标签逐位相同）：`tasks/route.py` 的 `RouteBatch.replay`
    （`score()` 读它）、`tasks/route_oracle.py` 的 `_arrive` 读 `batch.replay`、`tasks/route_rollout.py` 用 batch 的 `oracle_cls` 建脚本控制器。
    其他都放在新模块里，没有重构 `route.py` / `route_oracle.py`（阶段 C 也在改任务代码）。
  - 没动模型、HPC 和已有默认；只有 PFC 的输入维数随 token 变（字段码 12 维、one-hot 16 维、随机码 12 维）。
- token（每个查询步都给）：[阶段 3 维 | 规则码 | k / k_scale]。字段码 = [起点 3 | 方向 2 | 走多远 3]，one-hot 12 个单元，随机码 8 维。

### agent 定的选择（可以换，都是实现时定的）

1. **另外两种切分**：split2 留 BEGIN+1、X+k、X-all；split3 留 END-1、X-k、BEGIN+all。都满足"每个留出格子的行和列至少 2 个训练格子"；
   三种切分合起来，12 个格子里有 9 个各被留出一次（BEGIN+k、END-all、X+1 没留过）。split3 把 A1（BEGIN+all）留出去了：A1 是现有任务里最"标准"的，
   我想看它在只见过别的行"到头"时能不能拼出来。
2. **X 和 k 怎么抽**：X±k 先在 A3 的范围（1 到 min(6, L)）里均匀抽 k，再在"目标在路线上"的 X 里均匀抽 X；X±1、X±all 的 X 同 A2。
   这样 X+k 有约一半的题目标就是 END（和 X+all 走一样的路；短路线上更多），加上 k = 1 的题（和 X+1 一样），"白给"的题占 68%（X-k 同理 69%）。
   扣掉以后的数字更说明问题。
3. **没有"报什么"字段**："1 个、k 个停下处报，到头每个都报"，所以报什么由"走多远"决定，不单独编码。
4. **随机码**：每个格子一个 8 维高斯向量，归一化到 √3（和字段码的范数一样：三个 one-hot 各 1），`code_seed = 0`，18 个 run 共用同一组码。
5. **one-hot 留出的单元**：它的输入权重保持初始化时的随机值、从不更新（没有输入就没有梯度）。所以 one-hot 的留出格子等于"给 GRU 一个随机方向的输入"，
   不是 0 输入。X-1 用 one-hot 有 0.35、而且三个 seed 差很多（0.15 / 0.33 / 0.60），我推测和这个随机方向碰巧像哪个训练过的码有关（未验证）。
6. **退火放进同一个 run**：停止规则满足后接着跑 3000 步，学习率 × 0.1（v3-M3 是另开的）。
7. **定期评估只测训练半场**，最终评估两个半场都测。

## 结果

- 不训练的上限（2026-11-18，`$HPC_PFC_RUNS/lab/20261118-143745_v3_grid_check`）：12 个格子都是 1.000（3 个 seed × L 2 – 12 × 延迟 0 / 5 / 20 × 两个半场，
  每个格子 6912 题）；中途打错一个指令后能回到路线上（宽松判分 1.000），图 `figures/grid_ceiling.png` 用户看过。
- 管道检查（`20261118-145519_v3_grid_overfit_s0`）：模仿脚本的 loss 是 0；固定的一小批题上 600 步 loss 8.2 → 0.84、正确率 0 → 0.47，管道是通的。
- 训练：18 个 run 在 15.7k – 22.5k 步满足停止规则，再退火 3000 步。cluster 上每个 run 14 – 22 小时（2 个 CPU，最高内存 1.5 GB）。
- 训练过程（`heldout_curves.png`）：字段码的留出格子从训练开始就跟着训练过的格子一起涨，大约 3000 步开始。END-k、X+all、X-1、BEGIN+1、END-1 最后接近训练过的格子；
  X±k、X-all、BEGIN+all 涨到一半就停住，后面上下跳得很厉害（同一个 seed 前后两次评估能差 0.3）。
- 错误分类（`breakdown.png`，按"答错时执行的跳转和哪个格子的脚本一样"）：
  - 字段码：答错的题大多数不和任何格子的脚本一样（走的步数不对）；和同行格子一样的（"走多远"没用上）主要在 X±k：X+k 答错的 38% 走成了 X+1，X-k 答错的 38% 走成了 X-1。
    几乎没有走成同列格子的（起点或方向错）。
  - 按字段看（`final_eval.json` 的 `start_wrong` / `direction_wrong` / `hops_wrong`）：X-k 答错时，L = 2 几乎都只走 1 步（X-1）；L = 4、8 时走 1 – 5 步散开。
    BEGIN+all 答错时，L = 4 多数走 4 步（差最后一步到 END），L = 8 走 4 – 8 步（该走 9 步）。
  - one-hot：END-k 有 26% 走成了 BEGIN+all（别的格子），X+all、X-1 走成 X+1 / X-1 都有，像是在 X 行里乱挑。
  - 随机码：X+all 92% 走成 X+1，X-1 走成 X-all：留出的码被当成某个训练过的格子；END-k 一题都没对。
- 超出训练范围的 k（k = 7、8，L = 8，`k_extrap`）：字段码 0.27 – 0.91，各格子差很多；这是另一种泛化（数值外推），这次不展开。

## 解释（agent 的，标明是推测）

- **"起点"和"方向"两个字段确实被分开用了**（这条证据较强）：9 个留出格子答错的 10828 题里，起点错的只有 86 题（0.8%）；方向错的在 X±k、X-all、END-k、
  BEGIN+all 都 ≤ 2.4%，只有 X+all 8.6%、X-1（答错的只有 157 题，大多是停在 X 没动）高。one-hot 和随机码在同样的格子上做不到。
  构造上，三个字段是拼起来的 one-hot，所以"字段码有可能被分开用"是构造给的；"网络真的分开用了"是这次的发现。
- **"走多远"这个字段只部分组合上了**（推测）：它在 END 行（END-k）、X 行的"到头"（X+all、X-all）组合得好，在 X 行的 k（X±k）和 BEGIN 行的"到头"组合得差。
  一个可能的原因：计数（k）在 PFC 里怎么实现，可能和起点有关。BEGIN 和 END 起点时路线位置本身就是计数器（从端点数），X 起点时要从中间开始数；
  训练时 X±k 只有一个方向，网络可能学成了"X 行 + k = 某种和方向绑在一起的计数"。BEGIN+all 随 L 掉下去，像是"走到头"在 BEGIN 行被学成了"走固定几步"
  （训练过的 BEGIN 行只有 BEGIN+1、BEGIN+k，都是数步数）。这些都没验证，需要看 PFC 的表示（分析方向可以用这些 checkpoint）。
- **seed 之间差很多**，所以"能不能组合"不完全由任务结构决定，和训练的随机性有关；三个 seed 不够说清楚差别有多大。
- 这次只回答了"零样本能不能做"。设计里的第二个指标"把留出的格子加进训练以后学得多快"还没做（见下面）。

### 建议更新的结论 / 决策（由用户确认，还没改 PLAN / decisions）

PLAN"下一步（2026-11-18）"第 2 点下可以加一句（草稿）：

> 2026-11-19 字段网格第一轮完成（`lab/v3-compose`，handoff `2026-11-18_v3-compose-grid.md`）：字段码让 9 个留出格子里 6 个零样本 ≥ 0.89，one-hot 和随机码做不到；
> 答错时起点和方向几乎总是对的，错在"走多远"，X±k 和 BEGIN+all 最差（0.46 – 0.69，扣掉白给的题以后）。下一步：学习速度（字段码对 one-hot）。

decisions 里 11-18 那条"还没定"可以补：在单独的 session 实现、cluster 上用 CPU 跑；另外两种切分按上面的第 1 条。

## 复现

- 上限：`.venv/bin/python -m scripts.v3_grid_check --config configs/v3/grid_check.json`（本机约 15 分钟）；图：`.venv/bin/python -m scripts.v3_plot_grid --check <run>`。
- 管道检查：`.venv/bin/python -m scripts.v3_grid_overfit`。
- 训练（一个 run）：`.venv/bin/python -m scripts.v3_grid_train --config configs/v3/grid_train.json --split main --token fields --seed 0`；
  cluster 上用 `scripts/hoffman2/grid_job.sh`（README "字段网格" 一节；sweep 每行 `CONFIG SPLIT TOKEN TAG SEED`）。
- 图：`.venv/bin/python -m scripts.v3_plot_grid --runs ~/Dev/runs/hpc_pfc/lab/20261118-16*_v3_grid_*_s? --out <dir>`（`7ca74d5`）。
- run 目录：`$HPC_PFC_RUNS/lab/20261118-16*_v3_grid_{main,split2,split3,full}_{fields,onehot,random}_s{0,1,2}/`（没有中间的 step*.pt；
  完整的 checkpoint 在 `~/ClusterResults/hpc-pfc/20261118-160635_v3-grid-train/outputs/lab/`，cluster 上在 `results/hpc-pfc/20261118-160635_v3-grid-train/`）。

## 建议的下一步

1. **学习速度**（设计里的第二个指标，要用户定）。agent 的草案：从主切分的 `final.pt` 接着训练，12 个格子都加进来，固定步数（例如 3000 步），
   每 100 步测一次留出的 3 个格子；字段码 3 个 seed 对 one-hot 3 个 seed（随机码也可以加）。比"到 0.9 用了几步"和学习曲线下的面积。
   要定的：从 `final.pt` 接着训（不同条件停在不同步数，但都学会了训练过的格子）还是从同一步数的 checkpoint；混合比例（留出的 3 个格子按 12 个里的平均比例出，还是多给）；
   学习率（退火后的 × 0.1 还是原来的）。6 个 run，每个约 3000 步，cluster 上约 3 小时。
2. **看 PFC 的表示**：用这些 checkpoint 解码"起点 / 方向 / 走多远"，看 X±k 失败的 seed 和成功的 seed 差在哪。可以交给分析方向。
3. 如果要更确定 seed 之间的差别，X±k 和 BEGIN+all 所在的两个切分各多跑 3 个 seed（cluster，每个约 18 小时）。
