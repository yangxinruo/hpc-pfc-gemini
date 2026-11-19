# v3 方向 3（对比训练）：不依赖 HPC 的基线（Transformer、DNC）

- 日期 / branch / 最后一个 commit：2026-11-18 至 2026-11-19 / `lab/v3-baselines`（从 `lab/v3-base` 分出）/ 代码的最后一个 commit 是
  `11e5aff`（这份 handoff 在它之后的 commit 里；没有 push，没有合并）
- 任务（一句话）和结束条件：训练不依赖 HPC、模型改了也不用重跑的通用记忆网络（因果 Transformer 两种位置编码、DNC），做主网络的
  六个路线任务，看"框架经过训练能不能做比较灵活的计算"——用的灵活性轴是路线长度 L（训练到 8，测到 24）。结束条件：在 Hoffman2 上
  训练完 18 个 run，和主网络、PFC alone 并排的图，这份 handoff，相关测试通过。
- 对应 PLAN.md 的哪一部分：v3.x 探索线，导师 2026-11-16 的方向 3（对比训练）。依赖模型的对照（组件消融、监督方式比较、新规则的学习速度）
  不在这个窗口做。

## 结果一览（2026-11-19，写在最前面）

18 个训练 run 都跑完并取回了（cluster run `20261118-155852_v3-base-train`，代码 `a47f889`），另加 DNC 用 16 个 slot 的长路线评估
（`20261119-120908_v3-base-dnc16`，代码 `d2afafa`）。图在 `$HPC_PFC_RUNS/lab/20261119-122532_v3_base_figs/`（不进 repo）。
上一版图 `20261119-120539_v3_base_figs/` 里的 DNC 只有 32 个 slot 的评估，低估了 DNC，以新的为准。

1. **训练长度以内，通用网络能学会，而且比 PFC alone 好。** rotary Transformer（两个大小）和大的 DNC 在 L ≤ 8 上回放类（A1、A5）
   和 A3 是 0.90 – 1.00；PFC alone（GRU 512）在 L = 8 时 A1 是 0。参数相当（~13 万 / ~109 万）、步数相同（28000）。
2. **超出训练长度，没有一个基线能推广；主网络能。** 主网络只训练到 L = 8，到 L = 24 六个任务都在 0.97 以上。所有基线的 A1、A5
   从 L = 12 起都是 0（严格判分，三个 seed 每个都是）。A3 掉得最慢的是大的 DNC：L = 12 / 24 时 0.79 / 0.43；rotary Transformer
   0.11 – 0.22 / 0.02 – 0.10。这是这一步最主要的结论：**在长度这个轴上，HPC 给的东西不是"多一点记忆容量"能换来的。**
3. **两种基线坏的方式不一样**（回放位置图）。L = 16 时 rotary Transformer 从第一个物体起就错（BEGIN 之后几乎全是 0），像是学了
   "按相对位置取"，而相对距离超出了训练范围。大的 DNC 先说对前 6 – 8 个，再往后错（L = 12 时每个答案的正确率 0.67），A5（倒着说，
   要从最后一个开始）在 L = 12 已经掉到 0.14。
4. **A2、B2（问一个给定的物体 X）所有基线都随 L 下降**，和 PFC alone 的形状差不多：L = 8 时多数是 0.12 – 0.30（A2 例外：大的
   sinusoidal Transformer 0.44，大的 rotary Transformer 和大的 DNC 0.75 – 0.83）；主网络 1.00。
5. **DNC 的 slot 数本身是一个变量。** 训练时 16 个 slot；按 config（照 CA1 的 16 → 32）长路线评估给了 32 个。同样的题目上，只换
   slot 数，大的 DNC（seed 0）A1 在 L = 8 从 46 / 48 对变成 3 / 48 对。所以 DNC 的长路线另外用 16 个评估了一次；图里两条都画，
   结论用 16 个的。16 个 slot 的长路线评估在 L ≤ 12 上和各 run 自己的 `final_eval.json`（也是 16 个）一致（三个 seed 平均的最大差 0.0006）。
6. **三个限定**（细节在"解释"）：
   - **步数固定，有的还在涨。** 三个 run 到最后没离开平台期（tf_abs_small seed 0、tf_abs_large seed 1、dnc_small seed 1，
     训练集平均 0.23 – 0.24）；tf_abs_large 和 dnc_small 有的 seed 在 16000 – 20000 步后才离开，结束时还在涨。这是"训练量和
     PFC alone 相同时"的比较。
   - **监督不对称。** 主网络训练时模仿脚本控制器；基线和 PFC alone 只训练答案。
   - **B0 对基线不是白给的。** PFC alone 的 B0 由查询前 HPC 召回的东西直接给出；基线没有 HPC，要自己记住物体在哪、从移动推出现在在哪。
     所以基线的 B0 是一道真题，不能拿它和主网络 / PFC alone 比难度。

主表（严格正确率；训练区域；三个 seed 的平均；每格 1800 题。主网络和基线是同一批题（L 2 – 24）；PFC alone 是它自己的最终评估（L 2 – 12），
题目同主网络的 reeval。DNC 用 16 个 slot。A5 和 A1 几乎一样，略）：

约 13 万个可训练参数（主网络的 PFC；PFC alone GRU 128）：

| 任务 | 网络 | L = 2 | 4 | 8 | 12（没训练过） | 24（没训练过） |
|---|---|---|---|---|---|---|
| A1 正着说 | 主网络 | 1.00 | 0.99 | 0.99 | 0.99 | 0.97 |
| | PFC alone 128 | 0.78 | 0.01 | 0.00 | 0.00 | – |
| | Transformer sinusoidal | 0.57 | 0.50 | 0.00 | 0 | 0 |
| | Transformer rotary | 0.99 | 0.96 | 0.92 | 0 | 0 |
| | DNC | 0.63 | 0.59 | 0.50 | 0 | 0 |
| A3 第 k 个 | 主网络 | 1.00 | 1.00 | 0.98 | 0.98 | 0.97 |
| | PFC alone 128 | 0.46 | 0.21 | 0.08 | 0.04 | – |
| | Transformer sinusoidal | 0.62 | 0.62 | 0.56 | 0.09 | 0.02 |
| | Transformer rotary | 0.99 | 0.99 | 0.99 | 0.22 | 0.02 |
| | DNC | 0.66 | 0.65 | 0.61 | 0.47 | 0.26 |
| A2 X 后面是什么 | 主网络 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | PFC alone 128 | 0.96 | 0.46 | 0.19 | 0.13 | – |
| | Transformer sinusoidal | 0.77 | 0.36 | 0.14 | 0.07 | 0.03 |
| | Transformer rotary | 0.99 | 0.50 | 0.19 | 0.12 | 0.03 |
| | DNC | 0.77 | 0.33 | 0.12 | 0.07 | 0.02 |
| B2 从 X 往 d | 主网络 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| | PFC alone 128 | 0.57 | 0.39 | 0.16 | 0.10 | – |
| | Transformer sinusoidal | 0.52 | 0.46 | 0.22 | 0.09 | 0.05 |
| | Transformer rotary | 0.97 | 0.53 | 0.23 | 0.12 | 0.04 |
| | DNC | 0.67 | 0.51 | 0.24 | 0.11 | 0.03 |
| B0 这里有什么（对基线是真题，见上） | 主网络 / PFC alone 128 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.99 | 1.00 / – |
| | Transformer sinusoidal | 0.71 | 0.65 | 0.57 | 0.36 | 0.17 |
| | Transformer rotary | 1.00 | 0.98 | 0.90 | 0.76 | 0.04 |
| | DNC | 0.86 | 0.80 | 0.70 | 0.54 | 0.13 |

约 109 万个可训练参数（PFC alone GRU 512；主网络还是同一个）：

| 任务 | 网络 | L = 2 | 4 | 8 | 12（没训练过） | 24（没训练过） |
|---|---|---|---|---|---|---|
| A1 正着说 | PFC alone 512 | 0.97 | 0.65 | 0.00 | 0.00 | – |
| | Transformer sinusoidal | 0.65 | 0.52 | 0.28 | 0 | 0 |
| | Transformer rotary | 1.00 | 1.00 | 0.98 | 0 | 0 |
| | DNC | 1.00 | 0.98 | 0.94 | 0 | 0 |
| A3 第 k 个 | PFC alone 512 | 0.65 | 0.33 | 0.15 | 0.13 | – |
| | Transformer sinusoidal | 0.66 | 0.66 | 0.65 | 0.04 | 0.05 |
| | Transformer rotary | 1.00 | 1.00 | 1.00 | 0.11 | 0.10 |
| | DNC | 1.00 | 1.00 | 0.99 | 0.79 | 0.43 |
| A2 X 后面是什么 | PFC alone 512 | 0.99 | 0.55 | 0.20 | 0.13 | – |
| | Transformer sinusoidal | 0.82 | 0.63 | 0.44 | 0.07 | 0.03 |
| | Transformer rotary | 1.00 | 0.97 | 0.75 | 0.46 | 0.03 |
| | DNC | 1.00 | 0.96 | 0.83 | 0.38 | 0.07 |
| B2 从 X 往 d | PFC alone 512 | 0.86 | 0.49 | 0.19 | 0.10 | – |
| | Transformer sinusoidal | 0.44 | 0.40 | 0.18 | 0.10 | 0.03 |
| | Transformer rotary | 0.99 | 0.71 | 0.30 | 0.15 | 0.05 |
| | DNC | 0.98 | 0.71 | 0.29 | 0.13 | 0.04 |
| B0 这里有什么 | Transformer sinusoidal / rotary / DNC | 0.65 / 1.00 / 0.96 | 0.58 / 1.00 / 0.91 | 0.52 / 0.94 / 0.80 | 0.41 / 0.76 / 0.57 | 0.16 / 0.14 / 0.26 |

测试区域（没训练过的区域）和训练区域没有差别（三个 seed 平均，每格相差不超过 0.032），图另给（`v3_base_by_length_test_region.png`），不算进结论。

## 做了什么

- **用户定的（2026-11-18）**：
  1. 灵活性的轴只用"更长的 L"（训练 L ≤ 8，测到 24）。
  2. 基线：因果 Transformer（sinusoidal 和 rotary 两种位置编码）和 DNC。
  3. 按可训练参数对齐：~13 万（主网络的 PFC，130054）和 ~109 万（PFC alone 的 GRU 512，1085446）。
  4. 输入是每一步的原始输入：这一步的 token（14 维）、上一步看到的物体的 embedding（128 维，没看到是 0）、上一步实际的移动
     （5 维 one-hot；查询期和 t = 0 是 0）。不给 HPC 的任何读数，不给绝对位置。
  5. "Go with this plan"：18 个 run（3 种网络 × 2 个大小 × 3 个 seed），PFC alone 的答案、损失和判分，25000 + 3000 步，两次最终评估
     （L 2 – 12；L 2 – 24），题目和主网络、PFC alone 相同；B1 / B3 / B4 放第二轮。
- **agent 定的**：
  1. 答案头用 PFC 的 tied head：`y = β · E_ep · (U h)`（E_ep 是这个 episode 的 embedding）。
  2. Transformer：pre-LN、因果、small = d_model 64 / 2 层 / 4 头 / d_ff 304，large = 128 / 5 / 4 / 560。
     DNC（Graves 2016）：LSTM 控制器，usage / allocation、时间链接、三种读模式；small = 57 个单元、1 个读头，large = 294 个、2 个读头；
     slot 128 维（= 一个 embedding），训练 16 个，长路线评估 32 个（照 CA1 的 16 / 32）——后来发现这一条本身改变结果，另评估了 16 个的。
  3. 训练：Adam，前 500 步线性 warmup，最后 3000 步学习率 × 0.1，clip 1.0，batch 64，float32，没有噪声和活动代价。
  4. 学习率由 pilot 定（lr 1e-4 / 3e-4 / 1e-3，seed 0，3000 步）。3000 步时所有网络（以及同一步的 PFC alone）都还在平台期，
     严格正确率的差别在噪声以内，所以改用 2500 – 3000 步的平均训练损失，差 0.01 以内算打平、打平取小的：
     tf small 3e-4，tf large 1e-4，DNC 1e-3（两个大小）。pilot 的表在 `~/ClusterResults/hpc-pfc/20261118-144240_v3-base-pilot/SUMMARY.md`。
- **改动的文件**（都在 `agent-lab/` 下）：
  - 新：`hpcpfc_lab/baselines/`（`inputs.py` 输入编码、tied head、损失；`transformer.py`；`dnc.py`；`train.py` 训练循环、检查点、评估）。
  - 新：`configs/v3/base_train.json`（route / train / eval / run 照抄 `alone_train.json`，六个变体和各自的学习率）。
  - 新：`scripts/v3_base_train.py`（训练和最终评估；`--long-slots N` 给已训练完的 DNC 用 N 个 slot 重做长路线评估）、
    `scripts/v3_base_check.py`（不训练的检查）、`scripts/v3_base_overfit.py`、`scripts/v3_plot_base.py`（只画图）。
  - 新：`scripts/hoffman2/base_job.sh`、`scripts/hoffman2/base_dnc_slots_job.sh`；`scripts/hoffman2/README.md` 加了一节"基线"。
  - 新：`tests/test_v3_baselines.py`（27 个测试）。
  - 改：`hpcpfc_lab/tasks/route_alone.py`：评估函数多了可选的 `predict`（换一个出答案的函数）和 `conds`，默认行为不变。
  - `core/`、`shared/`、模型和任务都没有动。

## 检查

| 检查 | 预期 | 结果 |
|---|---|---|
| 参数量 | 每个变体和目标差不到 1% | 都在 0.3% 以内 |
| 题目 | 基线经 `predict` 看到的题目 = `eval_groups` 给主网络出的题（规则、L、物体、路线逐题相同） | 两次最终评估都相同 |
| 天花板 | 直接把目标当答案，经同样的分包、截断和判分：全对；晚一步：全错 | 全对 / 0 |
| 因果 | 从随机一步 t0 起换输入，t0 之前的输出逐位不变 | 六个变体都不变 |
| 初始 | 未训练时答案损失约 log 103 = 4.63，正确率约 0（B0 除外） | 如预期 |
| DNC 记忆（手设输入） | 按顺序写；沿写入顺序前后读 | 如预期 |
| 过拟合（24 道固定的题，L = 3） | 都能全对 | Transformer 第 50 – 75 步，DNC 第 525 – 850 步 |
| 续跑 = 不中断 | 暂停再续跑，参数逐位相同 | 相同（tf_tiny、dnc_tiny） |
| slot 数（同样的题，只换 slot 数） | 如果 slot 数不重要，答案应几乎不变 | 不成立：dnc_large seed 0，A1 L = 8：16 个 46 / 48，32 个 3 / 48 |
| `--long-slots` 等于 config 的 slot 数时 | 和 `final_eval_long.json` 逐题一致 | 一致（测试） |

全部测试：`pytest` 928 个通过（2026-11-19，`11e5aff` 上）。

## 解释

- **长度推广失败对两种基线都成立，形状不同。** rotary Transformer 在训练长度内几乎完美、一到 L = 12 回放类就是 0，而且
  从 BEGIN 后的第一个物体起就错：它取"第 j 个物体"的方式依赖它见过的相对距离，没学成"找到上一个说的、说它后面那个"这种和长度
  无关的做法。DNC 有按写入顺序读的机制（时间链接），在 L = 12 能多说对几个，但还是在第 6 – 8 个附近断掉——大致是训练时最长的
  路线长度。主网络的 PFC 不用学这个：顺序在 MEC / CA1 的结构里。
- **A2、B2 上所有网络（包括 PFC alone）的曲线都差不多。** 这两个任务要先找到 X 在哪、再取它的后继（或按方向走）。按 agent 定的
  回答时刻，答案在读到 X 的下一步就要说（同 PFC alone handoff 的限定）；Transformer 在一步里可以做多层注意力，DNC 和 GRU 只有一次更新。
  这一点使 A2 / B2 的数字偏低，三类网络受影响的程度可能不同，读的时候要带着这个限定。
- **DNC 的 slot 数。** DNC 学到的写 / 读策略依赖 slot 数（比如内容寻址的 softmax 在更多空 slot 上被摊薄，分配顺序也变了）；
  "给更多 slot = 更多记忆"在训练好的 DNC 上不成立。主网络没有这个问题：CA1 用 32 个单元的长路线评估，在 L ≤ 12 上和 16 个时
  三个 seed 平均最多差 0.004。
- **参数对齐不等于计算量对齐。** Transformer 每一步能看整段历史（随 T 增长的 KV），DNC 有 16 × 128 的外部记忆；
  主网络的 HPC 不算在 PFC 的 13 万参数里。按用户定的方式对齐，没有在别的轴上对齐。

## 要用户定的 / 下一步

- PLAN / decisions 还没改；要不要把结果和这里的"agent 定的"写进去，等用户说。
- 第二轮（用户 2026-11-18 定的）：B1 / B3 / B4，和 composition grid（decisions 2026-11-18）。
- 几个可做可不做的补充（每个只改一个变量；都没做）：
  1. 更长的训练（例如 2 倍步数），看还在涨的 run 和没离开平台期的 seed 会不会追上——回答"是训练量不够还是做不到"。
  2. 基线的"加长组"：和 PFC alone 一样训练到 L = 20、测 24，看长度推广失败是否只是没见过。
  3. DNC 训练时就用 32 个 slot。
  4. A2 / B2 多给几步再回答的变体（和 PFC alone 的同一个开放问题）。
- 依赖模型的对照（组件消融、监督方式比较、新规则的学习速度）不在这个窗口。

## 数据在哪里

- 训练 run：`$HPC_PFC_RUNS/lab/20261118-16*_v3_base_<variant>_s<seed>/`（18 个；DNC 的还有 `final_eval_long_slots16.json`、
  `train_slots16.log`）。不训练的检查：`20261118-143447_v3_base_check/`；过拟合：`20261118-1435*_v3_base_overfit_*` 和 `-1437*`。
- 图和数字：`$HPC_PFC_RUNS/lab/20261119-122532_v3_base_figs/`（`v3_base_by_length.png`、`v3_base_by_length_test_region.png`、
  `v3_base_curves.png`、`v3_base_positions.png`、`v3_base_report.txt`，包括逐题和主网络的配对比较）。
- 画图命令：

  ```bash
  L=~/Dev/runs/hpc_pfc/lab
  .venv/bin/python -m scripts.v3_plot_base --base $(ls -d $L/*_v3_base_tf_*_s? $L/*_v3_base_dnc_*_s?) \
    --main-long $L/20261116-011442_v3_m3_reeval_long_s0 $L/20261116-011442_v3_m3_reeval_long_s1 $L/20261116-011433_v3_m3_reeval_long_s2 \
    --alone $L/20261116-011605_* $L/20261116-011734_* $L/20261116-011818_* $L/20261116-011735_* $L/20261116-011815_* $L/20261116-011909_* \
    --out <目录>
  ```
- Cluster：`~/ClusterResults/hpc-pfc/` 下的 `20261118-144240_v3-base-pilot`、`20261118-155852_v3-base-train`、
  `20261119-120908_v3-base-dnc16`，各有 `SUMMARY.md`；results 区保留了 `final.pt` 和 `step025000.pt`（退火前），其它 step 的检查点没留。
  scratch 上的三个 run 都已删除。
