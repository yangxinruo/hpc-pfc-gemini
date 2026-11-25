# v1.2 M3（阶段 B，二维房间）不训练的一半：episode、B0–B4 的脚本控制器、HPC alone、出口 1 解码

- 日期 / branch / 最后一个 commit：2026-11-06 / `lab/v11-m3`（从 M2e 的 `e04e24e` 出发）/
  代码 `02c143e`（episode、控制器、检查）、`d4b0813`（出口 1 的 B 目标、测试）、`dac7238`（画图）；本 handoff 在其后的 commit。
- 任务和结束条件：做 M3 里不训练的部分。阶段 B 的 episode 生成；能从任意状态给出下一步的 B0–B4 脚本控制器；
  三项检查在 3 个 seed 上通过并画图（脚本控制器每个条件 ≥ 0.95、HPC alone 能做 B0、出口 1 的相对位置解码）。PFC 在 B 上的训练不在这个任务里。
- 对应 PLAN.md：里程碑 M3；"下一步：双线推进"第 2 条；待定项"没写过的地址也会想起物体"（这里只做诊断）。

## 一句话结果

**三项都过。** 脚本控制器每个条件 ≥ 0.984，错题全在 scaffold 的非不动点上，seed 2 没有错题；HPC alone 做 B0 全对。
出口 1 解码重复了 M1 的现象：B3、B4 直接答类别时，P_r h 和 h 搬不到测试区域（0.53–0.73）；改成先说出位移、再从位移推出答案，就能搬过去（P_r h 0.95，h、MEC 相位 1.0）。
另外，地址新异性 ν 能把写过和没写过的格子完全分开：写过的 ≤ 8e-5，房间外 ≥ 0.084。

## 做了什么

### 用户 11-06 定的（计划里的四个问题，都按推荐）

1. D_walk 照规格取 {0, 5, 20}。D_walk = 0 的退化当作负担最低的一档，记下来（见"解释"）。
2. 脚本控制器和 HPC alone 不走出房间，不加 BLANK；ν 只作诊断量记录，不给 PFC。BLANK 判据等训练那一半再定。
3. B1 用位移类别：dx、dy 两个头各 17 类（−8..8），不按 n 屏蔽，两个都对才算对。
4. 物体沿用 `resample_items`；物体泛化只在 K ≤ 16 上测，K = 24 的测试物体组用训练物体补（`n_from_set` = 20）。

### agent 定的实现选择（计划里列过）

- **episode**：
  - 房间下角的 x 在区域里随机，y 在环面上随机。
  - 学习期走 snake（x 快），第 0 步"不动"并看见，之后每步先移动再看见，每格都写入。
  - delay 是房间里的随机走：每步在不出房间的移动里均匀选，不看见、不写。
  - 查询期第 0 步显示 X，第 1 步显示 Y（照 A）。
- **题目**：
  - B2 给定 X 后，(d, k) 在 2(n − 1) 个合法组合里均匀抽。
  - B3 不出平局，B4 只出 |dx| ≠ |dy|。没有合法问题的题整题重抽（K = 2 时会遇到）。
- **答案类别**：接在阶段 A 的后面，依次是 V + 3 个物体、A4 的二选一、NEAR（X 近 / Y 近）、四个方向、DX、DY。
  这样两个阶段以后能共用一套答案。B3 的二选一和 A4 的不共用输出类，训练时再定。
- **T_q** = 最少步数 + 4。最少步数：B0 1，B1 3，B2 k + 3（最坏 n + 2），B3、B4 各 4。
- **脚本控制器**：同 M1，是看当前状态的小状态机，只用 PFC 原则上知道的东西，加真实的 MEC 位置。
  - 参照系：最后一次跳到的物体的格子。查询开始时参照系是"我"；跳到 FLOOR 或房间外的东西就丢掉参照系。
  - "我"在查询第 0 步记下：PFC 这一步读到的是 delay 最后一步的读数。
  - 位置、位移从 MEC 状态读（理想的 from-MEC，同 A4 的比较策略）。
  - B4 先跳 X 再跳 Y：X 先出现，少一步；和模型规格 5.6 一致，任务规格 3.2 写的是先 Y 后 X。
- **B0 的读法**：查询第 0 步 PFC 读到的是脚下那一格，所以 B0 只要 1 步。但 D_walk = 0 时有一个例外：`step()` 先读后写，学习期最后一步读到的 x_rec 是这一格写入之前的读数。
  所以 D_walk = 0 时控制器用刚看见的知觉 x_perc 答，其他时候用 x_rec。
- **HPC alone**：固定"停"，每步报 x_rec 最近的物体，不读规则。B1、B3、B4 没有对应的输出，不评（同 A4）。
- **恢复检查**：照 M1，在答案之前随机一步换成一个错的指令。错的跳转用房间里随机一格的内容作线索，包括 FLOOR；FLOOR 的跳转落在 W_hs 平均指向的地方，常常在房间外。
- **出口 1 解码**：照 M1 训练探针。点都在一个 9 × 9 的框里（|dx|、|dy| ≤ 8）。
  - B3 用三个点（我、X、Y）；B4 用两个点。
  - 每个题两种目标：直接答类别；或先说出位移（B3：X − 我、Y − 我；B4：X − Y），再推出答案，推出时平局算错。
  - 输入：P_r h（学出来的 / 随机的，d_r 16）、h、MEC 相位、位置细胞对照。每种输入都训练 16 000 步。
  - M1 的三个目标的随机数流不变，已逐位核对。

### 代码（都在 `agent-lab/` 下）

- 新文件：
  - `hpcpfc_lab/tasks/room.py`：episode、答案类别、`oracle_steps`
  - `hpcpfc_lab/tasks/room_oracle.py`：`RoomOracle`、`RoomOraclePFC`、`RoomHPCAlonePFC`、`RoomPerturbPFC`
  - `hpcpfc_lab/tasks/room_episode.py`：跑 episode，记下是否在房间里和 ν；打分
  - `hpcpfc_lab/tasks/m3_check.py`：三项检查和判据
- 改动：
  - `hpcpfc_lab/model/exit1_decode.py`：加 `near`、`near_disp`、`direction`、`direction_disp` 四个目标和三点探针
  - `scripts/v11_exit1_decode.py`：`--workers`、`--threads`，报告推出的答案
- config：`configs/v11/m3_stage_b.json`、`configs/v11/m3_exit1_decode.json`
- 脚本：`scripts/v11_m3_check.py`、`scripts/v11_plot_m3.py`、`scripts/v11_plot_m3_exit1.py`
- 测试：`tests/test_v11_room.py`、`tests/test_v11_room_oracle.py`；`tests/test_v11_exit1_decode.py` 加了 B 的目标
- 阶段 A 的代码没改；没碰 `core/`、`shared/`、legacy。

## 结果

### M3 检查（`~/Dev/runs/hpc_pfc/lab/20261106-203042_v11_m3_stage_b/`，commit `02c143e`，dirty = false）

每个 seed 172 800 题：5 个规则 × 3 个 n × 5 个 K × 3 个 D_walk × 2 个区域 × 3 个物体组 × 128 题。3 个 seed 并行，每个约 58 分钟。**6 项判据在 3 个 seed 上全过。**

| 检查 | 结果（3 个 seed） |
|---|---|
| 脚本控制器 | 每个条件 ≥ 0.984（seed 0、1），seed 2 全对。错题 seed 0 45 道、seed 1 32 道（各约 17 万道里），全部有一格在 scaffold 的非不动点上（seed 0、1 各 1 个，seed 2 没有），错题也就是走出房间的那些题。步数从没超过最少步数。按 D_walk、区域、物体组（训练 / 测试 / resample）分开看，都在 0.9998–1 |
| HPC alone | B0 每个条件都全对。B2 等于"脚下那格和目标格内容一样"的机会，随 K 下降：n = 5 从 0.89 降到 0.04，n = 9 从 0.97 降到 0.52（多数是两格都是 FLOOR） |
| 恢复（K = 8，D_walk = 5，每个（规则, n）256 题） | 给够步数后，除了非不动点上的 3 道，全部答对；在原来的 T_q 内答对 ≥ 0.988。平均多 0.5–1.4 步，最多多 9 步（B2）。13–31% 的被扰动的题在查询期走出过房间，回来后照样答对 |
| ν（诊断） | 控制器在房间里的查询步上 ≤ 8.1e-5；恢复检查里房间外的查询步 ≥ 0.084（n = 9 最小，n = 5 ≥ 0.19），100% 超过 τ = 0.05 |

图：`figures/m3_ceiling.png`、`m3_hpc_alone.png`、`m3_recovery.png`。

### 出口 1 解码（`~/Dev/runs/hpc_pfc/lab/20261106-203441_v11_m3_exit1_decode/`，commit `d4b0813`，dirty = false）

测试区域的正确率，3 个 seed 平均：

| 输入 | B1 位移 | B3 直接 | B3 从位移推出 | B4 直接 | B4 从位移推出 |
|---|---|---|---|---|---|
| P_r h 学出来的（d_r 16） | 0.985 | 0.68 | 0.95 | 0.53 | 0.95 |
| P_r h 随机的（d_r 16） | 0.27 | 0.53 | 0.59 | 0.29 | 0.47 |
| h | 1.0 | 0.73 | 1.0 | 0.73 | 1.0 |
| MEC 相位 | 1.0 | 0.96 | 1.0 | 0.95 | 1.0 |
| 位置细胞 | 0.016 | 0.57 | 0.54 | 0.21 | 0.17 |

（chance：B1 1/289，B3 0.5，B4 0.25）

- 训练区域里，P_r h 学出来的直接答类别本身就拟合不好：B3 0.91，B4 0.86（一个 seed 0.78）；从位移推出时 0.98–0.99。h 直接答 B3 在训练区域也只有 0.85。
- 按 gap 看（`figures/m3_exit1_gap.png`）：B3 直接答时，P_r h、h 的测试正确率随 |d_X − d_Y| 变大而升高，从 0.56 到约 1。从位移推出时，每个 gap 上都 ≥ 0.9。
- B1 位移和 M1 的同一条件一致：M1 里 d_r 16 训练 16 000 步是 0.985。

图：`figures/m3_exit1.png`、`m3_exit1_gap.png`。

### 失败或放弃的尝试

没有。小 config 的试跑（每个条件 16 题）里，判据"每个条件 ≥ 0.95"因为一道非不动点的题没过（1/16）；正式的 128 题过了。

测试：默认 `pytest` 587 passed（包括 M3 新加的 70 个）。

## 解释

**确定的**

1. 控制器和 HPC alone 的结果是构造使然：MEC 的移动是精确的置换，最多 81 次写入远在 W_sh 的容量内，W_hs 只有 K + 1 ≤ 25 个不同输入。所以检查的是接口和任务的实现，ceiling 接近 1 说明管道是通的。
2. 恢复检查直接检验了"从任意状态给出下一步"：控制器只靠参照系和 MEC 位置就能回来，走出房间也不需要读那一格，所以 M3 这一步用不上 BLANK。
3. 出口 1：位移目标能搬到测试区域，类别目标搬不过去。同样的点，只换探针的目标，结果就不同；MEC 相位是例外，两种目标都能搬。

**推测**

1. 和 M1 同一个机制：只要求类别答案时，在一块区域里比较绝对位置就够了，这个捷径在新区域不成立；要求说出位移时只能学平移不变的相位差。
   MEC 相位例外，可能因为范围只有 ±8：M1 里 MEC 相位在 |dx| ≤ 8 的"谁先"上也有 0.94。从 MEC 相位直接读相位差比从 h 或 P_r h 读容易。
2. **对 B 训练的预测**：
   - B3、B4 的答案是类别头，PFC 读的是 P_r h，可能也走这个捷径，测试区域掉到 0.5–0.7 附近。
   - B1 的位移头和 B3、B4 一起训练时，PFC 可能会共用位移的表征，就能搬过去。这正好接上 PLAN 待定项"A4 之外的操纵"（位移的训练能不能帮 A4、B3、B4 搬到测试区域）。
   - B3、B4 在测试区域的正确率要和 B1 一起报告。
3. **D_walk 的退化**（计划里量过）：
   - D_walk = 0 时"我"永远在 snake 终点那个角，B0 等于"刚看见的是什么"，B1、B3 等于问 X 在房间里的绝对位置。
   - 步数固定时，"我"只落在和终点同奇偶（x + y）的一半格子上。
   - 训练时 PFC alone 在 D_walk = 0 上可能不用 HPC 就能答 B0。
4. **ν 作 BLANK 的余量**：写的格子越多，没写过的格子上的 ν 越小（模型规格 6.3）。n = 9 写满 81 格时房间外最小 0.084，离 τ = 0.05 不远。房间更大或阶段 A、B 混在一起时要重新看。

**需要用户定的（训练那一半开始前）**

1. 从哪个 checkpoint 接着训：等 M2 分析线，已在 PLAN 待定项里。
2. 训练时 PFC 走出房间怎么办：BLANK / ν 作 PFC 的输入，还是先不管。M3 只给了诊断：ν 能分开，被扰动的题里 13–31% 走出过房间。
3. 训练的混合要不要包括 D_walk = 0（见推测 3）；K = 24 是不是像 L = 24 一样只作测试。
4. B3 的"X 近 / Y 近"和 A4 的"X 先 / Y 先"共用一组输出单元还是分开（现在分开）。

**建议更新（由用户确认）**

- `docs/PLAN.md`："当前阶段"加"M3 不训练的一半完成（本 handoff）"；M3 那一行的里程碑表写上"不训练的检查已过"；"待定的设计选择"加上面第 2–4 条。
- `docs/decisions.md` 加"2026-11-06 M3 不训练的部分"：
  - 用户定的四条（D_walk、不走出房间 + ν 诊断、B1 的类别、resample_items 和 K ≤ 16）；
  - agent 的实现选择（B4 先跳 X、B0 的读法、答案类别接在 A 后面、B2 的抽法、整题重抽、T_q）；
  - 结果和对 B 训练的预测。
- 任务规格 v1.0 第 3.2 节（Obsidian，用户改）：
  - B4 的控制器写成"跳到 X、记住 r_X；跳到 Y；比较"（和模型规格 5.6 一致）；
  - D_walk = 0 时"我"固定在 snake 终点、B0 只靠知觉；
  - 步数固定时的奇偶。

## 复现

```bash
cd agent-lab
.venv/bin/python -m scripts.v11_m3_check --config configs/v11/m3_stage_b.json --workers 3 --threads 3      # 约 1 小时
.venv/bin/python -m scripts.v11_plot_m3 --run-dir <run 目录>
.venv/bin/python -m scripts.v11_exit1_decode --config configs/v11/m3_exit1_decode.json --workers 3 --threads 1   # 约 20 分钟
.venv/bin/python -m scripts.v11_plot_m3_exit1 --run-dir <run 目录>
.venv/bin/python -m pytest tests/test_v11_room.py tests/test_v11_room_oracle.py tests/test_v11_exit1_decode.py
```

run 目录（`~/Dev/runs/hpc_pfc/lab/` 下）：`20261106-203042_v11_m3_stage_b`、`20261106-203441_v11_m3_exit1_decode`（各有 `log.txt`、`report.txt`、`results.json`、`figures/`）。

## 建议的下一步

- **M3 训练那一半**（等 checkpoint 定下来）：
  - token 的向量编码要扩：规则 one-hot 到 10 个，加 d 的 one-hot 和 k。
  - `MixedBatch` 要能把 `RoomBatch` 和 `SeqBatch` 混在一起：B 的 episode 最长 81 + 20 + 15 = 116 步，A 约 50 步，padding 会多。
  - `GroupOracles` 要接上 `RoomOracle`：标签接口相同，只是答案有两列。
  - B1 的两个头各算一个交叉熵。
  - 规格的顺序：先加 B0、B2，再加 B1、B3、B4。
- B3、B4 在测试区域的正确率和 B1 一起报告，对照上面的预测。
