# V3.5 双环境长程回放：教师标签时机能解释多少 A1/A3/A5 失分（Claude，第一轮）

- 日期：2026-12-04（进行中：续训对照在 Hoffman2 上跑，结果出来后补"续训对照的结果"一节）
- 仓库 / branch：`~/Dev/projects/hpc_pfc_gemini`，`claude/v35-claude-replay-cdf155`（app 生成的分支名，不是任务书建议的
  `lab/v35-claude-replay`），起点 `lab/v35-common-dev` 的 6bbe6d1
- commit：2c2f561（诊断脚本）、46ba5f1（`relabel_early_jump` 选项、两个续训 config、检查脚本、测试）
- 任务：Astra 任务书第一轮，先定位 A1/A5 的第一次偏离和 A3 的错，再只改一个有轨迹证据的标签变量做续训对照。
- 协作边界：没有动主目录 checkout、其他 agent 的分支和 worktree，没有 push。

## 做了什么

- 本 worktree 自己的 `agent-lab/.venv`（Python 3.13.5，按 `requirements.lock` 装，torch 2.14.1）。
  复评时 `sys.executable` = 本 worktree 的 `.venv/bin/python`，`hpcpfc_lab.__file__` = 本 worktree 的
  `agent-lab/hpcpfc_lab/__init__.py`，commit 6bbe6d1，都记在 run 的 `run_meta.json` 里。
- 新文件：
  - `scripts/v35_replay_diag.py`：开发题 A1/A3/A5 逐题追踪（同 `v35_common_dev evaluate` 的逐题噪声带，带 DAgger 控制器，
    PFC 自己走；432 题的预测和 `ref-nine` 逐题相同，脚本里有检查）；每个 JUMP 按时机分类（start、on_time、early、late_missed、
    late_done、home、away_jump 等）；A1/A5 第一次偏离和 A3 错误的分类；训练分布审计（同 config 的训练出题，只取 A1/A3/A5，
    按 `dual_train_step` 的三种掩码算每一步的标签进没进 loss）。
  - `scripts/v35_replay_diag_plot.py`：summary.json 和四联图（不做模拟）。
  - `hpcpfc_lab/tasks/route_dual_train.py`：`DualTrainParams.relabel_early_jump`（默认关，和 `mask_early_jump` 互斥）
    和 `relabel_early_jumps(ro)`：ContextOracle 接受为到达的提前跳那一步，标签改成 PFC 执行的那一跳（JUMP，cue = 这个
    landmark），进 loss。即旧仓库 c2'（hpc_pfc b8f1a9e，`ControllerParams.relabel_timing`）的"提前"那一半，只移植了这一半。
  - `configs/v35/claude_replay_cont_{ctl,early}.json`：P2 的 config，改成固定预算续训；两份只差
    `mask_early_jump` / `relabel_early_jump`（有测试）。
  - `scripts/v35_relabel_early_check.py`、`tests/test_v35_relabel_early.py`（4 个）。
- 假设 / 选择（agent 定，可以换）：
  - 续训起点是 `ref-nine` 的权重本身（Gemini P2 seed 0 的 final.pt，step 9500，sha256 31cad960…），新开 Adam。
  - 预算：3000 步 lr 5e-4（warmup 300）+ 1000 步退火（×0.1）；停止规则的 criterion 设成 1.01，两组一定跑满同样步数。
  - 训练出题、种子、任务比例（P2 的 rule_weights）、长度、噪声全和 P2 一样；两组用同一个种子，batch 和 GRU 噪声逐步相同。

## 结果

### 1. 基线复现（run `~/Dev/runs/hpc_pfc/lab/20261204-034353_v35_claude_baseline_nine`）

`scripts.v35_common_dev evaluate --kind nine` 用 `ref-nine/reference.json` 里的权重实际前向：1512 题的预测、答对与否、
答题步和 `ref-nine/predictions.jsonl` 逐题完全相同，`scores.json` 相同。双环境 L8 的 A1/A3/A5 = 15/19/21（各 24 题）。

| 每格 24 题 | A1 L4/8/12 | A3 L4/8/12 | A5 L4/8/12 |
|---|---|---|---|
| 双环境 | 22 / 15 / 11 | 22 / 19 / 16 | 22 / 21 / 14 |
| 单环境（同一权重） | 21 / 15 / 13 | 24 / 16 / 11 | 20 / 19 / 17 |

18 维指令 = 14 维旧指令 + 3 个空间规则 + 1 个 scope；v3-M4（17 维）的列一一对上，scope 列是 0 初始化（`to_dual_token`、
`load_dual_widened`）。

### 2. A1/A5 的第一次偏离（run `20261204-034844_v35_replay_diag_pack`；图和 summary `20261204-035824_v35_replay_diag_figs`）

报告序列层面：双环境 L8 的 A1+A5 错 12 道，10 道是多了一项（重复上一个答案），2 道是漏了一项（跳过一个 landmark）；
没有顺序错、过早结束，也没有另一个环境的物体混进来。单环境同权重的错也主要是重复和跳过。

追到产生第一个错答案的那一跳：

| 机制 | 双环境 L8（12 错 / 48） | 双环境 L4–12（39 / 144） | 训练分布 final（60 / 383） | 可复查题号（L8） |
|---|---|---|---|---|
| 被接受的提前跳之后，下一步又跳到同一个 landmark | 4 | 12 | 19 | `dual-A1-L8-any-008-any`、`-017`、`-020`，`dual-A5-L8-any-017-any` |
| 准时跳之后，下一步又跳一次 | 3 | 6 | 5 | `dual-A1-L8-any-000-any`、`-011`，`dual-A5-L8-any-004-any` |
| 离开 landmark 走了几步后跳回去 | 2 | 9 | 9 | `dual-A1-L8-any-005-any`、`-010` |
| 晚跳：走过了 landmark（再问几次后跳回去或丢掉） | 3 | 9 | 18 | `dual-A1-L8-any-013-any`（跳过）、`-006`（重复），`dual-A5-L8-any-003-any`（跳过） |
| 过早结束 / 其他 | 0 | 3 | 9 | |

"训练分布 final"是用 P2 的训练出题（训练环境、训练半场、L 2–8）重新抽的 12 个 batch，只看 A1/A5，权重是 final.pt。

**提前跳之后的再跳。** 下一步跳回同一个 landmark 的概率：

| | 被接受的提前跳之后 | 准时跳之后 | 晚跳之后 |
|---|---|---|---|
| 开发题双环境（A1+A5，L4–12） | 13/83 | 7/1121 | 0/27 |
| 训练分布，final | 23/99 | 5/1873 | 0/33 |
| 训练分布，step 0（v3-M4 加宽后，Gemini 的起点） | 21/286 | 14/844 | 4/439 |

被接受的提前跳几乎都落在真的下一个 landmark 上（开发题 82/83，final 97/99，step 0 286/286）。

### 3. 教师在早一步 / 晚一步的正确 JUMP 上给了什么标签，Gemini 的掩码盖住了什么

训练分布审计（12 个 batch，A1+A3+A5；run `20261204-035234_v35_replay_audit_step0` 和 `_final`）：

| 情况 | 教师标签 | P2 的掩码 | step 0：进 loss / 总数 | final：进 loss / 总数 |
|---|---|---|---|---|
| 提前一步跳（被接受） | 走（不是 JUMP） | `mask_early_jump` 盖住 | 0 / 366 | 0 / 147 |
| 晚一步，第一步（PFC 走了） | JUMP | 不盖 | 494 / 494 | 31 / 31 |
| 晚一步，第二步（PFC 照再问跳了） | JUMP | pending 掩码在 blank < 0.05 时盖住 | 30 / 494 | 13 / 31 |
| 偏离以后的跳回 | JUMP 回 anchor | `max_off_jump_run = 0` 全盖 | 0 | 0 |
| 跳回以后的"重报"答案 | 报 anchor 的物体 | 不盖 | A1 161、A5 246 个答案标签 | A1 19、A5 26 |

- `pending_trace` 掩码实际覆盖的是"漏跳以后控制器再问一次"的那些步，而且只在 blank < 0.05（走到 landmark 中心）时。
  晚一步跳的情况里，它盖住的正好是 PFC 真的跳了的那一步（step 0：464/494），留下的是 PFC 走了的那一步的 JUMP 标签。
  所以它不是旧仓库的 c2'（c2' 是把第一步改成 PFC 走的那步、保留第二步的 JUMP）。
- 提前跳那一步：教师给"走"，P2 把它盖掉，这一跳从来没被当成到达来训。
- Gemini 已有的三组对照里，P1（pending 掩码）和 P3（不加 pending 掩码，其他相同）训练集 A1 L8 是 0.632 / 0.639，
  pending 掩码这一项在那时就没有可见差别。

### 4. A3

双环境 L8 的 5 道错：3 道 k = L = 8 时走到 END 才停（多走一格），2 道早停一格（其中一道之前有一次跳回）。
停的地方读到的就是报出的答案，没有"地点对、报错"，也没有另一个环境的物体。所以是数到第 k 个的计数 / 停止错，
不是走错地点、不是报告时机。L12 的 8 道错：4 道 k = 9–12 根本不停（训练里 k ≤ 8），4 道多半是停在 END。
单环境同样（L8 的 8 道错里 5 道是 k = 8 停在 END）。

### 5. 续训对照的设计和不训练的检查

- 选的变量：提前跳那一步的标签（盖住 → 标成执行的那一跳）。理由：第 2 节，提前跳之后再跳的比例比准时跳之后高 25–75 倍，
  开发题 L8 的 12 道错里 4 道、训练分布 final 的 60 道错里 19 道是这一种；而 P2 在这一步不给任何标签。
- 检查（run `20261204-041516_v35_relabel_early_check`，起点权重，6 个训练 batch，lr 0）：ctl 走新代码和 2c2f561 的旧代码
  loss 逐位相同；early 组只在被接受的提前跳那几步改了标签（每 48 道题 2–10 步，原来都是"走"）；
  `setup_exit1` 之后 exit 1 和 final.pt 里的相同（exit1_x32.pt 本机两份 sha256 相同）。
- Hoffman2：run `runs/hpc-pfc/20261204-041723_v35-replay-cont`（commit 46ba5f1，env 8e7a8f52281e，和 Gemini 的相同），
  起点权重上传为 `data/hpc-pfc/v35-dual-p2-final/20261202-132951_v35_dual_p2_wgt_pend_s0`。
  array 0 = ctl（tag `claude_replay_cont_ctl`），1 = early（tag `claude_replay_cont_early`）；2 核、13G、14 h，`--chain 2`；
  jobs 4033017（第一段）、4033018（第二段，第一段没跑完时续跑）。04:18 开始；实测 9.6 s/步（ctl，Xeon Gold 6342）和 10.4 s/步（early，Xeon E5-2650 v4），约 11–12 h；两组 step 0 的评估相同。

## 续训对照的结果

（待补：两组 final.pt 在开发题上的逐题对照，A1/A3/A5 的分子分母，相对 ctl 新增答对 / 新增答错，B0–B4 同环境 / 跨环境。）

## 解释（agent 的，标明推测）

- （事实）双环境 L8 的 A1/A5 失分里没有另一个环境的路线插进来；单环境同权重的失分差不多，形状也一样。
  所以在这份权重上，A1/A5 的失分主要不是双环境特有的，至少第一次偏离不是。
- （事实）提前跳之后的再跳是最集中的一种错；P2 在提前跳那一步不给标签。
- （推测，没验证）提前跳从来不被当成到达训练，GRU 没学会"自己刚才那一跳已经算到达"，下一步读到这个 landmark 的低 blank，
  做了它在"第一次读到 landmark"时学到的动作：跳。续训对照就是测这一条。
- （推测）"晚跳、走过 landmark"那一类可能和晚一步的标签（第一步 JUMP 进 loss、第二步被 pending 掩码盖住）有关，这一轮不改。
- 首尾错误：开发题 L8 的第一次偏离里没有 BEGIN / END 边界错（A3 的 k = L 停在 END 是计数问题），暂时不需要"只换回三个标记向量"的对照。

## 复现

```bash
cd agent-lab
pack=$HOME/Dev/runs/hpc_pfc/lab/20261204-011759_v35_common_dev_v1
ref=$HOME/Dev/projects/hpc_pfc_gemini/scratch/hoffman2_staging/20261202-132206_v35-dual-9t-probe/outputs/lab/20261202-132951_v35_dual_p2_wgt_pend_s0
.venv/bin/python -m scripts.v35_common_dev evaluate --pack $pack --kind nine --run $ref --output <new dir>
.venv/bin/python -m scripts.v35_replay_diag --tag v35_replay_diag_pack                       # dev-pack trace (~2 min)
.venv/bin/python -m scripts.v35_replay_diag --suites --audit-batches 12 --tag v35_replay_audit_final
.venv/bin/python -m scripts.v35_replay_diag --suites --audit-batches 12 --tag v35_replay_audit_step0 \
    --init-checkpoint $HOME/Dev/runs/hpc_pfc/lab/20261116-022141_v3_m4_x32_all_s0/checkpoints/final.pt
.venv/bin/python -m scripts.v35_replay_diag_plot --pack-run <trace run> --audit-step0 <run> --audit-final <run>
.venv/bin/python -m scripts.v35_relabel_early_check
```

## 建议的下一步

- 两组结果出来后：开发题逐题对照；若 early 组 A1/A5 好、B 组不掉，按任务书再加两个训练种子（三个种子）。
- 晚一步的标签（c2' 的另一半）是第二个候选变量；`cmd_{t-1}` 输入是标签对照之后的独立可选变体。
