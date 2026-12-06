# V3.5 双环境长程回放：教师标签时机能解释多少 A1/A3/A5 失分（Claude，第一轮）

- 日期：2026-12-04 至 12-06（第一轮完成：诊断 + seed 0 的续训对照；seed 1、2 在 Hoffman2 上跑；下一步见文末）
- 仓库 / branch：`~/Dev/projects/hpc_pfc_gemini`，`claude/v35-claude-replay-cdf155`（app 生成的分支名，不是任务书建议的
  `lab/v35-claude-replay`），起点 `lab/v35-common-dev` 的 6bbe6d1
- commit：2c2f561（诊断脚本）、46ba5f1（`relabel_early_jump` 选项、两个续训 config、检查脚本、测试；Hoffman2 上跑的就是它）、
  之后的提交只加对比 / 画图脚本和本文件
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

## 续训对照的结果（seed 0，2026-12-04）

- Hoffman2：两组 04:18 开始，训练 4000 步（3000 + 1000 退火），ctl 9.6 s/步、early 10.4 s/步（early 训练 40046 s）。
  两组 step 0 的周期评估逐位相同（同一起点、同一 batch）。权重取回本机
  `~/ClusterResults/hpc-pfc/20261204-041723_v35-replay-cont/outputs/lab/20261204-04182{2,3}_claude_replay_cont_{ctl,early}_s0/`
  （全部 promote 到 `results/hpc-pfc/20261204-041723_v35-replay-cont`，50 MB，已取回同名本机目录，附 `SUMMARY.md`；
  scratch 上的 run 目录没删）。实际用量：ctl 10:38 h、8.74 GB；early 11:28 h、8.60 GB。
  Hoffman2 里自带的最终评估（每格 48 题，五个切分）方向相同，例如 test_env A1 L8 / L12：0.847 / 0.674 → 0.882 / 0.806，
  A5：0.757 / 0.674 → 0.854 / 0.792。
- 开发题复评（原封不动的题包，`scripts.v35_common_dev evaluate --kind nine`，每格 24 题）：
  run `~/Dev/runs/hpc_pfc/lab/20261204-152910_v35_replay_cont_{ctl,early}_devnine`；逐题对比 `20261204-153154_v35_replay_compare`
  （compare.json 里有每格的新增答对 / 新增答错题号）；图 `20261204-153156_v35_replay_cont_figs/cont.png`。

双环境，答对 / 24（P2 起点 → ctl → early）：

| | L4 | L8 | L12 |
|---|---|---|---|
| A1 | 22 → 21 → 20 | 15 → 18 → **22** | 11 → 14 → **20** |
| A3 | 22 → 23 → 23 | 19 → 18 → **21** | 16 → 15 → 16 |
| A5 | 22 → 23 → 23 | 21 → 19 → **23** | 14 → 18 → **22** |

同题号配对（early 相对 ctl，新增答对 / 新增答错，精确符号检验）：

| 题组 | n | ctl | early | +/− | p |
|---|---|---|---|---|---|
| 双环境 A1+A5 L8 | 48 | 37 | 45 | 10 / 2 | 0.039 |
| 双环境 A1+A5 L4–12 | 144 | 113 | 130 | 25 / 8 | 0.005 |
| 双环境 A3 L4–12 | 72 | 56 | 60 | 6 / 2 | 0.29 |
| 单环境 A1+A5 L4–12 | 144 | 122 | 140 | 21 / 3 | < 0.001 |
| 双环境 B0–B4（全部配对方式） | 576 | 545 | 544 | 2 / 3 | 1.0 |
| 单环境 B0–B4 | 360 | 330 | 329 | 2 / 3 | 1.0 |

B 组按任务和环境（三个 L 合计，每行 72 题；P2 → ctl → early）：B0 72 → 72 → 72；B1 同环境 70 → 71 → 71、跨环境 71 → 71 → 71；
B2 71 → 71 → 71；B3 同环境 66 → 69 → 67、跨环境 65 → 65 → 65；B4 同环境 62 → 64 → 65、跨环境 61 → 62 → 62。
单环境 B2 55 → 56 → 55，B3 63 → 64 → 66，B4 65 → 66 → 64。B 组没有可见变化（每格差 ≤ 2）。

机制（同样的追踪脚本，跑在两组的 final.pt 上；run `*_v35_replay_cont_{ctl,early}_trace`、`*_audit`）：

| | P2 起点 | ctl | early |
|---|---|---|---|
| 开发题双环境 A1+A5 L4–12 错题 | 39 | 31 | 14 |
| 其中提前跳之后再跳 | 12 | 13 | 5 |
| 准时跳之后再跳 | 6 | 4 | 2 |
| 走开时跳回 | 9 | 6 | 1 |
| 晚跳、走过 landmark | 9 | 7 | 6 |
| 过早结束 | 3 | 1 | 0 |
| 训练分布（同一批 12 个 batch）A1+A5 答对 / 383 | 323 | 330 | 354 |
| 训练分布 P(提前跳之后下一步再跳) | 23/99 | 15/80 | 19/738 |
| 训练分布 P(准时跳之后下一步再跳) | 5/1873 | 7/1884 | 1/1283 |

- early 组的 PFC 提前跳得多得多（开发题双环境 A1/A5 被接受的提前跳 467 次，ctl 72 次；训练分布 738 对 80），
  落点仍几乎都在真的下一个 landmark 上（464/467）；提前跳之后再跳的比例从约 19% 降到约 1–3%。
- 剩下最多的一类是"晚跳、走过 landmark"（6），和晚一步的标签处理（第 3 节）有关，这一轮没改。
- 开发题 L8 首尾（BEGIN/END）错误没有增加：early 组的错里没有过早结束，也没有边界项错。
- ctl 本身（P2 再训 4000 步）也比起点好一些（双环境 A1+A5 L4–12：105 → 113），early 比 ctl 再多 17 题。

## 解释（agent 的，标明推测）

- （事实，一个种子）只改提前跳那一步的标签（盖住 → 标成执行的那一跳），同预算、同 batch 续训，双环境 A1+A5 L4–12
  从 113 到 130（+25 / −8），L8 从 37 到 45；B 组不变。错题里少掉的主要是"提前跳之后再跳"和"走开时跳回"。
- （推测）对上面问题的回答：在这份权重上，教师标签的时机（准确说是提前跳那一步不给标签）能解释双环境 A1/A5 失分的大部分：
  ctl 的 31 道错里 early 组只剩 14 道。剩下的 14 道里一半是晚跳。A3 的错是计数 / 停止，不是这条机制，early 组 A3 只多对 4 道（不显著）。
  只有一个种子，需要另外两个种子确认。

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

## seed 1、2（2026-12-06 提交，进行中）

- 用户 12-06 选了"先训起点"，放在 Hoffman2 上。commit 3c956d2（`scripts/hoffman2/replay_chain_job.sh`：dual_job.sh 加上
  sweep 文件名和 `run:<TAG>` 起点；本机用极小步数试过：起点没训完时第二段直接报错退出，训完后第二段能读到起点的 final.pt）。
- Hoffman2 run `runs/hpc-pfc/20261206-043449_v35-replay-seeds`（env 8e7a8f52281e）：
  - 第一段 `job_base.sh`：P2 的 config 原样（`dual_9task_m4_probe_p2_wgt_pend.json`），seed 1、2，从
    `data/hpc-pfc/v3-m4-x32-all` 的 v3-M4 加宽起点训，tag `claude_p2_base`；2 核、13G、24 h，`--chain 2`，jobs 4313347 / 4313348。
  - 第二段 `job_cont.sh`：每个种子两组（ctl / early，和 seed 0 同样的 config），起点是本 run 里同种子的 `claude_p2_base`；
    14 h，`--chain 2`，`--after afterok:4313348`，jobs 4313375 / 4313376。
  - 预计：起点约 28 h（9500 步 × 约 10 s，加评估，分两段），续训约 11–12 h，合计约 40 h（不算排队）。
- P2 的停止规则（0.93 × 3 + 500）照旧，所以起点的步数可能因种子不同（seed 0 跑满了 8000 + 1500）。
- 跨种子时开发题的 BEGIN/END/FLOOR 来自 seed 0 的出题（题包原样）。结果出来后先看首尾错误有没有明显增加，
  再按任务书决定要不要做"只换回该种子三个标记向量"的对照。

## 重复跳：分析和建议（给本方向和其他方向）

- **是什么。** A1/A5 严格计分取每次 JUMP 后一步的报告，所以任何一次多余的跳都会多出一项。最常见的多余跳是"刚到一个
  landmark，下一步又跳到同一个 landmark"（重复跳），其次是离开几步后跳回去。在 P2 上，它们占双环境 A1+A5 L4–12 错题的
  27/39；没有一道是另一个环境的物体混进来。
- **从哪来（有轨迹证据）。** 重复跳集中在"控制器接受的提前跳"之后：P(下一步再跳 | 提前跳) 16–23%，准时跳之后只有 0.3–0.6%。
  P2 的 `mask_early_jump` 把提前跳那一步的标签遮掉（教师给的是"走"），这一跳从来不被当成到达来训。
- **因果证据（一个种子）。** 只把这一步标成执行的那一跳（`relabel_early_jump`），同预算续训后，提前跳之后再跳降到约 1–3%，
  双环境 A1+A5 错题 31 → 14，B 组不变。
- **机制（推测，还没有直接证据）。** PFC 的输入里没有自己上一步的动作；提前跳不被训练成"到达"，GRU 没学会"刚才那一跳已经算数"，
  下一步读到这个 landmark、blank 很低，就做了它在"第一次读到 landmark"时学到的动作。`cmd_{t-1}`（传出副本）变体可以直接检验这一点。
- **对其他方向的建议（由用户 / Astra 决定）。**
  - 只要还用这套模仿训练（DAgger 控制器 + `ContextOracle`），建议用 `relabel_early_jump: true`、`mask_early_jump: false`
    代替 P2 的设置；ctl 走新代码和旧代码逐位相同，改动只在被接受的提前跳那几步。
  - 去掉辅助 loss、改用只看答案的训练时，这个标签问题自然消失，但"多跳一次"这种错可能以别的形式出现。
    `scripts/v35_replay_diag.py` 可以直接对任何 dual 九任务 checkpoint 做同样的逐题分类（`--run <run 目录> --no-check`）。
  - pending 掩码（`min_jump_blank` + `pending_trace`）遮掉的是 PFC 晚一步、照再问跳了的那一步，留下的是 PFC 走了的那一步的
    JUMP 标签；和旧仓库的 c2' 相反。下面"晚跳标签对照"要检验它。

## 建议的下一步（用户 2026-12-06 同意的顺序，新开窗口执行）

1. **A3 诊断（不训练，先做）。** A3 L8 是九个任务里最低的一格（Hoffman2 评估 0.77–0.80）。错多在 k = L 时走到 END 才停、
   或早停一格。用同样的逐题追踪分清：是 END 成了强的"停"线索，还是 PFC 的计数在最后一格偏了一格；再决定改标签、改 k 的分布，
   还是记成计数能力的边界。
2. **晚跳标签对照（第二个变量）。** 修正组剩下的错里最大的一类是"晚跳、走过 landmark"（双环境 14 道里 6 道）。
   从 early 组的 final.pt 出发同预算续训，两组只差晚一步那两步的标签处理（c2' 的另一半）。可以和 seed 1、2 并行（Hoffman2 约 11 h）。
3. **`cmd_{t-1}` 输入（独立可选变体）。** 检验重复跳是不是"PFC 不知道自己刚跳过"；核对旧 checkpoint 的输入列和默认行为。
4. **长程。** 在新抽的题上（不动开发题）不训练地测 L16、L24 的双环境回放，看在哪个长度、因为什么开始坏。
- 同时：seed 1、2 在 Hoffman2 上跑（上一节）。结果出来后用同样的开发题逐题对比，三个种子一起报；看首尾错误决定要不要做
  "只换回该种子三个标记向量"的对照。三个种子、候选权重冻结以后，再请 Codex 生成最终确认题。
