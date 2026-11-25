# v1.2 M2e：A4（X 和 Y 谁先，只给答案）用 REINFORCE 训练

- 日期 / branch / 最后一个 commit：2026-11-05 至 11-06 / `claude/admiring-wiles-ec8b70`（从 M2d 的 `c65c126` 出发）/
  - 实现 `f9c6919`；画图 `a132876`、`7e07fd5`、`ee96171`；Hoffman2 脚本 `1ef27ab`；新 Adam + warmup `e615452`；
  - fail check 改成列表、`v11_m2_stop_at.py` `aee6dd1`；读答案的诊断 `7c32736`；M2e-cue `df1ff26`。
  - 三个正式 run 的 run_meta 是 `ee96171`，dirty = false。本 handoff 在其后的 commit。
- 任务和结束条件：按 M2d 的结论，A4 的指令和线索用 REINFORCE 训练，A1、A2、A3、A5 照 M2c 混着练。决定在哪跑（本机 / Hoffman2），
  先做不训练的检查，再试跑，再正式训练；结果画成图。
- 对应 PLAN.md：里程碑 M2 的 M2e；模型规格 v1.2 第 8 节（"都不行就对指令和线索用 REINFORCE"）；M2d handoff 的"建议的下一步"。

## 一句话结果

**REINFORCE 学会了"跳到 X 再沿列表走"，但没学会走的时候拿 Y 去比，所以长 L 停在 0.63–0.82，三个 seed 都没过 0.9。**
诊断显示 HPC 每一格都读对了，缺的是 PFC 走路时的 cue。用户 11-06 选了"只监督 cue"（M2e-cue），已经在跑，另写 handoff。

## 做了什么

### 设置（用户 11-05 同意的）

- A4 的行上切掉答案经 HPC 回到指令和线索的梯度（straight-through 不传），其他规则照 M2c。
  所以 A4 的答案交叉熵只训练答案头、GRU 和读出层；指令和线索只靠 REINFORCE。
- 判据 0.9（所有规则、L ≤ 16、训练切分，连续 3 次）；1 万步时 A4 训练切分在所有 L 上的平均 < 0.7 就停下商量。
- 用户在第一批 run 的第 3000 步加了第二个条件：1 万步时 A4 在 L = 8、12、16 上的平均也要 ≥ 0.7（L = 2–4 靠 PFC 自己记就能答对，会把平均抬高）。
- 检查和试跑在本机（M4 Pro）。正式训练也在本机跑了：约 1 s/step，3 个 seed 并行。Hoffman2 的脚本写好了（`scripts/hoffman2/`），没在 cluster 上试，等用户给账号信息。

### agent 定的训练细节

- 每个 batch：A1、A2、A3、A5 共 64 题（照 M2c）加 A4 32 题，(L, D) 均匀。
- 奖励 = 答对；基线按 L 的滑动平均（decay 0.9，从 0.5 起）；每个 episode 按查询步数平均，所以每题权重一样。
- 熵正则只给指令（0.01），线索的是 0。
- 起点：各 seed 的 M2c `final.pt`；**新的 Adam，学习率前 500 步线性升上去**（见下面"失败的尝试"）。

### 代码（都在 `agent-lab/` 下）

- `hpcpfc_lab/tasks/reinforce.py`（新）：REINFORCE 的项、按 L 的基线、A4 的轨迹统计（策略分类、跳转、用了几步）。
- `hpcpfc_lab/model/st.py`：`choose()` 支持硬的行（不传 straight-through 梯度）和按 softmax 抽样的行。
- `hpcpfc_lab/tasks/mixed.py`（`mark_rl`）、`train.py`（`rl_*`、`lr_warmup`）、`m2_train.py`（基线进 checkpoint，续跑逐位相同；评估记 A4 在做什么）、
  `curriculum.py`（`fail_check` 是条件的列表，每条可以只看部分 L）。
- `scripts/v11_m2e_check.py`（不训练的检查）、`scripts/v11_plot_m2e.py`（图和报告）、`scripts/v11_m2_stop_at.py`（从外面把 run 停在最新 checkpoint）、
  `scripts/v11_m2e_readout.py` + `scripts/v11_plot_m2e_readout.py`（读答案的诊断）。
- `configs/v11/m2e_train.json`；`tests/test_v11_reinforce.py`。

## 结果

### 不训练的检查（`20261105-172750_v11_m2e_check`，全过）

- 用新代码重跑 M2c 的前几步和第 0 步评估：逐位相同。
- 切梯度：A4 行上答案对指令、线索 logits 的梯度正好是 0，其他行不变。
- A4 的 oracle（比较、扫描）在 M2 的管道里：所有 L ≥ 0.99。
- 计时：约 1 s 一步训练，一次周期评估约 30 s。

### 失败的尝试和修掉的问题

1. **沿用 M2c 的 Adam 状态，梯度爆炸**（试跑 `pilotA/B`，`a132876`）：
   - 70 步内，旧规则的辅助指令损失从 0.007 升到 0.10–0.15，它经 HPC 的梯度冲到 1.1e7。REINFORCE 和 A4 的答案项都在 1 以下。
   - 换成新 Adam：最大 145；再加 500 步 warmup：最大 5，辅助指令损失 0.003（`e615452`）。
2. **续跑测试第一次无效**：`pgrep -f "python -m ..."` 匹配到的是 caffeinate 外壳，pilot 2B 原来的进程没被杀，和续跑的进程同时在写。
   改成杀 `MacOS/Python -m ...` 后重做（`resumeA/B`，120 步，第 50 步后杀掉续跑）：参数、history、评估、基线、优化器状态、warmup 的学习率、torch 随机数逐位相同。
3. **6000 步的检查没发生**：后台 watcher 里 zsh 不拆分文件列表变量，一直没触发。对 run 没影响；6000 步的数字事后从 log 里补看了。
4. **A1 的暂时崩塌**：试跑 2 在约 650 步、正式 seed 0 在约 750 步，A1 前两个答案对、之后错（和 M2c seed 2 的崩一样），约 2250 步后自己恢复。seed 1、2 没崩。

### 正式训练（`20261105-180856/180859/180901_v11_m2e_train_s0/1/2`）

| seed | 1 万步时 A4 长 L 平均 | 结果 | 停在 | final：A4 L = 8 / 12 / 16（训练切分） | 平均 |
|---|---|---|---|---|---|
| 0 | 0.838 | 继续 | 25000（agent 停，用户同意） | 0.840 / 0.832 / 0.783 | 0.818 |
| 1 | 0.724 | 继续 | 25000（同上） | 0.750 / 0.725 / 0.717 | 0.731 |
| 2 | 0.656 | **没过长 L 条件**，停 | 10000 | 0.693 / 0.595 / 0.590 | 0.626 |

- seed 2 的 run 早于长 L 条件，条件由外部 watcher 执行（`stop_note.json`）。seed 0、1 从约 8000 步起长 L 不再上升，用户 11-06 同意停下把 CPU 给 M2e-cue；
  停在 latest.pt（25000），final evaluation 已跑。
- 三个 seed 都没有一次达到判据。
- A4 的 final 在测试区域、测试物体上和训练切分几乎一样（相差 ≤ 0.03）；L = 24（没训练过）seed 平均 0.66。
- **旧规则没受影响**：A1、A2、A5 final ≥ 0.99；A3 seed 平均 ≥ 0.97（各 seed 最低 0.94，L = 24 平均 0.96、最低 0.90）。
  和 M2c 的 final 相比，A3 低 0.01–0.03，其余在 ±0.005 以内（`m2e_final.png` 右下）。
- 图和报告：`~/Dev/runs/hpc_pfc/lab/20261105-180856_v11_m2e_train_s0/figures_final/`
  （`m2e_training.png`、`m2e_eval.png`、`m2e_a4_steps.png`、`m2e_final.png`、`m2e_report.txt`）。

### 三个 seed 学到了什么（1 万步，L = 16 重放；图 `20261105-180901_v11_m2e_train_s2/figures_step10000/m2e_step10000_strategies.png`，由 scratch 脚本画，没进 repo）

- seed 0：跳到 X，往回走到 BEGIN。
- seed 1：跳到 X，往前走到 END。
- seed 2：跳到 BEGIN，走几步就离开列表，没有成形的策略。
- 都没学出"跳 X 再跳 Y"（比较策略，final 里 < 1%）。L = 2–4 主要靠不跳转、PFC 自己记住。
- 第 15000 步：seed 1 学成"走到 END 就答 Y 先"的捷径：路上有 Y 时 0.0–0.2 答对，没有时 0.98–1.0。

### 读答案的诊断（不训练，`7c32736`；`20261105-223824_v11_m2e_readout`（1 万步，3 个 seed）、`20261105-223924_v11_m2e_readout`（15000 步，seed 0、1））

问题：seed 0、1 已经走完了决定答案的那段（seed 0 84–94% 的 episode），为什么只答对约 0.8？每个 (seed, L) 500 题，L = 8、12、16，贪心选择。

| 量 | 结果 |
|---|---|
| 走路时 HPC 送回的物体对不对 | 100%（Y 那一格也是） |
| 走路时 PFC cue Y 的比例 | seed 0 11–17%，seed 1 1%（seed 1 cue X 31–45%） |
| 失配 n 能不能标出 Y 那一格（AUC） | 0.42–0.58 |
| 走完后对 z 的线性 probe（5 折交叉验证） | 0.67–0.78，和答案头差不多；最后一步也一样 |
| 走完后强制"不动" | 不变好（0.71–0.81 → 0.62–0.77） |
| **把走路时的 cue 换成 Y（权重不变）** | n 的 AUC 0.92–1.00；probe 0.78–0.95；seed 0 的答对率涨 2–5 个点，seed 1 不变（可能因为答案头没学过读这个信号） |

## 解释

**确定的**

1. 瓶颈不在 HPC，也不在"走没走完"：HPC 每格读对；走完以后答案根本没进 z。
2. 原因是走路时的 cue：CA1 在没有观察的步上比较的是 cue 和读出，PFC 不 cue Y，n 就不带"这格是不是 Y"的信息。
   把 cue 换成 Y 以后这个信息就在 n 里、也进了 z。
3. 设计好的扫描 oracle 本来就是"走的时候 cue Y，靠 n 的下降发现 Y"。REINFORCE 学到了走，没学到 cue。

**推测（没验证）**

1. REINFORCE 学不到 cue，可能因为单步 cue Y 的好处要等答案头学会读 n 才有，而且 Y 是约 100 个选项之一。线索的熵正则是 0，探索也少。
2. 1 万步时长 L 的差别（0.84 / 0.72 / 0.66）主要来自走路策略是否成形，而不是读答案的能力，三个 seed 读答案都差。

## 复现

```bash
cd agent-lab
.venv/bin/python -m scripts.v11_m2e_check --config configs/v11/m2e_train.json --seeds 0 1 2
# 正式训练：每个 seed 一个进程（实际是 caffeinate -i nohup ... &，3 个并行）
.venv/bin/python -m scripts.v11_m2_train --config configs/v11/m2e_train.json --seed 0 --threads 4 --tag v11_m2e_train
# 从外面停在最新 checkpoint，再续跑只做 final evaluation
.venv/bin/python -m scripts.v11_m2_stop_at --run <run 目录> --reason "<原因>"
.venv/bin/python -m scripts.v11_m2_train --resume <run 目录> --threads 4
.venv/bin/python -m scripts.v11_plot_m2e --runs <三个 run 目录> --out <目录>
.venv/bin/python -m scripts.v11_m2e_readout --runs <run 目录> --step 10000
.venv/bin/python -m scripts.v11_plot_m2e_readout --run <readout 目录>
.venv/bin/python -m pytest
```

可以删的 run（用户定）：`20261105-172736/172737_v11_m2e_pilotA/B_s0`（旧 Adam，爆炸）、`20261105-174615/174616_v11_m2e_pilot2A/B_s0`（续跑测试无效）、
`20261105-192546/192547_v11_m2e_resumeA/B_s0`（续跑测试，只有 120 步）、`20261105-172510_v11_m2e_check`（只有 seed 0、代码未提交时的检查，
后来在 `a132876` 上对 3 个 seed 重跑）。

## 建议更新（由用户确认）

- `docs/PLAN.md`："当前阶段"加 M2e 完成（本 handoff）、M2e-cue 进行中。
- `docs/decisions.md` 加"2026-11-05 M2e"：A4 切梯度只在 A4 上、判据 0.9、两个 fail check；训练细节（新 Adam + warmup，基线、熵）；结果和诊断；
  "2026-11-06 M2e-cue：A4 走路时的 cue 用交叉熵训向 Y，jump 的 cue 仍用 REINFORCE"。
- 模型规格 v1.2 第 8 节（Obsidian，用户改）：纯 REINFORCE 学得到走路、学不到比较对象。

## 建议的下一步

- M2e-cue（已在跑，`configs/v11/m2e_cue_train.json`）：看 1 万步时有没有形成走路策略、n 能不能标出 Y、长 L 有没有超过 M2e。结果另写 handoff。
- 备选（规格第 8 节最后一步）：比较 oracle 监督 A4 的指令和线索，之后撤掉。
- Hoffman2：等账号信息（用户名、Slurm account、highp、节点能否上网、用 branch push 还是 git bundle）。
