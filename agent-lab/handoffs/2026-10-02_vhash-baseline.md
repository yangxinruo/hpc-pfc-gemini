# Vector-HaSH 基线：原样跑通 Fig. 2–3（scaffold 与 cue 回忆）

- 日期 / branch / 最后一个 commit：2026-10-02 / `lab/vhash-baseline` / 本 handoff 所在的 commit（基线 run 用的代码是 `e51dc26`，汇总是 `7efac5d`）
- 任务和结束条件：不改代码，原样跑通 `~/Dev/external/vector_hash` 中 Fig. 2–3 的 notebook，记下基线数字；写 handoff；提出 agent-lab 的代码结构给用户确认。
- 对应 PLAN.md：阶段 1"搭底座"——"原样跑通 Vector-HaSH，复现路径积分与 cue 回忆，记下基线数字"。
  本次完成的是 **scaffold 与 cue 回忆**；**路径积分不在 Fig. 2–3 里**，还没做（见"建议的下一步"）。

## 做了什么

- 改动的文件（都在本 branch）：
  - `agent-lab/scripts/run_external_notebook.py`：用 nbclient 在模型自己的 `.venv` 里执行 notebook 的副本（原文件只读）。
    按 config 决定 cell 顺序、哪些 cell 允许抛哪种异常、对 notebook 自带开关做文本替换（逐条记进 run_meta）、
    在哪些 cell 后把变量存成 `.npz`，以及环境变量。注入的 cell（开头设 seed、检查解释器；变量 dump）在 metadata 里标了 `injected`。
    每个 run 写 `run_meta.json`、`run.log`、`executed.ipynb`、`figures/`、`dumps/`。
  - `agent-lab/configs/vhash_baseline/{fig2,fig2_generalization,fig3}.json`
  - `agent-lab/scripts/summarize_vhash_baseline.py`：从 dump 生成基线表（按 seed 平均），写 `summary.md/json`。
  - `.gitignore`：`/.claude/worktrees/` → `**/.claude/worktrees/`。session 从 `agent-lab/` 启动时，worktree 建在
    `agent-lab/.claude/worktrees/`，原规则只匹配根目录。注意中间带斜杠的模式（`.claude/worktrees/`）同样会被锚定，所以必须加 `**/`。
    **合并到 main 之前，主目录的 `git status` 仍会显示 `?? agent-lab/.claude/`。**
  - `docs/external.md`：vector_hash 的环境、运行方式、坑。
  - 本 handoff。
- repo 外的改动：
  - 建了 `~/Dev/external/vector_hash/.venv`（系统 `/usr/bin/python3` 3.9.6；作者 notebook 是 3.9.7），
    装了 `numpy==1.26.4 scipy matplotlib tqdm nbclient nbformat ipykernel`（scipy 1.13.1、matplotlib 3.9.4；完整列表见各 run 的 `pip_freeze`）。
    clone 里只多了未跟踪的 `.venv/`，跟踪的文件没有改动（每个 run 的 `external.modified` 为空）。kernel 的 matplotlib / IPython 缓存放在 `.venv/var/`。
  - 删除了本 worktree 的 `config.worktree` 里错误的 `core.hooksPath`（指向不存在的 `agent-lab/tools/hooks`，pre-commit hook 因此不运行）；
    现在继承主配置的 `tools/hooks`。之后的 commit 都经过了 hook。
  - branch 从自动生成的 `claude/phase-1-baseline-setup-d0bc61` 改名为 `lab/vhash-baseline`。

### 怎样算"原样"（做过的选择）

- **notebook 不设 seed。** 开头注入 `numpy.random.seed(s)` / `random.seed(s)`（代码只用 numpy 全局 RNG）。每个 config 跑 seed 0、1、2。
- **Fig. 2**（`Scaffold_testing_Fig_2.ipynb`）：cell 0–6 按顺序执行，参数全用 notebook 默认值。
- **Fig. 2 泛化变体**：唯一的改动是 cell 3 里 notebook 自带的开关 `test_generalization='no'` → `'yes'`（notebook 注释说 cell 5 的泛化图要这样跑）。
- **Fig. 3**（`Full_model_testing_Fig_3.ipynb`）：按作者的 `execution_count` 顺序执行 0,1,2,3,**6**,4,5,8,9,10,11。
  cell 4（cue 吸引域）和 cell 5（新奇检测）用到的 `pbook/Wpg/Wgp/thresh` 定义在 cell 6 里、读 miniImageNet 之前；
  cell 6 随后在 `np.load` 处抛 `FileNotFoundError`（数据不在 repo 里，路径是 clone 外的 `../../`），这是预期的。cell 7（彩色 miniImageNet）跳过。
- **没跑**：`autoencoder_assoc_mem_Fig_3.ipynb`（Fig. 3 的 autoencoder 基线；需要 tensorflow 和 miniImageNet）。
- **`OPENBLAS_NUM_THREADS=4`**（写在 config 的 `env` 里）。numpy 1.26.4 的 wheel 用 OpenBLAS；默认线程数下，
  在这台 M4 Pro 上有其他进程时，3600×600 的 `pinv` 要 102 s，限制到 4 线程是 0.1 s。第一轮 Fig. 3 因此在 cell 2 跑了 70 多分钟仍未结束，被我停掉。
  **核对过：Fig. 2 和泛化变体共 6 个 run，默认线程和 4 线程的 dump 逐位相同。**

## 结果

完整表格：`~/Dev/runs/hpc_pfc/lab/20261002-041759_vhash_baseline_summary/summary.md`（所有数值在同目录 `summary.json`）。
下面是要点，均为 3 个 seed 的均值 ± 标准差（标了的除外）。共同设置：grid 周期 λ = [3,4,5]（模块大小 λ² = 9,16,25，Ng = 50），Npos = 3600。

**Fig. 2：scaffold（grid ↔ place），notebook 默认 Np ∈ {25, 350}，Niter = 2，无噪声**

| | Np = 25 | Np = 350 |
|---|---|---|
| 容量（notebook 定义：已训练模式上的**平均**误差 ≤ 0.001） | 1（3 个 seed 都是） | 3600（3 个 seed 都是） |
| 训练 101 个后，其中是精确不动点的比例 | 0.185 ± 0.041 | 1.000 |
| 训练 3501 个后，同上 | 0.060 ± 0.020 | 1.000 ± 0.001 |
| 泛化：训练前 101 个位置后，3600 个位置中的不动点数 | 170 ± 39 | 3110 ± 172 |
| 泛化：训练前 501 / 3501 个后 | 212 ± 60 / 215 ± 70 | 3597 ± 1 / 3598 ± 2 |

- Np = 350、k ≥ 501 时，3600 个位置里不是不动点的个数随 k 波动：seed 0 为 0–3，seed 1 为 0–2，seed 2 为 3–10
  （首次全部是不动点：seed 0 在 k = 701，seed 1 在 k = 801，seed 2 从未出现）。不动点个数不随 k 单调增加。

**Fig. 2：scaffold 吸引域**（Np = 400，`W_gp` 用全部 3600 个位置做 Hebbian 训练，1 次迭代，100 次噪声抽样；横轴 |noise|/|hpc|）

| 0 | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 | 5.0 | 10.0 |
|---|---|---|---|---|---|---|---|
| 0.999 | 0.998 | 0.990 ± 0.005 | 0.949 ± 0.011 | 0.846 ± 0.015 | 0.527 ± 0.008 | 0.143 | 0.015 |

- p(correct) 在 |noise|/|hpc| = 3.5 处首次低于 0.5（3 个 seed 都是）。
- **零噪声下也有少数位置不是不动点**：seed 0 有 2 个（863、3599），seed 1 有 5 个，seed 2 有 1 个，位置各不相同。

**Fig. 3：完整模型 cue 回忆**（cue 是存储的模式本身，不加噪声；s → p → g（CAN）→ p → s；Np = 400，Ns = 3600，Niter = 1；sensory 是随机 ±1）

| Npatts | 1–401 | 601 | 1001 | 2001 | 3401 |
|---|---|---|---|---|---|
| s 的错误 bit 比例 | 0 | 0.080 | 0.208 | 0.309 | 0.358 |
| 每个输入 bit 的 MI | 1.0 | 0.599 | 0.263 | 0.108 | 0.059 |
| MI per bit × Npatts | = Npatts | 360 | 263 | 216 | 201 |

- place 状态的误差：seed 0、2 在所有 Npatts 下都是 0（< 1e-17）；seed 1 从 Npatts = 1801 起不为 0，2401 起再增大一档
  （按数值换算，相当于先有 1 个、后有 2 个 place 模式回忆错了）。
- cue 吸引域（Npatts = 600；比较对象是"干净 cue 的输出"，**不是**存储的模式）：翻转 10% bit 时 p = 0.995，
  20% 时 0.942 ± 0.010，30% 时 0.668 ± 0.022，40% 时 0.114，50% 时 0。
- 新奇检测（平均 place 活动落在 μ ± 2σ 之外判为新）：TP 约 0.955，几乎不随 Npatts 变化；TN 从 0.98（Npatts = 401）
  降到最低 0.755（2001），再回到 0.88（3201）。

**Fig. 3：Hopfield 基线**（干净 cue，最多 100 次迭代；3 个 seed × 每个 notebook 自带的 10 次）

| | 平均 overlap 首次 < 0.99 | 主要数字 |
|---|---|---|
| 全连接 Hebbian，N = 708 | Npatts = 91 | MI per bit：0.998（51）→ 0.786（101）→ 0.105（151）→ 0.051（791） |
| 稀疏连接，N = 7071，γ = 0.01 | Npatts = 21 | overlap：0.906（21）→ 0.043（41）→ 0（≥ 61） |

**和作者保存在 notebook 里的图对照**：这些曲线都一致——Fig. 2 容量（25 → 约 0，350 → 3600）、
Fig. 2 吸引域（≈ 3 时约 0.5）、Fig. 3 的 MI 曲线（400 以前为 1，3400 时约 0.06）、cue 吸引域（0.3 时约 0.7，0.4 时约 0.12）、
新奇检测（TN 在约 2000 处最低，约 0.8）、两种 Hopfield。作者的图只有一次 run，所以只能做定性对照。

**失败或放弃的尝试**
- 第一轮 Fig. 2 seed 1 和第一轮 Fig. 3 被我停掉（目录名加了 `_aborted`）：前者因为 3 个 run 同时跑把 CPU 占满，后者是上面说的 OpenBLAS 问题。
- 第一轮 Fig. 2 / 泛化变体的 6 个 run（默认线程）保留着，和最终结果逐位相同，只作为线程数的核对。
- 两个旧的汇总目录加了 `_superseded`（汇总脚本措辞修正前生成的）。

## 解释（agent 的看法，需要用户判断）

- **构造使然 vs 发现。**
  - 干净 cue 下 s → p 这一步是精确的，这是**构造使然**：`W_ps` 是对 sbook 的伪逆，Ns = 3600 ≥ Npatts，
    随机 ±1 的列线性无关，所以 `W_ps s_k = p_k` 精确成立。p → s 的读出 `W_sp` 是对 pbook（Np × Npatts）的伪逆，
    Npatts ≤ Np 时精确，超过之后只能做最小二乘。所以"400 个模式以内零误差、之后逐渐退化（memory continuum）"的拐点
    按构造就在 Np；除了 seed 1 里少数几个 place 错误，退化都发生在 p → s 这一步。
  - place 误差和零噪声下少数位置不是不动点，我**推测**是同一个原因：p → g 的 `W_gp` 是 Hebbian（`train_gcpc` = 1/N · g pᵀ），
    不是伪逆，会有串扰。这个推测**没有单独验证**。
  - notebook 的"容量"按平均误差算，所以 Np = 350 时即使有 1–2 个位置出错，容量仍记为 3600。
- **对 PLAN 的含义（推测）。**
  - **PFC → LEC 内容线索**：PFC 经低秩投影给出的 s̃ 不会是干净的 ±1 模式。所以更相关的基线是 cue 吸引域：
    Npatts = 600 时翻转 20% 仍有 94% 正确，30% 时降到 67%。之后应该用"低秩 / 带噪的 s̃"来测，不能用干净 cue。
  - **CA1 比较层**：PLAN 里的预测 ŝ = D h 就是这里的 `W_sp p`。Npatts ≤ Np 时 ŝ 精确；Npatts > Np 时，
    即使在熟悉的位置，ŝ 也有 8%（601）到 36%（3401）的 bit 错误。所以 CA1 误差 e 在熟悉位置不会接近 0，
    sanity check"熟悉与新位置的误差分布能分开"会受 Npatts / Np 影响。建议 CA1 的 sanity check 先在 Npatts ≤ Np 下做，再扫 Npatts / Np。
  - **新奇信号**：Vector-HaSH 自己的新奇检测（平均 place 活动）在 Npatts 约 2000 时 TN 只有约 0.76，可以作为 CA1 新奇信号的对照。
  - **1D / 2D**：Fig. 2–3 的位置顺序是按中国剩余定理排的，相邻编号的位置在空间上并不相邻；
    这些数字只涉及"存了哪些状态"，和空间排列无关。PLAN 里"先 1D 后 2D"要等路径积分的实验来回答。
- **建议更新的结论 / 决策**（由用户确认）：
  - `docs/PLAN.md` 阶段 1 的"复现路径积分与 cue 回忆"可以拆成两步，cue 回忆这一步已完成。
  - 是否把汇总（164 KB）放进 `evidence/`，由用户决定。

## 复现

```bash
cd agent-lab
PY=~/Dev/external/vector_hash/.venv/bin/python
for s in 0 1 2; do $PY scripts/run_external_notebook.py --config configs/vhash_baseline/fig2.json --seed $s; done
for s in 0 1 2; do $PY scripts/run_external_notebook.py --config configs/vhash_baseline/fig2_generalization.json --seed $s; done
for s in 0 1 2; do $PY scripts/run_external_notebook.py --config configs/vhash_baseline/fig3.json --seed $s; done   # 每个约 8 分钟
$PY scripts/summarize_vhash_baseline.py <上面 9 个 run 目录>
```

run 目录（都在 `~/Dev/runs/hpc_pfc/lab/`）：

- Fig. 2：`20261002-035942_vhash_fig2_seed0`、`20261002-040028_vhash_fig2_seed1`、`20261002-040114_vhash_fig2_seed2`
- 泛化：`20261002-040200_…_seed0`、`20261002-040246_…_seed1`、`20261002-040331_…_seed2`（`vhash_fig2_generalization`）
- Fig. 3：`20261002-035942_vhash_fig3_seed0`、`20261002-040814_vhash_fig3_seed1`、`20261002-040815_vhash_fig3_seed2`
  （seed 1、2 的 `dirty = true`：启动时本 handoff 有未提交的修改，代码和 `e51dc26` 相同，diff 在 `uncommitted.patch` 里）
- 汇总：`20261002-041759_vhash_baseline_summary`

## 建议的下一步

1. 用户确认下面的 agent-lab 结构，然后建 `agent-lab/.venv` 和包（装包前列清单）。
2. **路径积分基线**：Fig. 2–3 没有路径积分。候选 notebook：`Grid_place_tuning_curves_and_additional_expts_Fig1_4_6`（含 `pos60by60`、速度）、
   `11Rooms_11Maps_Fig_4`、`SplitterCells`、`VectorHASH_minimal_MLP_seq_Fig_5`。需要用户选：哪个对应 PLAN 里的 T0。
3. 在 agent-lab 里重写最小的 Vector-HaSH（grid code、CAN、scaffold、sensory 绑定、路径积分），用本次的数字做回归测试；
   如果用同样的 seed、按同样顺序调用 numpy 的全局 RNG，有可能做到逐位相同（未验证）。
4. 之后是 CA1 比较层的 sanity check（见"解释"里关于 Npatts / Np 的建议）。
5. 可选：扫 Np 找 scaffold 的阈值（notebook 默认只有 25 和 350 两个点）；用带噪 cue 扫容量（`pflip > 0`）；
   miniImageNet 实验（要下载数据集，先问用户）。

## 提议：agent-lab 的代码结构（待用户确认，尚未实施）

```text
agent-lab/
├── pyproject.toml        # 包名、依赖（宽松版本）、pytest 设置
├── requirements.lock     # pip freeze 的精确版本；装新包后更新（pod 上用它重建环境）
├── .venv/                # 已被 gitignore
├── hpcpfc_lab/           # 可 import 的包（flat layout，不用 src/ 目录，避免和 legacy 的 `src` 混淆）
│   ├── __init__.py
│   ├── paths.py          # 读 HPC_PFC_RUNS / HPC_PFC_EXTERNAL；建 run 目录；写 run_meta.json（+ uncommitted.patch）
│   ├── hpc/              # 自己重写的 Vector-HaSH：grid code、CAN、path integration、scaffold、sensory 绑定
│   │                     #   需要时从 vector_hash 复制小段，注释写明来源 repo / 文件 / commit / MIT
│   ├── ca1.py            # CA1 比较层（阶段 1 下一步）
│   └── pfc/              # 阶段 2
├── scripts/              # 可运行入口：从 agent-lab/ 用 `python -m scripts.<name>` 运行
│   └── external/         # 在第三方模型自己的 .venv 里运行的脚本（本次的两个脚本挪到这里）；
│                         #   只能用标准库 + 该 venv 里的包，不 import hpcpfc_lab
├── configs/              # 实验 config（JSON；需要时再考虑 YAML）
├── tests/                # pytest
├── handoffs/
└── legacy_level12/       # 冻结
```

需要用户决定的点：

1. **包名**。建议三个区域用同一个前缀：`hpcpfc_core`（core）、`hpcpfc_shared`（shared）、`hpcpfc_lab`（agent-lab）。
   互不相同、都不叫 `src`，从 import 语句一眼看出代码来自哪个区域。备选：`lab`（短，但太泛）、`agentlab`。
2. **Python 版本**：建议用 Homebrew 已有的 `/opt/homebrew/bin/python3.13` 建 `agent-lab/.venv`（torch 有 3.13 的 macOS arm64 wheel）；
   `pyproject.toml` 里写 `requires-python = ">=3.11"`，给 pod 留余地（RunPod 镜像的 Python 版本到时再确认）。
3. **依赖放哪**：建议 `pyproject.toml` 写宽松依赖（`torch`、`numpy`、`scipy`、`matplotlib`，dev 组里放 `pytest`），
   `requirements.lock` 记精确版本。legacy 的做法是依赖只写 `requirements.txt`、`pip install -e . --no-deps`，也可以沿用。
4. **shared 的接入**：shared 有 `pyproject.toml` 以后，在 agent-lab 的 venv 里 `pip install -e ../shared`。shared 归用户管，结构由用户定。
5. **numpy 的 BLAS**：numpy ≥ 2.0 的 macOS 14+ wheel 用 Accelerate，不会碰到本次的 OpenBLAS 线程问题；agent-lab 建议直接用 numpy 2.x。
6. **测试**：本次的两个脚本没有写单元测试（agent-lab 的 pytest 环境还没定），是靠实际运行和逐位对比来验证的。结构定下来后补上。
