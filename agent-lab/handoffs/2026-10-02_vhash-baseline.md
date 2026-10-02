# Vector-HaSH 基线：原样跑通 Fig. 2–3（scaffold 与 cue 回忆）

- 日期 / branch / 最后一个 commit：2026-10-02 / `lab/vhash-baseline` / （见 `git log`，本 handoff 所在 commit）
- 任务和结束条件：不改代码，原样跑通 `~/Dev/external/vector_hash` 中 Fig. 2–3 的 notebook，记下基线数字；写 handoff；提出 agent-lab 的代码结构给用户确认。
- 对应 PLAN.md：阶段 1"搭底座"——"原样跑通 Vector-HaSH，复现路径积分与 cue 回忆，记下基线数字"中的 **cue 回忆** 部分（Fig. 2–3 不含路径积分，见下）。

## 做了什么

- 改动的文件：
  - `agent-lab/scripts/run_external_notebook.py`：用 nbclient 在模型自己的 `.venv` 里执行 notebook 的副本（原文件只读）。
    按 config 选择 cell 顺序、允许指定 cell 抛指定异常、对 notebook 自带开关做文本替换（逐条记进 run_meta）、
    在指定 cell 后把变量存成 `.npz`。注入的 cell（开头设 seed、检查解释器；变量 dump）在 metadata 里标了 `injected`。
  - `agent-lab/configs/vhash_baseline/{fig2,fig2_generalization,fig3}.json`
  - `agent-lab/scripts/summarize_vhash_baseline.py`：从 dump 生成基线表（按 seed 平均）。
  - `.gitignore`：`/.claude/worktrees/` → `**/.claude/worktrees/`（session 从 `agent-lab/` 启动时 worktree 建在
    `agent-lab/.claude/worktrees/`，原规则只匹配根目录；中间带斜杠的模式会被锚定，所以必须加 `**/`）。
  - `docs/external.md`：补充 vector_hash 的环境和运行记录。
  - 本 handoff。
- repo 外的改动：
  - 建了 `~/Dev/external/vector_hash/.venv`（系统 `/usr/bin/python3` 3.9.6；作者 notebook 是 3.9.7），
    装了 `numpy==1.26.4 scipy matplotlib tqdm nbclient nbformat ipykernel`（实际版本见各 run 的 `run_meta.json` 里的 `pip_freeze`）。
    clone 里只多了未跟踪的 `.venv/`；kernel 的 matplotlib / IPython 缓存放在 `.venv/var/`，没有写进 home。
  - 删除了本 worktree 的 `config.worktree` 里错误的 `core.hooksPath`（指向不存在的 `agent-lab/tools/hooks`，导致 pre-commit hook 不运行）；
    现在继承主配置的 `tools/hooks`。
  - branch 从自动生成的 `claude/phase-1-baseline-setup-d0bc61` 改名为 `lab/vhash-baseline`。
- 关键设计选择和假设：见"结果"之前的"怎样算原样"。

### 怎样算"原样"

- **notebook 不设 seed。** 开头注入 `numpy.random.seed(s)` / `random.seed(s)`；代码用的都是 numpy 全局 RNG。
- **Fig. 2**（`Scaffold_testing_Fig_2.ipynb`）：cell 0–6 按顺序执行，参数全用 notebook 默认值。
- **Fig. 2 泛化变体**：唯一的改动是 cell 3 里 notebook 自带的开关 `test_generalization='no'` → `'yes'`
  （notebook 注释说 cell 5 的泛化图需要这样跑）。
- **Fig. 3**（`Full_model_testing_Fig_3.ipynb`）：按作者的 `execution_count` 顺序执行 0,1,2,3,**6**,4,5,8,9,10,11。
  cell 4（cue 吸引域）和 cell 5（新奇检测）用到的 `pbook/Wpg/Wgp/thresh` 定义在 cell 6 里、读 miniImageNet 之前；
  cell 6 随后在 `np.load` 处抛 `FileNotFoundError`（数据不在 repo 里，路径还是 clone 外的 `../../`），这是预期的。cell 7（彩色 miniImageNet）跳过。
- **没跑**：`autoencoder_assoc_mem_Fig_3.ipynb`（Fig. 3 的 autoencoder 基线；需要 tensorflow 和 miniImageNet）。

## 结果

（见下文各表）

## 复现

```bash
cd agent-lab
PY=~/Dev/external/vector_hash/.venv/bin/python
for s in 0 1 2; do $PY scripts/run_external_notebook.py --config configs/vhash_baseline/fig2.json --seed $s; done
for s in 0 1 2; do $PY scripts/run_external_notebook.py --config configs/vhash_baseline/fig2_generalization.json --seed $s; done
nohup $PY scripts/run_external_notebook.py --config configs/vhash_baseline/fig3.json --seed 0 > /dev/null 2>&1 &
$PY scripts/summarize_vhash_baseline.py ~/Dev/runs/hpc_pfc/lab/<run 目录>...
```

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
   `pyproject.toml` 里写 `requires-python = ">=3.11"`，给 pod 留余地（RunPod 镜像常见 3.10–3.12，到时再确认）。
3. **依赖放哪**：建议 `pyproject.toml` 写宽松依赖（`torch`、`numpy`、`scipy`、`matplotlib`，dev 组里放 `pytest`），
   `requirements.lock` 记精确版本。legacy 的做法是依赖只写 `requirements.txt`、`pip install -e . --no-deps`，也可以沿用。
4. **shared 的接入**：shared 有 `pyproject.toml` 以后，在 agent-lab 的 venv 里 `pip install -e ../shared`。shared 归用户管，结构由用户定。
5. **numpy 的 BLAS**：numpy ≥ 2.0 的 macOS 14+ wheel 用 Accelerate，没有本次遇到的 OpenBLAS 线程问题；agent-lab 建议直接用 numpy 2.x。
