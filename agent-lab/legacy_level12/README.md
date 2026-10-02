# hpc_pfc_model

> **已冻结（2026-10-02）。** 这是 v1 时期 Level 1/2A 的代码，作为参照保留，不再修改。
> 下面是当时的说明，对新代码不适用。新的规则见仓库根目录的 `AGENTS.md` 和 `docs/project_structure.md`。
> 旧的运行结果在 `$HPC_PFC_RUNS/legacy_level12/`（默认 `~/Dev/runs/hpc_pfc/legacy_level12/`）。

一个 computational neuroscience 模型项目:验证 **PFC-as-controller / HPC-as-relational-map** 的
factorization 假设——PFC(controller)通过 query 一个 relational memory(HPC)来扩展其处理
long sequence 的能力。

## 当前状态

**第一级已完成;第二级 Level 2A 已完成首轮实现、实验与 review。** 还没有引入 TEM / DNC,
当前仍用最小、完全可解释的组件验证机制:

- controller = 一个小 GRU
- memory = hand-crafted、ground-truth、完全可读的 relational memory(不学习)
- 接口 = cross-attention
- task = 一维序列上的单步及 k-hop predecessor / successor query

目标是回答:**「一个 controller 能否通过反复 query 一个正确的 relational structure 来解多步 task,
recurrence 何时真正必要,以及是否有证据需要 DNC?」** 完整路线图、数值和解释边界见 `PLAN.md`。

### 进度

**第一级完成(六步全部落地)。** 数据生成(`src/task.py`)、memory 构造与读取(`src/memory.py`)、
无训练 sanity check(`scripts/sanity_check.py`,**PASS,readout 100%**)、
GRU controller + 端到端训练(`src/model.py` + `scripts/train.py`,**held-out eval acc 100%**)、
诊断(`scripts/diagnose.py`)、factorization 测试(`scripts/factorization.py`)。

**Level 2A 首轮完成。** 新增 k-hop 数据层(`src/task_k.py`)、多步 controller(`src/model_k.py`)、
无训练 ceiling(`scripts/sanity_check_k.py`,**PASS**)、训练(`scripts/train_k.py`)和逐步诊断
(`scripts/diagnose_k.py`)。全套测试现为 **139 passed**。

当前结论:

- multi-step retrieval 本身成立;shuffle memory 与 cut feedback 会按预期把表现打回 chance / 0。
- `every_step` 重给 rule 时 recurrence 不必要;`step0_only` 时 hidden 必须跨步保存 rule。
- 当前任务没有显示需要 DNC;GRU 足够保存这段控制状态。
- mixed-k 的强结果依赖 teacher forcing,而 final-only free rollout 仍难训;F0 连续反馈还会累积
  off-manifold drift。因此 Level 2A 是机制 baseline,不是已经关闭的最终模型。
- 下一步选择更强的多步 task 还是 learned TEM interface,尚未决定。

## 环境

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps       # 让 `from src.xxx import ...` 在任何目录 / notebook 里都能用
```

一律用项目本地 `.venv`,不要往全局环境装包。

`pip install -e .` 是**一次性**的:它把仓库根注册进 `.venv`,之后 `from src.task import ...`
在任何目录、任何脚本跑法、以及 notebook 里都能直接用,不需要 `sys.path` 或 `-m`。
只有在**重建 `.venv`** 之后需要重跑这一条(`requirements.txt` 不含本项目自身,故不必改)。

## 跑最小 demo

按 `PLAN.md` 的动手顺序,当前**已经能跑**的入口:

```bash
# 第 1 步:数据生成 demo —— 打印 trial 与边缘分布,用眼睛核对答案
.venv/bin/python -m src.task

# 第 2 步:memory demo —— 把 relational 结构从 memory 里反解出来,用眼睛核对
.venv/bin/python -m src.memory

# 第 3 步:无训练 sanity check(第一级的命门)—— 应当 PASS,readout 准确率 100%
.venv/bin/python -m scripts.sanity_check

# 第 4 步:端到端训练 —— held-out eval acc 到 100%;结果自动归档到 results/<stamp>_<tag>/
.venv/bin/python -m scripts.train

# 第 5 步:诊断某一次训练 —— 读该 run 的 checkpoint,结果写回同一个 run 目录
.venv/bin/python -m scripts.diagnose results/<stamp>_<tag>/

# 第 6 步:factorization 实验 —— 泛化 pool-size 扫描 + 双向 factorization 表(自包含)
.venv/bin/python -m scripts.factorization

# Level 2A 第 1 步:k-hop 数据 demo —— 打印 z_0..z_k trajectory
.venv/bin/python -m src.task_k

# Level 2A 第 3 步:无训练多步 ceiling —— perfect feedback 必须全 k PASS
.venv/bin/python -m scripts.sanity_check_k

# Level 2A 第 4 步:默认 final-only free-rollout baseline(这是困难对照,不保证收敛)
.venv/bin/python -m scripts.train_k

# 复现当前 d=32 mixed-k teacher-forced baseline;eval 仍是 free rollout
.venv/bin/python -m scripts.train_k --teacher-forcing --steps 3500

# 测试 rule 必须由 recurrence 跨步携带的变体
.venv/bin/python -m scripts.train_k --teacher-forcing --steps 3500 --rule-schedule step0_only

# Level 2A 第 5 步:诊断到 k=6;结果写回同一个 run 目录
.venv/bin/python -m scripts.diagnose_k results/<stamp>_<tag>/ --k-max-eval 6

# 测试
.venv/bin/python -m pytest
```

## 目录

- `src/` —— 稳定、可复用、可测试的核心代码
- `scripts/` —— 可重复运行的命令行入口
- `tests/` —— 保护关键假设不被改坏
- `results/` —— 生成的输出(大文件不进 git)
- `scratch/` —— 本地临时沙盒(git 忽略,即抛即用)
- `PLAN.md` —— 阶梯式路线图、两级详细设计、结果与决策记录
- `AGENTS.md` —— 当前 coding agent 工作规则
- `CLAUDE.md` —— 早期 coding agent 规则,保留作历史兼容

## 一个原则

结构**按需长出来**:上面只有当前两级真正会用到的东西。`configs/`、`variants/`、`cluster/`、
`docs/`、`notebooks/` 等等,等某个真实需求把它逼出来时再加,不预先铺满。
