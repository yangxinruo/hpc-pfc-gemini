# hpc_pfc_model

一个 computational neuroscience 模型项目:验证 **PFC-as-controller / HPC-as-relational-map** 的
factorization 假设——PFC(controller)通过 query 一个 relational memory(HPC)来扩展其处理
long sequence 的能力。

## 当前状态

**第一级(minimal 机制验证)。** 还没有引入 TEM / DNC,先用最小组件把核心机制跑通:

- controller = 一个小 GRU
- memory = hand-crafted、ground-truth、完全可读的 relational memory(不学习)
- 接口 = cross-attention
- task = 一维序列上的 predecessor / successor query

目标是回答一个问题:**「一个 controller 通过 query 一个正确的 relational structure 来解 task」
这个机制本身能不能 work,以及能不能诱导出 factorization。** 完整路线图见 `PLAN.md`。

### 进度

**第一级完成(六步全部落地,90 tests)。** 数据生成(`src/task.py`)、memory 构造与读取(`src/memory.py`)、
无训练 sanity check(`scripts/sanity_check.py`,**PASS,readout 100%**)、
GRU controller + 端到端训练(`src/model.py` + `scripts/train.py`,**held-out eval acc 100%**)、
诊断(`scripts/diagnose.py`)、factorization 测试(`scripts/factorization.py`)。

核心结论:第一级的 factorization 大部分是**设计使然**,真正的实证产出是「操作从 ~30 个 graph 泛化到
~6.7e11」+「rule 在 hidden 里近似加性编码」+「selection 干净」。详见 `PLAN.md`。
下一步:**第二级(多步 controller)**——让 recurrence 真正承重,经验性回答「需不需要 DNC」。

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

# 测试
.venv/bin/python -m pytest
```

## 目录

- `src/` —— 稳定、可复用、可测试的核心代码
- `scripts/` —— 可重复运行的命令行入口
- `tests/` —— 保护关键假设不被改坏
- `results/` —— 生成的输出(大文件不进 git)
- `scratch/` —— 本地临时沙盒(git 忽略,即抛即用)
- `PLAN.md` —— 阶梯式路线图与第一级详细设计
- `CLAUDE.md` —— 给 coding agent 的项目规则

## 一个原则

结构**按需长出来**:上面只有第一级真正会用到的东西。`configs/`、`variants/`、`cluster/`、
`docs/`、`notebooks/` 等等,等某个真实需求把它逼出来时再加,不预先铺满。
