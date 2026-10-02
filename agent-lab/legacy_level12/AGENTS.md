# AGENTS.md

> **已冻结（2026-10-02）。** 这是 v1 时期 Level 1/2A 的代码，作为参照保留，不再修改。
> 下面是当时的规则，对新代码不适用。新的规则见仓库根目录的 `AGENTS.md` 和 `docs/project_structure.md`。
> 旧的运行结果在 `$HPC_PFC_RUNS/legacy_level12/`（默认 `~/Dev/runs/hpc_pfc/legacy_level12/`）。

## 项目目标

验证 PFC-controller 通过 query 一个 relational memory 来解 task 的机制。
当前阶段:**Level 2A 首轮完成并已 review**(多步 GRU controller + hand-crafted ground-truth memory
与 cross-attention)。第一级作为单步 baseline 长期保留。

**改任何代码前,先读 `PLAN.md`。** 它包含完整路线图、两级详细设计、当前结果与动手顺序。

## 工作规则

- 小步改动。动手前先说计划,说清楚会改哪些文件,等我确认再改。
- 每一级严格按 `PLAN.md` 的动手顺序推进(1 数据 → 2 memory → 3 无训练 sanity check → 4 训练 →
  5 诊断 → 6 factorization 测试),**不要跳步**。Level 2A 当前完成到第 5 步;
  Level 2 factorization 尚未做。当前进行到哪一步以我的指令为准。
- 每一步写成能**独立运行、能 print 出中间结果**的小脚本,不要把所有东西憋进一个大文件最后一起跑。
- **不要让 controller 看到完整序列。** 序列信息只能进 memory,controller 只拿到 query。
  这是整个实验成立的前提,任何让 controller 能"偷看"序列的实现都是错的。
- 先跑对应 level 的无训练 sanity check 确认管道在数学上通了,**再**上端到端训练。
  这是为了把"构造/接口 bug"和"训练 bug"分开。
- 科学假设或建模选择不清楚时,**停下来问我,不要自己替我决定**。
  如果某个假设确实需要先实现才能推进,把它实现成一个命名清晰的变体,并告诉我你做了什么假设。

## 代码约定

- 用 Python + PyTorch。
- **代码里一律用英文**:注释、docstring、变量名、assert 的错误信息、print/log 字符串。
  `.py` 文件和 `.ipynb` 的 **code cell** 都算。
  中文只出现在 markdown 里(`AGENTS.md`、`PLAN.md`、`README.md`、notebook 的 markdown cell)和我们的对话里。
- 可复用逻辑放 `src/`;可运行入口放 `scripts/`;测试放 `tests/`。
- 参数不要 hard-code 在函数深处;参数少时放在脚本顶部常量或简单 config/dataclass 即可。
- simulation / 训练逻辑与画图逻辑分开。
- 编码 memory 用的 embedding 表,和编码 query 里 item 用的 embedding 表**必须共用同一张**,
  否则 content matching 不成立。

## scratch/

- `scratch/` 是本地临时沙盒,git 忽略,只用于即抛即用的试验。
- 不要依赖 `scratch/` 里的代码做任何可复现的结果。
- 如果 scratch 里某段代码变得有用,把它 promote 到 `src/` 或 `scripts/`,不要长期留在 scratch。

## 环境

- **一律用项目本地 `.venv`。** 优先写死路径:`.venv/bin/python`、`.venv/bin/pytest`。
- **不要动全局 / 系统 Python 环境。** 我的全局环境是刻意保持干净的(几乎没装包)。
  任何 `pip install` 到全局、`brew install`、`conda` 操作、修改系统 python,**都要先问我批准**。
- 新包只装进 `.venv`,并同步写进 `requirements.txt`,同时告诉我为什么需要它。
- 本项目已 editable 安装(`pip install -e . --no-deps`),`from src.xxx import ...` 在任何
  目录 / notebook 里都能直接用。重建 `.venv` 后要重跑这一条(见 README)。

## 跑测试与验证

```bash
.venv/bin/python -m pytest                 # 单元测试
.venv/bin/python -m scripts.sanity_check   # 无训练验证管道(第一级的命门,务必先过)
.venv/bin/python -m scripts.sanity_check_k # Level 2A 多步 loop ceiling
.venv/bin/python -m scripts.train          # 端到端训练(sanity check 过了才跑)
.venv/bin/python -m scripts.train_k        # Level 2A final-only baseline
```

一律用 `python -m`,从仓库根跑。`scripts/` 和 `src/` 之间有 import,
`python scripts/xxx.py` 会把 `sys.path[0]` 设成 `scripts/`,找不到 `src`。

改完代码后,至少跑相关的测试并简要总结 diff 和你做过的任何假设。

## 目录

`src/` 核心代码;`scripts/` 入口;`tests/` 测试;`results/` 输出;`scratch/` 沙盒(忽略)。
