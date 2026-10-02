# agent-lab 代码结构与环境

- 日期 / branch / 最后一个 commit：2026-10-02 / `lab/agent-lab-setup`（从 `lab/vhash-baseline` 分出）/ 本 handoff 所在的 commit
- 任务和结束条件：按用户确认的提案（`2026-10-02_vhash-baseline.md` 末尾）建好 agent-lab 的包、环境和目录，测试通过，文档更新。
- 对应 PLAN.md：阶段 1 之前的准备工作，不涉及科学内容。

## 做了什么

- 新文件：
  - `agent-lab/pyproject.toml`：项目 `hpcpfc-lab`，包 `hpcpfc_lab`；依赖 `numpy>=2`、`scipy`、`matplotlib`，dev 组 `pytest`；`requires-python >= 3.11`。
  - `agent-lab/requirements.lock`：`pip freeze` 的精确版本（numpy 2.5.3、scipy 1.18.1、matplotlib 3.11.2、pytest 9.1.1 等）。
  - `agent-lab/hpcpfc_lab/__init__.py`、`agent-lab/hpcpfc_lab/paths.py`：`runs_root()`、`external_root()`、`repo_root()`、`git_state()`、
    `new_run_dir()`、`write_run_meta()`（dirty 时同时写 `uncommitted.patch`；未跟踪文件也算 dirty）。
  - `agent-lab/tests/test_paths.py`：7 个测试，git 状态在临时 repo 里测。
- 移动：`scripts/run_external_notebook.py`、`scripts/summarize_vhash_baseline.py` → `scripts/external/`（内容只改了文档字符串里的路径）。
- 文档：
  - `agent-lab/AGENTS.md`：结构、环境、运行方式（替换了原来的"结构待定"）。
  - `docs/project_structure.md`：第 3 节写明包名前缀 `hpcpfc_`，第 4 节去掉"开始写代码时再建"，并说明 `.venv` 属于某个 checkout。
  - `docs/decisions.md`：新增"agent-lab 的代码结构"一条。
  - `docs/external.md`：脚本的新路径。
- repo 外：在本 worktree 的 `agent-lab/.venv` 建了环境（Homebrew Python 3.13.5），`pip install -e ".[dev]"`。
- 做过的选择：
  - **torch 暂时不装**，等 PFC 代码开始时再加（提案里列了 torch；现在没有代码用它）。
  - 只建了有内容的模块；`hpc/`、`ca1.py`、`pfc/` 等有代码时再建，避免空文件。
  - `scripts/external/` 不能 import `hpcpfc_lab`，所以 `run_external_notebook.py` 里有一小段和 `paths.py` 重复的逻辑（已在 `paths.py` 的文档字符串里注明）。

## 结果

- `.venv/bin/python -m pytest`：7 passed。
- numpy 2.5.3 用的是 Accelerate：3600×3400 的 `pinv` 在默认线程下 2.7 s（vector_hash 的 numpy 1.26 / OpenBLAS 在默认线程下 3600×600 就要 102 s）。
- 挪动后的两个 external 脚本用 vector_hash 的解释器检查过（`--help`；汇总脚本对已有 run 重新输出了表格）。

## 复现

```bash
cd agent-lab
/opt/homebrew/bin/python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m pytest
```

## 建议的下一步

- 合并顺序：先 `lab/vhash-baseline`，再 `lab/agent-lab-setup`（后者建立在前者之上）。合并后，主目录里要按上面的命令建自己的 `agent-lab/.venv`。
- 下一个任务：`Grid_place_tuning_curves_and_additional_expts_Fig1_4_6` 的原样运行（另开 branch）。
