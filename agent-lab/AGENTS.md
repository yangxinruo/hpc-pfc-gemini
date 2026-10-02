# agent-lab/ —— agent 主导的探索

这里是 agent 开发和探索的地方。根目录 `AGENTS.md` 和 `docs/project_structure.md` 的规则全部适用。

- **新代码不放进 `legacy_level12/`。** legacy 是冻结的 Level 1/2A 代码，只读；需要其中的函数（例如 `attend()`、
  训练和诊断脚本）时，复制到新代码里并注明来源（`legacy_level12/<文件>`，commit）。
- agent-lab 只 import `shared`，不 import `core`、legacy 或 external。
- 每个任务在自己的 worktree / `lab/<主题>` branch 上完成，结束时在 `handoffs/` 写总结。
- 验证有效的想法不直接搬进 core；在 handoff 里说明，由用户决定是否在 core 里重写。

## 结构（2026-10-02 和用户确认）

```text
agent-lab/
├── pyproject.toml        # 包 hpcpfc_lab；宽松依赖；pytest 设置
├── requirements.lock     # 精确版本（pip freeze）；装新包后更新
├── .venv/                # 每个 checkout 各自一个（主目录、每个 worktree），已被 gitignore
├── hpcpfc_lab/           # 可 import 的包（flat layout）
│   ├── paths.py          # $HPC_PFC_RUNS / $HPC_PFC_EXTERNAL、run 目录、run_meta.json
│   ├── hpc/              # numpy 重写的 Vector-HaSH：grid、path_integration、scaffold、sensory；
│   │                     #   vhash_replay 按 notebook 的随机数顺序重放基线实验（只给回归用）
│   └── ...               # ca1.py、pfc/ 等，有代码时再建
├── scripts/              # 可运行入口
│   └── external/         # 在第三方模型自己的 .venv 里运行的脚本：只用标准库和该 venv 里的包，不 import hpcpfc_lab
├── configs/              # 实验 config（JSON）
├── tests/                # pytest
├── handoffs/
└── legacy_level12/       # 冻结
```

- **包名**：`hpcpfc_lab`。core、shared 建包时用同一个前缀（`hpcpfc_core`、`hpcpfc_shared`），都不叫 `src`。
- 从 vector_hash 等第三方代码复制小段时，注释写明来源 repo、文件、commit 和 license。
- 新的 run 用 `hpcpfc_lab.paths.new_run_dir()` 和 `write_run_meta()`，不要自己拼路径。

## 环境

Python 3.13（Homebrew 的 `/opt/homebrew/bin/python3.13`）；`pyproject.toml` 要求 `>=3.11`，给 pod 留余地。
在 `agent-lab/` 下：

```bash
/opt/homebrew/bin/python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock      # 精确版本
.venv/bin/python -m pip install -e . --no-deps            # 注册 hpcpfc_lab（可编辑）
.venv/bin/python -m pytest                                # 只跑 agent-lab/tests（跳过慢测试）
.venv/bin/python -m pytest -m slow                        # 慢测试：对 Vector-HaSH 基线的完整回归（约 5 分钟）
```

- 改了 `hpcpfc_lab/hpc/` 之后，除了默认测试，也跑一遍 `-m slow`。基线数字在 `tests/data/vhash_reference.json`（由 `scripts/extract_vhash_reference.py` 从基线 run 生成）。

- 新包：装进 `.venv`，加进 `pyproject.toml` 的 `dependencies`，重新生成 `requirements.lock`，并告诉用户为什么需要它。
- 可编辑安装指向建 venv 的那个 checkout；在 worktree 里工作时，用 worktree 自己的 `.venv`。
- numpy ≥ 2 在 macOS 上用 Accelerate。vector_hash 的 venv 用的是 numpy 1.26（OpenBLAS），在那里跑要设 `OPENBLAS_NUM_THREADS`，见 `docs/external.md`。

## 运行

- 入口在 `scripts/`，从 `agent-lab/` 运行：`.venv/bin/python -m scripts.<名字>`。
- `scripts/external/` 的脚本用第三方模型的解释器、按文件路径运行，例如
  `~/Dev/external/vector_hash/.venv/bin/python scripts/external/run_external_notebook.py --config configs/vhash_baseline/fig2.json --seed 0`。
