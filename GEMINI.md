# GEMINI.md

这里是 `hpc_pfc` 的并行开发副本 `hpc_pfc_gemini`。`AGENTS.md`、`docs/project_structure.md` 和各子目录的 `AGENTS.md` 仍然适用，但下面几条优先：

## 1. 隔离边界（文件夹内自由，文件夹外严格禁止）
- 工作区限定在当前文件夹 `hpc_pfc_gemini`。
- **未经明确批准，禁止读写本文件夹以外的任何路径**（包括原项目 `~/Dev/projects/hpc_pfc/`、`~/Dev/runs/`、`~/Dev/external/` 等）。
- 所有运行输出写到本文件夹下的 `scratch/runs`：运行会产生结果的脚本时，设置 `HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs`（已在 `.gitignore` 中）。

## 2. 目录与编辑权限
- **自由开发**：`agent-lab/` 下（`legacy_level12/` 除外），以及在 `docs/review_gemini/` 或其他合适目录编写/更新设计、分析与记录文档。
- **核心保护边界**（比照 `.claude/settings.json`，手动严格遵守）：
  - **严禁编辑**：`core/`、`agent-lab/legacy_level12/`。
  - **先征得同意再编辑**：`shared/`、`docs/PLAN.md`、`docs/decisions.md`、`AGENTS.md`、`GEMINI.md`。
- 改代码前先简短说明计划与涉及的文件，确认后再动手；科学假设或建模选择不清楚时，停下来问我。

## 3. Git 规则（仅限本文件夹本地）
- 允许在 `hpc_pfc_gemini` 内执行本地 Git 操作（状态查看、建/切分支、本地 commit 等）；**禁止操作本文件夹以外任何目录的 Git**。
- 豁免 `AGENTS.md` 中“必须使用 worktree”的要求：本副本本身即并行工作区，直接在本目录的专题分支（建议命名 `gemini/<topic>`）上开发即可。
- 沿用 `AGENTS.md` 的安全约束：不直接 commit 代码到 `main`；只 `git add` 自己改动的具体文件（禁用 `git add -A` / `git add .` / `git commit -a`）；不用 `--no-verify`、不改写历史；**不执行 `git push`**（远端操作由我来做）。

## 4. 环境、测试与运行
- 只使用 `agent-lab/.venv` 运行 Python；不动全局环境，安装新包前先问我。
- **测试与短时间无训练 sanity check**：可直接运行，无需事先询问（带 `HPC_PFC_RUNS=~/Dev/projects/hpc_pfc_gemini/scratch/runs`）。
- **正式训练、`-m slow` 回归测试或预计超过几分钟的任务**：先说明目的、配置和大致耗时，确认后再跑。

## 5. Handoff 与文档
- 阶段性开发任务结束后，按模板在 `agent-lab/handoffs/YYYY-MM-DD_gemini_<topic>.md` 写总结，并随代码提交在对应分支上。
- 审阅意见、架构分析、设计方案等文档放 `docs/review_gemini/` 或其他合适的目录。
