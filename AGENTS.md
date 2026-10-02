# AGENTS.md

hpc-pfc：PFC 如何控制海马检索的计算模型（Vector-HaSH 作为 HPC 底座 + rate RNN 作为 PFC）。

## 开始工作前必读

1. `docs/project_structure.md`：repo 结构、各目录的权限、路径、git 规则。**必须遵守。**
2. `docs/PLAN.md`：当前的科学计划和所处阶段。
3. 你要工作的目录下的 `AGENTS.md`（`core/`、`agent-lab/` 各有一份）。

## 最重要的几条（细节见 `docs/project_structure.md`）

- **不编辑 `core/` 和 `agent-lab/legacy_level12/`；改 `shared/` 先得到用户同意。**
- **在 worktree 里工作，不在主目录里。** 不 commit 到 main，不 push main。
  例外：文档修改可以直接 commit 到 main，commit 后告诉用户改了哪里（见 `docs/project_structure.md` 第 5 节）。
- **只 `git add` 自己改的具体文件**，不用 `git add -A` / `git add .` / `git commit -a`。
- 结果写到 `$HPC_PFC_RUNS`（默认 `~/Dev/runs/hpc_pfc`），第三方模型在 `$HPC_PFC_EXTERNAL`（默认 `~/Dev/external`），都不在 repo 里。
- 不动全局 Python 环境；装包先问。
- 任务结束写 handoff（`agent-lab/handoffs/`）。

## 工作方式

- 小步改动。动手前先说计划，说清楚会改哪些文件，等用户确认再改。
- **科学假设或建模选择不清楚时，停下来问用户，不要替用户决定。** 如果某个假设确实需要先实现才能推进，
  把它实现成一个命名清晰的变体，并告诉用户你做了什么假设。
- 先做不训练的 sanity check 得到 ceiling，确认管道在数学上是通的，**再**训练。这样能把构造 / 接口 bug 和训练 bug 分开。
- 每个组件都要有对照：说清楚"没有它的最简单模型"会因为什么失败。区分"构造使然"和"发现"。
- 一次只改一个变量。
- 每一步写成能独立运行、能 print 出中间结果的小脚本，不要把所有东西憋进一个大文件最后一起跑。

## 代码约定

- Python + PyTorch。
- **代码里一律用英文**：注释、docstring、变量名、错误信息、print / log。`.py` 文件和 notebook 的 code cell 都算。
  中文只出现在 markdown 和对话里。
- 可复用逻辑放包里，可运行入口放 `scripts/`，测试放 `tests/`。
- 参数不要 hard-code 在函数深处，放在 config 里。
- simulation / 训练逻辑与画图逻辑分开。
- 改完代码后至少跑相关测试，简要总结 diff 和你做过的任何假设。
