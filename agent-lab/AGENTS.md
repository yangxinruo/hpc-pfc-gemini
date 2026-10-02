# agent-lab/ —— agent 主导的探索

这里是 agent 开发和探索的地方。根目录 `AGENTS.md` 和 `docs/project_structure.md` 的规则全部适用。

- **新代码不放进 `legacy_level12/`。** legacy 是冻结的 Level 1/2A 代码，只读；需要其中的函数（例如 `attend()`、
  训练和诊断脚本）时，复制到新代码里并注明来源（`legacy_level12/<文件>`，commit）。
- agent-lab 自己的代码结构（包名、`pyproject.toml`、`.venv`）在第一个开发任务开始时和用户一起定。
- agent-lab 只 import `shared`，不 import `core`、legacy 或 external。
- 每个任务在自己的 worktree / `lab/<主题>` branch 上完成，结束时在 `handoffs/` 写总结。
- 验证有效的想法不直接搬进 core；在 handoff 里说明，由用户决定是否在 core 里重写。
