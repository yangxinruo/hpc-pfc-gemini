# CLAUDE.md

本项目的 agent 规则统一写在 `AGENTS.md`（Claude 和 Codex 共用一份）：

@AGENTS.md

## Claude Code 专用

- `.claude/settings.json` 禁止编辑 `core/` 和 `agent-lab/legacy_level12/`，编辑 `shared/` 需要用户确认。
  被拒绝时不要用 shell 命令或脚本绕过，告诉用户即可。
- worktree 放在 `.claude/worktrees/` 下（已被 gitignore）。
