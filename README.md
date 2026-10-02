# hpc-pfc

PFC 如何控制海马检索的计算模型：Vector-HaSH 作为 HPC 底座，rate RNN 作为 PFC，
比较几种已发表的 PFC–HPC 接口形式（见 `docs/PLAN.md`）。

## 结构

| 目录 | 内容 |
|---|---|
| `core/` | 我自己写的代码 |
| `agent-lab/` | agent 写的代码；`legacy_level12/` 是冻结的 Level 1/2A 代码 |
| `shared/` | task 生成器和评估指标，两边共用 |
| `evidence/` | 进 git 的小结果 |
| `docs/` | 计划、决策记录、结构说明、第三方模型清单 |
| `tools/` | 脚本和 git hooks |

repo 外：第三方模型在 `~/Dev/external/`，训练结果在 `~/Dev/runs/hpc_pfc/`。
完整的结构和规则见 `docs/project_structure.md`。

## 新 clone 之后

```bash
git config core.hooksPath tools/hooks   # 启用 pre-commit 检查（拒绝大文件）
tools/fetch_external.sh                 # 拉取第三方模型
```
