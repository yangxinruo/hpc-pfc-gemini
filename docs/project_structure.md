# 项目结构与工作方式

本文件定义 repo 的结构、各目录的权限、路径约定和 git 规则。所有 agent 开始工作前必读。
设计理由在用户的 Obsidian note 里（`项目代码结构说明 - 2026-10-02`），这里只写规则。
**想改变这里的任何结构或规则，先问用户。**

---

## 1. 三个位置

| 位置 | 内容 | 进 git | 代码中如何引用 |
|---|---|---|---|
| `~/Dev/projects/hpc_pfc/`（本 repo） | 代码、文档 | 是 | 相对 repo 根目录 |
| `$HPC_PFC_EXTERNAL`（默认 `~/Dev/external`） | 第三方模型，每个一个独立 clone，各项目共用 | 否 | 只通过环境变量 |
| `$HPC_PFC_RUNS`（默认 `~/Dev/runs/hpc_pfc`） | 训练结果、checkpoint、日志 | 否 | 只通过环境变量 |

- 代码里**不要写死**这两个位置的路径，也不要用 `../` 之类的相对路径去找它们。读环境变量，没设置时用上面的默认值。
  这样主目录、任何 worktree、pod 都指向同一个地方。
- **结果一律写到 `$HPC_PFC_RUNS` 下**，绝不写进 repo 或 worktree 里（worktree 被清理时会一起删掉）。

## 2. 目录与权限

```text
hpc_pfc/
├── AGENTS.md / CLAUDE.md     通用规则（CLAUDE.md 引用 AGENTS.md）
├── .claude/settings.json     权限规则（见下表）
├── docs/
│   ├── project_structure.md  本文件
│   ├── PLAN.md               当前的科学计划和阶段（执行用）
│   ├── decisions.md          决策记录
│   ├── connectivity.md       模型连接的解剖对照与建议（每条连接的文献依据和状态）
│   └── external.md           用到的第三方模型
├── core/                     用户自己写的代码
├── shared/                   task 生成器 + 评估指标（core 和 agent-lab 共用）
├── agent-lab/                agent 写的代码
│   ├── legacy_level12/       旧 Level 1/2A 代码（冻结）
│   └── handoffs/             每个 agent 任务的总结
├── evidence/                 从 runs 里挑出来、需要进 git 的小结果
└── tools/                    脚本（fetch_external.sh、git hooks 等）
```

| 目录 | agent 能做什么 | 不能做什么 |
|---|---|---|
| `core/` | 读、讲解、review、回答问题；在对话里给出建议代码 | **编辑任何文件**（settings 里 deny）。用户要求写测试等也先问清楚 |
| `shared/` | 读；提议修改 | 未经用户同意修改（settings 里 ask）。改动必须同时把 task 版本号加一 |
| `agent-lab/`（legacy 以外） | 自由开发 | 把新代码放进 `legacy_level12/` |
| `agent-lab/legacy_level12/` | 读；把需要的函数**复制**到新代码里并注明来源 | 编辑（settings 里 deny）；从新代码 import 它 |
| `agent-lab/handoffs/` | 每个任务结束时写一份 | — |
| `docs/` | 读；提议修改 | 自己做科学决定或结构决定后写进去。`PLAN.md`、`decisions.md` 只在用户确认后更新 |
| `evidence/` | 用户要求时，把结果从 runs 挪进来 | 放大文件、放可以轻易重新生成的东西 |
| `$HPC_PFC_EXTERNAL` | 读；在该模型自己的环境里运行 | 修改 clone 下来的代码；从本 repo 的代码 import 它 |

注意：settings 里的规则只拦截编辑工具。用 shell 命令或脚本绕过这些限制，同样违反规则。

## 3. 代码边界

- **import 方向**：`core` → `shared`，`agent-lab` → `shared`。core 和 agent-lab **互相不 import**；都不 import external 和 legacy。
- **包名唯一**：core、agent-lab、shared 的包名互不相同，不叫 `src`（legacy 用的是 `src`）。统一用 `hpcpfc_` 前缀：`hpcpfc_core`、`hpcpfc_shared`、`hpcpfc_lab`（agent-lab 的已建好，见 `agent-lab/AGENTS.md`）。
- **借鉴第三方代码**：只复制需要的一小段，在注释里写明来源 repo、文件、commit 和 license。
- agent-lab 里验证有效的东西不直接搬进 core；由用户决定是否在 core 里重写。

## 4. 环境

- 每个区域一个环境：`core/.venv`、`agent-lab/.venv`；每个第三方模型在自己的目录下有自己的 `.venv`。`.venv` 属于某一个 checkout（主目录或 worktree），可编辑安装指向那个 checkout。
- **不要动全局 / 系统 Python**。不要 `pip install` 到全局，不要 `brew` / `conda` 操作——都要先问用户。
- 新包只装进对应区域的 `.venv`，同步写进该区域的依赖文件，并告诉用户为什么需要它。
- 从区域根目录用 `python -m ...` 运行。

## 5. git 规则

**工作位置**
- 主目录（`~/Dev/projects/hpc_pfc/`）是用户的工作区，用户会在这里切 branch。**agent 不在主目录里工作**，一律在 worktree 里（`.claude/worktrees/<名字>/`，已被 gitignore）。
- 如果启动时不在 worktree 里，先问用户，或者新建：`git worktree add .claude/worktrees/<名字> -b lab/<名字>`。

**branch**
- `main`：始终能跑通。agent 不直接 commit 到 main，不 push main，不 force-push，不改写历史。
- 用户的 branch：`core/<主题>`、`shared/<主题>`。agent 的 branch：`lab/<主题>`（Claude 自动建的 `worktree-<名字>` 也算 agent 的）。
- 一个 branch 对应**一个有结束条件的任务**。任务主题变了，停下来告诉用户，开新的 branch，不在旧 branch 上继续延伸。
- 没有合并的 branch 在删除前打 tag `archive/<branch 名>` 并 push 这个 tag（否则 run 里记录的 commit 会丢）。删除和打 tag 由用户决定。

**commit**
- **只 `git add` 自己改过的具体文件**。禁止 `git add -A`、`git add .`、`git commit -a`：它们会把用户还没提交的改动一起提交。
- 不要用 `--no-verify` 绕过 hook。pre-commit hook 拒绝超过 5 MB 的文件；被拒时告诉用户，不要绕过。
- commit message 用英文，前缀标明区域：`core:`、`shared:`、`lab:`、`docs:`、`tools:`、`evidence:`。

**文档修改的例外**
- 文档（`docs/` 下的文件、各处的 `README.md`、`AGENTS.md` / `CLAUDE.md`）可以由 agent **直接 commit 到 main**，在主目录里也可以。
  前提不变：哪些文档的内容需要用户先同意（`PLAN.md`、`decisions.md`、规则文件），仍然先得到同意再改。
- commit 之后，**告诉用户改了哪些文件、每个文件改了什么**（几句话即可，不用贴完整 diff）。
- 这个例外只适用于文档。代码、`shared/`、`tools/`、`.claude/settings.json` 照常走 worktree / branch。push 仍然由用户决定。

## 6. 运行与结果

- 每次 run 一个目录：`$HPC_PFC_RUNS/<区域>/<YYYYMMDD-HHMMSS>_<tag>/`，区域是 `core`、`lab` 等。
- 每个 run 目录必须包含 `run_meta.json`，至少记录：`commit`、`branch`、`dirty`（有没有未提交的改动）、完整 config、`seed`、shared 的 task 版本、启动命令。
- `dirty` 为真时，同时把 `git diff HEAD` 存成 run 目录里的 `uncommitted.patch`（旧 legacy 结果全是 dirty，只靠 commit 还原不出当时的代码）。
- **长任务**（超过几分钟）：用 `nohup` 或单独的 tmux 窗口启动，不要作为 agent session 的子进程；日志写进 run 目录；能从 checkpoint 续跑。启动后报告 run 目录位置，不需要一直守着。
- 长任务不要在可能切 branch 的 checkout 里跑（例如用户的主目录）。
- 进 git 的结果放 `evidence/`，规则见 `evidence/README.md`。

## 7. 任务结束：handoff

每个 agent 任务结束时，在 `agent-lab/handoffs/YYYY-MM-DD_<主题>.md` 写一份总结，模板见 `agent-lab/handoffs/README.md`。
handoff 和代码在同一个 branch 上提交。区分：agent 记录事实、提出解释；科学结论由用户决定。

## 8. 新机器 / pod 初始化

```bash
git clone git@github.com:yangxinruo/hpc-pfc.git hpc_pfc && cd hpc_pfc
git config core.hooksPath tools/hooks      # 每个 clone 都要做一次
export HPC_PFC_EXTERNAL=...  HPC_PFC_RUNS=...   # 不用默认位置时（例如 pod 上的 /workspace）
tools/fetch_external.sh                    # 按 tools/external_manifest.tsv 拉取第三方模型
```

pod 上只有 `/workspace` 在重启后保留：repo、external、runs 都放在 `/workspace` 下。具体脚本在第一次上 pod 前补充。
