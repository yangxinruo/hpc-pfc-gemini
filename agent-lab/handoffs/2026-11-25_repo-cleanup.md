# repo 清理：worktree、branch、合并 v3-base、push

- 日期 / branch / 最后一个 commit：2026-11-25 / `lab/merge-v3-base`（快进合进 main）/ 见 main 上本文件所在的 commit
- 任务和结束条件：回收堆积的 worktree 和 branch，把能合的合进 main，其余整理后由用户决定；用户 2026-11-25 同意了第一步（不丢东西的清理），又同意了 A（把 `lab/v3-base` 合进 main）和 B（push）。
- 对应 PLAN.md：不涉及科学计划，只涉及 `docs/project_structure.md` 第 5 节的 git 规则。

## 做了什么

**清理前的情况**：56 个 worktree 占 26 GB（磁盘已用 98%），91 个本地 branch，app 里这个项目有 77 个对话，一个都没归档过。每个写代码的 worktree 都有一份约 930 MB 的 `agent-lab/.venv`。GitHub 上的 main 停在 `2a194c1`（2026-10-06），之后的 branch 一个都没 push。

**第一步（不丢东西的清理）**
- 在 app 里归档了 65 个对话，只留下最近还在用的 5 个（v3.5 规格、会议幻灯片 a2cef7、v3.3 框架问题 Extra、v3.4 评估、v3.4-M0 / `lab/v3.4-m0`）。主目录里 10 月开的 8 个对话 auto mode 不让 agent 归档，留给用户在侧边栏处理。
- 归档对话**不会删掉 worktree 文件夹**：app 会分离 HEAD，把文件夹放进它的"备用池"，以后自己回收。为了马上腾出空间，删掉了池里 28 份 `agent-lab/.venv`（约 25 GB，可用空间 12 → 37 GB）；文件夹本身（约 1 GB）留给 app。
- 两个 worktree 里有没提交的文件：v3.3 参考页、PDF 和英文 HTML 移到了 `~/Documents/Projects/hpc_pfc_project/notes/model-v3.3/worktree-copy-2026-11-17/`；advisor 10-21 的两个文件在 `meet-10-21-2026/` 有完全一样的副本，worktree 里那份删了。
- 30 个没合进 main、但已经被别的 branch 完整包含的 branch：先打 tag `archive/<原名>`，再删除。44 个已在 main 里的 branch 用 `git branch -d` 删除。核对过：清理前 91 个 branch 指向的 commit，现在都还能从剩下的 branch 或 tag 找到。
- 结束了 6 个 11-10 / 11-16 留下的 `tail` / `ugrep` 监视进程。

**A：把 `lab/v3-base` 合进 main**
- 在临时 worktree `.claude/worktrees/merge-v3-base`（branch `lab/merge-v3-base`，从 main 切出）里 `git merge --no-ff lab/v3-base`，没有冲突。改动 244 个文件，几乎都在 `agent-lab/`；另外带进了 `requirements.txt`（Hoffman2 用）和 `docs/PLAN.md` / `decisions.md` 里组合任务组字段网格的决定（用户 11-18 确认过，之前只在 v3 branch 上）。
- 在这个 worktree 里新建了自己的 `.venv`，跑了默认测试和 `-m slow`（结果见下），通过后在主目录 `git merge --ff-only lab/merge-v3-base`。
- 5 个 v3 方向的 branch（`lab/v3-m4-y128`、`lab/v3-stage-c`、`lab/v3-baselines`、`lab/v3-compose`、`lab/v3.4-m0`）**还没合**。用户说结论还没完全 review 完，所以留给用户决定。用 `git merge-tree` 试过，它们各自都能无冲突地合进 main。

**B：push**
- push 了 main、11 个末端 branch 和 30 个 `archive/*` tag。

**补充（同一天，用户："那5个v3的方向也合并一下"）：5 个 v3 方向合进 main**
- 在临时 worktree `.claude/worktrees/merge-v3-dirs`（branch `lab/merge-v3-dirs`，从 main 切出，有自己的 `.venv`）里逐个 `git merge --no-ff`，每合一个跑一次默认测试：
  - `lab/v3-m4-y128`：922 passed。第一次跑时 collection error，原因是 `ModuleNotFoundError: sklearn`：这个 branch 在 `pyproject.toml` 和 `requirements.lock` 里加了 scikit-learn（分析用的 ridge 解码器），而 venv 是按合并前的 lock 装的；按合并后的 lock 重装后通过。
  - `lab/v3-stage-c`：957 passed。
  - `lab/v3-baselines`：984 passed。
  - `lab/v3-compose`：1083 passed。唯一的冲突在 `scripts/hoffman2/README.md`：baselines 和 compose 各在文件末尾加了一节。解决方式是两节都保留，baselines 在前；核对过前 202 行和 baselines 版本完全一样，后面那节和 compose 新加的完全一样。`tasks/route.py` 是 git 自动合并的。
  - `lab/v3.4-m0`：1109 passed（`tasks/route_oracle.py` 自动合并）。
  - 最后在合并结果上跑 `pytest -m slow`：17 passed。
- 注意：根目录的 `requirements.txt`（Hoffman2 用，注释写着要和 `requirements.lock` 保持一致）里没有 scikit-learn。这是 y128 branch 原本就有的遗漏，合并时没改；后来在 branch `lab/req-sklearn` 上补上了（见文末补记）。
- 主目录的 `agent-lab/.venv` 要按新的 `requirements.lock` 再装一次（新增 scikit-learn、joblib、threadpoolctl）。

## 结果

- 剩下的 branch（5 个 v3 方向合并、删掉已合并的 branch 之后）：`main`、`lab/v3.4-m0`（已合进 main，但保留的 v3.4-M0 对话的 worktree 还在用它）、6 个 V1.2 实验末端（`claude/model-v1-2-a1-a5-analysis-614556`、`claude/v11-m3-{aux-disp-cad5cb, teacher-gpu-26cb09, b1-phases-831955, lr-4e7b19, teacher-26cb09}`），以及 4 个保留对话自己的 branch。
- 测试（合并结果，用 worktree 自己新建的 `.venv`，按 `requirements.lock` 安装）：`pytest` 901 passed、17 deselected（2 分 02 秒）；`pytest -m slow` 17 passed（5 分 33 秒）。唯一的 warning 是 `torch.jit.script` 已被弃用的提示。

## 解释

- worktree 越积越多，主要有两个原因：对话结束后从来没有归档；代码一直不进 main，所以每个代码 branch 永远是"未合并"状态。

## 复现

- 查看 branch 包含关系：`git merge-base --is-ancestor <branch> <tip>`；已删除的 branch 可以从 `archive/<原名>` tag 找回。

## 建议的下一步

- 5 个 v3 方向已经合进 main，但用户说还没完全 review 完；review 时发现的问题在 main 上改，或者开新 branch 改。
- 任务结束就归档对话；用户可以考虑打开 app 的自动归档（Settings → Claude Code）。
- `docs/PLAN.md` 里如果还写着 "`lab/v3-base` 未合并"，等用户同意后再改。

## 补记（同一天稍后）

- push：用户同意后把 main push 到 GitHub（origin/main `9a583fa` → `39a78f5`）。随后按用户要求删掉了 GitHub 上已合进 main 的 9 个 branch：5 个 v3 方向（`lab/v3-m4-y128` `9ad0cba`、`lab/v3-stage-c` `0b8c982`、`lab/v3-baselines` `ff1c78f`、`lab/v3-compose` `0bdcd50`、`lab/v3.4-m0` `fb7a5b8`），以及 4 个 10 月 2 日的旧 branch（`lab/agent-lab-setup` `9e51e94`、`lab/vhash-baseline` `fe8db24`、`lab/vhash-grid-place-tuning` `6cbc5c7`、`lab/vhash-path-integration` `02642bf`）。需要时用 `git branch <名字> <commit>` 原样重建。GitHub 上现在只剩 main 和 6 个 V1.2 实验 branch，外加 `archive/*` tag。本地的 `lab/v3.4-m0` 保留。
- 依赖（branch `lab/req-sklearn`）：
  - 根目录 `requirements.txt` 补上 `scikit-learn==1.9.1`、`joblib==1.6.0`、`threadpoolctl==3.8.0`，版本同 `requirements.lock`。
  - 检查时发现 `requirements.lock` 本身也不完整：`joblib` 1.6.0 需要 `cloudpickle>=3.0`，`scikit-learn` 1.9.1 需要 `narwhals>=2.0.1`，但 lock 里都没有，所以 pip 会装当时最新的版本。两个文件都补上了 `cloudpickle==3.1.3`、`narwhals==2.29.0`（即现在 pip 解析出的版本；合并测试那次装的版本没留下记录，按时间推断应该相同）。
  - 检查：
    - 用 `--no-deps` 只按 lock 装一个新 venv，`pip check` 显示没有缺少的依赖；默认测试 1109 passed。
    - 对 Linux x86_64（Python 3.12 和 3.13，manylinux wheel）做 `pip install --dry-run`，除 torch 外的全部 pin 都能解析，没有额外拉进未固定的包。torch 的版本没有改动。
