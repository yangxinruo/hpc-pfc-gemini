# results/

> **已冻结（2026-10-02）。** 这是 v1 时期 Level 1/2A 的代码，作为参照保留，不再修改。
> 下面是当时的说明（结果目录已移出 repo），对新代码不适用。新的规则见仓库根目录的 `AGENTS.md` 和 `docs/project_structure.md`。
> 旧的运行结果在 `$HPC_PFC_RUNS/legacy_level12/`（默认 `~/Dev/runs/hpc_pfc/legacy_level12/`）。

生成的输出放这里。大文件不进 git(见 `.gitignore`),但本说明文件保留。

## provenance 约定

每次正式运行建一个独立子目录,里面至少保留:

- 用到的参数(config 副本或脚本顶部常量的记录)
- 数值结果(如 metrics.csv)
- 关键图(如 attention 权重图、hidden 的 PCA 图)
- 一句话 run summary
- 当时的 git commit(`git rev-parse HEAD > git_commit.txt`)

这样以后不会出现"这张图到底是哪版代码跑出来的"的问题。

第一级早期可以先随意,但一旦开始比较不同设置,就该按上面组织。

## `scripts/train.py` 自动写什么

每次运行建 `results/<时间戳>_<配置标签>/`(如 `20260710-174350_n20l10d32_tied/`),自动写:

- `config.json` —— 全部超参、三个 seed(model / data / eval)、torch 版本、
  **git commit + `dirty` 标志**。`dirty=true` 表示跑的时候有未提交改动,
  那个 commit **不能**完整复现这次运行——看到它就先 commit 再重跑。
- `metrics.csv` —— step, loss, train_acc, eval_acc
- `curves.png` —— loss 与 accuracy 曲线
- `summary.txt` —— 一眼看清的最终数值与 provenance

run 目录被 git 忽略(产物不进库),但 `config.json` 里的 commit + 超参让你随时能重建。
