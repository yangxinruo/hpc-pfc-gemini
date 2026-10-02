# evidence/

从 `$HPC_PFC_RUNS` 里挑出来、需要进 git 的**小**结果。runs 里的大部分东西可以重新生成，不进 git；放进这里的是：

- 重新生成很贵的结果（长时间训练、大规模 sweep 的汇总）；
- 会被其他 config 当作输入的东西（例如选定的参数）；
- 支撑某个结论或图的最小证据（metrics、summary 表格、小图）。

规则：

- 一个结果一个子目录：`evidence/<YYYY-MM-DD>_<主题>/`，里面放一份 `README.md`，写清楚：来自哪个 run 目录、
  哪个 commit、支撑什么结论。
- 同时带上原 run 的 `run_meta.json`。
- 单个文件不超过 5 MB（pre-commit hook 会拒绝更大的）。不放 checkpoint。
- 什么东西进 evidence 由用户决定。
