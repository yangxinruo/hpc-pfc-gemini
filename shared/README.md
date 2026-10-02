# shared/

core 和 agent-lab 共用的"考卷"：**task 生成器和评估指标**。两边的模型在同一套 task 和指标下比较，结果才可比。

- 只放 task 定义、数据生成、评估指标；**不放模型实现**。
- 归用户管：agent 修改前必须得到用户同意（settings 里是 ask）。
- 每个 task 有版本号；task 的定义或指标一改，版本号加一，并记进每次 run 的 `run_meta.json`。
- 改动单独开一个 `shared/<主题>` branch，先合进 main，其他 branch 再从 main 更新。

计划中的内容（见 `docs/PLAN.md`）：T0 路径积分与回忆、T1 心理导航式检索、T2 轨迹依赖编码、T3 Julian 2026 复现、T4 反向检索。
