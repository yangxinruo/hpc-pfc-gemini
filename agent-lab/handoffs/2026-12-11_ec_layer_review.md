# v3.5 的 LEC 线索与 MEC 候选位置中继逐步等价检查

2026-12-11，分支 `lab/v35-ec-equivalence`，受检代码 `2ba1c22`。对应 v3.5 规格 §2.8、§3 和连接审计 §6–7。本轮只在独立副本验证前向等价性。仓库变更为本 handoff，检查程序和候选差异随 run 保存。

## 中继的定义

- LEC 只转发 PFC 的内容线索。深层算一次 `cortex.cue(cue, inp.E)`，浅层在当前步收到相同向量。实际观测和海马读回各自独立。比较时有观测优先用观测。
- MEC 深层对应 `mec.jump(u_jump)` 得到的候选位置。浅层在原有的未命中回退、再次归一化和指令选择之前收到候选，持续状态只有一份 `g`。真实移动仍有优先权。
- 检查用 `clone()` 给中继前后分配独立存储，便于排除共享存储的影响。模型可以直接复用同一个值。两处都没有新参数或跨步延迟。

大鼠腹内侧前额叶投到 LEC 和 MEC 第 V 层的轴突偏向 Vb，IL 注射的这组实验中 LEC 标记更密（n = 3）。小鼠切片中 Vb 到 III 层锥体细胞的投射和到 MEC II 层 stellate cells 的投射强度有别。把线索与读回分开、让 PFC 门控候选位置、层间保持编码都属于建模假设。[Ohara et al. 2018，Fig. S3](https://www.cell.com/article/S2211124718309094/pdf#page=15) · [Ohara et al. 2021，Fig. 6](https://elifesciences.org/articles/67262/figures#fig6)

## 检查结果

对照来自工作树原生 `step()`。脚本从同一版本的 `_step_fields` 生成候选副本，只在上述两处插入中继。仅 LEC、仅 MEC、二者同时启用各自滚动状态，逐步要求张量集合、形状、类型、设备一致，基线有限，数值通过 `torch.equal`。包括 grid、CA3 和 CA1 活动、内容查询权重、知觉、线索、读回、失配、空白、方向、RLS 键值和矩阵、GRU 隐状态、各输出头及动作。派生缓存不参与比较。

| 检查 | 题数 | 有效时间步 | 实际跳转 | 三个变体各自的最大绝对差 |
|---|---:|---:|---:|---:|
| 九任务单环境 | 648 | 77,256 | 2,679 | 0 |
| 九任务双环境 | 864 | 162,672 | 2,993 | 0 |
| 脚本，3 个种子各 2 条轨迹 | 6 | 192 | 39 | 0 |

- 闭环用共同开发题 v1 的 P2 seed 0 冻结权重，CPU float64，batch 8。每题独立的相同 GRU 噪声序列，σ = 0.05。长度 4、8、12。每种配置共 239,928 个有效步，含 5,672 次由模型执行的跳转，其中 144 次未命中权重 ≥ 0.5。归档的 1,512 个题号全部覆盖，基线预测与作答时刻逐题一致。四种配置均答对 1,327 题，包括其余 185 题在内的轨迹均通过等价检查。
- P2 没有写门。脚本单独启用 `pfc_write=True`，种子 0、1、2 覆盖 12 次 PFC 写入，以及观测优先、比较目标切换、空记忆和已有记忆的未命中、真实移动覆盖跳转、跨环境同址读回。第一版在移动一格后要求新建键，原模型仍覆盖旧键。新增用例改为先移动八格，另测原位覆盖。
- 负对照在相同的跳转前状态独立执行。把线索循环错移一维会改变内容查询权重，把候选换成当前位置则保留查询权重。三种子中两种错误都使预期读回的物体 5 变为 9，grid 最大绝对差为 1.91–1.92。
- 17 项已有测试通过。全程无训练。检查证明所测条件下的同一步前向等价，未检验反向梯度、其他训练种子、神经元编码一致性或层间传递的生物学必要性。

## 复现

完整 run 在 `$HPC_PFC_RUNS/lab/20261211-202813_v35_ec_equivalence`（默认根目录 `~/Dev/runs/hpc_pfc`）。`summary.json` 按任务汇总，`batches.jsonl` 给出题号，`steps.csv.gz` 按批次和时间步记录通过的比较及有效样本数，`scripted.json` 保留边界用例读数。`relay.diff` 和 `candidate.py` 记录受检改动。脚本、权重和题包指纹见 `run_meta.json`。

在受检版本的 `agent-lab/` 目录，用已配置依赖的 Python 运行。此次复用已安装的 agent-lab 依赖，导入路径已核实指向本 worktree。

```bash
run="${HPC_PFC_RUNS:-$HOME/Dev/runs/hpc_pfc}/lab/20261211-202813_v35_ec_equivalence"
ck="$HOME/ClusterResults/hpc-pfc/_staging/v35-dual-p2-final/20261202-132951_v35_dual_p2_wgt_pend_s0"
PYTHONPATH="$run" python -B -m check_ec --checkpoint-run "$ck"
python -B -m pytest -p no:cacheprovider -q tests/test_v35_step.py tests/test_v35_write_gate.py::test_rmw_oracle_ceiling_rls_overwrite_and_no_write_ablation tests/test_v35_common_dev_markers.py
```

后续若将中继写入正式模型，可用同一批冻结输入与本次原生基线做回归。增加层间延迟或引入读回再进入会改变计算，需要单独评估。
