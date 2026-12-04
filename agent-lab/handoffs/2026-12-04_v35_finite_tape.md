# V3.5 的有限读写纸带能执行哪些程序

2026-12-04，分支 `lab/v35-finite-tape-study`，承接首轮计数器 `a7feda2`。对应模型规格 v3.5 §2.11 和 Check K。目标是解释首轮边界失败，并在原生 PFC–HPC 闭环中验证有界纸带的计算能力。最终枚举协议的代码为 `0ef5e4c`。

## 结果

**同一份 128 单元 GRU 权重能执行二进制计数和回文判定。** 对两个程序都穷举了长度 1 至 6 的全部 126 个二进制输入，每个输入放在四个新位置。初始化后，真实位置、标准动作、剩余时间和整段纸带只用于评分。控制器每个物理步调用原生 `GRUPFC.forward` 和 `step`。表中每项的分母都是 504。

| 冻结权重 | GRU 噪声 σ | 计数到溢出，全程正确 | 回文，全程正确 | 回文，只看最终判定 |
|---|---:|---:|---:|---:|
| 按转移表构造，共用一份权重 | 0 | 504 | 504 | 504 |
| 同一构造权重 | 0.05 | 504 | 504 | 504 |
| 两项任务联合监督训练，共用一份权重 | 0 | 384 | 385 | 494 |
| 同一联合训练权重 | 0.05 | 299 | 351 | 494 |

计数每次加一都核对全部位、两个端标、返回最低位及最终清零停机。构造权重的逐步命令、有效写入和停机信号也全部与参考一致。6 位从 0 开始需连续完成 63 次普通加一，再清零溢出，共 1,969 个物理步。回文的严格分要求每个物理步的移动、写入、接受或拒绝时刻，以及终点读头与整条标记后的纸带正确。正反例都按实际输入频率纳入，长度 6 时 64 个串中有 8 个回文。联合权重在带噪长度 6 的 32 个回文试次中严格通过 16 个、判对 29 个；224 个非回文试次中严格通过 166 个、判对 222 个。

[构造权重及原生参数](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-041959_v35_tape_compiled>) · [联合训练权重及日志](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042239_v35_palindrome_joint_train>) · [构造计数器六个长度的原始结果索引](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042649_v35_tape_suite_compiled_counter_palindrome/widths.json>) · [联合计数器索引](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042650_v35_tape_suite_joint_counter_palindrome/widths.json>)

[构造回文 σ=0](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042700_v35_palindrome_evaluate/summary.json>) · [构造回文 σ=0.05](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042706_v35_palindrome_evaluate/summary.json>) · [联合回文 σ=0](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042713_v35_palindrome_evaluate/summary.json>) · [联合回文 σ=0.05](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042709_v35_palindrome_evaluate/summary.json>)

## 首轮为什么在边界出错

用首轮冻结权重，比较原先 8 个训练位置和 8 个留出位置。在推理时只平移 PFC 收到的 CA3 空间读出 `r`。两条轨迹从相同的纸带和读头起步，MEC、CA1 和控制器权重沿用原配置，σ=0。随后实际读头和记忆随各自的预测动作演化。做平移的入口仅用于诊断。

| 纸带位置及给 PFC 的空间读出 | 从 0000 成功 | 从 0111 成功 | 从 1111 成功 |
|---|---:|---:|---:|
| 训练位置，原生 | 8/8 | 8/8 | 8/8 |
| 训练位置，换成对应留出位置的读出 | 4/8 | 4/8 | 5/8 |
| 留出位置，原生 | 2/8 | 2/8 | 5/8 |
| 留出位置，换成对应训练位置的读出 | 4/8 | 5/8 | 7/8 |
| 留出位置，将这一路置零 | 6/8 | 6/8 | 8/8 |

在原位重算读出的假干预复现了原生分数。这组双向替换说明空间读出对错误有因果贡献。另一个问题是**认出符号的时刻早于抵达格中心**。沿全 1 纸带的正确轨迹，离 END 还有 3、2、1 个物理步时，全部 16 个位置都已把读回解码为 END。最后一格前，普通空白信号为 0.00088–0.00313，中心为 0.000335；V3.5 现有的严格空白信号在这两处分别为 0.627–0.989、0.0759。读出的这些差异说明中心仍可辨别。时序误差、空间输入依赖和部分恢复可以共同出现，各自对所有失败的份额尚未确定。[双向替换与逐步感受野数据](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042239_v35_tape_diagnosis>)

从同一 RMW 初始化做 450 次更新，保持监督、噪声、优化器和原测试题一致。在首轮带噪开发集，从 0000、0111、1111 到溢出的成绩依次为：

| 单变量条件 | 0000 | 0111 | 1111 |
|---|---:|---:|---:|
| 首轮，8 个训练位置 | 7/32 | 7/32 | 21/32 |
| 同 8 个位置，固定 GRU 对空间读出 r 的输入权重为 0 | 26/32 | 28/32 | 32/32 |
| 原生全部输入，将训练位置扩到 64 个，均在原训练半场 | 28/32 | 31/32 | 32/32 |
| 从 64 个位置条件单独打开既有严格空白读出 | 29/32 | 31/32 | 32/32 |

严格空白多出的一列在初始化时权重为零；对原 checkpoint 验证了命令、写门、cue、答案和隐状态的一致性。第二组独立位置的带噪 4 位全起点试次中，64 位置条件为 212/256；加入严格读出后同训练种子为 226/256，另一个小批次与噪声种子为 195/256。6 位三个起点分别为 37/48、35/48、37/48。严格读出的增益随种子和长度变化。[限制空间输入](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-040936_v35_counter_train>) · [扩展位置](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-040940_v35_counter_train>) · [严格读出第一种子](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-041325_v35_counter_train>) · [严格读出第二种子](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-041328_v35_counter_train>)

## 程序如何进入模型

**构造权重。** 将仓库已有的两张转移表展开为 29 个读符号的转移单元和 56 个移动途中保持方向的单元。另用 24 个单元表示常数，19 个单元空余。原生 GRU 的非线性根据上一步激活的单元和当前 CA1 内容选择下一步，线性头产生移动、写门、写入符号和终止类别。两纸带格相距 8 个物理步，这个节律由 GRU 隐状态保持。初始化前用固定词表向量设置读投影和输出头。运行时使用同一个普通 checkpoint、同一个 query token、相同的停机协议。构造权重只用 CA1 内容读回和自身隐状态；运行中无需读取转移表。计数器从最低位的 0 或 1 启动；回文机从左端 BEGIN 启动，字符沿用 Check K 的 A、B、X 词表。这个起始约定区分程序。原生 GRU 和 HPC 动力学代码均沿用仓库版本。

**联合学习。** 以扩展训练位置并打开严格空白读出的 4 位计数权重为起点。使用真实 HPC 生成的 384 条 3/4 位回文教师轨迹和 256 条 4 位计数教师轨迹，混合采样进行 750 次更新，训练噪声 σ=0.05。两个程序共用所有权重、恒定任务 token、写门和接受/拒绝头。全部最终位置均从训练中留出。第一次 3–6 位联合验证的 σ=0.05 结果为计数 325/400、回文 427/480；之后做表首 1–6 位全输入枚举，权重冻结。两套几何下成功比例不同。单独训练回文的 3–6 位开发评估为 423/480 严格通过；该数使用另一套位置。[单独回文训练](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-041613_v35_palindrome_train>) · [联合训练的 6 位计数开发复评](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042442_v35_counter_confirm_L6_joint_counter_palindrome_s352701/summary.json>)

## 外部纸带是否真的影响计算

在 3–6 位的 400 个计数配对试次中，测试时关闭写门使两份共用权重的全程成功都降到 0/400。在最后的带噪回文枚举中，两份权重关闭写门也均为 0/504 严格通过。回文只看答案时，构造权重仍有 248/504 判对，联合训练权重仍有 280/504 判对。严格判分包含正确的改写，因此还做了独立的因果检验。

从 0000 自主加一到 0001 后，把同一试次分叉。两个分支的 PFC 隐状态、当前读头、上一拍的所有读回和后续 GRU 噪声逐项共用。假干预在 CA1 的最高位重写原值；真干预只将该位从 0 改为 1。于是正确的后续轨迹分别应从 1 和 9 数到溢出，各还需 433 和 193 步。联合模型的 16 次里有 14 次前缀完全正确；其中假干预 12/14、翻位 13/14，12 对的两条轨迹都从头到尾与各自整数答案一致。保持记忆原样和假干预的通过试次相同。

构造模型在另一组干预噪声下，前缀 16/16 通过，假干预 15/16，翻位 16/16。一次假干预失败在后续第 280 步走错方向。主表的 504/504 是固定测试集实测，独立噪声仍能触发错误。[联合权重的记忆分叉](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042418_v35_counter_memory_edit/branches.json>) · [构造权重的记忆分叉](</Users/yangxinruo/Dev/runs/hpc_pfc/lab/20261204-042012_v35_counter_memory_edit/branches.json>)

## 证据范围

经典有界纸带机的一次配置由有限控制状态、读头位置和纸带内容决定。对长度 L、字母表 Γ、控制状态集合 Q，可用的离散配置数至多为 |Q|·L·|Γ|^L。本实验提供了两台具体机器在原生神经架构内的可执行构造，并验证了学习获得的控制策略在新长度和位置上的表现。物理布局为直线、格距固定、单位移动精确、HPC 初始化种子为 0。实验中实现的程序集、可用 GRU 单元数和受测长度都是有限的。支持任意程序描述的通用解释器、任意长度及任意噪声轨迹的保证，都需要进一步的构造或证明。[MIT 18.404J 有界自动机定义与配置计数，第 7 页](https://ocw.mit.edu/courses/18-404j-theory-of-computation-fall-2020/a48f01c5374e72ee4f68a70bc0e38583_MIT18_404f20_lec10.pdf#page=7)

## 复现

从本 worktree 的 `agent-lab/` 运行。训练权重和原始结果均在 `$HPC_PFC_RUNS/lab/`。每次训练或构造产生新目录；下列冻结权重可直接重放。构造与联合 checkpoint 的 SHA-256 分别以 `1d5123b2d19c5a2b` 和 `38f2d3dae986c2c8` 开头，两任务评估的 run_meta 记录相同来源指纹。

```bash
export HPC_PFC_RUNS="$HOME/Dev/runs/hpc_pfc"
lab="$HPC_PFC_RUNS/lab"
py=.venv/bin/python
compiled="$lab/20261204-041959_v35_tape_compiled/final.pt"
learned="$lab/20261204-042239_v35_palindrome_joint_train/final.pt"
"$py" -m scripts.v35_tape_study --checkpoint "$lab/20261204-032111_v35_counter_train/final.pt"
"$py" -m scripts.v35_compile_tape
"$py" -m scripts.v35_palindrome_study ceiling
"$py" -m scripts.v35_palindrome_study joint_train --config configs/v35/joint_tape.json --checkpoint "$lab/20261204-041325_v35_counter_train/final.pt" --detach
for ck in "$compiled" "$learned"; do
  "$py" -m scripts.v35_tape_confirm --config configs/v35/tape_exhaustive.json --checkpoint "$ck" --detach
  "$py" -m scripts.v35_palindrome_study evaluate --config configs/v35/tape_exhaustive.json --checkpoint "$ck" --eval-sigma 0.05 --detach
done
"$py" -m scripts.v35_tape_confirm --config configs/v35/tape_joint_confirm.json --checkpoint "$learned" --edit
"$py" -m scripts.v35_tape_audit "$lab/20261204-042649_v35_tape_suite_compiled_counter_palindrome" "$lab/20261204-042650_v35_tape_suite_joint_counter_palindrome" "$lab/20261204-042700_v35_palindrome_evaluate" "$lab/20261204-042706_v35_palindrome_evaluate" "$lab/20261204-042709_v35_palindrome_evaluate" "$lab/20261204-042713_v35_palindrome_evaluate"
```

独立核分从原始计数纸带和读头重建全部整数检查点，从独立的两端扫描算法复核回文逐步轨迹和标记纸带。最终枚举含 6,048 条已复核记录，计入两套权重、两档噪声及回文写门关闭对照。相关测试 23 项通过；全量默认回归 1,161 项通过，17 项慢测未选。实现集中在 `hpcpfc_lab/tasks/v35_{counter,palindrome,tape_compiler}.py`、对应 `scripts/v35_*.py`、`configs/v35/` 实验配置及 `tests/test_v35_finite_tape.py`。
