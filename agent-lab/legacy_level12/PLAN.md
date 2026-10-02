# PLAN — HPC/PFC model 路线图

> 这是项目的方法论主轴。coding agent 改代码前必须读此文件。
> 科学讨论在别处(Claude.ai Project 对话)发散进行,讨论出的**结论**沉淀到这里。

## 科学假设(项目最值钱的部分,先保护好)

Propose:PFC 通过把 HPC 当作 cognitive map(relational map)来扩展其处理 long sequence 的能力
——既有 PFC 的 flexibility,又有 HPC 提供的 relational structure。

核心 factorization 是**双向**且可证伪的:

- 同一个 PFC controller 能操作不同的 relational memory(same rule, different structure)
- 同一个 HPC 结构能支持不同的 rule(different rule, same structure)

长期目标 model 组件设想:HPC 用 Tim Behrens 组的 TEM 及其变体;PFC 初步设想基于 NTM / DNC
(已能做 rule-based operation,但没有 structured memory)。**但这些是终点,不是起点**(见下面阶梯)。

## 为什么不直接把 TEM 接到 DNC 上端到端训练(已讨论的结论)

三个已识别的风险,记录在此以免重蹈:

1. **接口失配(概念问题,不是工程问题):** TEM 不是 DNC 那种 addressable slot memory。
   TEM 是 generative model,relational 结构隐式分布在 `g` 的 transition dynamics 和 binding 矩阵里,
   没有现成的、语义清晰的 key/value 向量在那等你查。"PFC query 的到底是 TEM 的哪个 representation、
   retrieve 回来的是什么类型的东西"必须在写训练代码前先在纸上想清楚。
2. **训练目标打架:** TEM 靠 self-supervised sequence prediction 学出 grid-like / place-like code;
   下游 task 是 rule-based 目标。端到端训 task loss 很可能冲垮 TEM 的 structural representation
   ——得到一个能过 task 但 HPC module 里没有 relational 结构的网络,story 就塌了。
   co-training 策略建议顺序:(c) 裸 relational memory 跑通机制 → (a) pre-train TEM 后 freeze,只训 PFC+接口
   → (b) 联合训练但给 TEM 保留 auxiliary self-supervised loss 当 regularizer。
3. **风险集中:** TEM 和 DNC 各自都以难复现、难训、超参敏感著称。两个串起来端到端训,
   一旦不 work 根本 debug 不出是哪一环的问题——failure mode 全耦合。

## 阶梯式实现计划(每一级都能独立证伪)

- **第一级(完成):** 最小 PFC(GRU) + hand-crafted ground-truth relational memory + cross-attention。
  单步机制、诊断和 factorization baseline 已闭环。**详细设计见下。**
- **第二级(当前,Level 2A 首轮完成):** 保留同一个 GRU 和 ground-truth memory,先把 task 扩展为
  k-hop predecessor / successor,让 controller 真正多步 loop,再经验性检验 recurrence 是否承重、
  是否需要 DNC。首轮实现、实验、诊断和人工 review 已完成;当前任务没有给出需要 DNC 的证据。
  **详细设计与结果见「第二级详细设计与首轮结果」。**
- **第三级:** 把 hand-crafted memory 换成 learned 的 TEM,处理上面的接口和 co-training 问题。
  到这一步已有 work 的 baseline 和一套 diagnostic,TEM 掉不掉链子立刻能看出来。
- **贯穿始终:** 从一开始就让 model 产出可与 neural data 对齐的变量(query 时刻、retrieve 的 node、
  rank code、operation stage),别等模型搭完才回头想怎么和数据接——那样往往要重训。

---

## 第一级详细设计

目标:验证「一个 controller 通过 query 一个内容完全正确的 relational memory 来解 task」能不能 work,
并且能不能诱导出 factorization。只追求**能跑通、能证伪、每一部分完全理解**。

### Task:一维序列上的 predecessor / successor query

- N 个 item,用整数 token `0..N-1` 表示(如 N=10)。
- 每个 trial:随机生成长度 L 的序列(如 `[3,7,1,9,4]`, L=5),它定义 relational 结构
  (3 的后继是 7,7 的后继是 1 ……)。
- query = (item, rule),rule ∈ {successor, predecessor}。
  如 (item=7, rule=succ) → 答案 1;(item=7, rule=pred) → 答案 3。
- **边界方案 A(已定,见决策记录):** 头元素没有前驱、尾元素没有后继,因此 query 只从
  「有答案的位置」采样。不引入 NULL sentinel,答案空间就是 N,chance level = 1/N。
  非法 query(尾问 succ / 头问 pred)一律抛异常,不返回错误答案。
- **关键约束:序列本身不喂进 controller 的循环状态,序列信息只存在 memory 里。**
  controller 只拿到 query,想答对就必须 query memory。物理上不让 controller 看到完整序列。

### 数据流

```
序列 [3,7,1,9,4] ──构造──▶ Memory M(ground-truth key-value 向量)
                                    │
query (item=7, rule=succ) ──编码──▶ GRU controller ──▶ query 向量 q
                                    │
                    cross-attention: q 查 M ──▶ retrieved 向量 r
                                    │
                    [hidden; r] ──▶ 输出层 ──▶ 预测 token(答案=1)
```

### 部件 1:Memory 构造(本级核心,不学习)

序列每个位置 = memory 一个 slot。对每个 slot:

- **key** = 该位置 item 的 embedding。
- **value** = `[emb(predecessor); emb(successor)]`(前驱 embedding 拼后继 embedding)。

Controller 查时:用 item 匹配到那一行(content matching 定位),取回 value,
再根据 rule 决定用前半(pred)还是后半(succ)。**定位与选择分离**——正对应
HPC 存 relational 结构、PFC 存 rule 的假设。换 TEM 后这个 role division 还能延续。

- embedding:第一级用一张**随机初始化后冻结**的 `nn.Embedding(N, d)`,d=32(`requires_grad=False`)。
  **构造 memory 和编码 query 共用同一张表**,否则 content matching 不成立。
  冻结的理由见 2026-07-10 决策记录:它让第 3 步的 sanity check 成为第 4 步的对照,
  并让第一级成为 co-training 策略 (a)(pre-train → freeze → 只训 PFC + 接口)的忠实预演。
- 维度:keys `[L, d]` = `[5, 32]`;values `[L, 2d]` = `[5, 64]`。
- 头/尾 slot 缺失的那半段 value **填零向量**(边界方案 A 的直接后果)。零向量在 soft attention 下
  只稀释 `r` 的模长,不会注入错误方向;而若 attention 错误地把峰值放到头行去答 pred,
  `r ≈ 0`、与所有 item embedding 的相似度全趋近 0、argmax 退化——这是一个**响亮的 failure 信号**,
  比填随机 sentinel 好 debug。切片一律走命名常量(`PRED_HALF` / `SUCC_HALF`),
  因为 value 是 `[pred; succ]` 而 rule 编码是 `succ=0, pred=1`,**顺序相反**。

### 部件 2:query 编码

- item 用共享 embedding 表 → `[d]`。
- rule 用另一个小表 `nn.Embedding(2, d_rule)` → `[d_rule]`。
- 拼成 `[emb_item; emb_rule]` 作为 controller 输入。
- **controller 只跑一步**(单步查询即可解此 task)。多步推理(backtracking / path-finding)留到后面需要时再引入,别现在抬高 debug 复杂度。

### 部件 3:controller(GRU)

- 输入:`[d + d_rule]`。
- `GRUCell`,hidden size h=64,hidden0 零初始化,单步。
- `nn.Linear(h, d)` 把 hidden 投影成 attention query 向量 q(降到 32 维以匹配 key)。

### 部件 4:cross-attention(取回 relational fragment)

标准 scaled dot-product attention:

```
scores = q @ keys.T / sqrt(d)   # q:[d], keys:[L,d] → [L]
attn   = softmax(scores)        # [L],和为 1
r      = attn @ values          # [L]·[L,2d] → [2d]
```

用 soft attention(可微)而非硬查表,是为了让第一级机制和后面几级**完全一致**,
只换 memory 来源、不换机制。
**debug 抓手:存下 `attn` `[L]` 向量。** 理想接近 one-hot,峰值落在被 query 的 item 所在位置。
训练后若糊成均匀分布,说明 content matching 没学好——第一个要盯的诊断信号。

### 部件 5:输出层(用 rule 选前驱/后继)

三个层次,分工明确:

- **做法 B(无训练 sanity check):已完成。** succ 时直接取 r 的后 32 维,与所有 item
  embedding 算相似度看 argmax。纯检查 memory + attention,不训练。见第 3 步进度。
- **做法 A′(第 4 步第一版,已定):** `v = MLP([hidden; r]) → R^d`,再 `logits = v @ E.T`。
  即**绑定 readout**——和做法 B 的读出形式(`vec @ E.T`)一致,于是第 3 步量到的 100%
  直接就是 A′ 的天花板,「第 3 步是第 4 步的对照实验」这个性质完整保留。
- **做法 A(变体,留作对比):** `logits = MLP([hidden; r]) → N` 维,自由 head,不假设输出是某个
  embedding。若 A 训不动而 A′ 训得动,这个差本身就是结果(「rule 门控的难点在输出几何」)。

两者都实现,一个 flag 切换,先跑 A′。注意:两者都消费 `r`,所以都属于「PFC + HPC」;
**只看 `hidden`、不看 `r` 的 vanilla-PFC readout 在本级是 chance 天花板(10%)**——因为序列
不进 hidden,只给 `(item, rule)` 答案就不确定。把 head 写成「hidden-only ↔ hidden+r 一行可切」,
vanilla 就是一个自带的负对照(比破坏 memory 更 principled),不必单独建模型。

### loss

- `logits = MLP([hidden; r])`, 形状 `[N]`。
- `cross_entropy(logits, 正确答案 token)`。
- 一个 batch 放多个 trial(不同序列、不同 query),常规 minibatch。

### 量化 factorization(本级科学产出)

- **Same rule, different graphs:** 训练用一部分随机序列,测试用没见过的新序列。
  准确率不掉 = controller 学到的是"查前驱/后继"这个操作,不是背特定序列。几乎必 work,但要量出来作 baseline。
- **Different rules, same graph:** 固定一个序列,succ / pred 都问,看同一 memory 能否被两 rule 复用。

**诊断怎么做(⚠️ 以下三条只对当前的单步简化版有效,见下方限定):**

1. **`cos(q, E[item])` 的训练曲线(训练期指标,不是表征分析)。** 未训练时约 `0.00 ± 0.17`;
   若涨到接近 1,就是「controller 学会了 content-based addressing」的**直接**证据。一个标量。
2. **hidden 的加性分解(替代 PCA 的表征诊断)。** 收集所有 `(item, rule)` 的 hidden,
   拟合 `h(item, rule) ≈ a(item) + b(rule)`,看残差。**这才是 factorization 的表征版**,
   而且**可能失败**、因而可证伪。
3. **对 `r` 两半做 ablation(因果检验,替代 PCA)。** 把 `r` 的 succ 半段置零:succ 准确率应崩、
   pred 准确率应纹丝不动。这是「定位与选择分离 / PFC 存 rule」的**因果**证据,比看图有力。

**为什么不用「hidden 做 PCA 按 rule 上色」:** 本级 `hidden = f(item, rule)`,rule 本就是它的输入,
只有 `N×2 = 20` 个离散状态,按 rule 一定分离——这是构造的必然,不是发现,不可证伪。

**⚠️ 限定:上面三条是为本级的单步 regime 量身定的。** 一旦 controller 跑多步、或 task 有更丰富的
结构,`hidden` 变成一条轨迹、状态数不再是 20,届时 PCA / 动力学分析重新有意义,这三条要重新审视。

### 动手顺序(严格执行,别跳步)

1. **数据生成:** 给定 N、L,随机序列 + 随机 (item, rule) query + ground-truth 答案。
   先不碰网络,print 几十个 trial 用眼睛核对答案。
2. **memory 构造:** 序列 → keys `[L,d]`、values `[L,2d]`。单独测:手动挑一行,验证 value 前半是不是真的是前驱 embedding。
3. **无训练 sanity check(做法 B):** embedding 随机初始化即可(随机高维向量近似正交,content matching 大概率能区分)。
   跑一遍看 argmax 准确率。**过了 = 管道数学上通了。这是第一级的命门,务必过了再往下。**
4. **加 GRUCell + 做法 A′ 的绑定 readout,端到端训练**,看 loss 降、准确率涨。
5. **存 attention 权重**确认接近 one-hot;跑上面「量化 factorization」里的三个诊断
   (`cos(q, E[item])` 曲线、hidden 加性分解、`r` 两半 ablation)。**不做 hidden-PCA**(理由见上)。
6. **跑两个 factorization 测试。**

第 1–3 步纯逻辑无训练,可独立完成。第 4 步起涉及训练循环和调参。

元原则:每一步写成能独立跑、能 print 中间结果的小脚本,不要憋一个大文件。
分步验证、每步用眼睛确认——这个习惯比任何 ML 技巧都值钱。

### 进度

- [x] **第 1 步 数据生成** —— `src/task.py` + `tests/test_task.py`(39 passed)。
  - `.venv/bin/python src/task.py` 打印 trial 与边缘分布,供肉眼核对。
  - 产出:`Trial` / `Batch`(frozen dataclass;任务不变量由 `Trial.__post_init__` 强制,
    非法 trial 在类型层面构造不出来)、`make_rng` 显式随机流。
  - 已量到的事实:rule 50/50;**answer token 边缘分布均匀,chance level = 1/N = 10%**;
    `item_pos` 分布为 1:2:2:2:1(头尾各被一种 rule 排除),**第 5 步量 attention 准确率时
    不能拿 uniform 当 baseline**。
- [x] **第 2 步 memory 构造** —— `src/memory.py` + `tests/test_memory.py`(全套 55 passed)。
  - `.venv/bin/python -m src.memory` 把 relational 结构从 memory 里反解出来,供肉眼核对。
  - 产出:`make_memory(sequences, embeddings) -> (keys, values)`,rank 无关(`[L]` 与 `[B, L]` 通吃);
    `split_value(values) -> (pred, succ)`。**`memory.py` 拥有 `[pred; succ]` 布局**,外部不许手写切片。
  - `tests/test_memory.py` 永久保留 `_naive_memory` 参考实现,与向量化版逐位对拍;
    已用 4 种 mutation(平移错向、两半互换、硬编码 zeros、自建 embedding 表)验证测试是活的。
- [x] **第 3 步 无训练 sanity check(做法 B)** —— `scripts/sanity_check.py`,**PASS**。
  - `.venv/bin/python -m scripts.sanity_check`。N=10, L=5, d=32, 2000 trials, seed=0。
  - **readout 准确率 100.0000%**(succ / pred 各自也都 100%);
    **attention 峰值落在被 query 的 item 上 100.0000%**。
  - attention 峰值**大小**是 `0.949 ± 0.044`(最小 0.811),**不是 1.0**。
    这是 `1/sqrt(d)` 温度下 softmax 的解析结果,第 5 步看到它别当成没学好。
  - capacity check(证明这条管道**有能力失败**,100% 不是因为检查是空的):
    `d=8 → 71.85%`,`d=16 → 99.50%`,`d=32 → 100%`,`d=64 → 100%`。
    content matching 的容量取决于 `d`,与 controller 无关。
  - `attend(query, keys, values) -> (retrieved, attn)` 放在 `src/memory.py`:
    「怎么读这块 memory」属于 memory,「query 什么」才属于 controller。
    第 4 步的 `model.py` 必须调用同一个函数——无训练检查和被训练的东西必须是同一段代码,
    否则这个检查什么也没证明。
- [x] **第 4 步 端到端训练** —— `src/model.py` + `tests/test_model.py`(79 passed);
    `scripts/train.py`,**held-out eval acc 到 100%**。
  - `.venv/bin/python -m scripts.train`。默认 n=20, l=10, d=32, B=64, lr=1e-3, 500 步;
    ~200 步 eval acc 稳定 1.0000,与 sanity check 的 ceiling(此规模 0.9998)一致——对照闭合。
  - 产出:`Controller`(持 `E` 为冻结 buffer + 可学 `rule_emb`;readout `"tied"`=A′ / `"free"`=A);
    `ModelOutput(logits, attn, hidden, query)` 供诊断。
  - 红线以测试固定:两个不相交序列 + 同一 `(item, rule)` → `hidden` 逐位相同(序列进不了 controller)。
  - 已固定的事实:单步 + `h0=0` 下 `gru_cell.weight_hh` 梯度恒为 0(recurrence 未被使用),
    有专门测试盯着——改成多步 / 非零 `h0` 会让它变红。
  - **每次运行自动归档到 `results/<stamp>_<tag>/`**:config.json(超参 + 三 seed + git commit + dirty 标志
    + torch 版本)、metrics.csv、curves.png、summary.txt、**checkpoint.pt**(权重 + config,E 随 buffer)。
    产物不进 git,可复现性进 git。
- [x] **第 5 步 诊断** —— `scripts/diagnose.py` + `tests/test_diagnose.py`(全套 86 passed)。
  - `.venv/bin/python -m scripts.diagnose results/<run_dir>/`。从该 run 的 `checkpoint.pt` 读回模型
    (占位表构造 + `load_state_dict` 恢复真 `E`),用 `config.json` 里的 eval seed 重建同一批 held-out 数据,
    诊断结果写回**同一个** run 目录(`diagnostics.json` + `diagnostics.txt`)。一个 run 从此自包含。
  - 三个诊断(**不做 hidden-PCA**,理由见「量化 factorization」):
    1. **attention 对齐**:`cos(q, E[item])` mean ~0.77、峰值落在被 query item 上 100%、峰值大小 ~0.85。
       `cos<1` 是正常的——只需比其余 item 更近到能出峰值。
    2. **hidden 加性分解**:方向一致性 mean ~0.976,但**相对残差范数 ~0.22**(未训练参考 ~0.33)。
       方向一致性大半是架构自带(未训练就 ~0.95),残差范数才是训练真正增强加性的诚实度量。
    3. **`r` 两半 ablation(因果检验)**:抹 succ 半段 → 只有 succ 崩到 chance,pred 不动;抹 pred 半段对称。
       干净的对角崩塌 = 定位与选择分离(HPC 存结构 / PFC 存 rule)。
  - `Controller.forward` 加了诊断用的 `ablate` 参数(`None`/`"pred"`/`"succ"`),默认 `None` 不改变行为;
    signature 红线测试同步更新,并有专门测试防止「置零变 no-op」(曾因 `d:0` 空切片踩过)。
- [x] **第 6 步 两个 factorization 测试** —— `scripts/factorization.py` + `tests/test_factorization.py`(90 passed)。
  - `.venv/bin/python -m scripts.factorization`。自包含(自己训模型),不改任何现有代码。
  - **Test 1 — same rule, different graphs:** pool-size 扫描。`n=20,l=10` 共 ~6.7e11 种序列;
    训练池 {10,30,100,1000} 各与 held-out 池不相交。结果:**训 ~30 条就泛化到全部没见过的 graph**
    (held-out 0.998),只有 pool=10 才退化到 0.52。「学到操作而非背序列」的定量证据——
    比「大池上 100%」有力得多(后者构造上注定)。
  - **Test 2 — different rules, same graph:** 诚实标注的 factorization 表。四格里三格是**构造强制**
    (memory 恒等;attn 两 rule 同 slot 100%、`‖Δ‖₁≈0.04`,因为 keys=`E[item]`、只有 item 自己的 slot
    可定位;hidden 与序列隔离);唯一**学出来**的信号是 rule 沿一致方向改变 hidden
    (`‖Δh‖/‖h‖≈1.26`,加性残差 ≈0.23)。
  - **重要结论(见 2026-07-12 决策记录):** 第一级的 factorization 大部分是设计使然;真正的实证产出是
    「操作从极少 graph 泛化」+「rule 在 hidden 里近似加性编码」+「selection 干净(第 5 步 ablation)」。
    这正说明该往第二级(多步)走——单步任务里 controller 能做的太少,大部分结构是送的。

**第一级完成。** 六步全部落地。加入 Level 2A 后,当前全套测试为 **139 passed**。

---

## 第二级详细设计与首轮结果(Level 2A)

目标:在**不改变 memory 内容和读取机制**的前提下,把单步 query 扩展为多步 traversal,
让 feedback 与 recurrence 第一次真正进入计算图,并回答两个问题:

1. 同一个 controller 能否逐步 query 同一 relational memory,完成 k-hop predecessor / successor?
2. GRU recurrence 是「收到梯度」还是「行为上必要」,进而有没有理由引入 DNC?

### Task:k-hop predecessor / successor

- trial = `(sequence, item, rule, k)`,ground-truth trajectory 为 `z_0..z_k`;
  `z_0=item`,`z_k=answer`。
- succ 沿序列向右走 k 步,pred 向左走 k 步。边界方案 A 推广为:只采样整条 k-hop chain
  都落在序列内的 query,仍不引入 NULL token。
- `KTrial` 保存完整 `hop_items=z_0..z_k`;mixed-k 的 `KBatch` 用 `-1` pad 到 `k_max+1`,
  但所有 target 和 diagnostic 都按每个 trial 的 k mask。
- **k 不喂给 controller。** 外部 loop 决定 unroll 几步,loss 从第 `k-1` 步取最终答案;
  因而 k>训练 horizon 是 transition 的重复应用外推,但本级没有 learned halting。
- 红线保持不变:sequence 只用于构造 memory;controller 只能通过 `attend()` 接触 relational structure。

实现:`src/task_k.py` + `tests/test_task_k.py`。

### Memory:完全复用第一级

`src/memory.py` 不改:

```
keys[i]   = E[s_i]
values[i] = [E[s_{i-1}]; E[s_{i+1}]]
```

仍使用同一张冻结的随机表 `E`,同一个 `make_memory()`、`attend()` 和 `split_value()`。
Level 2A 一次只改变 task 与 controller loop,不把 learned memory 混进来。

### Controller loop

`src/model_k.py` 的每一步为:

```
e_0 = E[z_0]
for t = 0 .. k_max-1:
    ctrl_t    = rule_emb(rule)                         # every_step
              = rule_emb(rule) if t=0 else continue   # step0_only
    h_t       = GRUCell([e_t; ctrl_t], h_{t-1})
    q_t       = W_q h_t
    r_t, a_t  = attend(q_t, keys, values)
    v_t       = MLP([h_t; r_t])
    logits_t  = v_t @ E.T                              # decode z_{t+1}
    e_{t+1}   = Phi(v_t, logits_t)
loss = CE(logits_{k-1}, z_k)
```

两个 rule schedule 是刻意的因果轴:

- `every_step`:每一步重给 rule;当前 node + rule 已足够决定下一跳,recurrence 可能不必要。
- `step0_only`:只在 t=0 给 rule,之后给 learned `continue_emb`;若想继续同一方向走,
  hidden 必须跨步保存 rule。

三个 feedback map `Phi` 是另一个一等实验轴:

- **F0/free:** `e_{t+1}=v_t`,允许连续向量自由反馈,也允许逐步 off-manifold drift。
- **F1/soft:** `e_{t+1}=softmax(logits_t/tau) @ E`,投影回 vocabulary mixture。
- **F2/hard-STE:** forward 用 `E[argmax(logits_t)]`,backward 走 soft projection 的 straight-through gradient。

### 动手顺序与进度

- [x] **第 1 步 数据生成:** `src/task_k.py`;完整 trajectory、mixed-k padding、边界方案 A 均有测试固定。
- [x] **第 2 步 memory:** 原样复用 `src/memory.py`;没有为 Level 2 另写一套 memory。
- [x] **第 3 步 无训练 sanity check:** `scripts/sanity_check_k.py`,**PASS**。
  - `N=20,L=10,d=32,k=1..6,B=4000`:perfect feedback 全部 100%,证明 loop indexing 正确。
  - d=32 时 k=6:`raw=98.60%`,`soft=99.65%`,`hard=99.975%`;d=8/16 会随 k 明显衰减,
    证明反馈几何与 embedding capacity 确实能成为瓶颈。
- [x] **第 4 步 多步训练:** `src/model_k.py` + `scripts/train_k.py`。
  - 单步 k=1 的 F0 仍为 100%,与 Level 1 对齐。
  - fixed k=2、final-only free rollout 难训:F0 最好约 60%,F1 约 56%,F2 约 20%;
    把步数堆到 6000 也没有解决 F0 plateau。
  - intermediate auxiliary loss (`aux_weight=1`) 使 fixed k=2 F0 达到 100%;teacher forcing 训练、
    free-rollout eval 达到 95.2%。这把 failure 定位到 temporal credit assignment / feedback interface,
    而不是 ground-truth memory 本身。
  - mixed `k={1,2,3}` + teacher forcing,d=32:`every_step` overall 97.70%
    (`k1=100%,k2=99.25%,k3=93.77%`);`step0_only` overall 98.08%
    (`k1=100%,k2=99.47%,k3=94.68%`)。
- [x] **第 5 步 多步诊断:** `scripts/diagnose_k.py`。
  - `accuracy(k,phi)`:同一 checkpoint 在 F0/F1/F2 下 free rollout 到 k=6。
  - trajectory grid:`I_t` 检查 step t 是否 decode `z_{t+1}`;`A_t` 检查 attention 是否定位 `z_t`。
  - controls:C1 shuffle memory、C2 zero recurrent hidden、C3 cut node feedback。
  - off-manifold:`max_i cos(e_t,E_i)` 只量「像不像某个 item」,必须与 I/A correctness 合看。
- [ ] **第 6 步 Level 2 factorization:** 尚未做 graph-disjoint pool sweep 或多步双向 factorization;
  不能用 Level 1 的结果替代。

Level 2A 加入 49 个参数化 test case;与 Level 1 合计 **139 passed**。

### 诊断结果与当前结论

代表性 d=32、teacher-forced、mixed-k checkpoint 在训练 horizon 外继续 rollout:

- F0 随 k 累积误差:`every_step` 从 k1=100% 降到 k6=63.4%;`step0_only` 降到 70.05%。
  `I_t` 与 `A_t` 同步逐步下降,同时 nearest-E cosine 从 1 降到约 0.45/0.50,符合 off-manifold drift。
- 把同一权重在 eval 时换成 F1/F2,k=1..6 均为 100%。对 teacher-forced run,训练绕过 phi,
  因而这是干净的 feedback-interface 对照;对 free-rollout-trained run,换 phi 只能解释为 counterfactual diagnostic。
- C1 shuffle memory 后所有 k 回到约 5% chance:正确 relational memory 是因果必要的。
- C3 cut feedback 后 k=1 保持 100%、k>=2 为 0:模型确实沿 feedback path 逐节点行走。
- C2 zero hidden 在 `every_step` 下完全不掉,说明 recurrent weights 虽收到梯度,但行为上不必要;
  在 `step0_only` 下从 k2≈51% 继续降到 k6≈3%,说明 recurrence 的确在跨步保存 rule。

因此本级的结论是:

1. **多步 relational retrieval 机制成立。** 同一 controller 可以反复 query 同一 ground-truth memory,
   intermediate trajectory 可逐步观测和因果破坏。
2. **「recurrence 被使用」不等于「recurrence 必要」。** `every_step` 可由 node feedback + repeated rule
   完成;`step0_only` 才让 GRU hidden 真正承担 rule retention。
3. **当前任务没有给出需要 DNC 的证据。** GRU 足以保存这一小段控制状态;这不排除更复杂、真正需要
   多个中间变量或 learned halting 的任务将来需要 external working memory。
4. **首轮训练瓶颈主要是 credit assignment 和 feedback geometry。** auxiliary supervision / teacher forcing
   能解开训练,离散或 soft vocabulary projection 能阻止 F0 drift;这两者都必须诚实标注,不能当成纯 final-only
   free-rollout 自发学出的结果。

### 尚未关闭的限制

- 正式结果目前主要来自单个 model/data seed,没有多 seed 均值与方差。
- Level 2 尚未显式构造 train/test graph-disjoint pool,也未做 factorization step 6。
- mixed-k 的强结果依赖 teacher forcing;默认 final-only free rollout 仍没有稳定解决。
- k 由外部 loop 控制,没有 learned halting,所以尚未测试 controller 自主决定何时停止。
- 2026-07-13 的 run 都记录为 `dirty=true`:数值产物是在 Level 2 代码 commit 前生成的。
  代码现已 review 并归档,但这些旧 run 的 provenance 仍应保留其历史 dirty 标记;若要形成正式比较,
  应从干净 commit 重新做多 seed run。
- 下一步是增加更强的 Level 2 task/controls,还是进入 learned TEM interface,属于新的科学选择;
  本轮不替未来实验作决定。

---

## 决策记录

> 每次改变重要建模假设,在此追加一条(日期 + 决定 + 理由)。这比"让 agent 记住"可靠,进 git 可 review 可迁移。

### 2026-07-07
- 采用阶梯式计划,不直接串联 TEM+DNC 端到端训练。理由:接口失配、训练目标打架、风险集中(见上)。
- 第一级用 hand-crafted ground-truth memory + GRU controller,只验证机制。
- co-training 策略暂定顺序 (c) → (a) → (b),第一级对应 (c)。
- DNC 是否必要留到第二级再质疑,不默认使用。

### 2026-07-09

- **边界采用方案 A:** query 只落在有答案的位置,不引入 NULL sentinel。
  理由:答案空间保持 N,chance level 干净地等于 1/N;做法 B 的无训练 sanity check 里,
  不会多出一个随机初始化的 NULL embedding 参与 argmax 竞争;moving parts 最少。
  **代价:模型从未见过「无答案」的情形,边界行为未定义。** 将来若需要,把 sentinel
  实现成一个命名清晰的变体,而不是改掉方案 A。
- **memory 的头/尾 slot 缺失半段填零向量**(方案 A 的直接后果,理由见部件 1)。
- **随机性用显式传递的 `torch.Generator`,不用全局 seed。** 三条理由:
  (a) 传 seed 会诱导在采样函数里重新 seed,结果是一个 batch 里 B 个 trial 完全相同,而且静默——
      shape 全对、loss 照降;
  (b) 全局 seed 让数据依赖于模型初始化消耗了多少随机数,改 hidden size 就会换掉整个数据集,
      超参比较从此混着数据集差异;
  (c) 第 6 步的 held-out 序列需要精确控制哪些序列进过训练集,全局 seed 做不到。
  注:不同 seed **不保证** train / test 序列不相交(N=10, L=5 共 30240 种),
  第 6 步要显式切分序列集合。
- **`Trial` / `Batch` 用 frozen dataclass,任务不变量放 `Trial.__post_init__`。**
  理由:每个 trial 的字段数只会增长(将来还要 rank / stage / retrieved node 去对齐神经数据),
  而 tuple 的位置即身份,同类型字段调换是静默的(`answers` 和 `item_pos` 都是 `[B]` long)。
  不变量写进类型之后,任何地方构造出的 Trial 都被校验,**边界方案 A 成为「非法 trial 构造不出来」
  的类型级保证**,而不只是采样函数里的一条 assert。
- **不为将来的 task 预先建类层次**(不写 `BaseTrial`)。理由:rule of three——手上只有一个具体 task,
  提前抽象只会沿着猜错的轴切分。让将来变便宜的是测试 + 版本控制,不是提前写好的基类。
  而且第一级的 task 会作为 baseline / control 长期保留(factorization 测试需要它),
  「每个 task 一个 Trial 类」是正常状态,不是待清理的重复。
- **工具约定:** 代码(含 `.ipynb` code cell)里一律用英文;一律用项目本地 `.venv`,
  动全局 Python 环境要先经批准。详见 `CLAUDE.md`。

### 2026-07-10

- **第一级的 embedding 表 `E` 随机初始化后冻结(`requires_grad=False`),梯度不回流进 `E`。**
  这**推翻**了部件 1 原来写的「可学习的 `nn.Embedding`」。四条理由:
  (a) 让第一级的 claim 保持最强、最干净的形式——「controller 学会 query 一个**给定且正确**的
      relational memory」。若 `E` 可学,memory 的内容会与 controller 共同演化,
      claim 弱化成「两者共同适应」。
  (b) **让第 3 步的 sanity check 成为第 4 步的对照实验。** 两步用同一张 `E`:
      第 3 步量到的准确率(d=32 时应为 100%)就是第 4 步的参照线,训练后掉下来一定是
      controller / readout 的问题,不可能是 memory 或 embedding 的问题。
      若 `E` 可学,两步的 `E` 是两张表,这个对照就没了。
  (c) 让第一级成为 co-training 策略 (a)(pre-train → freeze → 只训 PFC + 接口)的忠实预演。
      第三级把 `E` 换成 TEM 学出的表征时,接口与诊断可原样搬过来。这就是 HPC / PFC 的分离。
  (d) 第 5 步的表征诊断不会被漂移的 embedding 混淆。
- **`make_memory` 内部不 `detach`。** 冻结由调用方通过 `E.requires_grad_(False)` 表达。
  注意 `requires_grad=False` 与 `detach()` **不等价**:前者是整张表的全局开关,后者能只切断一条路径。
  若将来需要「memory 侧冻结、query 侧可学」这种**不对称**配置,必须在调用点写
  `make_memory(seq, E.detach())`——`requires_grad` 这个 flag 表达不了它。
- **模型持有 `E` 用 `register_buffer`,不用 `nn.Parameter(requires_grad=False)`。**
  buffer 根本不进 `model.parameters()`,optimizer 物理上碰不到它;且 `.to(device)` / `state_dict()`
  照常带上它。`requires_grad=False` 的 Parameter 仍会被塞进 optimizer,只是碰巧 `grad is None`——
  那是薄冰不是墙。同 dataclass 而非 tuple 的思路:让做错在结构上不可能。
- **第 4 步输出层先用做法 A′(绑定 readout `logits = (MLP([hidden; r])) @ E.T`),A 作变体。**
  理由:A′ 与做法 B 读出形式一致,保住「第 3 步 = 第 4 步对照」;A 是自由 head。两者都实现、flag 切换。
  只看 hidden 的 vanilla-PFC readout 在本级是 chance 天花板(序列不进 hidden),
  留作自带负对照,不单独建模型。详见部件 5。
- **controller 用 `nn.GRUCell`,不搬旧的 `MyGRUCell`。** 第一级单步、`h0=0`,LayerNorm/dropout
  无用武之地,且 dropout 会污染 `attn`、`cos(q,E)` 等诊断量。注意单步 + 零初始 hidden 时 GRUCell
  数学上退化为一个前馈层,recurrence 未被使用——所以**第一级不能用来论证「需要 GRU」**,
  留 GRUCell 的唯一理由是第二级加多步推理时接口不变。「需不需要循环」这个假设第二级再质疑。
- **第 5 步诊断放弃「hidden 做 PCA」,改用 `cos(q,E[item])` 曲线 + hidden 加性分解 + `r` 两半 ablation。**
  理由:本级 `hidden=f(item,rule)` 只有 20 个离散状态、rule 本就是其输入,PCA 按 rule 必分离,
  不可证伪。**这三条诊断仅对当前单步 regime 有效**;多步 / 更丰富 task 下 hidden 成轨迹,
  PCA / 动力学分析重新有意义。详见「量化 factorization」。

### 2026-07-12

- **第一级完成。核心科学结论:第一级的 factorization 大部分是「构造使然」,不是「训练发现」。**
  实测(`scripts/factorization.py`)后重塑了第 6 步的两个测试,推翻了两条一度采纳的建议:
  (1) **「attention 与 rule 无关」不是可失败的发现,是设计强制的。** keys=`E[item]`,controller 只知
      item、不知邻居,所以唯一能定位的就是 item 自己的 slot——attn 对两 rule 必然相同
      (peak-on-item 两 rule 都 100%,`‖Δattn‖₁≈0.04`)。这是把 pred/succ 都存进 item 自己 slot 的
      memory 设计的必然。
  (2) **「小训练集正对照会让 held-out 崩」被高估。** 正确 memory 测试时照样提供,操作一旦学会就迁移。
      实测:pool=30 就泛化到 held-out 0.998,只有 pool=10 才退化到 0.52。真正有价值的做法是
      **pool-size 扫描**,亮点是「操作从 ~30 个 graph 就泛化到 ~6.7e11」。
  综上,第一级真正的实证产出只有三条:操作从极少 graph 泛化、rule 在 hidden 里近似加性编码
  (`‖Δh‖/‖h‖≈1.26`、残差≈0.23)、selection 干净(第 5 步 ablation)。四格 factorization 表里三格是送的。
- **决定往第二级(多步 controller)走,理由正是上一条。** 单步任务里 `gru_cell.weight_hh` 梯度恒为 0、
  attention 无处可去、大部分结构由设计强制——controller 几乎没被真正考验。多步任务(如 k-后继、路径)
  让 recurrence 第一次承重,并**经验性地回答「到底需不需要 DNC」**:先用会 loop 的 GRU 试,装不下中间
  状态再上外部工作记忆。**在有一个需要工作记忆的任务之前,不上 DNC。** memory / attend / 诊断框架全部复用,
  只换 controller 的 loop 和数据生成——一次只改一个变量。
- **第二级开工前要在 Project 对话里定清的建模选择**(讨论发散在那边,结论回沉到此):
  (a) 哪种多步任务(k-后继 / 路径 / 距离);(b) k 固定还是可变(可变 k 需要 halting,难度陡增);
  (c) 只监督最终答案还是中间步也监督;(d) loop 怎么闭合——中间答案 token 要不要重新 embedding 当下一步
  query 喂回;(e) 多步下「序列不进 controller」红线具体意味着什么(现在有 k 个 query)。
- **`factorization.py` 未把序列切分 promote 进 `task.py`**(遵「别改现有代码」)。决策记录 2026-07-09 里
  「第 6 步要显式切分序列集合」那条,已由 `factorization.py` 的 `make_pool` + 不相交断言在实验层面结掉;
  若第二级还要复用,再 promote 进 `task.py` 并补测试。

### 2026-07-17

- **Level 2A 首轮实现与人工 review 完成。** 接受 k-hop task、三种 feedback map、两种 rule schedule、
  teacher-forcing / auxiliary diagnostic ladder 和 `diagnose_k.py` 的四组诊断作为当前 baseline。
- **不引入 DNC。** `step0_only` 已证明 GRU recurrence 能保存当前任务所需的 rule;尚无行为证据说明
  controller 需要额外 addressable working memory。若未来任务要求同时维护多个中间变量,再重开此假设。
- **不把 teacher forcing 成功写成 final-only free-rollout 成功。** 当前最强 mixed-k 结果依赖 teacher forcing;
  F0 drift、phi switching 和 auxiliary supervision 都作为机制诊断分别报告。
- `scratch/level2_arch.md` 保留为首轮设计草稿;正式、可引用的当前结论以本节为准。
