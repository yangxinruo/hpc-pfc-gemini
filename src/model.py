"""
model.py — GRU controller + cross-attention + 输出层(动手顺序第 4 步)

组件:
    - 共享 embedding 表 nn.Embedding(N, d)   —— memory 和 query 共用
    - rule embedding 表 nn.Embedding(2, d_rule)
    - GRUCell(input = [d + d_rule], hidden = h=64),单步
    - Linear(h, d):把 hidden 投影成 attention query 向量 q
    - cross-attention:scores = q @ keys.T / sqrt(d); attn = softmax; r = attn @ values
    - 输出 MLP:[hidden; r] -> N 维 logits(做法 A)

第一级 controller 只跑一步。多步留到后面需要 backtracking / path-finding 时再加。

debug 抓手:forward 时把 attn [L] 返回出来存下看,理想接近 one-hot。
"""

# 建议超参(见 PLAN.md):
# N = 10; L = 5; d = 32; d_rule = 32; h = 64

# TODO(第4步): 实现模型。注意:
#   - embedding 表在构造 memory(memory.py)和编码 query 时是同一个对象,
#     所以要么把它作为模型的一个 module 持有,由模型对外提供一个 embed 接口给 memory 构造用;
#     要么在训练脚本里统一持有再传给两边。选一种,想清楚梯度怎么流。
#   - cross-attention 里除以 sqrt(d) 别忘了。
#   - forward 返回 (logits, attn),attn 供诊断。
#
# 先不要写这个文件!严格按顺序:先做完第 1、2、3 步(数据、memory、无训练 sanity check),
# 确认管道数学上通了,再回来实现本文件。见 CLAUDE.md 的工作规则。




