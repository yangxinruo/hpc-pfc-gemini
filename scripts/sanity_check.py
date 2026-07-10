"""
sanity_check.py — 无训练 sanity check(动手顺序第 3 步,做法 B)

第一级的命门。不训练任何东西,纯粹检查:
  memory 构造 + cross-attention 这条管道在数学上通不通。

做法 B:embedding 表随机初始化即可(随机高维向量近似正交,content matching 大概率能区分)。
  1. 生成一批 trial(task.py)
  2. 每个 trial 构造 memory(memory.py)
  3. 用 query 的 item embedding 当 q,跑 attention 取回 r
  4. 按 rule 取 r 的前半(pred)或后半(succ),与所有 item embedding 算相似度
  5. argmax 是否等于 ground-truth 答案?统计准确率

这一步过了(准确率应该很高),说明管道通了,才进第 4 步端到端训练。
过不了就停下来 debug,别急着加 GRU——问题一定在数据/memory/attention 三者之一。

    python scripts/sanity_check.py
"""

# TODO(第3步): 按上面 1-5 实现。多 print 中间量:
#   - 挑一两个 trial,print 它的 attn [L],确认接近 one-hot、峰值在对的位置。
#   - print 逐类(succ / pred)的准确率,别只看总数。
