"""
train.py — 端到端训练 + 诊断 + factorization 测试(动手顺序第 4-6 步)

前提:scripts/sanity_check.py 已经通过。否则先别跑这个。

第 4 步:GRU controller + 做法 A 的 MLP,minibatch 训练,看 loss 降、准确率涨。
第 5 步:存 attention 权重(确认接近 one-hot);存 hidden 做 PCA(按 rule 上色,看是否可分)。
第 6 步:两个 factorization 测试:
    - same rule, different graphs:测试用训练没见过的新序列,准确率不掉 = 学到了操作而非背序列。
    - different rules, same graph:固定序列问 succ / pred,看同一 memory 能否被复用;
      hidden 的 PCA 是否按 rule 分离。

    python scripts/train.py
"""

# TODO(第4-6步): 训练循环涉及调参,写到这里时把代码贴到 Claude.ai Project 对话里逐行过一遍。
# 记得:结果(图、metrics、这次的超参、git commit)存到 results/ 下一个独立子目录,见 results/README.md。
