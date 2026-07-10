# results/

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
