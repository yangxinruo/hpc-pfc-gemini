# 在 Hoffman2 上跑 M2 训练

这里的脚本用来把 `scripts/v11_m2_train.py` 的训练放到 UCLA Hoffman2（Slurm）上跑：一个 seed 一个 array task，
24 小时到点后由下一个排队的作业从 `latest.pt` 接着跑。M2e（2026-11-05）时写的，还没在 Hoffman2 上试过；
账号、CPU 类型和数据传输节点要用户确认后再填。

- 这个负载是 CPU、float64、Python 开销为主，GPU 没用。只申请 CPU 节点。
- Hoffman2 上单核可能比 M4 Pro 慢（没实测）。好处是几个 seed 和变体可以同时跑，不占笔记本。
- 下面的数字和命令来自 2026-11-05 读的公开文档（https://www.hoffman2.idre.ucla.edu/）：
  Slurm 登录 `hoffman2.oarc.ucla.edu`；campus 作业最长 24 小时，不写 `--time` 默认 2 小时；
  `$HOME` 60 GB、不清理；`$SCRATCH` 2 TB，文件 14 天后可能被删；Python 用 `module load python/3.12.13`；
  不要在登录节点上算东西。

## 一次性准备

1. **代码**（二选一，由用户定）：
   - push 这个 branch 到 GitHub，在 Hoffman2 上 `git clone`；
   - 不 push：在笔记本上 `scripts/hoffman2/sync.sh code <branch>` 把 branch 打成 bundle 拷过去，
     在 Hoffman2 上 `git clone -b <branch> ~/hpc_pfc.bundle ~/hpc_pfc`。commit 号和本地一样，`run_meta.json` 照常记录。
2. **环境**：在交互式计算节点上运行 `setup.sh`（建 `agent-lab/.venv`，装 CPU 版 torch 和 `requirements.lock`，跑快测试）：
   ```bash
   srun --time=01:00:00 --cpus-per-task=2 --mem=8G --pty $SHELL -l
   bash ~/hpc_pfc/agent-lab/scripts/hoffman2/setup.sh
   ```
3. **起点的 checkpoint**：M2e 从 M2c 三个 run 的 `final.pt` 开始。在笔记本上：
   ```bash
   export HOFFMAN2_USER=<用户名>
   scripts/hoffman2/sync.sh inputs ~/Dev/runs/hpc_pfc/lab/20261105-032725_v11_m2c_train_s0 \
       ~/Dev/runs/hpc_pfc/lab/20261105-032727_v11_m2c_train_s1 ~/Dev/runs/hpc_pfc/lab/20261105-032729_v11_m2c_train_s2
   ```
   约 10 MB。Hoffman2 上的 runs 默认放 `~/runs/hpc_pfc`（`HPC_PFC_RUNS`）。
4. **测速**（先跑一次再决定）：在交互式节点上
   `.venv/bin/python -m scripts.v11_m2e_check --config configs/v11/m2e_train.json --seeds 0 --skip a`，
   看 e 那一行的每步秒数。检查 a 要和 Mac 上的 M2c 逐位相同，换了平台（BLAS 不同）预计对不上，所以跳过。

## 提交

在登录节点上（`sbatch` 只是排队）：

```bash
export HPCPFC_ACCOUNT=<pi_...>          # 只有一个 account 时可以不设
export HPCPFC_CPU=intel-gold-6342       # 同一个 run 的所有作业用同一种 CPU，续跑才逐位相同
~/hpc_pfc/agent-lab/scripts/hoffman2/submit_chain.sh configs/v11/m2e_train.json v11_m2e_train 0-2 3
squeue -u $USER
```

- 3 个作业串起来，每个最多 24 小时，后一个从前一个的 `latest.pt` 接着跑（每 500 步存一次，到点最多丢 500 步）。
  run 已经结束的作业会直接退出。
- 日志：`~/runs/hpc_pfc/slurm_logs/<tag>_s<seed>.out`，训练本身的 log 在 run 目录的 `train.log`。

## 取回结果

在笔记本上：

```bash
scripts/hoffman2/sync.sh pull 'lab/*_v11_m2e_train_s*'      # 不带每 250 步的 step<N>.pt；加 --with-steps 才带
.venv/bin/python -m scripts.v11_plot_m2e --runs <三个 run 目录>
```

## 注意

- Linux 和 Mac 上的结果不会逐位相同（BLAS 不同），一个 run 要在同一个地方跑完；同一种 CPU 上续跑逐位相同。
- 节点能不能上网（pip、git）文档里没写，`setup.sh` 需要能连 PyPI 和 download.pytorch.org。
- 不改 `core/`、`shared/`；runs 不进 repo。
