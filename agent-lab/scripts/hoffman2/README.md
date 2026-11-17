# 在 Hoffman2 上训练（经 h2agent gateway）

agent 只通过 `ssh h2agent '<action> ...'` 和 `/opt/homebrew/bin/rsync` 用 Hoffman2，规则和全部命令见用户的 `hoffman2` skill
（`ssh h2agent help` 打印 gateway 的说明和限额）。这里只记本项目的做法。2026-11-06 起（M3 训练）。
M2e 时写的直接登录版脚本（setup.sh、m2_train.sbatch、submit_chain.sh、sync.sh）没用过，已被这里的做法取代。

- 负载是 CPU、float64、Python 开销为主，只用 CPU 节点。
- 一个 run 要在同一种平台上跑完（Linux 和 Mac 的 BLAS 不同，结果不逐位相同）。不指定 CPU 型号时，chain 的后一个作业
  可能落在别的 CPU 上，续跑就不再逐位相同（训练本身照常）；每个作业的 log 第一行记了 CPU 型号。

## 代码和环境

- gateway 只收整个 commit 的 `git archive`（要有 commit 号的头），setup-env 只读 snapshot 根目录的 `requirements.txt`。
  所以 repo 根目录有一个只给集群用的 `requirements.txt`（用户 2026-11-06 同意；版本同 `agent-lab/requirements.lock`，
  torch 用 CPU 版），上传时只打包 `agent-lab/` 和它（agent-lab 不 import repo 里别的目录），commit 必须干净：
  ```bash
  C=$(git rev-parse HEAD)
  git archive --format=tar "$C" agent-lab requirements.txt | ssh h2agent "upload-code hpc-pfc $C"
  ```
  （zsh 里不要写 `"$C:agent-lab"`：`:a` 是 zsh 的修饰符。）作业在 `$H2AGENT_CODE_DIR/agent-lab` 里运行。
- snapshot 里没有 `.git`：作业设 `HPC_PFC_COMMIT=$H2AGENT_COMMIT`，`run_meta.json` 的 commit 从这里来（`hpcpfc_lab.paths`）。
- 环境：`ssh h2agent "setup-env hpc-pfc $C"`，`ssh h2agent "list-envs hpc-pfc"` 直到 ready。同一个 requirements 复用同一个环境。

## 起点的 checkpoint

M3 从 seed 2 的 M2e-cue run 开始。把那个 run 的 `run_meta.json` 和 `checkpoints/final.pt` 放到 data 区（只增不改）：

```bash
R=/opt/homebrew/bin/rsync
SRC=~/Dev/runs/hpc_pfc/lab/20261106-011005_v11_m2e_cue_train_s2
mkdir -p /tmp/m2e-cue-s2/$(basename $SRC)/checkpoints
cp $SRC/run_meta.json /tmp/m2e-cue-s2/$(basename $SRC)/
cp $SRC/checkpoints/final.pt /tmp/m2e-cue-s2/$(basename $SRC)/checkpoints/
$R -a /tmp/m2e-cue-s2/ h2agent:data/hpc-pfc/m2e-cue-s2/
```

## 一个训练 run

1. `ssh h2agent "new-run hpc-pfc <name> --commit $C --purpose '<这个 run 测什么>'"`
2. 在 `~/ClusterResults/hpc-pfc/_staging/<name>/` 放 `job.sh`（复制 `train_job.sh`，按需改 `#SBATCH` 的
   `--array`、`--time`、`--mem`）和 `job.conf`，例如：
   ```bash
   SCRIPT=scripts.v11_m3_train
   CONFIG=configs/v11/m3_train.json
   TAG=v11_m3_train
   INIT_RUN=m2e-cue-s2/20261106-011005_v11_m2e_cue_train_s2
   EXTRA_ARGS=""
   MARGIN_SEC=1800
   ```
   可选：`CONTINUE_FAILED=1`：被 fail check 停下的 run（`final_eval.json` 的 stop 是 "failed"）由下一个作业用
   `--continue-failed` 接着训，而不是算作完成；`PAUSE_AT=30000`：训练停在这一步（`--pause-at`），然后写 `DONE`。
   接着训别的 run 里的 seed 时，把那个 seed 的 run 目录（去掉 `DONE`）放到新 run 的 `outputs/lab/` 下（2026-11-08 起）。
   `$R -a ~/ClusterResults/hpc-pfc/_staging/<name>/ h2agent:runs/hpc-pfc/<runid>/`
3. 先 pilot（`--array=1-1`、`--time=00:45:00`、`EXTRA_ARGS="--max-steps 30 --final-n 1"`），看每步秒数和
   `Maximum resident set size`，再按 1.5 倍定正式的资源。
4. `ssh h2agent "submit runs/hpc-pfc/<runid> job.sh --dry-run"`，再去掉 `--dry-run`；超过 24 小时用 `--chain N`。
   训练在离时限 `MARGIN_SEC` 秒时停在一步的边界、写 `latest.pt`，下一个作业从那里接着跑；跑完写 `DONE`，后面的作业直接退出。

## 取回

```bash
ssh h2agent "promote runs/hpc-pfc/<runid> outputs logs run.json"
$R -a h2agent:results/hpc-pfc/<runid>/ ~/ClusterResults/hpc-pfc/<runid>/
```

然后写 `~/ClusterResults/hpc-pfc/<runid>/SUMMARY.md`，把 `outputs/lab/<run>` 复制到 `$HPC_PFC_RUNS/lab/` 下画图。
scratch 上 14 天不动的文件会被删，取回后 `ssh h2agent "rm runs/hpc-pfc/<runid>"`。

## v3-M4：B1、B3、B4 的训练（`m4_job.sh`，2026-11-16 起）

和上面的做法相同，每个 array task 一个 run，用 `sweep.txt` 列出（一行一个：`CONFIG TAG SEED`）。起点是 data 区里三个 v3-M3 降学习率后的 checkpoint
（`data/hpc-pfc/v3-m3-main/<run>/checkpoints/final.pt`，PFC alone 那次已经传过）；主线的配置还要拟合好的出口 1：

```bash
R=/opt/homebrew/bin/rsync
mkdir -p /tmp/v3-m4-exit1 && cp ~/Dev/runs/hpc_pfc/lab/20261115-214705_v3_m4_exit1/exit1_x32.pt /tmp/v3-m4-exit1/
$R -a /tmp/v3-m4-exit1/ h2agent:data/hpc-pfc/v3-m4-exit1/
```

`job.conf`：

```bash
INIT_DATA=v3-m3-main
EXIT1_DATA=v3-m4-exit1
EXIT1_NAME=20261115-214705_v3_m4_exit1
EXTRA_ARGS=""
MARGIN_SEC=3600
```

`sweep.txt`（6 个：只加 B1 的主线、学出来的 P_r 的对照，各 3 个 seed；"三个一起加"的主线在本机跑）：

```text
configs/v3/m4_train_x32_b1.json v3_m4_x32_b1 0
configs/v3/m4_train_x32_b1.json v3_m4_x32_b1 1
configs/v3/m4_train_x32_b1.json v3_m4_x32_b1 2
configs/v3/m4_train_learned_all.json v3_m4_learned_all 0
configs/v3/m4_train_learned_all.json v3_m4_learned_all 1
configs/v3/m4_train_learned_all.json v3_m4_learned_all 2
```

pilot：`--array=0-0`（再加一行对照的可以 `0,3`）、`--time=00:45:00`、`EXTRA_ARGS="--max-steps 30 --eval-every 30 --final-n 1"`。
训练在离时限 `MARGIN_SEC` 秒时停在一步的边界、写 `latest.pt`（`scripts/v3_m4_train.py --hours`），下一个作业接着训；续训和不中断地训逐位相同（同一种 CPU 上）。

**内存：`--mem=4G` 只够训练，不够最终评估（2026-11-16 在 cluster 上训练的 8 个 run 都在最终评估时被 OOM 杀掉）。**
pilot 用的是 `--final-n 1`，所以没量到：真的最终评估（`final_n` 200）先把所有题生成好再跑，本机峰值 5.9–10.6 GB（8 次），cluster 上没量过。
训练本身 1.5–1.7 GB，`checkpoints/final.pt` 在最终评估之前已经写好，所以训练结果不会丢；串起来的下一个作业只会重做最终评估、再被杀一次。当时的补救是在本机做最终评估（题目相同）：

```bash
RUN=<run 目录名>
$R -a --include='checkpoints/' --include='checkpoints/final.pt' --include='evals.json' --include='run_meta.json' \
   --include='history.json' --include='train.log' --exclude='*' \
   h2agent:runs/hpc-pfc/<runid>/outputs/lab/$RUN/ ~/Dev/runs/hpc_pfc/lab/$RUN/
.venv/bin/python -m scripts.v3_m4_train --resume ~/Dev/runs/hpc_pfc/lab/$RUN --threads 2      # 有 final.pt：只做最终评估，约 2–3 分钟
```

之后取回整个 run 时用 `rsync --ignore-existing` 复制到 `$HPC_PFC_RUNS/lab/`，不要盖掉本机做出来的 `final_eval.json`。
下次要么把最终评估改成一批一批生成题（4G 就够），要么用完整的 `final_n` 做 pilot 再定 `--mem`。

### v3-M4：接着训一个跑完的 run（`scripts/v3_m4_continue.py`）

在本机准备好新的 run 目录（只有 `run_meta.json` 和复制来的 `checkpoints/latest.pt`），放进 staging 的 `outputs/lab/` 下一起传上去；
`m4_job.sh` 按 tag 和 seed 找到它，走"resume"那条路。`sweep.txt` 的 CONFIG 只用来查 `init.runs`，写原来的 config 即可。

```bash
STAGE=~/ClusterResults/hpc-pfc/_staging/v3-m4-continue
HPC_PFC_RUNS=$STAGE/outputs .venv/bin/python -m scripts.v3_m4_continue --from <跑完的 run> --steps 10000 --lr-scale 0.1
# sweep.txt: configs/v3/m4_train_x32_all.json v3_m4_x32_all_lr0p1 0    （tag = 新 run 目录名里的 tag）
# job.sh: m4_job.sh 的副本，--array 和 --time 按这次的任务数和步数改
```
