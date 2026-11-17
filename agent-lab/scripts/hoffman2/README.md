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

## PFC alone（v3-M3 的对照，2026-11-15 起）

入口是 `scripts.v3_alone_train`（`configs/v3/alone_train.json`、`alone_long.json`），作业脚本是 `alone_job.sh`：
一个 array 任务跑一个 run，任务 i 读 `sweep.txt` 的第 i + 1 行（`CONFIG N_Z TAG SEED`）。和上面不同的地方：

- **出口 1 的预训练文件**：config 在 `$HPC_PFC_RUNS/lab/20261113-232951_v3_m0_exit1/` 下找 `exit1_v3.3_seed<seed>.pt`。
  把这几个文件放到 data 区，作业开始时自己复制到 run 的 `outputs/lab/` 下：
  ```bash
  R=/opt/homebrew/bin/rsync
  SRC=~/Dev/runs/hpc_pfc/lab/20261113-232951_v3_m0_exit1
  $R -a --include='exit1_v3.3_seed[0-2].pt' --exclude='*' $SRC/ h2agent:data/hpc-pfc/v3-m0-exit1/
  ```
- staging 目录里放 `job.sh`（复制 `alone_job.sh`）、`sweep.txt` 和 `job.conf`：
  ```bash
  EXIT1_DATA=v3-m0-exit1
  EXIT1_NAME=20261113-232951_v3_m0_exit1
  EXTRA_ARGS=""
  MARGIN_SEC=3600
  ```
  `sweep.txt` 例如（12 行：三个宽度和加长组，各 3 个 seed）：
  ```text
  configs/v3/alone_train.json 128 v3_alone_z128 0
  configs/v3/alone_train.json 256 v3_alone_z256 0
  configs/v3/alone_long.json 128 v3_alone_long_z128 0
  ```
- pilot：同一个脚本，`--array` 只留每种设置一行，`--time=00:45:00`，
  `EXTRA_ARGS="--steps 30 --anneal-steps 0 --eval-every 30 --final-n 1"`。
- 2026-11-15 的 pilot：每步时间取决于节点的 CPU 型号，不取决于核数（同一种 CPU 上 2 核和 4 核一样），所以每个任务 2 核、4G。
  慢节点上 GRU 128 / 256 约 1.45 秒 / 步，GRU 512 约 1.64，加长组约 3.1；新节点（Xeon 6736P）约快一倍。加长组要 `--chain 2`。
- 正式跑（2026-11-16，run `20261116-003717_alone-train`，28000 步加最终评估）实际用的时间：GRU 128 是 8.5 – 9.3 小时，
  GRU 256 是 9.2 – 12.6 小时，GRU 512 是 14.2 – 18.6 小时，加长组 10.5 – 21.5 小时；内存峰值 1.5 – 2.2 GB。12 个任务都在第一段里跑完。
- 第二段（`--chain 2` 的第 2 个作业）发现 run 已经跑完就直接结束。当时脚本在这条路上用了 `exit 0`，Slurm 却把它记成 FAILED
  （log 最后一行是 "TERM environment variable not set."：作业跑在 login shell 里，显式 `exit` 之后它的 logout 文件出错）。
  对结果没有影响。现在两个作业脚本在"没有事可做"的路上都不再用 `exit`，而是走到脚本末尾（这个改动只在本机模拟过，还没在 cluster 上跑过）。
- 训练在离时限 `MARGIN_SEC` 秒时停下；最终评估要在剩下的时间里跑完。没跑完的话，下一个作业看到 `final.pt` 只补评估。
- **主网络在更长路线上的重新评估**（不训练）：`reeval_job.sh`。把主网络三个 run 的 `run_meta.json` 和
  `checkpoints/final.pt` 放到 data 区（`data/hpc-pfc/v3-m3-main/<run 名>/`），`sweep.txt` 每行 `RUN_NAME SEED`，`job.conf`：
  ```bash
  MAIN_DATA=v3-m3-main
  EXIT1_DATA=v3-m0-exit1
  EXIT1_NAME=20261113-232951_v3_m0_exit1
  TAG=v3_m3_reeval_long
  REEVAL_ARGS="--resample-sets train test --lengths 2 3 4 6 8 12 16 20 24 --n-a 32"
  ```

## 取回

```bash
ssh h2agent "promote runs/hpc-pfc/<runid> outputs logs run.json"
$R -a h2agent:results/hpc-pfc/<runid>/ ~/ClusterResults/hpc-pfc/<runid>/
```

然后写 `~/ClusterResults/hpc-pfc/<runid>/SUMMARY.md`，把 `outputs/lab/<run>` 复制到 `$HPC_PFC_RUNS/lab/` 下画图。
scratch 上 14 天不动的文件会被删，取回后 `ssh h2agent "rm runs/hpc-pfc/<runid>"`。
