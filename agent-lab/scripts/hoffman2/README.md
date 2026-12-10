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

## 基线（对比训练，2026-11-18 起）

入口是 `scripts.v3_base_train`（`configs/v3/base_train.json`，`--variant` 选网络），作业脚本是 `base_job.sh`：一个 array 任务跑一个 run，
任务 i 读 `sweep.txt` 的第 i + 1 行（`VARIANT TAG SEED [LR]`）。不需要 data 区的任何文件（基线不读 HPC，没有出口 1；embedding 由 `build_model` 按 seed 生成）。

- `job.conf`：
  ```bash
  CONFIG=configs/v3/base_train.json
  EXTRA_ARGS=""                    # 只给新 run；pilot："--steps 3000 --anneal-steps 0 --keep-every 0"
  FINAL_ARGS=""                    # 新 run 和续跑都给；pilot："--final-lengths 24"（只跑最重的条件，量内存）
  DONE_FILE=final_eval_long.json   # pilot：final_eval_long_pilot.json
  MARGIN_SEC=7200                  # 训练在离时限 2 小时时停；两次最终评估在剩下的时间里跑，没跑完的由下一个作业补
  ```
- `sweep.txt` 例如（六个变体 × 3 个 seed）：
  ```text
  tf_abs_small v3_base_tf_abs_small 0
  dnc_large v3_base_dnc_large 2
  ```
  第四列可选：学习率（`--lr`，学习率 pilot 用）。
- 一个 run 写两次最终评估：`final_eval.json`（L = 2 … 12，题目同主网络的 reeval 和 PFC alone）和 `final_eval_long.json`（L = 2 … 24，题目同主网络的加长评估和 PFC alone 加长组）。
  有 `final.pt` 的 run 续跑时只补还没有的评估。
- 资源（2026-11-18 的正式 sweep 量出来的）：峰值内存 1.7 – 3.1 GB（`--mem=4G` 够），墙钟 0.9 – 19 小时（dnc_large 在慢节点上最长），
  一个 24 小时作业都能跑完；`--chain 2` 只是保险。
- DNC 训练时 16 个 slot，`final_eval_long.json` 按 config 用 32 个；同样的题目上，多出来的 slot 本身就会改变它的答案。
  所以 DNC 在长路线上另外用 16 个 slot 评估一次：`base_dnc_slots_job.sh`（一个 array 任务一个已训练完的 DNC run，
  `outputs/lab/<run>/` 里放这个 run 的 `run_meta.json` 和 `checkpoints/final.pt`，`sweep.txt` 每行一个 run 目录名），
  调用 `v3_base_train --resume <run> --long-slots 16`，写 `final_eval_long_slots16.json`。每个 3 – 5 分钟，1.6 GB。

## 字段网格（组合任务组，`grid_job.sh`，2026-11-18 起）

从头训练（不用起点的 checkpoint），每个 array task 一个 run，`sweep.txt` 一行一个：`CONFIG SPLIT TOKEN TAG SEED`
（`scripts/v3_grid_train.py --split --token` 覆盖 config 的 `grid.split`、`grid.token`）。出口 1 用 `x32`，data 区里已有
（`data/hpc-pfc/v3-m4-exit1/exit1_x32.pt`，v3-M4 时传的）。

`job.conf`：

```bash
EXIT1_DATA=v3-m4-exit1
EXIT1_NAME=20261115-214705_v3_m4_exit1
EXTRA_ARGS=""
MARGIN_SEC=3600
```

`sweep.txt`（18 个：三种切分和 12 格都训练，字段 token；主切分上的 one-hot 和随机码；各 3 个 seed）：

```text
configs/v3/grid_train.json main fields v3_grid_main_fields 0
configs/v3/grid_train.json split2 fields v3_grid_split2_fields 0
configs/v3/grid_train.json split3 fields v3_grid_split3_fields 0
configs/v3/grid_train.json full fields v3_grid_full_fields 0
configs/v3/grid_train.json main onehot v3_grid_main_onehot 0
configs/v3/grid_train.json main random v3_grid_main_random 0
（每种再加 seed 1、2）
```

pilot 要跑到作业里内存最大的那一步，也就是**完整大小的最终评估**（v3-M4 的教训）：`--array=0-0`、
`EXTRA_ARGS="--max-steps 30 --eval-every 30 --anneal-steps 20"`，`final_n` 不改。最终评估按 `eval.chunk` 个条件一批生成题。

## v3.5 双环境 context 任务（`ctx_job.sh`，阶段 II-2a）

入口是 `scripts.v35_context_train`，作业脚本是 `ctx_job.sh`：一个 array task 跑一个 run，`sweep.txt` 一行一个 `CONFIG TAG SEED [INIT_REL]`。
复用 data 区已有的 `v3-m3-main` 与 `v3-m0-exit1`（无需重传）；`final_eval` 按 split 分块生成题目，2026-11-29 实测峰值内存 `5.25–5.60 GB`，2 核 `10G`、`24:00:00` 单段跑完无需 chain（4000 步微调 4.4–6.9 h，6500 步从头对照 11.1 h）。

`job.conf`（Step 1 + Step 2 从 `v3-m3-main` 起步，以及 Step 1 从头对照均可混在同一个 sweep）：

```bash
INIT_DATA=v3-m3-main
EXIT1_DATA=v3-m0-exit1
EXIT1_NAME=20261113-232951_v3_m0_exit1
EXTRA_ARGS=""
MARGIN_SEC=2400
```

`sweep.txt` 示例（第 4 列省略或写 `-` 时按 `INIT_DATA + config.init.runs[SEED]` 自动解析；`ctx_step1_any_scratch.json` 无 `init.runs` 自动从头训；若 Step 2 想接 Step 1 的输出，把第 4 列写成 `data` 区相对路径如 `v35-ctx-step1/<run>`）：

```text
configs/v35/ctx_step1_any_m3.json v35_ctx_step1_any_m3 0
configs/v35/ctx_step1_any_m3.json v35_ctx_step1_any_m3 1
configs/v35/ctx_step1_any_m3.json v35_ctx_step1_any_m3 2
configs/v35/ctx_step1_any_scratch.json v35_ctx_step1_any_scratch 0
configs/v35/ctx_step2_both_m3.json v35_ctx_step2_both_m3 0
configs/v35/ctx_step2_both_m3.json v35_ctx_step2_both_m3 1
configs/v35/ctx_step2_both_m3.json v35_ctx_step2_both_m3 2
```

pilot：`--array=0,4`、`--time=00:45:00`、`EXTRA_ARGS="--max-steps 30 --anneal-steps 10 --eval-every 30"`（保留完整 `final_n=64` 实测峰值内存与每步时间）。

## v3.5 双环境全 9 任务长回放探针（`dual_job.sh`）

入口是 `scripts.v35_dual_train`，作业脚本是 `dual_job.sh`（沿用 `ctx_job.sh` 的无显式 `exit 0` 风格，适合 `--chain` 续跑）：每个 array task 跑一个 run，`sweep.txt` 一行一个 `CONFIG TAG SEED [INIT_REL]`。

起点是单环境 `v3-M4`（`20261116-022141_v3_m4_x32_all_s{0,1,2}`），复用 data 区已有的 `v3-m4-exit1/exit1_x32.pt`；首次运行前先把 `v3-M4` 的 `run_meta.json` 与 `checkpoints/final.pt` 放到 `data/hpc-pfc/v3-m4-x32-all/`：

```bash
R=/opt/homebrew/bin/rsync
for S in 20261116-022141_v3_m4_x32_all_s0 20261116-073949_v3_m4_x32_all_s1 20261116-134747_v3_m4_x32_all_s2; do
    mkdir -p /tmp/v3-m4-x32-all/$S/checkpoints
    cp ~/Dev/projects/hpc_pfc_gemini/scratch/runs/lab/$S/run_meta.json /tmp/v3-m4-x32-all/$S/
    cp ~/Dev/projects/hpc_pfc_gemini/scratch/runs/lab/$S/checkpoints/final.pt /tmp/v3-m4-x32-all/$S/checkpoints/
done
$R -a /tmp/v3-m4-x32-all/ h2agent:data/hpc-pfc/v3-m4-x32-all/
```

`job.conf`：

```bash
INIT_DATA=v3-m4-x32-all
EXIT1_DATA=v3-m4-exit1
EXIT1_NAME=20261115-214705_v3_m4_exit1
EXTRA_ARGS=""
MARGIN_SEC=3600
```

3-way 并行探针 `sweep.txt`（`seed 0`，`batch=48, lr=5e-4, warmup=300, max_steps=8000, anneal=1500`）：

```text
configs/v35/dual_9task_m4_probe_p1_unif_pend.json v35_dual_p1_unif_pend 0
configs/v35/dual_9task_m4_probe_p2_wgt_pend.json v35_dual_p2_wgt_pend 0
configs/v35/dual_9task_m4_probe_p3_unif_nomask.json v35_dual_p3_unif_nomask 0
```

pilot（必须保留完整 `final_n=48` 以实测真实峰值内存和每步耗时）：`--array=0-2`（或 `0-0`）、`--time=00:45:00`、`EXTRA_ARGS="--max-steps 30 --anneal-steps 10 --eval-every 30"`。正式跑建议 `--time=24:00:00 --chain 2`，取回后用 `python -m scripts.v35_dual_diagnose <run_dirs...> --rollout-diag` 一键汇总评估曲线、在轨错误分类与 `cmd_{t-1}` 对照触发判据。
