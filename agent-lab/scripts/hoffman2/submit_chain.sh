#!/bin/bash
# Queue an M2 training run on Hoffman2: N_JOBS array jobs (one task per seed), each starting after the previous
# one ends (afterany), so a run longer than the 24-hour limit continues from its latest checkpoint. Run on a login
# node from anywhere; it only calls sbatch.
#
#   scripts/hoffman2/submit_chain.sh <config> <tag> <seeds> [n_jobs]
#   scripts/hoffman2/submit_chain.sh configs/v11/m2e_train.json v11_m2e_train 0-2 3
#
# Set before running (e.g. in ~/.bashrc):
#   HPCPFC_REPO      the clone of hpc-pfc (default ~/hpc_pfc)
#   HPC_PFC_RUNS     where runs go (default ~/runs/hpc_pfc: $HOME is not purged; $SCRATCH is, after 14 days)
#   HPCPFC_ACCOUNT   Slurm account (sbatch --account; see `h2 whoami`), optional when you have only one
#   HPCPFC_CPU       CPU type constraint (sbatch -C), so every job of a chain runs on the same CPU type and a resume
#                    repeats the run exactly; default intel-gold-6342 (check the names with `sinfo -o %f`)
#   HPCPFC_PARTITION optional partition / --qos=highp, passed as extra sbatch arguments in HPCPFC_SBATCH_EXTRA

set -euo pipefail
CONFIG=${1:?config, e.g. configs/v11/m2e_train.json}
TAG=${2:?tag, e.g. v11_m2e_train}
SEEDS=${3:?seeds as an array spec, e.g. 0-2}
N_JOBS=${4:-3}
REPO=${HPCPFC_REPO:-$HOME/hpc_pfc}
export HPC_PFC_RUNS=${HPC_PFC_RUNS:-$HOME/runs/hpc_pfc}
CPU=${HPCPFC_CPU:-intel-gold-6342}
LOGS=$HPC_PFC_RUNS/slurm_logs
mkdir -p "$LOGS" "$HPC_PFC_RUNS/lab"
[[ -f "$REPO/agent-lab/$CONFIG" ]] || { echo "no config $REPO/agent-lab/$CONFIG"; exit 1; }
[[ -x "$REPO/agent-lab/.venv/bin/python" ]] || { echo "no venv; run scripts/hoffman2/setup.sh first"; exit 1; }

ARGS=(--array="$SEEDS" -C "$CPU" --output="$LOGS/${TAG}_s%a.out"
      --export=ALL,REPO="$REPO",CONFIG="$CONFIG",TAG="$TAG",HPC_PFC_RUNS="$HPC_PFC_RUNS")
[[ -n "${HPCPFC_ACCOUNT:-}" ]] && ARGS+=(--account="$HPCPFC_ACCOUNT")
# shellcheck disable=SC2206
[[ -n "${HPCPFC_SBATCH_EXTRA:-}" ]] && ARGS+=($HPCPFC_SBATCH_EXTRA)

prev=""
for i in $(seq 1 "$N_JOBS"); do
    dep=()
    [[ -n "$prev" ]] && dep=(--dependency=afterany:"$prev")
    prev=$(sbatch --parsable "${ARGS[@]}" "${dep[@]}" "$REPO/agent-lab/scripts/hoffman2/m2_train.sbatch")
    echo "job $i of $N_JOBS: $prev"
done
echo "logs: $LOGS/${TAG}_s<seed>.out; runs: $HPC_PFC_RUNS/lab/*_${TAG}_s<seed>"
echo "watch: squeue -u \$USER; cancel the chain: scancel <job ids>"
