#!/bin/bash
# Stage C, working-memory variant, the control "fine-tune from v3-M3" (configs/v3/wm_finetune.json): one seed per array
# task, two phases as v3-M3's recipe, on Hoffman2 through the h2agent gateway (scripts/v3_m3_train.py both times):
#   phase 1  a new run from the annealed v3-M3 checkpoint of the seed (the config's block "init"), until the stop rule
#   phase 2  the annealing phase: --anneal-from the finished phase-1 run, ANNEAL_STEPS steps at a tenth of the rate
# Each phase pauses at a step boundary MARGIN_SEC before the job's time limit (--hours) and the next job of the chain
# resumes it (--resume); a phase whose run has final_eval.json is finished. After phase 2 the task writes DONE in the
# phase-2 run, and the remaining links of a chain exit at once. One job runs as many phases as its time allows.
#
# sweep.txt: one line per array task (task i reads line i + 1): CONFIG TAG ANNEAL_TAG SEED
# job.conf (sourced; the gateway exports nothing else, --export=NONE):
#   INIT_DATA     directory under the data area with the finished v3-M3 runs (<run>/checkpoints/final.pt)
#   EXIT1_DATA    directory under the data area with exit1_v3.3_seed<seed>.pt
#   EXIT1_NAME    the directory under $HPC_PFC_RUNS/lab/ the config looks for them in (the block "exit1")
#   ANNEAL_STEPS  steps of phase 2 (v3-M3: 3000)
#   EXTRA_ARGS    further arguments for a new phase-1 run (e.g. "--max-steps 10 --eval-every 10 --final-n 2" for a
#                 pilot); may be empty
#   MARGIN_SEC    seconds kept free before the time limit (a periodic evaluation and the final evaluation must fit)
#
# Resources: the step time is v3-M3's (2.3 - 2.7 s per step with the periodic evaluations on 2 cores, v3-M4's cluster
# runs); memory: training 1.5 - 1.7 GB, the final evaluation (final_n 200, all episodes drawn first) 6 - 11 GB on the
# laptop, so 16G.
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-2
#SBATCH --job-name=v3-wm-ft
#SBATCH --open-mode=append

set -euo pipefail
source ./job.conf
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" sweep.txt)
read -r CONFIG TAG ANNEAL_TAG SEED <<< "$LINE"
[[ -n "${SEED:-}" ]] || { echo "sweep.txt has no complete line for task $SLURM_ARRAY_TASK_ID: '$LINE'"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
T_JOB=$(date +%s)
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID (chain ${H2AGENT_CHAIN_INDEX:-?}/${H2AGENT_CHAIN_LENGTH:-?})" \
     "on $(hostname), $(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $CONFIG, tags $TAG / $ANNEAL_TAG," \
     "seed $SEED"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"     # python -m does not find scripts/ from the cwd here (safe path)

# copy a file into place under a name of this task first, then rename (atomic: tasks may start in the same second)
put() {
    local src=$1 dst=$2
    if [[ ! -f "$dst" ]]; then
        mkdir -p "$(dirname "$dst")"
        cp "$src" "$dst.task$SLURM_ARRAY_TASK_ID"
        mv -f "$dst.task$SLURM_ARRAY_TASK_ID" "$dst"
    fi
}
for F in "$H2AGENT_DATA_DIR/$EXIT1_DATA"/exit1_*.pt; do
    put "$F" "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$(basename "$F")"
done
INIT_RUN=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["init"]["runs"][sys.argv[2]])' "$CONFIG" "$SEED")
put "$H2AGENT_DATA_DIR/$INIT_DATA/$INIT_RUN/checkpoints/final.pt" "$HPC_PFC_RUNS/lab/$INIT_RUN/checkpoints/final.pt"

latest_run() { ls -d "$HPC_PFC_RUNS"/lab/*_"$1"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true; }
hours_left() { python -c "print(round(($H2AGENT_TIME_LIMIT_SEC - ($(date +%s) - $T_JOB) - ${MARGIN_SEC:-3600}) / 3600, 3))"; }
enough() { python -c "import sys; sys.exit(0 if $1 > 0.05 else 1)"; }
ARGS=(--threads "$SLURM_CPUS_PER_TASK")

# phase 1
RUN1=$(latest_run "$TAG")
if [[ -z "$RUN1" || ! -f "$RUN1/final_eval.json" ]]; then
    H=$(hours_left); enough "$H" || { echo "no time left for phase 1"; exit 0; }
    if [[ -n "$RUN1" && ( -f "$RUN1/checkpoints/latest.pt" || -f "$RUN1/checkpoints/final.pt" ) ]]; then
        echo "phase 1: resuming $RUN1 ($H h)"
        /usr/bin/time -v python -m scripts.v3_m3_train --resume "$RUN1" --hours "$H" "${ARGS[@]}"
    else
        [[ -n "$RUN1" ]] && { echo "phase 1: $RUN1 has no checkpoint; starting over"; mv "$RUN1" "$RUN1.incomplete"; }
        echo "phase 1: new run from $INIT_RUN ($H h)"
        /usr/bin/time -v python -m scripts.v3_m3_train --config "$CONFIG" --seed "$SEED" --tag "$TAG" --hours "$H" \
            "${ARGS[@]}" ${EXTRA_ARGS:-}
    fi
    RUN1=$(latest_run "$TAG")
    [[ -f "$RUN1/final_eval.json" ]] || { echo "phase 1 paused"; exit 0; }
fi
echo "phase 1 finished: $RUN1"

# phase 2
RUN2=$(latest_run "$ANNEAL_TAG")
if [[ -n "$RUN2" && -f "$RUN2/DONE" ]]; then
    echo "phase 2 done: $RUN2"
    exit 0
fi
if [[ -z "$RUN2" || ! -f "$RUN2/final_eval.json" ]]; then
    H=$(hours_left); enough "$H" || { echo "no time left for phase 2"; exit 0; }
    if [[ -n "$RUN2" && ( -f "$RUN2/checkpoints/latest.pt" || -f "$RUN2/checkpoints/final.pt" ) ]]; then
        echo "phase 2: resuming $RUN2 ($H h)"
        /usr/bin/time -v python -m scripts.v3_m3_train --resume "$RUN2" --hours "$H" "${ARGS[@]}"
    else
        [[ -n "$RUN2" ]] && { echo "phase 2: $RUN2 has no checkpoint; starting over"; mv "$RUN2" "$RUN2.incomplete"; }
        echo "phase 2: annealing from $RUN1 ($H h)"
        /usr/bin/time -v python -m scripts.v3_m3_train --anneal-from "$RUN1" --anneal-steps "$ANNEAL_STEPS" \
            --anneal-lr-scale 0.1 --tag "$ANNEAL_TAG" --hours "$H" "${ARGS[@]}"
    fi
    RUN2=$(latest_run "$ANNEAL_TAG")
fi
if [[ -n "$RUN2" && -f "$RUN2/final_eval.json" ]]; then
    touch "$RUN2/DONE"
    echo "phase 2 finished: $RUN2"
fi
