#!/bin/bash
# One field-grid training run (scripts/v3_grid_train.py) per array task, on Hoffman2 through the h2agent gateway.
# Copy this file, a job.conf and a sweep.txt into the gateway run dir (see README.md, "Field grid"); submit with
# --chain N when a run may need more than one job. The gateway activates the run's venv, cd's into the run dir and
# exports H2AGENT_*.
#
# sweep.txt: one line per array task (task i reads line i + 1): CONFIG SPLIT TOKEN TAG SEED
#   CONFIG   config path relative to agent-lab/ in the code snapshot, e.g. configs/v3/grid_train.json
#   SPLIT    grid.split: main, split2, split3 or full
#   TOKEN    grid.token: fields, onehot or random
#   TAG      run tag, e.g. v3_grid_main_fields (one tag per (config, split, token): a run is found again by tag and seed)
#   SEED     the run's seed
# job.conf (sourced; the gateway exports nothing else, --export=NONE):
#   EXIT1_DATA   directory under the data area that holds the fitted exit 1 file exit1_x32.pt
#   EXIT1_NAME   the directory under $HPC_PFC_RUNS/lab/ the config looks for it in (the block "exit1")
#   EXTRA_ARGS   further arguments for a new run (e.g. "--max-steps 30 --eval-every 30 --anneal-steps 0" for a pilot)
#   MARGIN_SEC   seconds kept free before the job's time limit: training pauses at a step boundary before it, and
#                a periodic evaluation plus the final evaluation have to fit in what is left
#
# Per array task: a new run in outputs/lab/<stamp>_<TAG>_s<SEED>/ ($HPC_PFC_RUNS = outputs), or the latest such run
# resumed from checkpoints/latest.pt (or, with final.pt there, only evaluated); a finished run (final_eval.json) gets
# DONE and the task ends at once, so the remaining links of a chain end immediately. No `exit` on the paths that have
# nothing to do (alone_job.sh: an explicit exit in the gateway's login shell makes Slurm list the task as FAILED).
#
# Resources: 2 cores (the step time follows the node's CPU model, not the number of cores: PFC-alone pilots of
# 2026-11-15). Memory: set from this job's own pilot, which runs the final evaluation at its full size (the final
# evaluation draws its episodes in chunks of eval.chunk conditions; v3-M4's, drawn all at once, was OOM-killed at 4G).
#SBATCH --time=24:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-17
#SBATCH --job-name=v3-grid
#SBATCH --open-mode=append

set -euo pipefail
source ./job.conf
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" sweep.txt)
read -r CONFIG SPLIT TOKEN TAG SEED <<< "$LINE"
[[ -n "${SEED:-}" ]] || { echo "sweep.txt has no complete line for task $SLURM_ARRAY_TASK_ID: '$LINE'"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
HOURS=$(python -c "print(max(0.05, ($H2AGENT_TIME_LIMIT_SEC - ${MARGIN_SEC:-3600}) / 3600))")
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID (chain ${H2AGENT_CHAIN_INDEX:-?}/${H2AGENT_CHAIN_LENGTH:-?})" \
     "on $(hostname), $(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $CONFIG, split $SPLIT," \
     "token $TOKEN, tag $TAG, seed $SEED; training hours $HOURS"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"     # python -m does not find scripts/ from the cwd here (safe path)

# the fitted exit 1 file, where the config looks for it (several tasks may start in the same second: copy under a
# name of this task, then rename, which is atomic)
mkdir -p "$HPC_PFC_RUNS/lab/$EXIT1_NAME"
for F in "$H2AGENT_DATA_DIR/$EXIT1_DATA"/exit1_*.pt; do
    NAME=$(basename "$F")
    if [[ ! -f "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$NAME" ]]; then
        TMP="$HPC_PFC_RUNS/lab/$EXIT1_NAME/.$NAME.task$SLURM_ARRAY_TASK_ID"
        cp "$F" "$TMP"
        mv -f "$TMP" "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$NAME"
    fi
done

latest_run() { ls -d "$HPC_PFC_RUNS"/lab/*_"${TAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true; }
ARGS=(--threads "$SLURM_CPUS_PER_TASK" --hours "$HOURS")

RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/DONE" ]]; then
    echo "$TAG seed $SEED: $RUN is done"
elif [[ -n "$RUN" && -f "$RUN/final_eval.json" ]]; then
    echo "$TAG seed $SEED: $RUN has finished"
elif [[ -n "$RUN" && ( -f "$RUN/checkpoints/latest.pt" || -f "$RUN/checkpoints/final.pt" ) ]]; then
    echo "$TAG seed $SEED: resuming $RUN"
    /usr/bin/time -v python -m scripts.v3_grid_train --resume "$RUN" "${ARGS[@]}"
else
    if [[ -n "$RUN" ]]; then
        echo "$TAG seed $SEED: $RUN has no checkpoint (the job before stopped in its first interval); starting over"
        mv "$RUN" "$RUN.incomplete"
    fi
    echo "$TAG seed $SEED: new run"
    /usr/bin/time -v python -m scripts.v3_grid_train --config "$CONFIG" --split "$SPLIT" --token "$TOKEN" \
        --seed "$SEED" --tag "$TAG" "${ARGS[@]}" ${EXTRA_ARGS:-}
fi
RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/final_eval.json" && ! -f "$RUN/DONE" ]]; then
    touch "$RUN/DONE"
    echo "$TAG seed $SEED: finished"
fi
