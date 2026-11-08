#!/bin/bash
# One seed of a training run (scripts/v11_m3_train.py) per array task, on Hoffman2 through the h2agent gateway.
# Copy this file and a job.conf into the gateway run dir (see README.md); submit with --chain N for runs longer
# than one job. The gateway activates the run's venv, cd's into the run dir and exports H2AGENT_*.
#
# job.conf (sourced; the gateway exports nothing else, --export=NONE):
#   SCRIPT       training entry, e.g. scripts.v11_m3_train
#   CONFIG       config path relative to agent-lab/ in the code snapshot, e.g. configs/v11/m3_train.json
#   TAG          run tag, e.g. v11_m3_train
#   INIT_RUN     the source run dir under the data area, e.g. m2e-cue-s2/20261106-011005_v11_m2e_cue_train_s2
#   EXTRA_ARGS   further arguments for a new run (e.g. "--max-steps 30" for a pilot); may be empty
#   MARGIN_SEC   seconds kept free before the job's time limit (training pauses at a step boundary before it)
#   CONTINUE_FAILED  optional; non-empty: a run that a fail_check stopped (final_eval.json with stop "failed") is
#                continued (--continue-failed) instead of being finished
#   PAUSE_AT     optional; training pauses at this step (--pause-at), and the run then gets DONE
#
# Per array task: a new run in outputs/lab/<stamp>_<TAG>_s<seed>/ ($HPC_PFC_RUNS = outputs), or the latest such run
# resumed from checkpoints/latest.pt; a finished run (final_eval.json, or paused at PAUSE_AT) gets DONE and the task
# exits at once, so the remaining links of a chain end immediately.
#
#SBATCH --time=24:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --array=1-2
#SBATCH --job-name=m3-train
#SBATCH --open-mode=append

set -euo pipefail
source ./job.conf
SEED=${SLURM_ARRAY_TASK_ID:?run as an array job}
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
HOURS=$(python -c "print(max(0.05, ($H2AGENT_TIME_LIMIT_SEC - ${MARGIN_SEC:-1800}) / 3600))")
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SEED (chain ${H2AGENT_CHAIN_INDEX:-?}/${H2AGENT_CHAIN_LENGTH:-?}) on" \
     "$(hostname), $(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; training hours $HOURS"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"     # python -m does not find scripts/ from the cwd here (safe path)

latest_run() { ls -d "$HPC_PFC_RUNS"/lab/*_"${TAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true; }
stopped_failed() {    # final_eval.json with stop "failed", and CONTINUE_FAILED set
    [[ -n "${CONTINUE_FAILED:-}" && -f "$1/final_eval.json" ]] &&
        [[ $(python -c 'import json, sys; print(json.load(open(sys.argv[1])).get("stop"))' "$1/final_eval.json") == failed ]]
}
ARGS=(--threads "$SLURM_CPUS_PER_TASK" --hours "$HOURS")
[[ -n "${PAUSE_AT:-}" ]] && ARGS+=(--pause-at "$PAUSE_AT")

RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/DONE" ]]; then
    echo "seed $SEED: $RUN is done"
    exit 0
elif [[ -n "$RUN" ]] && stopped_failed "$RUN"; then
    echo "seed $SEED: continuing $RUN after its fail check"
    /usr/bin/time -v python -m "$SCRIPT" --resume "$RUN" --continue-failed "${ARGS[@]}"
elif [[ -n "$RUN" && -f "$RUN/final_eval.json" ]]; then
    echo "seed $SEED: $RUN has finished"
    touch "$RUN/DONE"
    exit 0
elif [[ -n "$RUN" && ( -f "$RUN/checkpoints/latest.pt" || -f "$RUN/checkpoints/final.pt" ) ]]; then
    echo "seed $SEED: resuming $RUN"
    /usr/bin/time -v python -m "$SCRIPT" --resume "$RUN" "${ARGS[@]}"
else
    if [[ -n "$RUN" ]]; then
        echo "seed $SEED: $RUN has no checkpoint (the job before stopped in its first interval); starting over"
        mv "$RUN" "$RUN.incomplete"
    fi
    echo "seed $SEED: new run"
    /usr/bin/time -v python -m "$SCRIPT" --config "$CONFIG" --seed "$SEED" --init-run "$H2AGENT_DATA_DIR/$INIT_RUN" \
        --tag "$TAG" "${ARGS[@]}" ${EXTRA_ARGS:-}
fi
RUN=$(latest_run)
if [[ -n "$RUN" ]] && stopped_failed "$RUN"; then
    echo "seed $SEED: stopped by its fail check; the next job continues it"
elif [[ -n "$RUN" && -f "$RUN/final_eval.json" ]]; then
    touch "$RUN/DONE"
    echo "seed $SEED: finished"
elif [[ -n "$RUN" && -n "${PAUSE_AT:-}" ]] && tail -n 3 "$RUN/train.log" | grep -q "(pause_at)"; then
    touch "$RUN/DONE"
    echo "seed $SEED: paused at step $PAUSE_AT; done"
fi
