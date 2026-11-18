#!/bin/bash
# One baseline training run (scripts/v3_base_train.py: a Transformer or a DNC without HPC) per array task, on Hoffman2
# through the h2agent gateway. Copy this file, a job.conf and a sweep.txt into the gateway run dir (README.md,
# "Baselines"); submit with --chain N when a run may need more than one job. The gateway activates the run's venv,
# cd's into the run dir and exports H2AGENT_*.
#
# sweep.txt: one line per array task (task i reads line i + 1): VARIANT TAG SEED [LR]
#   VARIANT  a key of the config's "variants", e.g. tf_rope_small
#   TAG      run tag (a run is found again by tag and seed), e.g. v3_base_tf_rope_small
#   SEED     the run's seed
#   LR       optional: the learning rate (--lr), overriding the variant's
# job.conf (sourced; the gateway exports nothing else, --export=NONE):
#   CONFIG       config path relative to agent-lab/ in the code snapshot, e.g. configs/v3/base_train.json
#   EXTRA_ARGS   further arguments for a new run (a pilot: "--steps 3000 --anneal-steps 0"); may be empty
#   FINAL_ARGS   arguments for both new and resumed runs (a pilot: "--final-lengths 24"); may be empty
#   DONE_FILE    the file that marks a finished run: final_eval_long.json (a pilot: final_eval_long_pilot.json)
#   MARGIN_SEC   seconds kept free before the job's time limit: training pauses at a step boundary before it, and
#                the final evaluations run in what is left (a run with final.pt resumes with the evaluations only)
#
# Per array task: a new run in outputs/lab/<stamp>_<TAG>_s<SEED>/ ($HPC_PFC_RUNS = outputs), or the latest such run
# resumed from checkpoints/latest.pt (with final.pt there: only the final evaluations it does not have yet); a finished
# run gets DONE and the task does nothing, so the remaining links of a chain end at once.
#SBATCH --time=24:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-17
#SBATCH --job-name=v3-base
#SBATCH --open-mode=append

set -euo pipefail
source ./job.conf
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" sweep.txt)
read -r VARIANT TAG SEED LR <<< "$LINE"
[[ -n "${SEED:-}" ]] || { echo "sweep.txt has no complete line for task $SLURM_ARRAY_TASK_ID: '$LINE'"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
HOURS=$(python -c "print(max(0.05, ($H2AGENT_TIME_LIMIT_SEC - ${MARGIN_SEC:-7200}) / 3600))")
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID (chain ${H2AGENT_CHAIN_INDEX:-?}/${H2AGENT_CHAIN_LENGTH:-?})" \
     "on $(hostname), $(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $CONFIG, $VARIANT," \
     "tag $TAG, seed $SEED, lr ${LR:-config}; training hours $HOURS"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"     # python -m does not find scripts/ from the cwd here (safe path)

latest_run() { ls -d "$HPC_PFC_RUNS"/lab/*_"${TAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true; }
ARGS=(--threads "$SLURM_CPUS_PER_TASK" --hours "$HOURS")
FINAL=()
read -r -a FINAL <<< "${FINAL_ARGS:-}" || true      # empty arrays expand as ${A[@]+"${A[@]}"} (bash < 4.4 and set -u)
DONE_FILE=${DONE_FILE:-final_eval_long.json}

# No `exit` on the paths that have nothing to do (alone_job.sh: the login shell's logout file fails after an explicit
# exit and Slurm lists the task as FAILED); the script ends by reaching its last line instead.
RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/DONE" ]]; then
    echo "$TAG seed $SEED: $RUN is done"
elif [[ -n "$RUN" && ( -f "$RUN/checkpoints/latest.pt" || -f "$RUN/checkpoints/final.pt" ) ]]; then
    echo "$TAG seed $SEED: resuming $RUN"
    /usr/bin/time -v python -m scripts.v3_base_train --resume "$RUN" "${ARGS[@]}" ${FINAL[@]+"${FINAL[@]}"}
else
    if [[ -n "$RUN" ]]; then
        echo "$TAG seed $SEED: $RUN has no checkpoint (the job before stopped in its first interval); starting over"
        mv "$RUN" "$RUN.incomplete"
    fi
    echo "$TAG seed $SEED: new run"
    LR_ARGS=()
    [[ -n "${LR:-}" ]] && LR_ARGS=(--lr "$LR")
    /usr/bin/time -v python -m scripts.v3_base_train --config "$CONFIG" --variant "$VARIANT" --seed "$SEED" \
        --tag "$TAG" ${LR_ARGS[@]+"${LR_ARGS[@]}"} "${ARGS[@]}" ${FINAL[@]+"${FINAL[@]}"} ${EXTRA_ARGS:-}
fi
RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/$DONE_FILE" && ! -f "$RUN/DONE" ]]; then
    touch "$RUN/DONE"
    echo "$TAG seed $SEED: finished"
fi
