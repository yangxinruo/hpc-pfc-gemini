#!/bin/bash
# The final evaluation of a finished v3-M3 run's checkpoint again (scripts/v3_m3_reeval.py), one run per array task,
# on Hoffman2 through the h2agent gateway. No training. Copy this file, a job.conf and a sweep.txt into the gateway
# run dir (see README.md, "PFC alone").
#
# sweep.txt: one line per array task (task i reads line i + 1): RUN_NAME SEED
#   RUN_NAME   the run's directory name under MAIN_DATA in the data area (run_meta.json and checkpoints/final.pt)
#   SEED       its seed (for the pretrained exit 1 file)
# job.conf (sourced):
#   MAIN_DATA    directory under the data area that holds the finished runs
#   EXIT1_DATA   directory under the data area that holds the pretrained exit 1 files exit1_v3.3_seed<seed>.pt
#   EXIT1_NAME   the directory under $HPC_PFC_RUNS/lab/ the runs' configs look for them in (the block "exit1")
#   TAG          tag of the evaluation runs, e.g. v3_m3_reeval_long
#   REEVAL_ARGS  the evaluation's arguments, e.g. "--resample-sets train test --lengths 2 3 4 6 8 12 16 20 24
#                --n-a 32"
#
# Per array task: outputs/lab/<stamp>_<TAG>_s<SEED>/ with final_eval.json; a task whose evaluation is there exits.
#
#SBATCH --time=04:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-2
#SBATCH --job-name=m3-reeval
#SBATCH --open-mode=append

set -euo pipefail
source ./job.conf
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" sweep.txt)
read -r RUN_NAME SEED <<< "$LINE"
[[ -n "${SEED:-}" ]] || { echo "sweep.txt has no complete line for task $SLURM_ARRAY_TASK_ID: '$LINE'"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID on $(hostname)," \
     "$(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $RUN_NAME, seed $SEED; $REEVAL_ARGS"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"

mkdir -p "$HPC_PFC_RUNS/lab/$EXIT1_NAME"
EXIT1_FILE="exit1_v3.3_seed${SEED}.pt"
# several tasks of one seed may start in the same second: copy under a name of this task, then rename (atomic)
if [[ ! -f "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$EXIT1_FILE" ]]; then
    TMP="$HPC_PFC_RUNS/lab/$EXIT1_NAME/.$EXIT1_FILE.task$SLURM_ARRAY_TASK_ID"
    cp "$H2AGENT_DATA_DIR/$EXIT1_DATA/$EXIT1_FILE" "$TMP"
    mv -f "$TMP" "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$EXIT1_FILE"
fi

DONE_RUN=$(ls -d "$HPC_PFC_RUNS"/lab/*_"${TAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true)
# no `exit` when there is nothing to do (scripts/hoffman2/alone_job.sh: an explicit exit makes Slurm list the task as
# FAILED); the script ends by reaching its last line
if [[ -n "$DONE_RUN" && -f "$DONE_RUN/final_eval.json" ]]; then
    echo "$TAG seed $SEED: $DONE_RUN is done"
else
    /usr/bin/time -v python -m scripts.v3_m3_reeval --run "$H2AGENT_DATA_DIR/$MAIN_DATA/$RUN_NAME" --tag "$TAG" \
        --threads "$SLURM_CPUS_PER_TASK" $REEVAL_ARGS
fi
