#!/bin/bash
# One PFC-alone training run (scripts/v3_alone_train.py) per array task, on Hoffman2 through the h2agent gateway.
# Copy this file, a job.conf and a sweep.txt into the gateway run dir (see README.md, "PFC alone"); submit with
# --chain N when a run may need more than one job. The gateway activates the run's venv, cd's into the run dir and
# exports H2AGENT_*.
#
# sweep.txt: one line per array task (task i reads line i + 1): CONFIG N_Z TAG SEED
#   CONFIG   config path relative to agent-lab/ in the code snapshot, e.g. configs/v3/alone_train.json
#   N_Z      the GRU width (--n-z)
#   TAG      run tag, e.g. v3_alone_z128 (one tag per (config, width): a run is found again by tag and seed)
#   SEED     the run's seed
# job.conf (sourced; the gateway exports nothing else, --export=NONE):
#   EXIT1_DATA   directory under the data area that holds the pretrained exit 1 files exit1_v3.3_seed<seed>.pt
#   EXIT1_NAME   the directory under $HPC_PFC_RUNS/lab/ the configs look for them in (the block "exit1")
#   EXTRA_ARGS   further arguments for a new run (e.g. "--steps 30 --anneal-steps 0" for a pilot); may be empty
#   MARGIN_SEC   seconds kept free before the job's time limit: training pauses at a step boundary before it, and
#                the final evaluation has to fit in what is left
#
# Per array task: a new run in outputs/lab/<stamp>_<TAG>_s<SEED>/ ($HPC_PFC_RUNS = outputs), or the latest such run
# resumed from checkpoints/latest.pt (or, with final.pt there, only evaluated); a finished run (final_eval.json) gets
# DONE and the task exits at once, so the remaining links of a chain end immediately.
#
# Resources (pilot of 2026-11-15, runs 20261115-220626_alone-pilot and 20261115-220807_alone-pilot-2cpu): the step
# time follows the node's CPU model, not the number of cores (2 cores and 4 cores give the same ratio to the laptop
# on the same CPU model), so 2 cores; peak memory 1.4 - 2.1 GB.
#SBATCH --time=24:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-11
#SBATCH --job-name=pfc-alone
#SBATCH --open-mode=append

set -euo pipefail
source ./job.conf
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" sweep.txt)
read -r CONFIG N_Z TAG SEED <<< "$LINE"
[[ -n "${SEED:-}" ]] || { echo "sweep.txt has no complete line for task $SLURM_ARRAY_TASK_ID: '$LINE'"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
HOURS=$(python -c "print(max(0.05, ($H2AGENT_TIME_LIMIT_SEC - ${MARGIN_SEC:-3600}) / 3600))")
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID (chain ${H2AGENT_CHAIN_INDEX:-?}/${H2AGENT_CHAIN_LENGTH:-?})" \
     "on $(hostname), $(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $CONFIG, GRU $N_Z," \
     "tag $TAG, seed $SEED; training hours $HOURS"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"     # python -m does not find scripts/ from the cwd here (safe path)

# the pretrained exit 1 of this seed, where the config looks for it (each task copies its own seed's file only)
mkdir -p "$HPC_PFC_RUNS/lab/$EXIT1_NAME"
EXIT1_FILE="exit1_v3.3_seed${SEED}.pt"
# several tasks of one seed may start in the same second: copy under a name of this task, then rename (atomic)
if [[ ! -f "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$EXIT1_FILE" ]]; then
    TMP="$HPC_PFC_RUNS/lab/$EXIT1_NAME/.$EXIT1_FILE.task$SLURM_ARRAY_TASK_ID"
    cp "$H2AGENT_DATA_DIR/$EXIT1_DATA/$EXIT1_FILE" "$TMP"
    mv -f "$TMP" "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$EXIT1_FILE"
fi

latest_run() { ls -d "$HPC_PFC_RUNS"/lab/*_"${TAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true; }
ARGS=(--threads "$SLURM_CPUS_PER_TASK" --hours "$HOURS")

# No `exit` on the paths that have nothing to do: the gateway runs the job in a login shell, whose logout file fails
# after an explicit exit ("TERM environment variable not set."), and Slurm then lists the task as FAILED (seen on the
# second link of run 20261116-003717_alone-train). The script ends by reaching its last line instead.
RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/DONE" ]]; then
    echo "$TAG seed $SEED: $RUN is done"
elif [[ -n "$RUN" && -f "$RUN/final_eval.json" ]]; then
    echo "$TAG seed $SEED: $RUN has finished"
elif [[ -n "$RUN" && ( -f "$RUN/checkpoints/latest.pt" || -f "$RUN/checkpoints/final.pt" ) ]]; then
    echo "$TAG seed $SEED: resuming $RUN"
    /usr/bin/time -v python -m scripts.v3_alone_train --resume "$RUN" "${ARGS[@]}"
else
    if [[ -n "$RUN" ]]; then
        echo "$TAG seed $SEED: $RUN has no checkpoint (the job before stopped in its first interval); starting over"
        mv "$RUN" "$RUN.incomplete"
    fi
    echo "$TAG seed $SEED: new run"
    /usr/bin/time -v python -m scripts.v3_alone_train --config "$CONFIG" --seed "$SEED" --n-z "$N_Z" --tag "$TAG" \
        "${ARGS[@]}" ${EXTRA_ARGS:-}
fi
RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/final_eval.json" && ! -f "$RUN/DONE" ]]; then
    touch "$RUN/DONE"
    echo "$TAG seed $SEED: finished"
fi
