#!/bin/bash
# One v3-M4 training run (scripts/v3_m4_train.py) per array task, on Hoffman2 through the h2agent gateway.
# Copy this file, a job.conf and a sweep.txt into the gateway run dir (see README.md, "v3-M4"); submit with
# --chain N when a run may need more than one job. The gateway activates the run's venv, cd's into the run dir and
# exports H2AGENT_*.
#
# sweep.txt: one line per array task (task i reads line i + 1): CONFIG TAG SEED
#   CONFIG   config path relative to agent-lab/ in the code snapshot, e.g. configs/v3/m4_train_x32_b1.json
#   TAG      run tag, e.g. v3_m4_x32_b1 (one tag per config: a run is found again by tag and seed)
#   SEED     the run's seed (the v3-M3 run it starts from is the config's init.runs[SEED])
# job.conf (sourced; the gateway exports nothing else, --export=NONE):
#   INIT_DATA    directory under the data area that holds the finished v3-M3 runs (<run>/checkpoints/final.pt)
#   EXIT1_DATA   directory under the data area that holds the fitted exit 1 file(s), e.g. exit1_x32.pt
#   EXIT1_NAME   the directory under $HPC_PFC_RUNS/lab/ the configs look for them in (the block "exit1")
#   EXTRA_ARGS   further arguments for a new run (e.g. "--max-steps 30 --eval-every 30 --final-n 1" for a pilot)
#   MARGIN_SEC   seconds kept free before the job's time limit: training pauses at a step boundary before it, and
#                a periodic evaluation plus the final evaluation have to fit in what is left
#
# Per array task: a new run in outputs/lab/<stamp>_<TAG>_s<SEED>/ ($HPC_PFC_RUNS = outputs), or the latest such run
# resumed from checkpoints/latest.pt (or, with final.pt there, only evaluated); a finished run (final_eval.json) gets
# DONE and the task exits at once, so the remaining links of a chain end immediately.
#
# Resources: as the PFC-alone runs (pilots 20261115-220626_alone-pilot, 20261115-220807_alone-pilot-2cpu: the step
# time follows the node's CPU model, not the number of cores), 2 cores; memory from this job's own pilot.
# That pilot ran the final evaluation with --final-n 1: 4G fits the training (1.5 - 1.7 GB) but NOT the final
# evaluation at its real size (final_n 200: every episode is generated before the first rollout; 5.9 - 10.6 GB peak
# on the laptop, not measured here). With 4G the job is OOM-killed there, after checkpoints/final.pt is saved; a
# chain's next link only repeats that. Make the final evaluation on the laptop (README.md, "v3-M4"), or raise --mem
# after a pilot at the full final_n.
#SBATCH --time=24:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-5
#SBATCH --job-name=v3-m4
#SBATCH --open-mode=append

set -euo pipefail
source ./job.conf
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" sweep.txt)
read -r CONFIG TAG SEED <<< "$LINE"
[[ -n "${SEED:-}" ]] || { echo "sweep.txt has no complete line for task $SLURM_ARRAY_TASK_ID: '$LINE'"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
HOURS=$(python -c "print(max(0.05, ($H2AGENT_TIME_LIMIT_SEC - ${MARGIN_SEC:-3600}) / 3600))")
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID (chain ${H2AGENT_CHAIN_INDEX:-?}/${H2AGENT_CHAIN_LENGTH:-?})" \
     "on $(hostname), $(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $CONFIG, tag $TAG," \
     "seed $SEED; training hours $HOURS"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"     # python -m does not find scripts/ from the cwd here (safe path)

# the fitted exit 1 files, where the configs look for them (several tasks may start in the same second: copy under
# a name of this task, then rename, which is atomic)
mkdir -p "$HPC_PFC_RUNS/lab/$EXIT1_NAME"
for F in "$H2AGENT_DATA_DIR/$EXIT1_DATA"/exit1_*.pt; do
    NAME=$(basename "$F")
    if [[ ! -f "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$NAME" ]]; then
        TMP="$HPC_PFC_RUNS/lab/$EXIT1_NAME/.$NAME.task$SLURM_ARRAY_TASK_ID"
        cp "$F" "$TMP"
        mv -f "$TMP" "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$NAME"
    fi
done
INIT_RUN=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["init"]["runs"][sys.argv[2]])' "$CONFIG" "$SEED")

latest_run() { ls -d "$HPC_PFC_RUNS"/lab/*_"${TAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true; }
ARGS=(--threads "$SLURM_CPUS_PER_TASK" --hours "$HOURS")

RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/DONE" ]]; then
    echo "$TAG seed $SEED: $RUN is done"
    exit 0
elif [[ -n "$RUN" && -f "$RUN/final_eval.json" ]]; then
    echo "$TAG seed $SEED: $RUN has finished"
    touch "$RUN/DONE"
    exit 0
elif [[ -n "$RUN" && ( -f "$RUN/checkpoints/latest.pt" || -f "$RUN/checkpoints/final.pt" ) ]]; then
    echo "$TAG seed $SEED: resuming $RUN"
    /usr/bin/time -v python -m scripts.v3_m4_train --resume "$RUN" "${ARGS[@]}"
else
    if [[ -n "$RUN" ]]; then
        echo "$TAG seed $SEED: $RUN has no checkpoint (the job before stopped in its first interval); starting over"
        mv "$RUN" "$RUN.incomplete"
    fi
    echo "$TAG seed $SEED: new run from $INIT_DATA/$INIT_RUN"
    /usr/bin/time -v python -m scripts.v3_m4_train --config "$CONFIG" --seed "$SEED" --tag "$TAG" \
        --init-run "$H2AGENT_DATA_DIR/$INIT_DATA/$INIT_RUN" "${ARGS[@]}" ${EXTRA_ARGS:-}
fi
RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/final_eval.json" ]]; then
    touch "$RUN/DONE"
    echo "$TAG seed $SEED: finished"
fi
