#!/bin/bash
# One v3.5 two-environment 9-task training run (scripts/v35_dual_train.py) per array task, on Hoffman2 through the
# h2agent gateway. Handles fine-tuning from v3-M4 (or any widened checkpoint) as well as from-scratch controls.
#
# sweep.txt: one line per array task (task i reads line i + 1): CONFIG TAG SEED [INIT_REL]
#   CONFIG    config path relative to agent-lab/ in the code snapshot, e.g. configs/v35/dual_9task_m4_probe_p1_unif_pend.json
#   TAG       run tag, e.g. v35_dual_p1_unif_pend (one tag per config: a run is found again by tag and seed)
#   SEED      the run's seed
#   INIT_REL  optional override path relative to $H2AGENT_DATA_DIR (e.g. v3-m4-x32-all/<run>);
#             omit or pass "-" to fall back to INIT_DATA + config.init.runs[SEED] (or train from scratch if none).
# job.conf (sourced; the gateway exports nothing else, --export=NONE):
#   INIT_DATA   optional directory under $H2AGENT_DATA_DIR holding init runs (e.g. v3-m4-x32-all); empty for scratch
#   EXIT1_DATA  directory under $H2AGENT_DATA_DIR holding exit1_x32.pt (e.g. v3-m4-exit1)
#   EXIT1_NAME  directory name under $HPC_PFC_RUNS/lab/ expected by config.exit1 (e.g. 20261115-214705_v3_m4_exit1)
#   EXTRA_ARGS  optional extra args for new runs (e.g. "--max-steps 30 --anneal-steps 10 --eval-every 30" for a pilot)
#   MARGIN_SEC  seconds kept free before the job's time limit for pausing and final evaluation (default 3600)
#
# Resources: CPU-only float64 (0 GPU). 2 cores (step time depends on CPU model, not core count). Start with --mem=16G
# and verify exact Max RSS + step time on a 30-step pilot with full final_n before submitting the full chain.
# No explicit `exit` on done paths so Slurm never marks chained jobs as FAILED on login-shell logout (see README.md).
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-2
#SBATCH --job-name=v35-dual-9t
#SBATCH --open-mode=append

set -euo pipefail
source ./job.conf
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" sweep.txt)
read -r CONFIG TAG SEED INIT_REL <<< "$LINE"
[[ -n "${SEED:-}" ]] || { echo "sweep.txt has no complete line for task $SLURM_ARRAY_TASK_ID: '$LINE'"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
HOURS=$(python -c "print(max(0.05, ($H2AGENT_TIME_LIMIT_SEC - ${MARGIN_SEC:-3600}) / 3600))")
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID (chain ${H2AGENT_CHAIN_INDEX:-?}/${H2AGENT_CHAIN_LENGTH:-?})" \
     "on $(hostname), $(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $CONFIG, tag $TAG," \
     "seed $SEED; training hours $HOURS"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"

# Copy fitted exit 1 files atomically into $HPC_PFC_RUNS/lab/$EXIT1_NAME
mkdir -p "$HPC_PFC_RUNS/lab/$EXIT1_NAME"
for F in "$H2AGENT_DATA_DIR/$EXIT1_DATA"/exit1_*.pt; do
    NAME=$(basename "$F")
    if [[ ! -f "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$NAME" ]]; then
        TMP="$HPC_PFC_RUNS/lab/$EXIT1_NAME/.$NAME.task$SLURM_ARRAY_TASK_ID"
        cp "$F" "$TMP"
        mv -f "$TMP" "$HPC_PFC_RUNS/lab/$EXIT1_NAME/$NAME"
    fi
done

# Resolve optional init checkpoint directory (scratch if none)
INIT_ARGS=()
if [[ -n "${INIT_REL:-}" && "$INIT_REL" != "-" ]]; then
    INIT_ARGS=(--init-run "$H2AGENT_DATA_DIR/$INIT_REL")
elif [[ -n "${INIT_DATA:-}" ]]; then
    INIT_RUN=$(python -c 'import json, sys; r = json.load(open(sys.argv[1])).get("init", {}).get("runs", {}); print(r.get(sys.argv[2], ""))' "$CONFIG" "$SEED")
    if [[ -n "$INIT_RUN" ]]; then
        INIT_ARGS=(--init-run "$H2AGENT_DATA_DIR/$INIT_DATA/$INIT_RUN")
    fi
fi

latest_run() { ls -d "$HPC_PFC_RUNS"/lab/*_"${TAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true; }
ARGS=(--threads "$SLURM_CPUS_PER_TASK" --hours "$HOURS")

RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/DONE" ]]; then
    echo "$TAG seed $SEED: $RUN is done"
elif [[ -n "$RUN" && -f "$RUN/final_eval.json" ]]; then
    echo "$TAG seed $SEED: $RUN has finished"
elif [[ -n "$RUN" && ( -f "$RUN/checkpoints/latest.pt" || -f "$RUN/checkpoints/final.pt" ) ]]; then
    echo "$TAG seed $SEED: resuming $RUN"
    /usr/bin/time -v python -m scripts.v35_dual_train --resume "$RUN" "${ARGS[@]}"
else
    if [[ -n "$RUN" ]]; then
        echo "$TAG seed $SEED: $RUN has no checkpoint (previous job stopped early); starting over"
        mv "$RUN" "$RUN.incomplete"
    fi
    if [[ ${#INIT_ARGS[@]} -gt 0 ]]; then
        echo "$TAG seed $SEED: new run (${INIT_ARGS[*]})"
    else
        echo "$TAG seed $SEED: new run from scratch"
    fi
    /usr/bin/time -v python -m scripts.v35_dual_train --config "$CONFIG" --seed "$SEED" --tag "$TAG" \
        ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} "${ARGS[@]}" ${EXTRA_ARGS:-}
fi

RUN=$(latest_run)
if [[ -n "$RUN" && -f "$RUN/final_eval.json" && ! -f "$RUN/DONE" ]]; then
    touch "$RUN/DONE"
    echo "$TAG seed $SEED: finished"
fi
