#!/bin/bash
# Two-stage v3.5 dual 9-task training on Hoffman2 through the h2agent gateway (Claude, dual-env replay, 2026-12-06):
# stage 1 trains starting checkpoints (e.g. P2 for seeds 1, 2), stage 2 continues from them in the SAME h2agent run
# directory, submitted with `--after afterok:<stage-1 job>`. Same logic as dual_job.sh (Gemini) except:
#   - SWEEP names the sweep file (one copy of this script per stage: sed the SWEEP line), and
#   - INIT may be "run:<TAG>": the latest finished run (with DONE) of that tag and this line's seed under
#     $HPC_PFC_RUNS/lab of this run directory; the job fails if it is missing or unfinished.
#
# sweep file: one line per array task (task i reads line i + 1): CONFIG TAG SEED [INIT]
#   CONFIG  config path relative to agent-lab/ in the code snapshot
#   TAG     run tag (a run is found again by tag and seed, for resuming)
#   SEED    the run's seed
#   INIT    "-" or omitted: INIT_DATA + config.init.runs[SEED] (or scratch if INIT_DATA is empty);
#           "run:<TAG>": see above; anything else: a path relative to $H2AGENT_DATA_DIR
# job.conf (sourced): INIT_DATA, EXIT1_DATA, EXIT1_NAME, EXTRA_ARGS, MARGIN_SEC as in dual_job.sh.
#SBATCH --time=24:00:00
#SBATCH --mem=13G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-1
#SBATCH --job-name=v35-replay-chain
#SBATCH --open-mode=append

set -euo pipefail
SWEEP=sweep.txt
source ./job.conf
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" "$SWEEP")
read -r CONFIG TAG SEED INIT_REL <<< "$LINE"
[[ -n "${SEED:-}" ]] || { echo "$SWEEP has no complete line for task $SLURM_ARRAY_TASK_ID: '$LINE'"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
HOURS=$(python -c "print(max(0.05, ($H2AGENT_TIME_LIMIT_SEC - ${MARGIN_SEC:-3600}) / 3600))")
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID:-?}_$SLURM_ARRAY_TASK_ID (chain ${H2AGENT_CHAIN_INDEX:-?}/${H2AGENT_CHAIN_LENGTH:-?})" \
     "on $(hostname), $(lscpu 2>/dev/null | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $SWEEP: $CONFIG," \
     "tag $TAG, seed $SEED, init ${INIT_REL:--}; training hours $HOURS"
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

# Resolve the init checkpoint directory
INIT_ARGS=()
if [[ "${INIT_REL:-}" == run:* ]]; then
    ITAG=${INIT_REL#run:}
    IRUN=$(ls -d "$HPC_PFC_RUNS"/lab/*_"${ITAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true)
    if [[ -z "$IRUN" || ! -f "$IRUN/DONE" || ! -f "$IRUN/checkpoints/final.pt" ]]; then
        echo "init run for tag $ITAG seed $SEED is missing or unfinished: '${IRUN}'"
        exit 1
    fi
    INIT_ARGS=(--init-run "$IRUN")
elif [[ -n "${INIT_REL:-}" && "$INIT_REL" != "-" ]]; then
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
