#!/bin/bash
# One seed of an M2 training run (scripts/v11_m2_train.py) on Hoffman2's Slurm cluster, as an array job: the array
# index is the seed. A job continues the seed's run if one exists ($HPC_PFC_RUNS/lab/*_<TAG>_s<seed>, from
# checkpoints/latest.pt, which a resume repeats exactly on the same CPU type) and exits at once if it has finished
# (final_eval.json exists). Campus jobs stop after 24 hours, so submit_chain.sh queues several of these one after
# another; at most one checkpoint interval (run.checkpoint_every steps) is lost at each limit.
#
# Submit with scripts/hoffman2/submit_chain.sh, not directly. Environment it needs (set by submit_chain.sh):
#   REPO     the clone of hpc-pfc on Hoffman2 (agent-lab/.venv set up by setup.sh)
#   CONFIG   config path relative to agent-lab/, e.g. configs/v11/m2e_train.json
#   TAG      run tag, e.g. v11_m2e_train
#   HPC_PFC_RUNS
#
#SBATCH --job-name=hpcpfc-m2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=23:50:00
#SBATCH --open-mode=append

set -euo pipefail
SEED=${SLURM_ARRAY_TASK_ID:?run as an array job (--array=<seeds>)}
cd "$REPO/agent-lab"
module purge
module load python/3.12.13
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=.venv/bin/python

RUN=$(ls -d "$HPC_PFC_RUNS"/lab/*_"${TAG}"_s"${SEED}" 2>/dev/null | sort | tail -n 1 || true)
echo "$(date -Is) job $SLURM_JOB_ID array $SLURM_ARRAY_JOB_ID seed $SEED on $(hostname) ($(lscpu | grep 'Model name' | sed 's/.*: *//'))"
if [[ -n "$RUN" && -f "$RUN/final_eval.json" ]]; then
    echo "seed $SEED: $RUN has finished; nothing to do"
    exit 0
elif [[ -n "$RUN" && -f "$RUN/checkpoints/latest.pt" ]]; then
    echo "seed $SEED: resuming $RUN"
    exec $PY -m scripts.v11_m2_train --resume "$RUN" --threads "$SLURM_CPUS_PER_TASK"
elif [[ -n "$RUN" ]]; then
    echo "seed $SEED: $RUN has no checkpoint yet (the job before stopped in its first interval); starting over"
    mv "$RUN" "$RUN.incomplete"
fi
echo "seed $SEED: new run"
exec $PY -m scripts.v11_m2_train --config "$CONFIG" --seed "$SEED" --threads "$SLURM_CPUS_PER_TASK" --tag "$TAG"
