#!/bin/bash
# The DNC baselines' evaluation on longer routes with the 16 memory slots they trained with (scripts/v3_base_train.py
# --long-slots 16), one finished run per array task: outputs/lab/<run>/ holds that run's run_meta.json and
# checkpoints/final.pt (copied from results/hpc-pfc/20261118-155852_v3-base-train); writes final_eval_long_slots16.json.
#SBATCH --time=02:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --array=0-5
#SBATCH --job-name=v3-base-dnc16
set -euo pipefail
D=$(sed -n "$((${SLURM_ARRAY_TASK_ID:?run as an array job} + 1))p" sweep.txt)
[[ -n "$D" ]] || { echo "sweep.txt has no line for task $SLURM_ARRAY_TASK_ID"; exit 1; }
export HPC_PFC_RUNS="$H2AGENT_RUN_DIR/outputs" HPC_PFC_COMMIT="$H2AGENT_COMMIT"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "$(date -Is) job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID on $(hostname), $(lscpu | grep 'Model name' | sed 's/.*: *//'); commit $H2AGENT_COMMIT; $D"
RUN="$H2AGENT_RUN_DIR/outputs/lab/$D"
cd "$H2AGENT_CODE_DIR/agent-lab"
export PYTHONPATH="$H2AGENT_CODE_DIR/agent-lab"
/usr/bin/time -v python -m scripts.v3_base_train --resume "$RUN" --long-slots 16 --threads "$SLURM_CPUS_PER_TASK"
