#!/bin/bash
#SBATCH --job-name=crown_holdout
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#
# One run of the crown and date holdout per array task: line
# $SLURM_ARRAY_TASK_ID of $HOLDOUT_TASKS, "HALF FOLD". Do not sbatch this
# directly: `python scripts/crown_date_holdout.py submit` writes the task list,
# leaves out what is finished and sets the array limit.

set -euo pipefail

: "${HOLDOUT_CHIPS:?}"
: "${HOLDOUT_FOLDS:?}"
: "${HOLDOUT_RUNS:?}"
: "${HOLDOUT_EPOCHS:?}"
: "${HOLDOUT_TASKS:?}"
: "${TEMPORAL_LOCAL:?}"

set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate flower
set -u
source scripts/slurm/stage_chips.sh

read -r HALF FOLD <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$HOLDOUT_TASKS")"
echo "SLURM job: ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "Run:       train on ${HALF}, hold out fold ${FOLD}"
CHIPS=$(stage_chips "$HOLDOUT_CHIPS" "$TEMPORAL_LOCAL")

python scripts/crown_date_holdout.py train "$HALF" "$FOLD" --chip-dir "$CHIPS" \
    --chips "$HOLDOUT_CHIPS" --folds "$HOLDOUT_FOLDS" --runs "$HOLDOUT_RUNS" \
    --epochs "${HOLDOUT_EPOCHS//:/,}"
