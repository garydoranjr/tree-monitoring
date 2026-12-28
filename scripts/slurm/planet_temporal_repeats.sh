#!/bin/bash
#SBATCH --job-name=temporal_rep
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#
# One step of the repeated temporal CV per array task: line
# $SLURM_ARRAY_TASK_ID of $REPEATS_TASKS, either "train SEED FOLD" or
# "score SEED". Do not sbatch this directly: `python
# scripts/temporal_repeats.py submit` writes the task list, leaves out what is
# finished and sets the array limit. Settings come from the config that was
# sourced before it (config/temporal_cv_20261012.sh).

set -euo pipefail

: "${TEMPORAL_CHIPS:?}"
: "${TEMPORAL_LOCAL:?}"
: "${REPEATS_RUNS:?}"
: "${REPEATS_FOLDS:?}"
: "${REPEATS_EPOCH:?}"
: "${REPEATS_TASKS:?}"

set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate flower
set -u
source scripts/slurm/stage_chips.sh

read -r STEP SEED FOLD <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$REPEATS_TASKS")"
echo "SLURM job:   ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "Step:        ${STEP} seed ${SEED} ${FOLD:+fold ${FOLD}}"
CHIPS=$(stage_chips "${TEMPORAL_CHIPS//\{seed\}/$SEED}" "$TEMPORAL_LOCAL")

COMMON=(--chip-dir "$CHIPS" --folds-template "$REPEATS_FOLDS" --runs "$REPEATS_RUNS")
case "$STEP" in
    train) python scripts/temporal_repeats.py train "$SEED" "$FOLD" "${COMMON[@]}" ;;
    score) python scripts/temporal_repeats.py score "$SEED" "${COMMON[@]}" --epoch "$REPEATS_EPOCH" ;;
    *) echo "Unknown step '$STEP' in $REPEATS_TASKS" >&2; exit 1 ;;
esac
