#!/bin/bash
#SBATCH --job-name=spatial_halves
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#
# Train and score one direction of the west/east test per array task: line
# $SLURM_ARRAY_TASK_ID of $HALVES_TASKS, "DIRECTION SEED". Do not sbatch this
# directly: `python scripts/spatial_halves.py submit` writes the task list and
# leaves out what is finished. Settings come from the config that was sourced
# before it (config/spatial_halves_20261012.sh).

set -euo pipefail

: "${HALVES_CHIPS:?}"
: "${HALVES_SPLIT:?}"
: "${HALVES_RUNS:?}"
: "${HALVES_EPOCHS:?}"
: "${HALVES_TASKS:?}"
: "${TEMPORAL_LOCAL:?}"

set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate flower
set -u
source scripts/slurm/stage_chips.sh

read -r DIRECTION SEED <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$HALVES_TASKS")"
echo "SLURM job:   ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "Run:         ${DIRECTION} seed ${SEED}"
STAGED=$(stage_chips "$HALVES_CHIPS" "$TEMPORAL_LOCAL")

if [ "$DIRECTION" = temporal ]; then
    # the finished temporal cross-validation, scored the same way for comparison
    python scripts/spatial_halves.py score-temporal "$HALVES_RUNS/temporal_e012.npz" \
        --chips "$STAGED" --folds "${TEMPORAL_FOLDS:?}" --runs "${TEMPORAL_RUNS:?}"
    exit
fi
python scripts/spatial_halves.py train "$DIRECTION" "$SEED" --chip-dir "$STAGED" \
    --chips "$HALVES_CHIPS" --split "$HALVES_SPLIT" --runs "$HALVES_RUNS" \
    --epochs "${HALVES_EPOCHS//:/,}"
