#!/bin/bash
#SBATCH --output=logs/smooth_coreg_%x_%A_%a.out
#SBATCH --error=logs/smooth_coreg_%x_%A_%a.err
#
# One manifest row per array task for the per-mosaic steps of
# scripts/smooth_bundle_coreg.py (see docs/handoff_smooth_coreg_gattaca2.md).
#
#   N=$(( $(wc -l < $R/manifest.csv) - 2 ))       # last row index
#   sbatch -J load -A tree-monitoring -p compute --cpus-per-task=2 --mem=8G \
#       --time=1:00:00 --array=0-$N%40 scripts/slurm/smooth_coreg_array.sh load
#   sbatch -J warp -A tree-monitoring -p compute --cpus-per-task=2 --mem=8G \
#       --time=1:00:00 --array=0-$N%40 scripts/slurm/smooth_coreg_array.sh warp
#
# Settings (environment, with defaults):
#   R       results dir       /scratch/tree-monitoring/results/smooth_coreg
#   OUT     warped mosaics    /scratch/tree-monitoring/stri/smooth_coreg_global
#   FIT     fit dir           $R/fit
#   MODEL   field model       bs100

set -euo pipefail

STEP="${1:?usage: smooth_coreg_array.sh load|warp}"
R="${R:-/scratch/tree-monitoring/results/smooth_coreg}"
OUT="${OUT:-/scratch/tree-monitoring/stri/smooth_coreg_global}"
FIT="${FIT:-$R/fit}"
MODEL="${MODEL:-bs100}"
IDX="${SLURM_ARRAY_TASK_ID:?run as a Slurm array}"

set +u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate flower
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Under sbatch, BASH_SOURCE points at Slurm's spool copy; fall back to the
# submit directory, which should be the repo root.
[ -f "$REPO/scripts/smooth_bundle_coreg.py" ] || REPO="$SLURM_SUBMIT_DIR"
SCRIPT="$REPO/scripts/smooth_bundle_coreg.py"

echo "job ${SLURM_JOB_ID} task ${IDX} step ${STEP} on $(hostname)"
case "$STEP" in
  load) python "$SCRIPT" load "$R/cache" --manifest "$R/manifest.csv" --index "$IDX" ;;
  warp) python "$SCRIPT" warp "$FIT" "$OUT" --manifest "$R/manifest.csv" --model "$MODEL" --index "$IDX" ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
esac
