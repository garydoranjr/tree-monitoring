#!/bin/bash
#SBATCH --job-name=ocm_sites
#SBATCH --output=logs/ocm_sites_%j.log
#SBATCH --partition=gpu
#SBATCH --account=tree-monitoring
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#
# OmniCloudMask masks, on one A100, of the observability-site Planet images that
# `fetch_site_planet.py images` downloaded to scratch. The images are kept.
# Finished masks are skipped, so a timed-out job can be resubmitted. Extra
# arguments go to `fetch_site_planet.py mask`, e.g.
#
#     sbatch scripts/slurm/mask_site_planet.sh --site robson_creek
#
# About 4 s per image after ~5 min of start-up (2026-12-24), so ~900 images an
# hour; all 12,680 take about 14 h (pass --time=1-00:00:00).

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate flower
SITES=/scratch/tree-monitoring/observability_sites
mkdir -p /local/gdoran_flower/tmp
export TMPDIR=/local/gdoran_flower/tmp  # masks are written here first, then copied
nvidia-smi -L
python -u scripts/fetch_site_planet.py mask --outdir config/observability_site_orders \
    --images "$SITES/images" --masks "$SITES" --device cuda "$@"
