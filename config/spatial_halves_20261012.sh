# Settings for the west/east test on all 142 chips, both ways
# (scripts/spatial_halves.py). Source this on gattaca2 from the repo root. The
# chips and training arguments are those of the temporal cross-validation, so
# that the two compare; see docs/planet_temporal_generalization.md.
source config/temporal_cv_20261012.sh

export SPATIAL_HALVES_SPLIT=config/spatial_halves/split_20261012.csv
export SPATIAL_HALVES_RUNS=${TEMPORAL_RUNS}_spatialhalves
# The temporal grid plus 20: one window per chip gives 36 steps an epoch against 59
# for a temporal fold, so epoch 20 here has the steps of epoch 12 there.
export SPATIAL_HALVES_EPOCH_GRID=1,2,3,5,8,12,17,20,25,40
