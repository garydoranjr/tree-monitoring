# Temporal generalization of the Planet Mask R-CNN, and applying it between drone flights

Scripts:
- [`scripts/make_temporal_folds.py`](../scripts/make_temporal_folds.py)
- [`scripts/train_planet_image_maskrcnn.py`](../scripts/train_planet_image_maskrcnn.py), with `--folds/--fold` and `--save-epochs`
- [`scripts/eval_temporal_cv.py`](../scripts/eval_temporal_cv.py)
- [`scripts/temporal_repeats.py`](../scripts/temporal_repeats.py) (repeats over random folds)
- [`scripts/crown_date_holdout.py`](../scripts/crown_date_holdout.py) (crowns and dates held out together)
- [`scripts/spatial_halves.py`](../scripts/spatial_halves.py) (west/east test on all chips, both ways) and
  [`scripts/compare_spatial_temporal_tests.py`](../scripts/compare_spatial_temporal_tests.py) (the earlier west/east
  test against the temporal one on the same windows)
- [`scripts/plot_temporal_cv.py`](../scripts/plot_temporal_cv.py)
- [`scripts/plot_temporal_cv_detail.py`](../scripts/plot_temporal_cv_detail.py)
- [`scripts/coreg_planet_to_nearest_drone.py`](../scripts/coreg_planet_to_nearest_drone.py)
- [`scripts/apply_planet_maskrcnn.py`](../scripts/apply_planet_maskrcnn.py)
- [`scripts/plot_crown_species_comparison.py`](../scripts/plot_crown_species_comparison.py)
- [`scripts/make_crown_timeseries_html.py`](../scripts/make_crown_timeseries_html.py), with the page template
  [`scripts/crown_timeseries_template.html`](../scripts/crown_timeseries_template.html); served with image layers by
  [`scripts/serve_crown_timeseries.py`](../scripts/serve_crown_timeseries.py) and
  [`scripts/crown_viewer_imagery.py`](../scripts/crown_viewer_imagery.py)
- the Slurm wrappers `scripts/slurm/planet_temporal_{cv,eval,final}.sh`,
  `scripts/slurm/planet_coreg_nearest.sh` and `scripts/slurm/planet_apply.sh`

Settings: [`config/temporal_cv_20261012.sh`](../config/temporal_cv_20261012.sh).
Folds: [`config/temporal_folds_20261012.csv`](../config/temporal_folds_20261012.csv).
Chips: `20261012_full_label_extended2_mkl_x4_coreg_4band_stretch_stats_curated`
(142 chips; see [planet_training_chips_50ha.md](planet_training_chips_50ha.md)).
A MODIS-calibrated copy of the same chips with a fixed input stretch
(`--fixed-stretch`) is set up in
[`config/temporal_cv_20261012_cal.sh`](../config/temporal_cv_20261012_cal.sh); see
[planet_radiometric_calibration.md](planet_radiometric_calibration.md#classifier-input-stretch).

This pipeline is not in the `Snakefile`. It depends on the chip set, the drone
orthos and GPU training on gattaca2, none of which can be reproduced from
within the repo. The command lines below are the record.

## Question

The model will be used for **temporal interpolation over the same plot**:
1. It is trained on Planet chips within ±2 days of a drone flight, labeled
   from that flight's crown classifications.
2. It is then applied to the Planet scenes in between, which are more than a
   few days from any flight but no more than about a month from a training
   chip.

How well does it do on such a scene?

Every earlier result used the east/west split (`get_split`, 'left' and
'right'). That split trains on the left 512 × 512 window of every chip and tests
on the right window. **Every date is in both train and test**, so the split
measures transfer across ~400 m of forest on dates the model has seen. It says
nothing about new dates. The opposite holds for deployment: the ground is the
same, and the date is new.

## Procedure in brief

1. **Temporal CV.** Hold out contiguous blocks of dates, train on the rest, and
   score the held-out chips. Record each held-out chip's distance in days to
   the nearest training chip, and break the error down by that distance.
2. **Pick the training length.** Choose the epoch with the best pooled
   held-out score.
3. **Train the final model** on all 142 chips for that many epochs.
4. **Apply it.** Coregister each Planet scene away from the drone dates to the
   nearest drone ortho, then predict per scene and per crown, flagging scenes
   more than 30 days from any training chip.

## Fold design

`make_temporal_folds.py` builds the folds in four steps:

1. **Read the dates.** Each chip's Planet date comes from its stem, and its
   drone flight date(s) from the `coreg_ok` records of `coreg_log.json`.
2. **Group by flight.** Chips that share a flight share a label, so they are
   grouped (union-find) and never split across folds.
3. **Cut blocks.** The groups are cut, in time order, into contiguous **blocks
   spanning at most 14 days** of Planet dates (`--block-days`).
4. **Assign blocks to folds.** The blocks are dealt, in time order, to
   **6 folds** (`--n-folds`). Each block goes to the fold with the fewest chips
   so far, excluding the fold of the previous block. So:
   - folds are balanced;
   - neighboring blocks are never held out together;
   - every held-out gap has training data on both sides unless the record
     itself has a gap there.

For each chip, `days_to_nearest_train` is the distance in days from its Planet
date to the nearest Planet date of a chip in another fold. That is its distance
to training data when its fold is held out.

**Why 14-day rather than 30-day blocks.** Counting every Planet scene from
January 2021 to January 2026 (before cloud filtering), the distance to the
nearest training chip is distributed as follows:

| Days to nearest training chip | 0–3 | 4–7 | 8–14 | 15–30 | >30 |
|---|---|---|---|---|---|
| Planet scenes | 545 | 242 | 327 | 401 | 202 |
| Held-out chips, 14-day blocks | 7 | 27 | 51 | 35 | 22 |
| Held-out chips, 30-day blocks | 0 | 3 | 25 | 52 | 62 |

With 30-day blocks the CV almost never sees a chip 4–7 days from training data,
yet that is a common case in deployment. With 14-day blocks, every bin from 4
to 30 days has a usable sample.

**The resulting folds** (instances are the left- plus right-window crowns at
`--min-instance-size 64`):

| Fold | Blocks | Chips | Instances | Median days to train | Max | Chips > 30 d |
|---|---|---|---|---|---|---|
| 0 | 6 | 24 | 2,229 | 10 | 55 | 1 |
| 1 | 5 | 25 | 1,791 | 30 | 58 | 11 |
| 2 | 6 | 23 | 1,885 | 12 | 75 | 2 |
| 3 | 9 | 24 | 1,404 | 11 | 75 | 5 |
| 4 | 10 | 24 | 1,461 | 12 | 92 | 2 |
| 5 | 7 | 22 | 1,337 | 13 | 31 | 1 |

This gives 43 blocks, 142 chips and 62 flights in total. Every flight is in
exactly one fold, the longest block spans 13 days, and no two adjacent blocks
share a fold. Fold 1 holds most of the sparse 2021 flights, so it is the fold
furthest from its training data.

**What a fold trains and tests on.** In fold mode both the left and right
512 × 512 windows of every chip are samples, for training and testing alike.
Whole chips are not used, for two reasons:
- torchvision's detection transform rescales inputs to `min_size=800`, so a
  1468 × 820 chip would be seen at a different scale from the 512 windows;
- the 2020–23 phantom chips have unlabeled margins.

A held-out chip shows the same trees as the training chips on other dates,
which is the deployment situation.

## Procedure

### 1. Make the folds (Mac, done)

```bash
F=/Volumes/Earth03/flower
python scripts/make_temporal_folds.py \
  $F/20261012_full_label_extended2_mkl_x4_coreg_4band_stretch_stats_curated \
  config/temporal_folds_20261012.csv --block-days 14 --n-folds 6
```

The CSV is committed (force-added past the `*.csv` ignore rule), so the
cluster trains on exactly these folds. It has these columns:
- `chip`, `planet_date`, `drone_dates`
- `block`, `block_start`, `block_end`
- `fold`, `days_to_nearest_train`, `n_instances`

### 2. Copy the inputs to gattaca2 (Mac, done)

Steps 3–7 all run on gattaca2 and read from `/scratch/tree-monitoring`. The
drone orthos (`stri/`) and the crown map are already there. Copy the chip set
and the clipped Planet scenes with their OmniCloudMask masks:

```bash
F=/Volumes/Earth03/flower
rsync -a $F/20261012_full_label_extended2_mkl_x4_coreg_4band_stretch_stats_curated \
  gattaca2:/scratch/tree-monitoring/
rsync -a $F/planet_clipped/4band $F/planet_clipped/ocm \
  gattaca2:/scratch/tree-monitoring/planet_clipped/   # 1.2 GB + 0.26 GB
```

The jobs stage the chip set onto `/local/gdoran_flower` themselves
(`scripts/slurm/stage_chips.sh`) and verify it by checksum.

### 3. Temporal CV training (gattaca2)

On gattaca2, from the repo root at the commit that adds this doc:

```bash
mkdir -p logs
source config/temporal_cv_20261012.sh
CV=$(sbatch --parsable scripts/slurm/planet_temporal_cv.sh)
sbatch --dependency=afterok:$CV scripts/slurm/planet_temporal_eval.sh
```

Each array task trains one fold:
- settings `--ocm-masks --min-instance-size 64 --lr 1e-4`, flat LR, batch 4;
- 40 epochs, with checkpoints at epochs 1, 2, 3, 5, 8, 12, 17, 25 and 40.

A fold trains on about 118 chips × 2 windows. On an A100 with chips staged to
`/local`, a fold took 30–35 min (about 50 s/epoch). With the 2-GPU-per-user
limit (see [gattaca2_cluster.md](gattaca2_cluster.md)) the array runs one or
two folds at a time, so the six folds take about 2–3 h.

40 epochs is enough: every earlier run peaked between epoch 4 and 12 and then
overfit, and each epoch here has twice as many samples. If the pooled curve
is still rising at 40, extend `TEMPORAL_EPOCH_GRID` and rerun.

The eval job writes `$TEMPORAL_RUNS/temporal_cv.json` and the per-window
`temporal_cv_windows.csv` (every epoch). It prints three tables:
- the pooled metrics per epoch;
- the selected epoch, picked by pooled `test_map/map_50`;
- the breakdowns by distance bin and by fold.

**Pooling.** Metrics are pooled over all folds: one IoU, mAP and TP/FP/FN
accumulator across every held-out window. They are not averages of per-fold
scores, because a fold holds only 22–25 chips.

### 4. Plot (gattaca2)

```bash
source config/temporal_cv_20261012.sh
python scripts/plot_temporal_cv.py \
  $TEMPORAL_RUNS/temporal_cv.json $TEMPORAL_RUNS/temporal_cv.png
```

`plot_temporal_cv_detail.py` draws four more figures that show IoU, precision
and recall next to mAP@50. It writes `temporal_cv_metrics`, `temporal_cv_bins`,
`temporal_cv_chips` and `temporal_cv_season` (PNG and PDF):

```bash
python scripts/plot_temporal_cv_detail.py $TEMPORAL_RUNS/temporal_cv.json \
  $TEMPORAL_RUNS/temporal_cv_windows.csv $TEMPORAL_RUNS/temporal_cv
```

The per-chip values sum the left and right windows of each chip. The script
checks that the per-chip TP/FP/FN add up to the pooled counts. The figures
were made on the Mac from the Earth03 copy (`/Volumes/Earth03/flower/202610_temporal/`).

### 5. Train the final model (gattaca2)

```bash
source config/temporal_cv_20261012.sh
export TEMPORAL_FINAL_EPOCHS=$(python -c "import json; print(json.load(open('$TEMPORAL_RUNS/temporal_cv.json'))['best_epoch'])")
sbatch scripts/slurm/planet_temporal_final.sh
```

`--fold all` trains on all 142 chips, using both windows, with no test set.
The model is `$TEMPORAL_RUNS/final_e<E>/last_model.pth`. Its `params` record
the training chips, and the apply step uses them to compute each scene's
distance to training data.

### 6. Coregister the scenes away from drone dates (gattaca2)

This step needs only the CPU, and it can run while the CV trains:

```bash
source config/temporal_cv_20261012.sh
sbatch scripts/slurm/planet_coreg_nearest.sh
```

The job runs `coreg_planet_to_nearest_drone.py` on
`$APPLY_PLANETDIR` and `$APPLY_OCMDIR`, with one `--drone-dir` per entry of
`$TEMPORAL_DRONE_DIRS` (`stri/globus/RGB`, then
`stri/C3KW2X/BCI_50ha_timeseries_local_alignment`, then
`stri/24782016/BCI_50ha_timeseries_local_alignment`), and passes
`--exclude-within-days 2 --min-clear-fraction 0.1 --workers 8`. It writes
`$APPLY_COREG_JSON`.

**Scene selection.** `--dry-run` reports the selection without
coregistering. It found 798 scenes in 104 ortho groups. Of the 2,146 clipped
scenes, it skipped:
- 766 within 2 days of a flight;
- 580 below 10 % clear;
- 2 without an OCM mask.

| Year | Scenes | Median days to a flight | Max |
|---|---|---|---|
| 2020 | 160 | 12 | 42 |
| 2021 | 167 | 9 | 17 |
| 2022 | 182 | 9 | 17 |
| 2023 | 88 | 3 | 14 |
| 2024 | 57 | 3 | 4 |
| 2025 | 29 | 3 | 7 |
| 2026 | 115 | 84 | 203 |

The distance here is to any drone flight, including the 2018–2020 phantom
flights that have no training chips. The 2020 scenes and most of the 2026
scenes are far from any training chip (the chips span 2021-01 to 2026-01), and
the apply step flags them `in_envelope = false`.

**Coregistration.** Each scene is matched to the ortho nearest in time with
`compute_coreg_shift`, using the training build's AROSICS settings: Red band,
`ws=(200, 200)`, `max_shift=10`. Each ortho group runs in a fresh process, and
a mavic ortho takes about 1 min to load. The JSON is rewritten after each
group, so an interrupted run resumes where it stopped.

In a test on 2025-02-12 to 02-28, 1 of 2 scenes coregistered (shift 7.3 m E,
1.4 m N). The full run took 72 min with 8 workers, and 546 of the 798 scenes
(68 %) coregistered, more than the training build's 40 %. A scene that
fails is still predicted, but its crown rows use unshifted polygons and are
flagged `coreg_ok = false`.

### 7. Apply (gattaca2)

```bash
source config/temporal_cv_20261012.sh
export TEMPORAL_FINAL_EPOCHS=<E>
sbatch scripts/slurm/planet_apply.sh
# when the array has finished:
python scripts/apply_planet_maskrcnn.py concat $APPLY_OUT
```

**Chip and grid.** Each scene is reprojected (bilinear) onto the grid of a
training chip (`--grid-like`). For the normal 367 × 205 px cutouts this
reproduces the training chips byte for byte. It also brings the few scenes
delivered on a 353 × 191 px grid onto the common 1468 × 820 grid.

**Tiled prediction.**
- The model runs on 512 × 512 tiles at stride 384.
- A detection is kept only from the tile whose core (overlaps split at their
  midpoint) holds its box center, and dropped if that center is cloudy, as in
  `evaluate()`.
- Masks are binarized at 0.5.
- Every detection the model returns (score ≥ 0.05) is kept in the rasters.
  `--det-thresh` (default 0.5) applies only to the crown statistics and the QA
  outlines.

Then copy the results back to Earth03:

```bash
rsync -a gattaca2:/scratch/tree-monitoring/202610_temporal_apply/ \
  /Volumes/Earth03/flower/202610_temporal_apply/
```

## Outputs

Under `$APPLY_OUT` (`202610_temporal_apply/`):

| File | Contents |
|---|---|
| `coreg_nearest_drone.json` | one record per selected scene. Fields: `scene`, `planet_rel` (path under `planet_clipped/4band`), `date`, `clear_fraction`, `drone_date`, `days_to_drone`, `drone_file`, `coreg_ok`, `x_shift_m`, `y_shift_m`. The shift is the AROSICS (drone → Planet) translation, as in `coreg_log.json` |
| `pred/<scene>.pred.tif` | float32, 3 bands on the raw Planet chip grid (EPSG:32617, 0.75 m). Band 1 is the instance id, where 1 is the highest-scoring instance, the best-scoring instance wins on overlaps, and 0 is none. Band 2 is the highest instance score covering the pixel. Band 3 is clear (OCM clear and not nodata) |
| `pred/<scene>.pred_coreg.tif` | the same bands, with the transform translated by −shift into drone / crown-map geometry (coregistered scenes only) |
| `qa/<scene>.png` | RGB render (cloud-aware 2/98 % stretch) with outlines of instances scoring ≥ `--det-thresh` in red, and cloud and nodata tinted blue |
| `crowns/<scene>.csv`, joined into `crown_timeseries.csv` | one row per crown in `BCI_50ha_2022_09_29_crownmap_improved.shp` (2,280) per scene; columns below |
| `scenes/<scene>.json`, joined into `scene_summary.csv` | per scene: the shared fields plus `drone_date`, `clear_fraction`, `valid_fraction`, `n_detections`, `n_detections_above_thresh`, `positive_px`, `det_thresh`, `model`, `model_epoch` |

Columns of `crown_timeseries.csv`:
- **shared with `scene_summary.csv`:** `scene`, `date`, `days_to_drone`,
  `days_to_nearest_train`, `in_envelope` (true when the scene is 30 days or
  less from a training chip), `coreg_ok`, `x_shift_m`, `y_shift_m`
- **crown identity:** `tag`, `mnemonic`
- **statistics:** `crown_px`, `crown_clear_frac`, `pos_frac`, `max_score`,
  `n_instances`

The crown statistics are computed on the crown polygons translated by +shift
onto the Planet grid:
- `crown_clear_frac` is the clear fraction of the crown's pixels.
- `pos_frac` is the fraction of the crown's clear pixels covered by an
  instance scoring at least `--det-thresh`.
- `max_score` is the highest instance score on a clear crown pixel.
- `n_instances` counts the distinct instances above the threshold that touch
  the crown.

Where polygons overlap, a pixel belongs to the smaller crown.

## Results

Temporal CV run on gattaca2 on 2026-10-17 and 18 (`$TEMPORAL_RUNS/temporal_cv.json`;
figure `temporal_cv.png`). The pooled held-out `map_50` peaks at
**epoch 12 (E\* = 12)**. It then falls slightly (0.336–0.340 from epoch 17 to
40), while IoU and precision keep rising and recall falls. So the later epochs
trade detections for cleaner masks rather than generalizing better.

| Epoch | 1 | 2 | 3 | 5 | 8 | **12** | 17 | 25 | 40 |
|---|---|---|---|---|---|---|---|---|---|
| Pooled `map_50` | 0.169 | 0.247 | 0.269 | 0.303 | 0.335 | **0.354** | 0.337 | 0.340 | 0.336 |
| Pooled `test_iou` | 0.199 | 0.209 | 0.203 | 0.227 | 0.280 | **0.352** | 0.381 | 0.407 | 0.422 |

| | Pooled `map_50` | `test_iou` | Precision | Recall |
|---|---|---|---|---|
| Temporal CV, epoch 12 | 0.354 | 0.352 | 0.242 | 0.477 |

| Days to nearest training chip | Chips | `map_50` | `test_iou` | Precision | Recall |
|---|---|---|---|---|---|
| 0–3 | 7 | 0.512 | 0.416 | 0.305 | 0.600 |
| 4–7 | 27 | 0.435 | 0.420 | 0.298 | 0.549 |
| 8–14 | 51 | 0.372 | 0.385 | 0.278 | 0.496 |
| 15–30 | 35 | 0.258 | 0.272 | 0.185 | 0.386 |
| >30 | 22 | 0.203 | 0.217 | 0.124 | 0.347 |

Precision and recall are the event metrics (`test_event/*`).

**Skill falls steadily with distance from training data.** `map_50` drops
from about 0.5 within 3 days of a training chip, to 0.37 at 1–2 weeks, to 0.26
at 2–4 weeks. Within the 30-day envelope that the apply step flags, the
weakest interpolated scenes therefore score about half as well as scenes near
a flight.

**Skill is seasonal.** By calendar month at epoch 12 (`temporal_cv_season.png`;
all years together, counts summed over chips), the dry-season chips
(December to April, 110 chips) score far above the wet-season ones (May to
November, 32 chips):

| Season | Days to nearest training chip | Chips | `test_iou` | Precision | Recall |
|---|---|---|---|---|---|
| Dry (Dec–Apr) | ≤ 14 | 85 | 0.399 | 0.287 | 0.522 |
| Dry (Dec–Apr) | 15–30 | 19 | 0.325 | 0.247 | 0.422 |
| Dry (Dec–Apr) | > 30 | 6 | 0.314 | 0.216 | 0.459 |
| Wet (May–Nov) | 15–30 | 16 | 0.187 | 0.117 | 0.323 |
| Wet (May–Nov) | > 30 | 16 | 0.124 | 0.051 | 0.193 |

August to October is the weakest stretch (IoU 0.11–0.13, precision
0.04–0.06). No wet-season chip is within 14 days of training data: their
median distance is 30.5 days, against 12 for the dry season. Distance alone
does not explain the gap, though. At the same 15–30 days, wet-season IoU is
0.19 against 0.33 in the dry season. Scenes are cloudier then, there are fewer
flights and the canopy is in full leaf, so the wet-season interpolation is the
least reliable part of the apply output.

By fold at epoch 12, `map_50` is 0.365–0.376 for folds 0 and 2–5 and
0.292 for fold 1. Fold 1 holds most of the sparse 2021 flights and is the
furthest from its training data (median 30 days).

**Apply run** (2026-10-18, model `final_e12`, 4 shards of about 8 min each).
All 798 selected scenes were predicted, giving 1,819,440 crown rows
(798 × 2,280). Of these scenes, 546 have a coregistered raster as well as the
raw one. 478 scenes are `in_envelope` (30 days or less from a training chip),
almost all of them from 2021 to 2025. Of the 160 scenes from 2020 only 3 are
in the envelope, and of the 115 from 2026 only 14.

| Year | Scenes | In envelope | `coreg_ok` | Median days to train | Median detections ≥ 0.5 |
|---|---|---|---|---|---|
| 2020 | 160 | 3 | 107 | 250 | 22.5 |
| 2021 | 167 | 159 | 124 | 14 | 28 |
| 2022 | 182 | 133 | 122 | 15.5 | 19 |
| 2023 | 88 | 85 | 66 | 9 | 18.5 |
| 2024 | 57 | 55 | 38 | 4 | 32 |
| 2025 | 29 | 29 | 19 | 4 | 38 |
| 2026 | 115 | 14 | 70 | 98 | 27 |

**MODIS-calibrated chips** (2026-10-24, `config/temporal_cv_20261012_cal.sh`,
`~/Documents/tree-flowering/202610_temporal_cal/`). The same folds, chips,
labels and training settings, but with the chips as MODIS-calibrated surface
reflectance and `--fixed-stretch config/planet_fixed_stretch.yml` (see
[planet_radiometric_calibration.md](planet_radiometric_calibration.md#classifier-input-stretch)).
Folds took 34–41 min each and the pooled evaluation 24 min. Pooled `map_50`
again peaks at **epoch 12**, so both runs are compared there
(`compare_temporal_cv.py`, figure `temporal_cv_toa_vs_cal.png`):

| Run | Pooled `map_50` | 0–3 d | 4–7 d | 8–14 d | 15–30 d | >30 d |
|---|---|---|---|---|---|---|
| TOA, epoch 12 | 0.354 | 0.512 | 0.435 | 0.372 | 0.258 | 0.203 |
| Calibrated, epoch 12 | 0.346 | 0.516 | 0.399 | 0.377 | 0.239 | 0.200 |

| Run | Pooled `test_iou` | 0–3 d | 4–7 d | 8–14 d | 15–30 d | >30 d |
|---|---|---|---|---|---|---|
| TOA, epoch 12 | 0.352 | 0.416 | 0.420 | 0.385 | 0.272 | 0.217 |
| Calibrated, epoch 12 | 0.361 | 0.410 | 0.419 | 0.392 | 0.292 | 0.226 |

**Calibration does not improve temporal transfer.** Pooled `map_50` falls by
0.008 and IoU rises by 0.009, both within noise. A second TOA seed differs from
the first by 0.022 in both metrics at epoch 12
([repeat run](#augmentation-ablation-and-repeat-run-h1-h8)). The far bins, where a
different atmosphere should matter most, do not improve either: at 15–30 days
`map_50` falls by 0.019 while IoU rises by 0.020, and beyond 30 days both are
flat. Fold 1 (the sparse 2021 flights) drops from 0.292 to 0.268 in `map_50`;
the other folds move by −0.04 to +0.02. The calibrated run is ahead early in
training (`map_50` 0.308 against 0.269 at epoch 3) and its precision is higher
at every epoch but epoch 5 (0.263 against 0.242 at epoch 12), with recall lower from
epoch 8 on. The wet season stays the weak spot (IoU 0.10–0.13 from August to
October). The spatial benchmark, by contrast, gains about 0.02 in both
metrics ([planet_training_chips_50ha.md](planet_training_chips_50ha.md#modis-calibrated-chips-full_mkl_cal)).

**Calibrated apply run** (2026-10-24, model `final_e12` in
`202610_temporal_cal/`, trained in 12 min, 4 shards of about 8 min each,
output `/scratch/tree-monitoring/202610_temporal_apply_cal/`). It reads
`planet_clipped_calfill/4band` and reuses the TOA coregistration
(`202610_temporal_apply/coreg_nearest_drone.json`):

```bash
source config/temporal_cv_20261012_cal.sh
export TEMPORAL_FINAL_EPOCHS=12
FINAL=$(sbatch --parsable -A tree-monitoring scripts/slurm/planet_temporal_final.sh)
sbatch -A tree-monitoring --dependency=afterok:$FINAL scripts/slurm/planet_apply.sh
python scripts/apply_planet_maskrcnn.py concat $APPLY_OUT
```

792 of the 798 scenes were predicted, giving 1,805,760 crown rows
(792 × 2,280). The 6 skipped scenes are Dove Classic `1105` scenes from 2020
to 2022 with no SR product, so they are absent from `planet_clipped_calfill`.
Of the 792, 475 are in the envelope and 543 have a coregistered raster.

**Re-registration (2026-12-08).** The run read the coregistration log
before it was re-run with the 90 m search and NCC check
(`docs/handoff_rerun_coregistration.md`; the old log is
`coreg_nearest_drone_maxshift10.json`). The 45 scenes the new log adds were
re-scored from their saved `pred.tif` with
`apply_planet_maskrcnn.py rescore`, which equals rerunning them, then
`concat`. 588 of the 792 now have a coregistered raster. The old per-scene
files and the old `crown_timeseries.csv` / `scene_summary.csv` are in
`202610_temporal_apply_cal/pre_recoreg/`. The 45 shifts agree with the
results viewer's independent alignment (`portal/results/align.py`) within
4.7 m (median 1.5 m). On those scenes only 1,380 of the 4,180 crown-scenes
that had scored at least 0.5 still do (3,062 now), so the unshifted scores
were mostly read off neighboring crowns. The figures and tables below for
this run predate the re-scoring.

```bash
D=/Volumes/Earth03/flower; A=$D/202610_temporal_apply_cal
python scripts/apply_planet_maskrcnn.py rescore \
    $D/202610_temporal_apply/coreg_nearest_drone.json $A \
    --crowns $D/stri/24784053/BCI_50ha_2022_09_29_crownmap_improved/BCI_50ha_2022_09_29_crownmap_improved.shp
python scripts/apply_planet_maskrcnn.py concat $A
```

The calibrated model returns more confident detections than the TOA one in
2021–2023 and 2026, and slightly fewer in 2024–2025:

| Year | Scenes | Median detections ≥ 0.5, TOA | Calibrated |
|---|---|---|---|
| 2020 | 157 | 22.5 | 23 |
| 2021 | 166 | 28 | 30.5 |
| 2022 | 180 | 19 | 29 |
| 2023 | 88 | 18.5 | 38.5 |
| 2024 | 57 | 32 | 30 |
| 2025 | 29 | 38 | 30 |
| 2026 | 115 | 27 | 32 |

(The TOA medians are over all of that year's scenes, including the 6 the
calibrated run skips.) The temporal CV found no skill difference between the
two models. Against the drone labels the calibrated output is slightly worse,
entirely on scenes with a borrowed offset
([below](#calibrated-apply-run-against-the-drone-labels)), and it also lacks
the 6 Dove Classic scenes. So the TOA apply output stays the reference.

## Repeated cross-validation over random folds

**Status (2026-12-28):** built and tested on the Mac; no repeat has been
trained yet, because gattaca2 could not be reached from there. The fold files of
repeats 1-3 are committed. The full rerun is for the retrained drone models.

One cross-validation gives one number per metric. Repeating it with other fold
assignments shows how much that number depends on which dates are held out
together and on the randomness of training. Scripts:
- `make_temporal_folds.py --seed N` makes the folds of repeat N;
- `scripts/temporal_repeats.py` queues, trains, scores and tabulates the repeats;
- `scripts/slurm/planet_temporal_repeats.sh` is the array job it submits.

### Random folds

The date blocks are the same as before (whole flights, at most 14 days). With
`--seed`, they are visited in random order, and each goes to the least-filled
fold that neither neighboring block is in. The first draw that meets these limits
is kept:

| Balanced over folds | Allowed distance from the mean fold | Time-order folds | Repeats 1-3 |
|---|---|---|---|
| Chips | 15% | 22-25 | 21-27 |
| Crown instances | 25% | 1,337-2,229 | 1,389-1,911 |
| Wet-season chips (May-November) | 70% | 2-9 | 3-9 |

- The wet-season limit is loose because one block holds 8 of the 32 wet-season
  chips.
- Without `--seed` the output is unchanged: it is byte-identical to
  `config/temporal_folds_20261012.csv`.
- **The distance to training data does not vary between repeats.** Neighboring
  blocks are never held out together, so each chip's nearest training chip is
  always in the next block (median 13 days, 22 chips beyond 30 days, in every
  assignment). The spread over repeats therefore does not include the effect of
  larger gaps.

```bash
F=/Volumes/Earth03/flower
CHIPS=$F/20261012_full_label_extended2_mkl_x4_coreg_4band_stretch_stats_curated
for S in 1 2 3; do
  python scripts/make_temporal_folds.py $CHIPS \
    config/temporal_repeats/folds_20261012_s$S.csv --seed $S \
    --blocks-out config/temporal_repeats/blocks_20261012_s$S.csv \
    --drone-labels $F/vicente_202509/geo_folds.csv \
    --drone-splits-dir $F/vicente_202509/temporal_splits_s$S
done
```

### Sharing the date blocks with the drone classifier

`--blocks-out` writes the fold table with one row per date block: `block`,
`start`, `end`, `fold`, `seed`, `n_chips`, `n_instances`, `n_drone_polygons`,
`planet_dates` and `drone_dates`. Fold k means the same for both models: model k
was not trained on those dates. `heldout_model_for_date(blocks, date)` returns
the drone model to label a flight with.

Labeled drone dates without a Planet chip (most dates before 2021) join a chip
block if it stays within 14 days, and otherwise form blocks of their own. These
go to the fold with the fewest labeled polygons, and never change the chip folds.
Repeats 1-3 have 91 blocks, 48 of them without a chip, and hold out 239-280 of the
1,543 labeled polygons per fold.

`--drone-splits-dir` writes `drone_fold<K>.csv` (`polygon_id`, `split`), the
format that `train_drone_image_segformer.py` already reads.

**Order of work for a rerun.** The folds have to exist before the drone models
are trained, but the chips are labeled by those models:
1. make the block table from the current chip set and the new drone labels;
2. train the drone models on its splits, and label every flight with the model
   that held it out;
3. build the chips from those labels, and give them the same folds with
   `make_temporal_folds.py NEW_CHIPS OUT.csv --from-blocks BLOCKS.csv`, which stops
   if a flight is not in the table.

Each repeat then has its own chip set. `$TEMPORAL_CHIPS` may contain `{seed}` for
this, as may `--chips` and `--classifications` of `collect`.

**What the drone classifier still needs:**
- a job that trains the flowering and leafless models for every fold (12 trainings
  per repeat);
- in `train_drone_image_segformer.py`, a `--seed`, a way to run without Weights &
  Biases, and a rule for the epoch to use (it saves all 100);
- a wrapper around `crown_classification.py`, which takes one model and one
  mosaic, that picks the model for each flight's date;
- a decision on the eastern 20%: the splits hold out dates only, so to keep that
  area out of training its polygons must be removed from each `train` split.

### Running the repeats

On gattaca2, from the repo root, with the `flower` env active:

```bash
source config/temporal_cv_20261012.sh
python scripts/temporal_repeats.py submit --seeds 1,2,3 --dry-run   # show the jobs
python scripts/temporal_repeats.py submit --seeds 1,2,3
python scripts/temporal_repeats.py status --seeds 1,2,3
```

- All folds of all repeats are one array limited to two tasks at a time
  (`--max-gpus 1` leaves a GPU free). Scoring is a second array that starts when
  the first has ended, so the limit holds throughout.
- Each repeat trains with `--seed` set to its fold seed.
- The same `submit` command resumes after a failure: it leaves out finished folds
  and scored repeats, and refuses to run while repeat jobs are queued. A fold
  that was cut off starts over. A finished fold whose fold file or settings have
  changed is an error, not a silent reuse.
- Output goes to `${TEMPORAL_RUNS}_repeats/s<seed>/`.

Then, on the Mac, where the crown outlines and classification tables are:

```bash
F=/Volumes/Earth03/flower
rsync -a --exclude '*.pth' \
  gattaca2:Documents/tree-flowering/202610_temporal_repeats/ $F/202610_temporal_repeats/
python scripts/temporal_repeats.py collect --runs $F/202610_temporal_repeats --seeds 1,2,3 \
  --reference unseeded=$F/202610_temporal/temporal_cv.json,$F/figs/20261103_presentation/materials/temporal_eval_cache.npz \
  --reference seed1=$F/202610_temporal_seed1/temporal_cv.json
```

`collect` writes `repeats.csv` (one row per repeat), `repeats_summary.csv` (mean,
standard deviation, minimum, maximum and range) and `repeats_reference.csv`. All
metrics are at epoch 12, the epoch the paper uses; the best epoch of each repeat is
listed next to them. `--min-clear` sets how much of a crown must be clear (default
1.0). With `--min-clear 0.9` it reproduces the published values of the first
cross-validation: 73% of leafless and 33% of flowering crown-dates detected, 3.3%
false alarms.

**What to compare the spread with.** The two training seeds on the same folds
(unseeded and `--seed 1`) differ at epoch 12 by 0.022 in `map_50`, 0.022 in IoU,
0.026 in precision and 0.020 in recall. If the spread over repeats is of that
size, the choice of folds adds little to the noise of training.

## Holding out crowns and dates together

**Status (2026-12-28):** built and tested on the Mac with 4 chips, 2 folds and 1
epoch; not yet trained in full. The evidence from saved runs below needed no
training.

The temporal cross-validation tests new dates on trees the model has seen, so its
score may include memory of individual crowns. Scripts:
- `scripts/crown_date_holdout.py` submits, trains, scores, checks and tabulates;
- `scripts/slurm/planet_crown_date_holdout.sh` is the array job it submits;
- `scripts/crown_memory.py` holds the crown histories, baselines and intervals;
- `scripts/crown_memory_evidence.py` makes the evidence from saved runs.

### Design

Each of the six temporal folds is trained twice, on the west or the east window of
its training chips only (`--train-window left` or `right`): 12 runs. Each model
scores both windows of its held-out chips and of the next fold's chips, whose dates
it trained on.

| Cell | Dates | Crowns |
|---|---|---|
| `new_seen` | new | seen in training on other dates |
| `seen_new` | seen | new |
| `new_new` | new | new |
| `seen_seen` | seen | seen (training data: a measure of fit, not a test) |

- **The cells hold the same crown-dates.** Each half is the training side once, so
  every crown-date falls in every cell, and the models of all cells have the same
  number of training windows. East-west differences cancel.
- **A new crown has no pixel in the training half on any chip.** The windows share
  no pixel. Scene shifts move some crowns across the line, so the 85 crowns that
  touch both halves on some chip are left out (861 touch the west, 851 the east).
- **Why not mask crowns inside the training chips.** An event crown without a label
  is trained as background unless its area is ignored in the loss. The model would
  also still see its pixels as context for its neighbors.
- **Baselines on the same crown-dates.** Own-crown persistence is the crown's label
  on its nearest clear date in the other folds. Same-species persistence is the
  majority state of the other crowns of the species in the training half, on the
  nearest training date (or the same date, for seen dates). For new crowns only the
  second is available to the model.
- **Intervals** resample date blocks and 96 m tiles together (500 draws). They do
  not include the variation from training.
- **Epochs 12 and 25 are both reported.** With half the windows, epoch 25 has about
  the gradient steps of epoch 12 of the six-fold run. The main result is epoch 12,
  the epoch the paper uses.

**Weaknesses**
- `new_seen` minus `new_new` is the value of having seen the same ground: the crown,
  its neighbors and its surroundings. It is an upper bound on memory of the crown.
- The model can still learn a species in one half and use it in the other. That is
  not crown memory, and `new_new` includes it.
- Crowns near the dividing line have neighbors of the same species in training.
  `--buffer-m` leaves out crowns near the line.
- Each model has half the training windows, so all cells should fall below the
  six-fold run. `--six-fold-cache` puts that run on the same crown-dates.
- There is one plot and one dividing line.

### Running it

On gattaca2, from the repo root, with the `flower` env active:

```bash
source config/temporal_cv_20261012.sh
python scripts/crown_date_holdout.py submit --dry-run
python scripts/crown_date_holdout.py submit      # --after JOBID to wait for other jobs
python scripts/crown_date_holdout.py status
```

Run `submit` again to resume. Expect about 3-4 GPU hours, estimated from the 27
minutes that a fold of the six-fold run took for 40 epochs. Then, on the Mac:

```bash
F=/Volumes/Earth03/flower
rsync -a --exclude '*.pth' \
  gattaca2:Documents/tree-flowering/202610_temporal_crownholdout/ $F/202610_temporal_crownholdout/
python scripts/crown_date_holdout.py collect --runs $F/202610_temporal_crownholdout \
  --six-fold-cache $F/figs/20261228_paper_clear100/materials/temporal_eval_cache.npz
```

For the rerun on new labels, pass `--chips`, `--folds` and `--runs` to `submit`, and
also `--outlines` and `--classifications` to `collect`. `check` tests a new fold
file: no held-out date, flight or block in training, and one grid for all chips.

### What saved runs already show

`crown_memory_evidence.py` scores one more saved model on all 142 chips: the
checkpoint trained on the west windows of 56 chips (epoch 12). The other 86 chips
are 76-812 days from its training dates. Tables are in
`figs/20261228_crown_memory` on Earth03. All crown-dates are fully clear, and the
intervals are as above.

**Persistence.** The paper compares 0.54 with 0.35, but these are different
measures. Both were recomputed:
- 0.54 is an area-weighted overlap between two sets of drone labels: a flight's
  event crowns against those of the flight of the nearest training chip, over every
  mapped crown of at least 64 px, clouded or not.
- 0.35 is a pixel IoU of the detector's masks with the label masks, on clear pixels.

On the same 143,475 held-out crown-dates and with the same metrics, the two are about
equal overall. The detector is ahead when training dates are far away:

| Days to training | Detector overlap | Persistence overlap | Detector AUROC | Persistence AUROC |
|---|---|---|---|---|
| All | 0.50 (0.45-0.55) | 0.49 (0.40-0.55) | 0.86 | 0.80 |
| 0-7 | 0.59 | 0.64 | 0.90 | 0.88 |
| 8-14 | 0.53 | 0.52 | 0.86 | 0.82 |
| 15-30 | 0.40 | 0.35 | 0.81 | 0.71 |
| >30 | 0.33 (0.11-0.46) | 0.15 (0.08-0.23) | 0.83 | 0.61 |

**Detection follows the crown's history** in the six-fold run:

| Crown's labels on training dates | Leafless detected | Flowering detected | False alarms |
|---|---|---|---|
| Event on the nearest date | 0.81 of 4,246 | 0.53 of 659 | 0.30 of 3,065 |
| Event, but not on the nearest date | 0.55 of 1,634 | 0.23 of 943 | 0.058 of 46,676 |
| Never an event | 0.21 of 133 | 0.08 of 188 | 0.009 of 85,931 |

No event crown-date lacked a clear training date, so "never seen" cannot be tested
here. At equal species, season and crown size, an event on the nearest training date
raises detection by 0.21 (0.13-0.28) for leafless and 0.24 (0.04-0.40) for flowering
crowns, and false alarms by 0.23 (0.16-0.29).

**Much of that is not memory.** The west-trained model never saw the east crowns, yet
its false alarms there also rise with the crown's label on the six-fold run's nearest
training date: by 0.20 (0.11-0.30), against 0.32 (0.21-0.43) for the six-fold model on
the same 40,135 crown-dates. A crown near the end of its event, or with a wrong label,
does look like an event. The excess of 0.12 (0.01-0.22) is what memory could explain.

**New crowns on new dates are still detected.** On the 86 chips, the west-trained
model reached:

| | West (seen crowns) | East (new crowns) | Difference | Minus the same difference for the six-fold run |
|---|---|---|---|---|
| Crown AUROC | 0.85 | 0.82 | 0.04 (-0.02 to 0.09) | 0.03 (-0.02 to 0.08) |
| Crown AP | 0.54 | 0.44 | 0.11 (-0.01 to 0.23) | 0.05 (-0.03 to 0.13) |
| Leafless recall | 0.81 | 0.67 | 0.14 (0.06 to 0.22) | 0.11 (0.01 to 0.20) |
| Flowering recall | 0.31 | 0.30 | 0.01 (-0.15 to 0.17) | -0.06 (-0.22 to 0.12) |

**Limits.** The two models differ in training size (56 windows against about 237) and
in how freely they flag crowns (7-8% against 3% false alarms), which affects
differences in rates. The west checkpoint's training dates are far from its test dates,
so it could remember a crown's habits but not its recent state. This bounds memory
loosely and does not replace the trained test.

## West/east test on all 142 chips, both ways

**Status (2026-12-28):** built, and tested on the Mac with 6 chips, 1 epoch and a
reduced model (frozen backbone, small input). No full model is trained yet. The
comparison of the earlier 56-chip test with the temporal one is done.

- `scripts/spatial_halves.py` splits, checks, submits, trains, scores and tabulates;
- `scripts/slurm/planet_spatial_halves.sh` is the array job it submits;
- `config/spatial_halves_20261012.sh` has the settings;
- `config/spatial_halves/split_20261012.csv` is the split and the chip list.

### Why the earlier test had 56 chips

It used an older chip set, not a filter on the current one.
`20260706_..._curated` holds the 56 chips rated Good out of 131 made from the
Phantom flights of 2020-2023 (25 flights, scenes of 2021-01-28 to 2023-10-17). The
142 are these same files, byte for byte, plus 86 chips from 2024-01 to 2026-01: 70
from Mavic flights and 16 from the later Phantom flights. The reported model was
trained on the west windows of the 56. Later models trained on the west of 126 or
142 chips were still scored on the east of the 56, to compare with it.

### Design

| | Columns of the 1,468 px chip | Easting (m) |
|---|---|---|
| `train_west`: train | 94-606 | 625,801.5-626,185.5 |
| `train_west`: test | 734-1246 | 626,281.5-626,665.5 |
| `train_east`: train | 862-1374 | 626,377.5-626,761.5 |
| `train_east`: test | 222-734 | 625,897.5-626,281.5 |

- **Test windows** are the two standard 512 x 512 px (384 m) windows. The two
  directions together test exactly the 284 windows and 10,107 labels of the
  temporal cross-validation.
- **Buffer.** Each training window is moved 128 px (96 m) away from the dividing
  line, so that strip is in neither. The widest outline is 55 m and the
  co-registration shifts range over 39 m in x.
- **No crown is in both.** A tag with any part in the training window on any chip
  is not scored. With the buffer that drops 2 tags in each direction; without it,
  86 tags would touch both sides.
- **All dates are in both training and test.** This tests new ground at seen dates,
  the opposite of the temporal cross-validation.
- **Same trainer, settings, scoring and metrics** as the temporal cross-validation.
  Only the window columns change.
- **Half the training windows.** A model trains on 142 windows, against about 236
  for a temporal fold. Epoch 12 is reported as in the temporal results, and epoch
  20 as well, which has the gradient steps of epoch 12 there. The amount of training
  data still differs. The `new_seen` cell of the crown-and-date holdout trains on
  about 118 windows of one half and is the closer reference for that.

Crown-dates of at least 64 px, fully clear and wholly inside the zone
(`spatial_halves.py check`). A crown in the buffer can also be partly in a window:

| Direction | Zone | Crowns | Crown-dates | Leafless | Flowering |
|---|---|---|---|---|---|
| `train_west` | train | 765 | 70,227 | 2,734 | 1,158 |
| | buffer, any part | 277 | 22,964 | 1,136 | 309 |
| | test | 735 | 71,252 | 3,202 | 772 |
| `train_east` | train | 762 | 74,801 | 2,802 | 728 |
| | buffer, any part | 267 | 21,401 | 1,363 | 299 |
| | test | 728 | 69,139 | 3,017 | 1,127 |

**The drone classifier's held-out area.** Its test polygons start at easting
626,523 (the eastern 20% of `geo_folds.csv`). All of the west was open to its
training, so labels there may be better than on new ground. In the east test
window, 37% of the width was held out from the drone classifier; in the
`train_east` training window, 62%. `collect` reports the two parts separately. If
the retrained drone models use other areas, pass `--drone-holdout-x`.

**Intervals** resample 96 m squares of ground (16 per half) or the blocks of dates.
They hold the trained models fixed. For training noise, add `--seeds 1,2,3`.

### Running it

On gattaca2, from the repo root, with the `flower` env active:

```bash
source config/spatial_halves_20261012.sh
python scripts/spatial_halves.py submit --dry-run
python scripts/spatial_halves.py submit          # --after JOBID to wait for other jobs
python scripts/spatial_halves.py status
```

This queues three tasks, at most two at a time: the two directions, and scoring
the finished temporal models the same way (`temporal_e012.npz`). The same command
resumes after a failure. Then on the Mac:

```bash
F=/Volumes/Earth03/flower
rsync -a --exclude '*.pth' gattaca2:Documents/tree-flowering/202610_temporal_spatialhalves/ \
  $F/202610_temporal_spatialhalves/
python scripts/spatial_halves.py collect --runs $F/202610_temporal_spatialhalves
python scripts/spatial_halves.py collect --runs $F/202610_temporal_spatialhalves --epoch 20
```

For new labels, make a split file (`split OUT.csv --chips NEW_CHIPS`), copy the
config with the new chips, split, folds and runs, and pass the new `--chips`,
`--split`, `--folds`, `--outlines` and `--classifications` to `collect`.

### How much of the gap between the two existing tests is the test set

`compare_spatial_temporal_tests.py compare` scores the temporal models on exactly
the 56 east windows of the west/east test (same crowns, dates and labels). Output:
`figs/20261228_spatial_halves/footing_*.csv` on Earth03.

| | Precision, score 0.5 | Recall, score 0.5 | Detection AP | Leafless found | Flowering found | False alarms |
|---|---|---|---|---|---|---|
| Temporal, 142 chips, both halves | 0.50 | 0.41 | 0.35 | 0.73 | 0.33 | 0.033 |
| Temporal, 56 chips, east | 0.47 | 0.36 | 0.30 | 0.67 | 0.32 | 0.034 |
| West/east, 56 chips, east | 0.32 | 0.26 | 0.17 | 0.60 | 0.34 | 0.065 |

- **The test set explains the smaller part:** 0.03 of the 0.17 gap in precision and
  0.05 of the 0.15 in recall. The rest remains on identical windows: 0.14 (95%
  interval over blocks of dates 0.11-0.17) and 0.10 (0.07-0.13).
- **The west/east model gives twice the false alarms.** It finds fewer small
  leafless crowns (0.37 against 0.53 at 36-100 m2), and about as many above 200 m2.
  Flowering does not differ measurably.
- **The two test sets are alike in crown size** (median event crown 146 and 147 m2).
  The 56 east windows have fewer flowering events (17% against 23% of events), fewer
  wet-season events (3% against 9%), and other species: *Hura crepitans*,
  *Quararibea stenophylla* and *Cavanillesia platanifolia* are commoner, *Jacaranda
  copaia* is rarer, and *Spondias mombin* is absent.
- **What this cannot show.** The remaining gap is not space against time alone: the
  west/east model saw 56 windows from 2021-2023, a temporal fold about 236 from
  2021-2026. A saved model trained on the west of all 142 chips does no better on
  these windows (mAP50 0.105 at epoch 12 and 0.149 at its best, against 0.168), so more
  dates of the same ground did not close the gap. That model has no buffer and still
  has fewer windows than a temporal fold. Epoch 12 is also the west/east model's best
  epoch on this very test set, which favors it.

## Crown-level comparison with the drone classifications

`plot_crown_species_comparison.py` compares the apply run's per-crown calls
with the drone crown classifications, by species. It runs on the Mac, from the
Earth03 copy, in about 5 s:

```bash
python scripts/plot_crown_species_comparison.py \
  /Volumes/Earth03/flower/202610_temporal_apply/crown_species
```

It writes `crown_species_{timeseries,season,agreement}.{png,pdf}` and
`crown_species_agreement.csv`.

**The drone label is the training-mask rule applied per crown.** The rule is
`apply_drone_labels_coreg.py --mode both`: a crown is an *event* (flowering or
deciduous) when `1 − (1 − p_flowering)(1 − p_deciduous) > 0.5`. Here it is
applied to the per-crown mean probabilities in `results/crown_classifications.nc4`
(phantom, 2018 to 2024-03-18) and `crown_classifications_mavic.nc4` (mavic,
from 2024-03-19). The classification rasters are almost constant inside a
crown: the within-crown standard deviation of `p_flowering` is about 0.01 on a
2022-03-30 sample. So the crown mean gives the same answer as the per-pixel
rule.

**The Planet call.** A Planet crown is an event when at least 25 % of its
clear pixels lie under a detection scoring 0.5 or more (`pos_frac ≥ 0.25`,
`--pos-frac`). On both sides, only these crowns are used:
- crowns of at least 64 Planet pixels, the training `--min-instance-size`
  (2,000 of the 2,227 crown tags);
- Planet crowns at least 50 % clear.

The choice of rule was checked on the matched set below:

| Planet rule | Precision | Recall | Share of crowns called |
|---|---|---|---|
| `pos_frac ≥ 0.10` | 0.47 | 0.41 | 4.2 % |
| **`pos_frac ≥ 0.25`** | **0.56** | **0.39** | **3.3 %** |
| `pos_frac ≥ 0.50` | 0.68 | 0.29 | 2.0 % |
| `max_score ≥ 0.50` | 0.35 | 0.42 | 5.8 % |

The drone label calls 4.8 % of the same crown-scenes events. `max_score`
ranks crowns slightly better (AUROC 0.75, against 0.70 for `pos_frac`), but
at any useful cutoff it calls far more false events.

**Species.** The twelve species with the most drone event crown-dates over
the apply period are shown.

**Agreement.** Each Planet scene is matched to the drone flight it was
coregistered to (`drone_date`). The match uses only scenes that are
coregistered, in the envelope, and 3 to 7 days from that flight (the apply
step excludes scenes within 2 days). That gives 304,890 crown-scenes in 203
scenes, matched to 74 flights.

| Species | Drone events | Precision | Recall | Drone share | Planet share |
|---|---|---|---|---|---|
| *Cavanillesia platanifolia* | 1,204 | 0.90 | 0.61 | 0.50 | 0.34 |
| *Tachigali panamensis* | 361 | 0.82 | 0.62 | 0.08 | 0.06 |
| *Dipteryx oleifera* | 989 | 0.75 | 0.70 | 0.23 | 0.22 |
| *Hura crepitans* | 1,268 | 0.74 | 0.60 | 0.14 | 0.11 |
| *Platypodium elegans* | 586 | 0.73 | 0.50 | 0.32 | 0.22 |
| *Handroanthus guayacan* | 373 | 0.72 | 0.46 | 0.16 | 0.11 |
| *Ceiba pentandra* | 572 | 0.72 | 0.59 | 0.15 | 0.12 |
| *Tabebuia rosea* | 423 | 0.70 | 0.41 | 0.16 | 0.10 |
| *Cordia alliodora* | 326 | 0.64 | 0.27 | 0.19 | 0.08 |
| *Jacaranda copaia* | 1,363 | 0.54 | 0.17 | 0.08 | 0.03 |
| *Zanthoxylum ekmanii* | 636 | 0.51 | 0.08 | 0.07 | 0.01 |
| *Quararibea stenophylla* | 798 | 0.30 | 0.18 | 0.03 | 0.02 |
| other species | 5,590 | 0.39 | 0.32 | 0.025 | 0.021 |
| all species | 14,489 | 0.56 | 0.39 | 0.048 | 0.033 |

**Interactive per-crown viewer.** `make_crown_timeseries_html.py` writes one
self-contained page (about 22 MB, with plotly.js inlined so it opens offline):

```bash
python scripts/make_crown_timeseries_html.py \
  /Volumes/Earth03/flower/202610_temporal_apply/crown_timeseries_viewer.html
```

- **The map** is the 2022-09-29 crown map, and a crown is selected by
  clicking it. It colors crowns by one of:
  - the selected species;
  - the drone event probability at a flight;
  - the Planet `max_score` or `pos_frac` in a scene.

  The ◀ ▶ buttons (or the arrow keys) step through flights or scenes.
- **The crown panel** plots, for the selected crown:
  - the drone `p_flowering` and `p_deciduous`, and the event probability
    1 − (1 − p_f)(1 − p_d), at every flight from 2018 to 2026;
  - the Planet `max_score` at every scene, with `pos_frac` available from
    the legend.

  Gray points are outside the 30-day envelope, and open circles are scenes
  that were not coregistered. Hovering over a point gives its clear fraction
  and its distances to the nearest drone flight and training chip. Clicking a
  point moves the map to that date.
- **The manual-label strip** (between the two panels) shows the labels made
  by eye on the drone images at the flights they were made on: flowering
  yes (filled orange), maybe (open orange) or no (small gray), and leafless
  (green, leafing below 50 %) or in leaf (small gray). Hovering gives the
  label, its source and the drone probability on that flight.
  - Vicente's labels (`vicente_20260618_labels.csv`, `--labels`) are reduced
    to one per crown-date by majority vote and joined to the crown tag through
    the dated crown map; crowns that share a tag are left out. They cover the
    phantom flights (2018 to 2024-03-18).
  - Paulino's unverified labels (`latest_paulino_label.gpkg`,
    `--paulino-labels`) fill crown-dates Vicente did not label, including
    mavic flights, and are drawn as diamonds.
  - In all, 80,012 labeled crown-dates on 2,188 of the 2,227 crowns (1,832
    from Paulino).
  - The info line counts how many manual flowering and leafless dates the
    drone classifier found, its false alarms, and how many manual events had
    a Planet event in a clear scene within 10 days. It also says how many of
    the crown's labels were used to train the drone classifier, where
    agreement is expected.
  - Two map colorings use the labels: *Manual label on date*, and *Drone vs
    manual label on date* (agree, drone only, manual only). *Only crowns with
    manual labels* restricts the crown list.
- **The species panel** repeats the species shares of
  `crown_species_timeseries.png` for the selected crown's species.
- **Filtering.** A minimum Planet clear fraction (default 0.5) filters both
  panels and the map. The page includes only crown-scenes at least 10 % clear
  (`--store-min-clear`).
- **The URL** keeps the selected tag (`#<tag>`), so a crown can be linked
  directly.
- **Scenes with no detections.** The 108 scenes in which the model made no
  detection at any score (`n_detections` = 0 in `scene_summary.csv`) plot as 0
  for every crown, so both panels hide them unless *Show Planet scenes with no
  detections* is checked. The map and the info line still count them.

**Image layers (served viewer).** `serve_crown_timeseries.py` serves the same
page from a local Flask server, with image layers under the crown map:

```bash
python scripts/crown_viewer_imagery.py prerender --jobs 3   # once, about 2 h
python scripts/serve_crown_timeseries.py                    # http://127.0.0.1:8050
```

- **Drone flight.** The orthomosaic of the current flight. Phantom uses the
  local alignment that `crown_classifications.nc4` was built from, and mavic
  uses `globus/RGB`. Colors are the classifier's (mavic is scaled with
  `config/crown_classification_mavic.yml`).
  - The mosaics have no overviews, and reading one takes 20 s to 2 min, so a
    0.25 m overview of each of the 200 flights is cached as WebP (about 4 MB
    each) in `/Volumes/Earth03/flower/crown_viewer_cache/drone/`. `prerender`
    fills the cache, and a flight that is missing is rendered on first view.
  - Zoomed in past the overview's resolution, the server reads a near-native
    crop of the visible window.
- **Planet scene.** The current scene, from the `planet_rel` file in
  `coreg_nearest_drone.json` under `--planet-dir`, with a per-band 2/98 %
  stretch over clear pixels. Coregistered scenes are translated by −shift into
  crown-map geometry, as `pred_coreg.tif` is; the others are shown in raw
  Planet geometry.
- **Overlays.** *Detection scores* is pred band 2 (the highest instance score
  per pixel, orange, more opaque at higher score), and *cloud mask* tints
  pixels that are not clear (pred band 3) blue. Both are taken from the pred
  raster in the same geometry as the scene.
- **Navigation.** Scroll to zoom the map, drag to pan, and double-click (or
  *Reset view*) to see the whole plot. *Zoom to crown* frames the selected
  crown, and *Crown fill* sets the fill opacity (0 shows outlines only). The
  images follow the map date. Under *Highlight species*, ◀ ▶ step through the
  image layer's flights or scenes.

**What the comparison shows.**
- **Large deciduous and mass-flowering canopy species track the drone
  closely.** *Dipteryx*, *Hura*, *Ceiba* and *Cavanillesia* reach precision
  0.7–0.9 and recall 0.6–0.7, and their Planet shares follow the drone's
  dry-season peaks year by year.
- **Planet under-calls everywhere** (3.3 % against 4.8 %), most of all for
  *Zanthoxylum*, *Jacaranda*, *Cordia* and *Quararibea*. Their events are
  likely smaller in area or lower in contrast at 3 m.
- ***Zanthoxylum's* September–October drone peak is missed entirely.** This
  matches the wet-season weakness in the temporal CV.
- Before 2021 and after 2026-01, almost every Planet scene is outside the
  envelope (gray in the time series). There the Planet shares still rise
  with the drone in season, but they are not validated.

### Calibrated apply run against the drone labels

The same comparison was run on the calibrated apply output (2026-10-25).
Its viewer is in the same directory:

```bash
python scripts/plot_crown_species_comparison.py \
  /Volumes/Earth03/flower/202610_temporal_apply_cal/crown_species \
  --apply-dir /Volumes/Earth03/flower/202610_temporal_apply_cal
python scripts/make_crown_timeseries_html.py \
  /Volumes/Earth03/flower/202610_temporal_apply_cal/crown_timeseries_viewer.html \
  --apply-dir /Volumes/Earth03/flower/202610_temporal_apply_cal
python scripts/serve_crown_timeseries.py \
  --apply-dir /Volumes/Earth03/flower/202610_temporal_apply_cal \
  --planet-dir /Volumes/Earth03/flower/planet_clipped_calfill/4band \
  --coreg-json /Volumes/Earth03/flower/202610_temporal_apply/coreg_nearest_drone.json
python scripts/compare_crown_agreement.py \
  /Volumes/Earth03/flower/202610_temporal_apply_cal/crown_agreement_toa_vs_cal
```

`compare_crown_agreement.py` scores both runs on the same crown-scenes. A
crown-scene enters only if it passes the filters in both runs, which drops the
6 Dove Classic scenes. A few tags are shared by several polygons, so crowns
are paired polygon by polygon. Scenes 3 to 7 days from their coregistered
flight form two strata, in the 30-day envelope and outside it. The script
writes `crown_agreement_toa_vs_cal.{csv,png,pdf}` and `_rules.csv`, and
prints the breakdowns below. The bootstrap intervals resample scenes
(2,000 draws).

| Stratum | Scenes | Drone events | Precision, TOA → cal | Recall, TOA → cal | 95 % interval, Δ precision | Δ recall |
|---|---|---|---|---|---|---|
| In envelope | 202 | 14,478 | 0.561 → 0.542 | 0.392 → 0.368 | −0.033 to −0.005 | −0.046 to 0.000 |
| — own MODIS fit | 148 | 12,199 | 0.562 → 0.552 | 0.409 → 0.398 | −0.024 to +0.002 | −0.031 to +0.012 |
| — borrowed offset | 54 | 2,279 | 0.553 → 0.459 | 0.299 → 0.209 | −0.159 to −0.030 | −0.160 to −0.003 |
| Outside envelope | 48 | 2,228 | 0.489 → 0.436 | 0.349 → 0.342 | −0.096 to −0.014 | −0.042 to +0.028 |
| — own MODIS fit | 33 | 1,842 | 0.502 → 0.466 | 0.403 → 0.385 | −0.081 to +0.007 | −0.054 to +0.019 |
| — borrowed offset | 15 | 386 | 0.319 → 0.237 | 0.093 → 0.140 | −0.209 to +0.020 | −0.040 to +0.126 |

The in-envelope TOA row is the [table above](#crown-level-comparison-with-the-drone-classifications)
restricted to the shared scenes. The 18 flights outside the envelope are
mostly in 2020 (26 scenes) and 2022 (16).

- **On scenes with their own MODIS fit, the two models agree with the drone
  equally well.** The differences are about 0.01 and within noise.
- **The loss comes from scenes that borrow an offset.** Precision drops by
  about 0.09 and recall by 0.09 in the envelope. A borrowed offset removes
  the sensor and seasonal bias but not that day's atmosphere
  ([planet_radiometric_calibration.md](planet_radiometric_calibration.md),
  caveat 11). The fixed stretch passes that residual on to the model, whereas
  the TOA per-image stretch absorbs it.
- **Calibration does not help outside the envelope either.** This was the
  case the temporal CV could not test. Precision falls (0.489 → 0.436) and
  recall is flat, and the 2020 scenes account for most of the drop
  (precision 0.488 → 0.415).
- **The two models disagree on few calls.** Their calls differ on 3.0 % of
  in-envelope crown-scenes (Cohen's κ 0.53). Planet calls 3.3 % and 3.2 % of
  crown-scenes events, against 4.8 % for the drone. By species, the largest
  in-envelope drops are *Zanthoxylum* precision (0.51 → 0.43) and
  *Cavanillesia* and *Tabebuia* recall (0.61 → 0.55, 0.41 → 0.35). *Ceiba*
  recall rises (0.59 → 0.65).
- **The Planet rule still holds.** For the calibrated run, `pos_frac ≥ 0.25`
  gives precision 0.54 and recall 0.37, and `max_score ≥ 0.5` gives
  0.33 / 0.40. AUROC is 0.69 for `pos_frac` and 0.76 for `max_score`, as for
  TOA (0.70, 0.75).

So the TOA apply output stays the reference. Calibration could only help if
offsets were fitted for more scenes, or if borrowed-offset scenes fell back
to a per-image stretch.

### Offset-jitter apply run against the drone labels

The calibrated model trained with offset augmentation
([below](#offset-augmentation-2026-10-28)) was applied to the same 792
scenes on 2026-10-29. It used the same calibrated inputs and TOA
coregistration as the calibrated run. The final model is
`config/temporal_cv_20261012_cal_offjit1.sh` trained on all 142 chips for
17 epochs, the epoch its CV selected. The TOA and calibrated final models
use epoch 12.

```bash
F=/Volumes/Earth03/flower
A=$F/202610_temporal_apply_cal_offjit1
python scripts/plot_crown_species_comparison.py $A/crown_species --apply-dir $A
python scripts/make_crown_timeseries_html.py $A/crown_timeseries_viewer.html --apply-dir $A
python scripts/compare_crown_agreement.py $A/crown_agreement_toa_vs_offjit1 \
  --toa-dir $F/202610_temporal_apply --cal-dir $A \
  --cal-label 'MODIS-calibrated, offset jitter 1' --cal-color '#8a5bd6'
python scripts/compare_crown_agreement.py $A/crown_agreement_cal_vs_offjit1 \
  --toa-dir $F/202610_temporal_apply_cal --cal-dir $A \
  --toa-label 'MODIS-calibrated, fixed stretch' --toa-color '#1baf7a' \
  --cal-label 'MODIS-calibrated, offset jitter 1' --cal-color '#8a5bd6'
```

The pairing and strata are as above. All three runs share the same
crown-scenes, so the TOA and calibrated values reproduce the table above.
The intervals are scene-bootstrap 95 % intervals of jitter minus the other
run.

| Stratum | Scenes | Precision / recall: TOA, cal, jitter | Δ precision vs TOA | Δ recall vs TOA | Δ precision vs cal | Δ recall vs cal |
|---|---|---|---|---|---|---|
| In envelope | 202 | 0.561 / 0.392, 0.542 / 0.368, 0.599 / 0.314 | +0.021 to +0.054 | −0.098 to −0.054 | +0.042 to +0.071 | −0.062 to −0.044 |
| — own MODIS fit | 148 | 0.562 / 0.409, 0.552 / 0.398, 0.614 / 0.335 | +0.036 to +0.068 | −0.093 to −0.050 | +0.047 to +0.078 | −0.071 to −0.053 |
| — borrowed offset | 54 | 0.553 / 0.299, 0.459 / 0.209, 0.493 / 0.202 | −0.124 to 0.000 | −0.160 to −0.015 | −0.001 to +0.066 | −0.032 to +0.016 |
| Outside envelope | 48 | 0.489 / 0.349, 0.436 / 0.342, 0.538 / 0.316 | +0.009 to +0.086 | −0.064 to −0.002 | +0.073 to +0.132 | −0.048 to −0.006 |
| — own MODIS fit | 33 | 0.502 / 0.403, 0.466 / 0.385, 0.576 / 0.353 | +0.033 to +0.109 | −0.078 to −0.020 | +0.077 to +0.143 | −0.054 to −0.009 |
| — borrowed offset | 15 | 0.319 / 0.093, 0.237 / 0.140, 0.298 / 0.137 | −0.191 to +0.074 | −0.030 to +0.110 | +0.002 to +0.099 | −0.045 to +0.026 |

A fixed `pos_frac` cutoff compares the runs at different operating points.
The table below therefore also gives threshold-free measures from
`_rules.csv`:
- the average precision of each crown score against the drone label;
- the highest recall any `pos_frac` rule can reach (`pos_frac > 0`).

The chance level of average precision is the drone event share, 0.048 in
the envelope and 0.033 outside it.

| Stratum | AP of `pos_frac`: TOA / cal / jitter | AP of `max_score` | Highest `pos_frac` recall |
|---|---|---|---|
| In envelope | 0.306 / 0.292 / 0.268 | 0.251 / 0.229 / 0.227 | 0.424 / 0.403 / 0.346 |
| — own MODIS fit | 0.319 / 0.316 / 0.290 | 0.262 / 0.246 / 0.241 | 0.442 / 0.433 / 0.367 |
| — borrowed offset | 0.234 / 0.161 / 0.156 | 0.193 / 0.141 / 0.155 | 0.330 / 0.244 / 0.229 |
| Outside envelope | 0.240 / 0.229 / 0.235 | 0.207 / 0.188 / 0.199 | 0.366 / 0.361 / 0.335 |
| — own MODIS fit | 0.277 / 0.265 / 0.271 | 0.236 / 0.207 / 0.220 | 0.421 / 0.403 / 0.368 |
| — borrowed offset | 0.070 / 0.080 / 0.088 | 0.067 / 0.094 / 0.102 | 0.101 / 0.158 / 0.179 |

Mean detections per scene, from `scene_summary.csv` over the same scenes,
given as all detections (score ≥ 0.05) / those scoring 0.5 or more:

| Stratum | TOA | Calibrated | Offset jitter |
|---|---|---|---|
| In envelope, own fit | 190 / 66 | 181 / 64 | 135 / 46 |
| In envelope, borrowed | 92 / 25 | 106 / 24 | 190 / 18 |
| Outside envelope, own fit | 172 / 52 | 173 / 55 | 128 / 37 |
| Outside envelope, borrowed | 45 / 9 | 109 / 19 | 142 / 15 |

- **Offset jitter does not fix the borrowed-offset loss.**
  - On the 54 in-envelope borrowed-offset scenes, precision and recall are
    0.493 / 0.202, against 0.459 / 0.209 for the calibrated run. Both
    intervals against the calibrated run cover zero. TOA stays well ahead,
    at 0.553 / 0.299.
  - The average precision of `pos_frac` is 0.156, against 0.161 calibrated
    and 0.234 TOA. Only the `max_score` ranking gains a little (0.155
    against 0.141), still short of TOA's 0.193.
- **Its higher precision comes from making fewer calls.**
  - It calls 2.5 % of in-envelope crown-scenes an event, against 3.3 % for
    TOA and 4.8 % for the drone. So precision rises (0.599) and recall falls
    (0.314).
  - The model is less confident overall. On own-fit scenes, its detections
    scoring 0.5 or more drop by about 30 %.
  - On borrowed scenes it nearly doubles its detections, but fewer of them
    score 0.5 or more. This is the CV's −1 SD pattern: many extra
    low-scoring detections.
  - `pos_frac` counts only detections scoring 0.5 or more. So no `pos_frac`
    cutoff reaches TOA's recall: the most it can reach in the envelope is
    0.346, against 0.392 for TOA at the standard rule.
- **Its ranking is worse, not just shifted.**
  - In the envelope, the average precision of `pos_frac` is 0.268, against
    0.292 calibrated and 0.306 TOA. On own-fit scenes it is 0.290, against
    0.316 and 0.319.
  - So the precision gain at `pos_frac ≥ 0.25` is a move along a lower
    curve. This is the same lesson as
    [matched detection counts](#comparing-runs-at-matched-detection-counts)
    in the CV.
- **Outside the envelope, it is level with TOA.**
  - The average precision of `pos_frac` is 0.235, against 0.240 TOA and
    0.229 calibrated.
  - It recovers the precision that calibration lost (0.538, against 0.436),
    at lower recall.
  - The 15 borrowed-offset scenes there rank better under both calibrated
    models than under TOA. They hold only 386 drone events.
- **The calls differ little between runs.** Against TOA, they differ on
  2.7 % of in-envelope crown-scenes (κ 0.53). Against the calibrated run,
  2.5 % (κ 0.55). The largest in-envelope recall drops against TOA are in
  *Cavanillesia* (0.611 → 0.487), *Hura* (0.595 → 0.461) and *Tabebuia*
  (0.407 → 0.291).
- **The CV gain does not carry over.** In the CV this model had the best
  `map_50`, the best recall at matched detection counts, and a borrowed-chip
  recall of 0.41. The apply comparison differs in three ways:
  - It scores crowns, not instance masks.
  - It has 54 borrowed-offset scenes, not 12 chips.
  - Its final model is trained on every chip for 17 epochs, against 12 for
    the other two.

  The `max_score` ranking uses every detection, and it shows no gain in the
  envelope either (0.227, against 0.229). So the 0.5 cutoff alone does not
  explain the gap. Nor does the epoch mismatch, probably: in the CV, this
  run's `map_50` is 0.355 at epoch 12 and 0.361 at epoch 17. A `final_e12`
  run would settle it, but has not been done.

So the TOA apply output stays the reference, and offset augmentation as
trained here is not adopted. The remaining option for the borrowed-offset
scenes is the one above: give them a per-image stretch.

## Why calibration did not help

Candidate explanations for the null temporal-CV result, tested cheapest first:

| | Explanation | Test |
|---|---|---|
| H1 | The training augmentation already covers the radiometric variation. Every run applies `ColorJitter(brightness=0.2, contrast=0.2)` to the RGB channels, hard-coded on. There are no flips or rotations, copy-paste is off, and the input is RGB only. | Jitter ablation |
| H2 | Too few scenes are calibrated directly (39 % of date-satellite groups) | CV split by offset source |
| H3 | The architecture is the limit | DINOv3 satellite backbone |
| H4 | The model uses within-chip contrast, which a per-scene linear correction leaves unchanged | Test-time offset sensitivity |
| H5 | Calibration removes little of the input variation. What remains is seasonal canopy change, PS2 color casts, local haze, and sun and view geometry. | Per-chip skill drivers |
| H6 | Skill comes partly from the persistence of the same trees' state on nearby dates | Persistence baseline from the drone labels |
| H7 | Label noise caps both runs equally | Per-chip skill by label source and grade |
| H8 | Training run-to-run variance is unmeasured; each arm was run once with no seed | Chip bootstrap; repeat run |
| H9 | The calibrated chips (from the SR product) are shifted or blurred relative to the TOA chips the labels were coregistered to | Chip-pair shift and sharpness |
| H10 | ImageNet normalization and hyperparameters were set on TOA inputs | Conditional retrain |

Where they stand (2026-10-29; details in the subsections below):

- **Supported: H4, H6.** The TOA model is nearly blind to scene-level
  offsets (H4). Much of its skill is memory of the same crowns (H6).
- **Measured: H8.** Every arm now has two seeds. They differ by up to 0.022
  in pooled `map_50` and IoU at a single epoch. Calibration's `map_50` change
  is inside that spread. Its IoU and precision gain at equal epochs is mostly
  a by-product of emitting fewer detections. At matched detection counts,
  calibrated and TOA runs agree to within 0.003 in precision and recall, and
  to +0.005 in IoU ([below](#comparing-runs-at-matched-detection-counts)).
- **Partly supported: H1, H2, H5.**
  - H1: jitter helps both arms. It helps TOA slightly more, by about one seed
    spread, so the first seed's clear difference was mostly noise.
  - H2: borrowed-offset chips lose skill. The calibrated model loses about
    17 times as much pooled IoU from an offset error as the TOA model, so any
    offset left after calibration costs it skill directly.
  - H5, H7: skill follows crown contrast and label content, not the scene's
    radiometric state.
- **Not supported: H3, H9.** A frozen DINOv3 backbone is far behind in
  `map_50`, and satellite pretraining does worse than web pretraining. The
  calibrated chips match the TOA chips geometrically.
- **Untested: H10.**
- **Offset augmentation helps.** Training the calibrated model with random
  offsets of about the size of calibration error (`--offset-jitter 1`) gives
  the highest pooled `map_50` of any run at every epoch from 8 on. It also
  gives the best recall at matched detection counts, and it cuts the `map_50`
  loss from a 1 SD test-time offset by a factor of 4–6
  ([below](#offset-augmentation-2026-10-28)).
  - That gain does not carry over to the drone labels (2026-10-29).
  - Applied to the 792 scenes, it makes fewer, more precise calls, but it
    ranks crowns worse than both TOA and the calibrated model.
  - It does not recover the borrowed-offset scenes.
  - TOA stays the reference
    ([apply run](#offset-jitter-apply-run-against-the-drone-labels)).

### CV split by offset source, with a chip bootstrap (H2, H8)

`compare_temporal_cv.py --windows ... --chip-meta` pools the per-window counts
of each run (`temporal_cv_windows.csv`) at epoch 12 over strata of chips. It
also gives a paired chip-bootstrap 95 % interval (2,000 resamples) of
calibrated minus TOA. The interval covers chip sampling only, not training
variance. mAP cannot be pooled from window counts, so the strata report IoU and
crown precision and recall only. The pooled and per-bin values reproduce
`temporal_cv.json` exactly.

```bash
python scripts/compare_temporal_cv.py \
  --run toa=/Volumes/Earth03/flower/202610_temporal/temporal_cv.json \
  --run cal=/Volumes/Earth03/flower/202610_temporal_cal/temporal_cv.json \
  --windows toa=/Volumes/Earth03/flower/202610_temporal/temporal_cv_windows.csv \
  --windows cal=/Volumes/Earth03/flower/202610_temporal_cal/temporal_cv_windows.csv \
  --chip-meta /Volumes/Earth03/flower/20261012_full_label_extended2_mkl_x4_coreg_4band_cal_curated/chips.csv
```

| Chips | n | IoU, TOA → cal | Δ IoU 95 % | Precision, TOA → cal | Δ precision 95 % | Recall, TOA → cal | Δ recall 95 % |
|---|---|---|---|---|---|---|---|
| All | 142 | 0.352 → 0.361 | +0.002 to +0.018 | 0.242 → 0.263 | +0.010 to +0.031 | 0.477 → 0.462 | −0.031 to −0.000 |
| Own MODIS fit | 130 | 0.356 → 0.368 | +0.004 to +0.020 | 0.245 → 0.269 | +0.015 to +0.035 | 0.484 → 0.471 | −0.028 to +0.004 |
| Borrowed, same instrument | 10 | 0.266 → 0.253 | −0.033 to +0.010 | 0.189 → 0.157 | −0.065 to +0.008 | 0.370 → 0.302 | −0.109 to −0.032 |
| Borrowed, same satellite | 2 | 0.324 → 0.276 | −0.056 to −0.014 | 0.241 → 0.159 | −0.119 to −0.021 | 0.369 → 0.282 | −0.232 to +0.085 |
| 0–3 d | 7 | 0.416 → 0.410 | −0.029 to +0.016 | 0.305 → 0.320 | −0.018 to +0.042 | 0.600 → 0.614 | −0.009 to +0.035 |
| 4–7 d | 27 | 0.419 → 0.419 | −0.015 to +0.011 | 0.298 → 0.318 | −0.002 to +0.038 | 0.549 → 0.516 | −0.052 to −0.014 |
| 8–14 d | 51 | 0.384 → 0.391 | −0.005 to +0.022 | 0.278 → 0.289 | −0.005 to +0.027 | 0.496 → 0.494 | −0.030 to +0.031 |
| 15–30 d | 35 | 0.271 → 0.292 | +0.004 to +0.039 | 0.185 → 0.205 | −0.005 to +0.049 | 0.386 → 0.356 | −0.061 to +0.003 |
| >30 d | 22 | 0.217 → 0.226 | −0.004 to +0.020 | 0.124 → 0.147 | +0.010 to +0.037 | 0.347 → 0.327 | −0.034 to −0.008 |

- **On chips with their own fit, calibration gives a small gain that chip
  sampling resolves.** IoU rises by 0.012 and precision by 0.024, and recall
  falls by 0.013 (not resolved). It is the same precision-for-recall trade as in
  the pooled numbers.
- **The 12 borrowed-offset chips go the other way.** Recall falls by 0.07–0.09,
  as on the borrowed scenes in the drone comparison. They are 8 % of the chips,
  and they pull the pooled gain down to +0.009 IoU.
- So coverage (H2) does matter, but full coverage would add only about 0.003 to
  the pooled IoU gain. The own-fit gain is small either way.
- **The chip bootstrap understates the uncertainty.** A TOA repeat with another
  seed ([below](#augmentation-ablation-and-repeat-run-h1-h8)) differs from the
  first TOA run by −0.022 pooled IoU at epoch 12. Its bootstrap interval
  (−0.028 to −0.017) excludes zero, although the two runs differ only in
  training randomness. So an interval that excludes zero here does not, on its
  own, show a real effect. Calibration's IoU gain is positive at every epoch
  from 5 on (+0.009 to +0.026). The seed spread at those epochs is 0.003–0.006,
  except 0.022 at epoch 12. That makes the gain probably real but small.
- **Most of that gain is fewer detections (2026-10-28).** At epoch 12, the
  calibrated run emits 17,762 detections and the TOA run 19,930. IoU and
  precision rise as a run emits fewer
  ([below](#comparing-runs-at-matched-detection-counts)). Compared at the same
  detection count and averaged over two seeds per arm, calibration changes
  precision and recall by at most 0.003, and IoU by about +0.005.

### Persistence baseline (H6)

`persistence_baseline.py` uses no imagery. It predicts one drone flight's crown
events from another flight's labels, with the labeling rule and the 64 px crown
minimum of `plot_crown_species_comparison.py` (2,000 crowns, 200 flights). It
runs in about a minute on the Mac:

```bash
python scripts/persistence_baseline.py --folds config/temporal_folds_20261012.csv \
  --cv-json /Volumes/Earth03/flower/202610_temporal/temporal_cv.json
```

The CV analog predicts each chip's flight from the flight of the
nearest-dated chip in the other folds, which is the training data that fold's
model saw. "Area Jaccard" weights crowns by their area (crown pixels that are
events on both dates over those that are events on either), as an
approximation of the CV's binary IoU.

| Days to nearest training chip | Chips | Persistence precision | Persistence recall | Persistence area Jaccard | CV IoU, TOA e12 |
|---|---|---|---|---|---|
| 0–3 | 7 | 0.804 | 0.810 | 0.740 | 0.416 |
| 4–7 | 27 | 0.791 | 0.785 | 0.686 | 0.419 |
| 8–14 | 51 | 0.667 | 0.699 | 0.597 | 0.384 |
| 15–30 | 35 | 0.479 | 0.487 | 0.376 | 0.271 |
| >30 | 22 | 0.274 | 0.232 | 0.161 | 0.217 |
| Pooled | 142 | 0.644 | 0.650 | 0.539 | 0.352 |

Over all flight pairs up to 60 days apart, persistence falls in the same way:
area Jaccard is 0.65 at 4–7 d, 0.54 at 8–14 d, 0.39 at 15–30 d and 0.25 at
31–60 d.

- **A crown's state on the nearest training date predicts its state on the
  held-out date better than the model does,** out to 30 days. The comparison
  flatters persistence. It is scored on drone crowns with exact geometry, while
  the CV is scored on 3 m Planet pixels with coregistration error. So
  persistence is an upper bound on what remembering the same crowns could give,
  not a like-for-like competitor.
- **The CV's decline with distance has the same shape as persistence.** A model
  that reads events from the image alone would have no reason to lose skill
  with distance from the training dates, apart from seasonal shift. So part of
  the temporal-CV skill is probably the model recognizing the same crowns and
  their recent state (H6). Beyond 30 days, the model beats persistence (0.217
  vs 0.161), so it does read some events from the imagery.
- **The spatial benchmark points the same way.** On new ground at seen dates,
  the TOA model peaks at IoU 0.293. On seen ground at new dates, the temporal
  CV pooled IoU is 0.352 (0.42 within a week). The test chips and label sources
  differ, so this is indicative only.
- Skill that comes from memory of the same crowns does not depend on input
  radiometry, which helps explain why calibration changes the temporal CV so
  little. The temporal CV therefore overstates skill on dates far from any
  flight. A crown-level CV score (model calls per crown, as in the drone
  comparison) would allow a like-for-like comparison with persistence.

### What drives per-chip skill (H5, H7)

`temporal_cv_chip_drivers.py` joins the per-chip IoU of both runs at epoch 12 to
properties of each chip and scene. It reports Spearman correlations, raw and
partial on days to the nearest training chip, and IoU pooled by group. The
persistence column comes from `persistence_baseline.py --out-prefix P`:

```bash
python scripts/persistence_baseline.py --folds config/temporal_folds_20261012.csv --out-prefix P
python scripts/temporal_cv_chip_drivers.py \
  --windows toa=/Volumes/Earth03/flower/202610_temporal/temporal_cv_windows.csv \
  --windows cal=/Volumes/Earth03/flower/202610_temporal_cal/temporal_cv_windows.csv \
  --persistence P_cv.csv
```

With 142 chips, |ρ| above about 0.17 is significant at 5 %.

| Property | ρ with TOA IoU | partial | ρ with cal − TOA | partial |
|---|---|---|---|---|
| Days to nearest training chip | −0.66 | | +0.12 | |
| Persistence area Jaccard | +0.64 | +0.12 | −0.09 | +0.03 |
| Labeled crowns per chip | +0.62 | +0.48 | −0.02 | +0.04 |
| Crown contrast-to-noise, TOA red input | +0.52 | +0.46 | −0.10 | −0.07 |
| Day of year | −0.42 | −0.18 | +0.14 | +0.09 |
| Clear fraction | +0.28 | +0.25 | −0.01 | +0.01 |
| Sun elevation | −0.25 | −0.14 | +0.16 | +0.14 |
| TOA red input median (haze) | −0.13 | −0.06 | +0.08 | +0.06 |
| Scene calibration offset, mean abs RGB | −0.05 | −0.03 | +0.16 | +0.15 |
| Saturated share, fixed stretch | +0.07 | −0.01 | +0.05 | +0.06 |
| View angle | −0.09 | −0.13 | −0.08 | −0.08 |
| Coregistration shift | −0.07 | +0.05 | +0.05 | +0.04 |

| Group | Chips | IoU TOA | IoU cal |
|---|---|---|---|
| Dry season (Jan–Apr) | 101 | 0.385 | 0.391 |
| Wet season (May–Dec) | 41 | 0.202 | 0.211 |
| PSB.SD | 133 | 0.357 | 0.368 |
| PS2 | 7 | 0.214 | 0.216 |
| phantom labels | 72 | 0.372 | 0.377 |
| mavic labels | 70 | 0.325 | 0.339 |

- **The scene's radiometric state does not predict TOA skill.** Haze (TOA input
  level), the size of the calibration correction, and saturation all have
  |ρ| ≤ 0.13 with TOA IoU. If radiometric differences between scenes were
  limiting the TOA model, its worst chips would be the hazy or strongly
  corrected ones. They are not, so there was little for calibration to fix.
- **Skill follows the crowns' contrast in the image and the label content.**
  Crown contrast-to-noise (ρ +0.46 after removing distance) and the number of
  labeled crowns (+0.48) are the strongest predictors after distance and
  persistence. Contrast-to-noise is unchanged by a per-scene linear correction
  (H4). Chips with few events score low IoU partly because IoU is unstable with
  small denominators.
- **The calibration gain is only weakly patterned.** It is a little larger
  where the correction was larger (ρ +0.16) and where the sun is higher
  (+0.16), both at the edge of significance. It is about the same in both
  seasons (+0.006 dry, +0.009 wet), so calibration does not fix the
  wet-season weakness.

### Calibrated vs TOA chip geometry (H9)

The calibrated chips are SR-product clips resampled onto the TOA chip grids,
while the labels were coregistered on TOA. `compare_chip_sets.py` checks each
pair for a shift, extra blur and per-band agreement over valid, OCM-clear pixels
(`results/planet_calibration/chip_sets_toa_vs_cal.csv`, about 5 min on the Mac):

```bash
python scripts/compare_chip_sets.py \
  /Volumes/Earth03/flower/20261012_full_label_extended2_mkl_x4_coreg_4band_stretch_stats_curated \
  /Volumes/Earth03/flower/20261012_full_label_extended2_mkl_x4_coreg_4band_cal_curated \
  /Volumes/Earth03/flower/results/planet_calibration/chip_sets_toa_vs_cal.csv
```

The shift is an integer phase-correlation start refined by masked
Lucas–Kanade. Plain phase correlation underestimated a known shift: on the
`--self-test 1.6` check (1.2 m per axis), it returned 1.05 m. The cause is that
nodata and cloud pixels sit at the same place in both copies. The refined
estimate recovers 1.200 m on every chip.

**There is no geometric confound.** The median red-band shift is 0.005 m
(90th percentile 0.25 m, maximum 0.51 m, below one 0.75 m chip pixel and a
sixth of a Planet pixel). The mean shift is 0.01 m in each axis. The sharpness
ratio (Tenengrad over variance, calibrated over TOA) is 0.99–1.03 (10th–90th
percentile; full range 0.95–1.11). Per-band correlation is at least 0.976
(blue) and 0.989 (green, red, NIR) on every chip. The calibrated chips differ
from the TOA chips only radiometrically.

### Test-time offset sensitivity (H4, H1)

`radiometric_sensitivity.py` re-scores each fold's epoch-12 checkpoint on its
held-out chips with an offset added to the raw chip before the model's own
stretch. The offset is k times the across-scene SD of the fitted
Planet–MODIS offsets (blue / green / red 0.0158 / 0.0149 / 0.0158 in
reflectance), with the same sign in every band, as haze would add. This is the
size of the scene-to-scene error that calibration removes. The TOA chips store
radiance counts, so each band's offset is converted per chip with the slope of
the TOA band against the calibrated copy over clear pixels.

The run took about 2 h on the Mac CPU. MPS hit GPU command-buffer errors and a
float64 failure, so use `--device cpu` there; CUDA is much faster.

```bash
python scripts/radiometric_sensitivity.py \
  --chip-dir /Volumes/Earth03/flower/20261012_full_label_extended2_mkl_x4_coreg_4band_stretch_stats_curated \
  --cal-chip-dir /Volumes/Earth03/flower/20261012_full_label_extended2_mkl_x4_coreg_4band_cal_curated \
  --folds config/temporal_folds_20261012.csv \
  --run-template '/Volumes/Earth03/flower/202610_temporal/fold{fold}' \
  --units toa --device cpu --k=-1,0,1 \
  --out-csv /Volumes/Earth03/flower/202610_temporal/sensitivity_toa.csv
```

At k = 0 it reproduces `temporal_cv.json` (pooled IoU 0.3518, map_50 0.3544 vs
0.3541). The CSV of the first run was not kept. A re-run on 2026-10-27, written
to the path above, reproduced every pooled value below to four decimals.

| TOA model, offset | Pooled `map_50` | IoU | Precision | Recall |
|---|---|---|---|---|
| −1 SD | 0.3515 | 0.3512 | 0.252 | 0.474 |
| none | 0.3544 | 0.3518 | 0.242 | 0.478 |
| +1 SD | 0.3491 | 0.3447 | 0.233 | 0.475 |

**The TOA model hardly notices errors as large as those calibration removes.**
Offsets of ±1 SD cost at most 0.005 in pooled `map_50` and 0.007 in pooled
IoU. Within distance bins the largest IoU change is 0.012 (15–30 d, +1 SD). The per-image stretch and
the training jitter already make the model close to invariant to scene-level
offsets. So calibration could recover at most about this much, and the observed
gain on own-fit chips (+0.012 IoU) is of that order. This confirms H4, and H1
in its weak form. Whether jitter specifically is what buys the invariance is
the question for the ablation below.

**Calibrated model** (2026-10-27, gattaca2, CUDA). The calibrated folds'
checkpoints are only on gattaca2, so this run used them there. It adds the
same offsets in reflectance to the calibrated chips, ahead of the fixed
stretch:

```bash
python scripts/radiometric_sensitivity.py \
  --chip-dir /scratch/tree-monitoring/20261012_full_label_extended2_mkl_x4_coreg_4band_cal_curated \
  --folds config/temporal_folds_20261012.csv \
  --run-template '$HOME/Documents/tree-flowering/202610_temporal_cal/fold{fold}' \
  --units reflectance --device cuda --k -1,0,1 \
  --out-csv $HOME/Documents/tree-flowering/202610_temporal_cal/sensitivity_cal.csv
```

At k = 0 it reproduces `temporal_cv.json` (pooled map_50 0.346, IoU 0.361).
The output is `202610_temporal_cal/sensitivity_cal.csv` on Earth03. Both
models are plotted in `figs/planet_temporal/radiometric_sensitivity.png`:

```bash
F=/Volumes/Earth03/flower
python scripts/plot_radiometric_sensitivity.py \
  --run TOA=$F/202610_temporal/sensitivity_toa.csv \
  --run calibrated=$F/202610_temporal_cal/sensitivity_cal.csv \
  --plot figs/planet_temporal/radiometric_sensitivity.png
```

| Calibrated model, offset | Pooled `map_50` | IoU | Precision | Recall |
|---|---|---|---|---|
| −1 SD | 0.194 | 0.239 | 0.166 | 0.274 |
| none | 0.346 | 0.361 | 0.263 | 0.462 |
| +1 SD | 0.278 | 0.313 | 0.203 | 0.410 |

**Under the fixed stretch, an offset error goes straight into the model.** At
−1 SD the calibrated model loses 0.152 pooled `map_50` and 0.122 IoU. At +1 SD
it loses 0.068 and 0.048. That is 17 times the TOA model's largest IoU loss,
and 30 times its `map_50` loss. Every fold loses IoU at both signs, by 0.07
to 0.17 at −1 SD and 0.03 to 0.07 at +1 SD. So does every distance bin, by
0.03 to 0.14. The cause is where each input recipe puts the forest, and so
what the training ColorJitter (brightness ±20 %, multiplicative) can imitate.
These numbers come from 15 chips, every tenth of the set:

- **Fixed stretch.** The visible bands span only 0.041–0.046 in reflectance
  (`config/planet_fixed_stretch.yml`), so a 1 SD offset (0.015–0.016) is
  0.33–0.39 of the input range. Clear forest sits near 0.3 in stretched units,
  where ±20 % brightness moves it by only about ±0.06. Training never shows the
  model a shift of the size of an offset error.
- **TOA per-image stretch.** This stretch does not remove an offset. Its lower
  bound is the nodata 0, so it only divides each band by its 99.9th
  percentile. But TOA content sits high in the range (the 1st percentile of
  valid pixels is at 0.58–0.80), so ±20 % brightness moves it by about ±0.16.
  A 1 SD offset is 0.12–0.19 of the range (blue / green / red medians 0.12 /
  0.13 / 0.19, measured with the same per-chip TOA gain as the test). The
  jitter therefore already covers it.

The borrowed offsets have an RMSE of 0.013–0.015 in the visible bands
([planet_radiometric_calibration.md](planet_radiometric_calibration.md#sources-of-uncertainty),
item 11), which is about 1 SD. That fits the recall loss on the
borrowed-offset chips and scenes. Calibration thus trades the TOA model's
invariance for a dependence on the offset being right. Where the offset is
fit, that roughly breaks even. Where it is borrowed, it loses. The direct fix
is to keep the fixed stretch and add an additive offset of about 1 SD to the
calibrated chips in training (`--offset-jitter`, below), so that the model
sees errors of the size it meets. A per-image stretch on the calibrated chips
would not help, because it divides but does not subtract.

**Seven-point grid (2026-10-28).** `scripts/slurm/radiometric_sensitivity.sh`
re-ran both models on gattaca2 at k = −2, −1, −0.5, 0, 0.5, 1 and 2, with
`SENS_EPOCH=12`. The results are in `sensitivity_e12.csv` in
`202610_temporal/` and `202610_temporal_cal/` on Earth03. At k = −1, 0 and +1
they reproduce the two tables above to four decimals. The full grid is in the
table in [Offset augmentation](#offset-augmentation-2026-10-28).
- **The TOA model barely moves even at ±2 SD.** It loses 0.033 / 0.013 in
  `map_50` and 0.014 / 0.015 in IoU.
- **The calibrated model collapses.** Its `map_50` falls to 0.010 at −2 SD
  and 0.006 at +2 SD.
- **Its loss is asymmetric.** Half an SD costs it 0.017 `map_50` on the
  negative side and 0.016 on the positive side, but a full SD costs 0.152 and
  0.068.

### Augmentation ablation and repeat run (H1, H8)

`train_planet_image_maskrcnn.py --no-color-jitter` turns off the training
ColorJitter, and `--seed N` seeds Python, NumPy and torch. Both are stored in
`params`. Their defaults (jitter on, no seed) reproduce every earlier run.
There are three CV-only configs, which unset the apply settings so they cannot
overwrite the parent runs' output:

| Config | Run | Tests |
|---|---|---|
| `config/temporal_cv_20261012_nojit.sh` | TOA, no jitter | H1: if TOA drops clearly more than calibrated without jitter, jitter was standing in for calibration |
| `config/temporal_cv_20261012_cal_nojit.sh` | Calibrated, no jitter | H1 |
| `config/temporal_cv_20261012_seed1.sh` | TOA, `--seed 1` | H8: the run-to-run spread the other differences are judged against |

```bash
for C in nojit cal_nojit seed1; do
  source config/temporal_cv_20261012_$C.sh
  CV=$(sbatch --parsable -A tree-monitoring scripts/slurm/planet_temporal_cv.sh)
  sbatch -A tree-monitoring --dependency=afterok:$CV scripts/slurm/planet_temporal_eval.sh
done
```

The three runs finished on gattaca2 on 2026-10-27. Their `temporal_cv.json` and
`temporal_cv_windows.csv` are in `202610_temporal_{nojit,cal_nojit,seed1}/` on
Earth03. Each pair was compared with `compare_temporal_cv.py`, with `--run` and
`--windows` for both runs, `--chip-meta` and `--epoch 12`, for example:

```bash
F=/Volumes/Earth03/flower
python scripts/compare_temporal_cv.py \
  --run toa=$F/202610_temporal/temporal_cv.json \
  --run seed1=$F/202610_temporal_seed1/temporal_cv.json \
  --windows toa=$F/202610_temporal/temporal_cv_windows.csv \
  --windows seed1=$F/202610_temporal_seed1/temporal_cv_windows.csv \
  --chip-meta $F/20261012_full_label_extended2_mkl_x4_coreg_4band_cal_curated/chips.csv \
  --epoch 12
```

Seed-1 repeats of the other three arms finished on 2026-10-28:
`config/temporal_cv_20261012_{cal,nojit,cal_nojit}_seed1.sh`, with output in
`202610_temporal_{cal,nojit,cal_nojit}_seed1/` on Earth03. They were
submitted with the loop above, using `for C in cal_seed1 nojit_seed1
cal_nojit_seed1`. Every arm now has
two seeds. These repeats are in the tables below, but not in the figure.

The five first runs are plotted in `figs/planet_temporal/temporal_cv_jitter_seed.png`
(the same command with all five `--run`s, `--style toa=#2a78d6
--style seed1=#2a78d6:dotted --style nojit=#2a78d6:dashed --style cal=#1baf7a
--style cal_nojit=#1baf7a:dashed --plot ...`). Pooled held-out `map_50` by
epoch (the selection metric):

| Run | 3 | 5 | 8 | 12 | 17 | 25 | 40 | Peak |
|---|---|---|---|---|---|---|---|---|
| TOA | 0.269 | 0.303 | 0.335 | **0.354** | 0.337 | 0.340 | 0.336 | 0.354 (e12) |
| TOA, seed 1 | 0.283 | 0.309 | 0.333 | 0.332 | **0.354** | 0.342 | 0.328 | 0.354 (e17) |
| TOA, no jitter | 0.299 | 0.301 | **0.329** | 0.320 | 0.319 | 0.315 | 0.317 | 0.329 (e8) |
| TOA, no jitter, seed 1 | 0.279 | 0.308 | 0.328 | 0.318 | **0.330** | 0.326 | 0.312 | 0.330 (e17) |
| Calibrated | 0.308 | 0.330 | 0.340 | **0.346** | 0.344 | 0.335 | 0.336 | 0.346 (e12) |
| Calibrated, seed 1 | 0.297 | 0.326 | 0.333 | **0.353** | 0.340 | 0.338 | 0.331 | 0.353 (e12) |
| Calibrated, no jitter | 0.303 | 0.316 | 0.329 | 0.335 | **0.338** | 0.331 | 0.321 | 0.338 (e17) |
| Calibrated, no jitter, seed 1 | 0.307 | 0.313 | 0.328 | **0.331** | 0.320 | 0.321 | 0.313 | 0.331 (e12) |

Pooled IoU and crown recall:

| Run | IoU e12 | IoU e17 | IoU e40 | Recall e12 | Recall e17 | Recall e40 |
|---|---|---|---|---|---|---|
| TOA | 0.352 | 0.381 | 0.421 | 0.477 | 0.450 | 0.417 |
| TOA, seed 1 | 0.330 | 0.387 | 0.416 | 0.458 | 0.451 | 0.406 |
| TOA, no jitter | 0.349 | 0.388 | 0.410 | 0.432 | 0.419 | 0.382 |
| TOA, no jitter, seed 1 | 0.350 | 0.379 | 0.413 | 0.434 | 0.435 | 0.379 |
| Calibrated | 0.361 | 0.397 | 0.431 | 0.462 | 0.445 | 0.408 |
| Calibrated, seed 1 | 0.350 | 0.397 | 0.424 | 0.472 | 0.440 | 0.398 |
| Calibrated, no jitter | 0.373 | 0.404 | 0.419 | 0.448 | 0.428 | 0.380 |
| Calibrated, no jitter, seed 1 | 0.369 | 0.391 | 0.417 | 0.442 | 0.420 | 0.374 |

**Run-to-run spread (H8).** The two TOA seeds reach the same peak `map_50`
(0.354), but at different epochs. Epoch 12 happened to be a good checkpoint for
the first seed, so the two runs differ there by 0.022 in both `map_50` and IoU.
At the other epochs from 8 on they differ by 0.001–0.017 in `map_50` and
0.003–0.006 in IoU.
- **The chip bootstrap does not cover this.** Its interval for seed 1 minus
  TOA at epoch 12 is −0.028 to −0.017 in IoU, so it would call a pure seed
  change significant.
- **The calibrated seeds agree more closely.** From epoch 8 on they differ by
  0.003–0.007 in `map_50` and 0.000–0.011 in IoU. Both peak at epoch 12
  (0.346 and 0.353).
- **Calibration does not change `map_50`.** Averaged over the two seeds per
  arm, calibrated minus TOA is −0.005 to +0.006 from epoch 8 on.
- **At equal epochs, calibration raises IoU and precision.** Averaged over
  seeds, IoU rises by +0.009 to +0.023 and precision by +0.018 to +0.054, and
  19 of the 20 cross-seed pairs are positive. But the calibrated runs emit
  fewer detections at the same epoch. At matched detection counts, the gain
  shrinks to +0.005 IoU, and precision and recall differ by at most 0.003
  ([below](#comparing-runs-at-matched-detection-counts)).
- **The selected epoch is itself noisy.** The epoch-12 choice for the final
  model rests on a peak that a second TOA seed puts at epoch 17.

**Jitter ablation (H1).** With one seed, turning off ColorJitter cost the TOA
run more than the calibrated run: 0.024 against 0.009 in mean `map_50` from
epoch 12 on. The second seed does not repeat this.
- **With seed 1, the two arms lose the same.** Over the same epochs, TOA loses
  0.015–0.024 (mean 0.018) and calibrated 0.017–0.022 (mean 0.019).
- **Averaged over seeds, TOA loses slightly more.** Its `map_50` falls by
  0.018–0.024 (mean 0.021), against 0.011–0.016 (mean 0.014) for calibrated.
- **The same holds for recall at matched detection counts.** TOA loses
  0.020–0.026 and calibrated 0.012–0.016. Precision and IoU change by no more
  than the seed spread.
- **Without jitter, calibration still adds little.** Averaged over seeds,
  calibrated minus TOA `map_50` is 0.000 to +0.014 (mean +0.005).
- **So jitter helps both arms (H1, weak form).** It does slightly more for
  TOA, but the difference is about one seed spread. The first seed's clear gap
  was mostly noise. The TOA arm's offset invariance still owes much to the
  jitter (see [the offset test](#test-time-offset-sensitivity-h4-h1)). But
  dropping the jitter shows no sign that it was standing in for calibration.

### DINOv3 backbone (H3)

H3 asks whether a backbone pretrained on satellite imagery would do better
than the COCO-pretrained Mask R-CNN. `scripts/train_planet_image_dinov3.py`
trains a semantic segmenter on a DINOv3 ViT-L/16. The default backbone is
`facebook/dinov3-vitl16-pretrain-sat493m`, pretrained on 493 M Maxar RGB tiles
at 0.6 m. The control, `facebook/dinov3-vitl16-pretrain-lvd1689m`, is the same
architecture pretrained on web images, so the pair separates satellite
pretraining from DINOv3 itself.

- **Inputs and labels are those of the Mask R-CNN runs.** It uses the
  `PlanetMaskRCNNDataset` TOA chips with the per-image stretch, the same
  ColorJitter, both windows of each chip, the same folds, OCM cloud handling
  and the `--min-instance-size 64` rule. The input is normalized with each
  backbone's own mean and std.
- **Model.** Patch tokens from layers 6, 12, 18 and 24 are projected and
  resampled to 3 m, which is Planet's native pixel and 1/4 of the 0.75 m chip
  grid. A small conv stem on the image is concatenated at the same resolution,
  then two GroupNorm conv blocks produce a per-pixel event logit. By default
  the backbone is frozen and only the decoder (about 4 M parameters) trains.
  `--finetune-blocks N` also trains the last N blocks, at `--backbone-lr`.
- **Loss and instances.** The loss is BCE plus soft Dice on the union of the
  kept crowns. Dropped crowns and cloudy pixels are ignored. Instances for
  scoring are the 8-connected components of probability ≥ 0.5, scored by mean
  probability, with the cloudy-center rule of `filtered_predictions`.
  `eval_temporal_cv.py` recognizes the checkpoints (`'kind': 'dinov3'`) and
  scores them through the same path as the Mask R-CNN. Fed the ground truth,
  that path returns 1.0 on every metric.

**Overfit check (Mac, 3 TOA chips, 6 windows, batch 2, no jitter).** The test
was whether the model can fit its own training chips:

| Run | Epochs (steps) | Training IoU, mean of last 10 epochs | Best |
|---|---|---|---|
| Frozen, no image stem, BatchNorm decoder | 60 (180) | 0.53 | 0.56 |
| Frozen, stem, GroupNorm decoder | 60 (180) | 0.46 | 0.50 |
| Last 4 blocks fine-tuned, stem, GroupNorm | 60 (180) | 0.51 | 0.53 |
| Frozen, stem, GroupNorm (the cluster setting) | 300 (900) | 0.74 | 0.76 |

The early plateau near 0.5 was under-training, not a capacity limit of the
frozen features. Over 300 epochs IoU rose steadily (0.46, 0.55, 0.62, 0.64,
0.71 and 0.74 at epochs 60, 100, 150, 200, 250 and 300), and loss fell from
0.55 to 0.23. At 60 epochs, fine-tuning 4 blocks added little (0.51 vs
0.46). The run without the image stem was ahead at 60 epochs, but it also
used a BatchNorm decoder, which was replaced because its IoU drifted down
late in a run. So the stem's effect is confounded with the norm change and
remains untested. The cluster runs use the setting that was carried to 300
epochs: frozen backbone, stem, GroupNorm decoder. This is the cheaper phase
C1. One temporal-CV
fold gets about 59 steps per epoch at batch 4, so about 2,400 steps by epoch
40, which is 2.6 times what the overfit needed. A Mask R-CNN control on the
same 3 chips (`train_planet_image_maskrcnn.py --chips`) reached only 0.17 by
epoch 12 and crashed at epoch 24 on MPS (below). It is not a usable
comparison, because 3 steps per epoch under-trains it too.

**Weights on gattaca2.** Both backbones are gated on Hugging Face (account
`garydoranjr` has access). They were downloaded on the Mac and copied to
Earth03 `flower/hf_hub` as a hub cache with plain files (`refs/` and
`snapshots/`, no symlinks, 1.1 GB each). Sync that to
`/scratch/tree-monitoring/hf_hub`. The DINOv3 configs set
`HF_HUB_CACHE=/scratch/tree-monitoring/hf_hub HF_HUB_OFFLINE=1`, so the
training and eval jobs need no login or network. The checkpoints hold only the
decoder (15 MB), and the backbone is reloaded from that cache at eval.

```bash
rsync -aL /Volumes/Earth03/flower/hf_hub/ gattaca2:/scratch/tree-monitoring/hf_hub/   # Mac

for C in dinov3sat dinov3web; do                                                      # gattaca2
  source config/temporal_cv_20261012_$C.sh
  CV=$(sbatch --parsable -A tree-monitoring scripts/slurm/planet_temporal_cv.sh)
  sbatch -A tree-monitoring --dependency=afterok:$CV scripts/slurm/planet_temporal_eval.sh
done
```

`scripts/slurm/planet_temporal_cv.sh` runs `$TEMPORAL_TRAIN_SCRIPT`, which
defaults to the Mask R-CNN trainer. The configs keep the parent's epoch grid
(1–40) and write to `202610_temporal_dinov3{sat,web}`. GPU time per fold was
not recorded.

**Results (phase C1, frozen backbone; 2026-10-27).** The `temporal_cv.json` and
`temporal_cv_windows.csv` of both runs are on Earth03. They were compared
against the TOA Mask R-CNN with `compare_temporal_cv.py`, using
`--run toa=… --run web=… --run sat=…`, the TOA and SAT-493M windows, and
`--chip-meta` at `--epoch 40`, with `--plot
figs/planet_temporal/temporal_cv_dinov3.png`. Pooled held-out metrics:

| Run | `map_50` e12 | `map_50` e40 | IoU e1 | IoU e12 | IoU e40 | Precision e40 | Recall e40 |
|---|---|---|---|---|---|---|---|
| Mask R-CNN, TOA | **0.354** | 0.336 | 0.199 | 0.352 | 0.421 | 0.548 | 0.417 |
| DINOv3, SAT-493M | 0.201 | 0.235 | 0.329 | 0.386 | 0.404 | 0.388 | 0.303 |
| DINOv3, LVD-1689M (web) | 0.226 | 0.260 | 0.331 | 0.402 | 0.421 | 0.395 | 0.324 |

Both DINOv3 runs select epoch 40, the last on the grid, and `map_50` is still
rising slowly there (0.221 → 0.235 and 0.246 → 0.260 from epoch 25).

- **The frozen DINOv3 segmenter finds the event pixels about as well as Mask
  R-CNN, but not the crowns.** Its pixel IoU is 0.33 after one epoch and
  matches or beats Mask R-CNN up to epoch 17. At epoch 40 the web backbone
  ties (0.421) and the SAT-493M backbone is 0.017 behind. Its `map_50` stays
  0.09–0.12 below Mask R-CNN's peak, and crown recall is 0.30–0.32 against
  0.42–0.48. Instances here are connected components of the probability map.
  These merge touching crowns and split patchy ones, so a crown-level match at
  IoU 0.5 fails even where the pixels are right. The gap is in instance
  separation, not in the features.
- **Satellite pretraining does not help.** The web-image backbone is ahead of
  SAT-493M in `map_50` at every epoch from 5 on (by 0.014–0.026), and in IoU at
  every epoch. One likely reason is a scale mismatch: SAT-493M was trained on
  0.6 m Maxar tiles, while these are 3 m Planet pixels resampled to 0.75 m.
  On the strata at epoch 40, SAT-493M minus TOA Mask R-CNN is −0.028 to
  −0.005 in IoU (paired chip bootstrap). Within distance bins, the interval
  excludes zero only at 0–3 and 4–7 days, where SAT-493M is behind by 0.03–0.10.
  Farther from training data, the two are level.
- **So H3 is not supported in the form tested.** A satellite-pretrained
  backbone does not lift temporal transfer, and the architecture is not what
  holds back calibration. Fine-tuning blocks (phase C2,
  `--finetune-blocks 4`) would not answer H3, because web already beats
  SAT-493M frozen. It is worth running only to pursue a pixel-level model
  (for example with crown polygons from the drone segmentation as instances),
  which is a separate question.

**Mac pitfalls found on the way.**
- *Exit hang with DataLoader workers on MPS.* Twice, a run wrote its last
  checkpoint and then slept at 0 % CPU for hours. On macOS torch shares
  tensors only through the `file_system` strategy, so each DataLoader worker
  starts a `torch_shm_manager` daemon. Non-persistent workers left 240 of them
  (60 epochs × 2 loaders × 2 workers), each holding the multiprocessing
  resource tracker's pipe open. At exit, `ResourceTracker.__del__` waits for
  the tracker, the tracker waits for that pipe to close, and the daemons wait
  for the main process to exit. A `sample` stack showed the main thread in
  `os.waitpid` under `Py_FinalizeEx`, and `lsof` showed the daemons holding
  the pipe. The DINOv3 trainer now uses loader workers only on CUDA, which
  also made Mac epochs about 5 times faster. The Mask R-CNN trainer loads data
  in the main process and is not affected. Linux uses the `file_descriptor`
  strategy, which starts no daemons.
- *MPS float64 error in the Mask R-CNN mask head.* `Cannot convert a MPS
  Tensor to float64` is raised from the mask head's BatchNorm during
  evaluation. It hit the 3-chip Mask R-CNN run at epoch 24 and
  `radiometric_sensitivity.py` at fold 2. It is probably an MPS bug on an
  empty ROI batch (a window with no detections), but this is unconfirmed. Use
  CPU or CUDA for Mask R-CNN evaluation.

### Comparing runs at matched detection counts

`eval_temporal_cv.py` keeps every detection the model returns, down to its
own score floor of 0.05. The 0.5 in its settings binarizes masks; it is not a
score cutoff. Pooled IoU and crown precision and recall therefore depend on
how many detections a checkpoint emits, and that number falls steadily with
training epoch. For the TOA run it falls from 44,932 at epoch 5 to 7,687 at
epoch 40, against 10,107 labeled crowns. Over the same range, precision rises
from 0.11 to 0.55, IoU from 0.23 to 0.42, and recall falls. A run that emits
fewer detections at a given epoch thus looks better on IoU and precision,
without ranking crowns any better. `map_50` ranks detections by score, so it
does not have this problem.

`scripts/plot_temporal_cv_detections.py` compares runs at the same detection
count instead. It pools each run's `temporal_cv_windows.csv` per epoch, plots
IoU, precision and recall against the number of detections, and interpolates
each metric between epochs (linearly in log detections) at common counts:

```bash
F=/Volumes/Earth03/flower; W=temporal_cv_windows.csv
python scripts/plot_temporal_cv_detections.py \
  --windows toa=$F/202610_temporal/$W --windows seed1=$F/202610_temporal_seed1/$W \
  --windows cal=$F/202610_temporal_cal/$W --windows cal_seed1=$F/202610_temporal_cal_seed1/$W \
  --windows cal_offjit05=$F/202610_temporal_cal_offjit05/$W \
  --windows cal_offjit1=$F/202610_temporal_cal_offjit1/$W \
  --style toa=#2a78d6 --style seed1=#2a78d6:dotted \
  --style cal=#1baf7a --style cal_seed1=#1baf7a:dotted \
  --style cal_offjit05=#eb6834 --style cal_offjit1=#8a5bd6 \
  --plot figs/planet_temporal/temporal_cv_detections.png
```

The TOA and calibrated rows below are means over the two seeds of each arm.
The seeds differ by at most 0.007 at these counts, except TOA at 20,000
(0.013 IoU, 0.021 recall). Blank cells lie outside the run's range of
detection counts.

| Run | IoU at 20k / 15k / 12k / 10k | Precision | Recall |
|---|---|---|---|
| TOA | 0.345 / 0.374 / 0.395 / 0.408 | 0.238 / 0.310 / 0.375 / 0.438 | 0.467 / 0.455 / 0.443 / 0.431 |
| TOA, no jitter | 0.333 / 0.367 / 0.389 / 0.399 | 0.229 / 0.293 / 0.359 / 0.420 | 0.441 / 0.431 / 0.422 / 0.411 |
| Calibrated | 0.349 / 0.378 / 0.400 / 0.413 | 0.239 / 0.310 / 0.372 / 0.436 | 0.469 / 0.453 / 0.440 / 0.428 |
| Calibrated, no jitter | 0.344 / 0.376 / 0.394 / 0.405 | 0.236 / 0.299 / 0.362 / 0.424 | 0.453 / 0.441 / 0.426 / 0.415 |
| Calibrated, offset jitter 0.5 | 0.347 / 0.381 / 0.408 / 0.422 | 0.245 / 0.318 / 0.391 / 0.455 | 0.480 / 0.470 / 0.461 / 0.448 |
| Calibrated, offset jitter 1 | 0.344 / 0.384 / 0.407 / — | 0.250 / 0.323 / 0.395 / — | 0.486 / 0.476 / 0.466 / — |

- **Precision and IoU follow detection count across every run.** In the
  figure, the six runs fall on nearly one curve. Most of the IoU and precision
  differences between runs at equal epochs come from how far each has thinned
  its detections.
- **Calibration matches TOA.** It changes precision and recall by at most
  0.003, and adds +0.004 to +0.005 IoU, which may reflect slightly better mask
  shapes.
- **Jitter is worth recall.** Without it, recall is 0.020–0.026 lower for TOA
  and 0.012–0.016 lower for calibrated.
- **Offset jitter gives the most recall.** Both offset-jitter runs beat the
  calibrated mean by 0.011–0.026 in recall and 0.006–0.023 in precision.
  This is the only difference here that clearly exceeds the seed spread.

### Offset augmentation (2026-10-28)

`train_planet_image_maskrcnn.py --offset-jitter S` (with `--fixed-stretch`)
adds k times the across-scene SD of the fitted offsets (0.0158 / 0.0149 /
0.0158 / 0.0355 in blue / green / red / NIR reflectance) to every band of each
training sample. k ~ N(0, S) is drawn per sample and shared by the bands. It
is stored in `params` as `offset_jitter` and `offset_sd`. The runs are
`config/temporal_cv_20261012_cal_offjit1.sh` (S = 1) and
`config/temporal_cv_20261012_cal_offjit05.sh` (S = 0.5), each the calibrated
config plus the flag. After its eval, each run's
`scripts/slurm/radiometric_sensitivity.sh` job re-ran the offset test at its
own best epoch. Results are in `202610_temporal_cal_offjit{1,05}/` on Earth03.
Each config exports its settings into the shell that sources it, so use a
fresh shell. `radiometric_sensitivity.sh` takes its settings from the sourced
config. It uses the run's `best_epoch` unless `SENS_EPOCH` is set, and the
grid `SENS_K` (default −2, −1, −0.5, 0, 0.5, 1, 2). It writes
`$TEMPORAL_RUNS/sensitivity_e<epoch>.csv`. TOA runs also need the
calibrated copy of the chips in `SENS_CAL_CHIPS`, to convert the offsets.

```bash
for C in cal_offjit1 cal_offjit05; do
  source config/temporal_cv_20261012_$C.sh
  CV=$(sbatch --parsable -A tree-monitoring scripts/slurm/planet_temporal_cv.sh)
  EV=$(sbatch --parsable -A tree-monitoring --dependency=afterok:$CV scripts/slurm/planet_temporal_eval.sh)
  sbatch -A tree-monitoring --dependency=afterok:$EV scripts/slurm/radiometric_sensitivity.sh
done
# The reference models on the same grid, from their epoch-12 checkpoints:
( source config/temporal_cv_20261012_cal.sh
  SENS_EPOCH=12 sbatch -A tree-monitoring --export=ALL scripts/slurm/radiometric_sensitivity.sh )
( source config/temporal_cv_20261012.sh
  SENS_EPOCH=12 SENS_CAL_CHIPS=/scratch/tree-monitoring/20261012_full_label_extended2_mkl_x4_coreg_4band_cal_curated \
    sbatch -A tree-monitoring --export=ALL scripts/slurm/radiometric_sensitivity.sh )
```

Each run took about 4 GPU-hours: six folds of 35–40 min, plus a 25-min eval.
The results were copied back with `rsync` of `temporal_cv*` and
`sensitivity_*` from `gattaca2:Documents/tree-flowering/202610_temporal_<run>/`.

Pooled held-out `map_50` by epoch:

| Run | 3 | 5 | 8 | 12 | 17 | 25 | 40 | Peak |
|---|---|---|---|---|---|---|---|---|
| Offset jitter 0.5 | 0.299 | 0.339 | 0.347 | **0.356** | 0.355 | 0.353 | 0.349 | 0.356 (e12) |
| Offset jitter 1 | 0.286 | 0.313 | 0.355 | 0.355 | **0.361** | 0.357 | 0.357 | 0.361 (e17) |
| Best of the eight other Mask R-CNN runs | 0.308 | 0.330 | 0.340 | 0.354 | 0.354 | 0.342 | 0.336 | 0.354 |

**CV skill.** Both offset-jitter runs reach a higher pooled `map_50` than any
of the eight other Mask R-CNN runs at every epoch from 8 on. The margin is
+0.001 to +0.020 for S = 1, with the largest gains at late epochs, where the
other runs decline. Their peak is 0.007 above the best other peak. At equal
epochs they emit more detections, for example 29,762 at epoch 12 for S = 1
against 17,762 for the calibrated run. So their raw IoU and precision look
worse: IoU 0.297 at epoch 12 against 0.361. At matched detection counts they
have the best recall and precision of all runs (table above).

**Test-time offset response.** Each run's own best epoch is used: epoch 12
for TOA, calibrated and S = 0.5, and epoch 17 for S = 1. These are the
pooled values. Detections are derived as recall × 10,107 crowns / precision.

| Model | Metric | −2 SD | −1 | −0.5 | 0 | +0.5 | +1 | +2 SD |
|---|---|---|---|---|---|---|---|---|
| TOA | `map_50` | 0.321 | 0.352 | 0.356 | 0.354 | 0.353 | 0.349 | 0.341 |
| Calibrated | `map_50` | 0.010 | 0.194 | 0.329 | 0.346 | 0.330 | 0.278 | 0.006 |
| Offset jitter 0.5 | `map_50` | 0.031 | 0.297 | 0.350 | 0.356 | 0.356 | 0.332 | 0.031 |
| Offset jitter 1 | `map_50` | 0.070 | 0.326 | 0.354 | 0.361 | 0.356 | 0.351 | 0.102 |
| TOA | IoU | 0.338 | 0.351 | 0.353 | 0.352 | 0.349 | 0.345 | 0.337 |
| Calibrated | IoU | 0.040 | 0.239 | 0.354 | 0.361 | 0.345 | 0.313 | 0.055 |
| Offset jitter 0.5 | IoU | 0.090 | 0.235 | 0.318 | 0.339 | 0.326 | 0.302 | 0.089 |
| Offset jitter 1 | IoU | 0.084 | 0.245 | 0.344 | 0.359 | 0.348 | 0.319 | 0.122 |
| TOA | Recall | 0.432 | 0.474 | 0.476 | 0.478 | 0.476 | 0.475 | 0.465 |
| Calibrated | Recall | 0.013 | 0.274 | 0.438 | 0.462 | 0.451 | 0.410 | 0.038 |
| Offset jitter 0.5 | Recall | 0.068 | 0.424 | 0.482 | 0.482 | 0.484 | 0.468 | 0.153 |
| Offset jitter 1 | Recall | 0.158 | 0.458 | 0.481 | 0.482 | 0.481 | 0.478 | 0.271 |
| TOA | Detections | 17,309 | 19,048 | 19,591 | 19,930 | 20,199 | 20,635 | 21,289 |
| Calibrated | Detections | 9,547 | 16,675 | 16,904 | 17,762 | 18,952 | 20,377 | 28,756 |
| Offset jitter 0.5 | Detections | 21,423 | 34,210 | 24,166 | 21,391 | 23,014 | 25,682 | 61,779 |
| Offset jitter 1 | Detections | 59,536 | 32,702 | 19,549 | 17,691 | 18,770 | 21,604 | 58,799 |

```bash
F=/Volumes/Earth03/flower
python scripts/plot_radiometric_sensitivity.py \
  --run TOA=$F/202610_temporal/sensitivity_e12.csv \
  --run calibrated=$F/202610_temporal_cal/sensitivity_e12.csv \
  --run "offset jitter 0.5=$F/202610_temporal_cal_offjit05/sensitivity_e12.csv" \
  --run "offset jitter 1=$F/202610_temporal_cal_offjit1/sensitivity_e17.csv" \
  --bar-k=-1,1 --plot figs/planet_temporal/radiometric_sensitivity_offjit.png
```

- **Offset jitter stops the model losing crowns at ±1 SD.** With S = 1, a
  1 SD offset costs 0.035 (−1 SD) and 0.011 (+1 SD) in `map_50`, against
  0.152 and 0.068 for the calibrated model. Recall falls by only 0.023 and
  0.004, against 0.188 and 0.051. S = 0.5 sits in between. At −1 SD, every
  fold and every distance bin loses `map_50`: −0.030 to −0.047 per fold for
  S = 1, against −0.091 to −0.206 for the calibrated model.
- **It does not stop the IoU loss, because a negative offset adds false
  detections.**
  - At −1 SD the S = 1 model's IoU drops from 0.359 to 0.245, about as much as
    the calibrated model's (0.361 to 0.239). Its precision halves (0.275 to
    0.142).
  - The failure modes differ. The calibrated model emits fewer detections and
    misses crowns. The S = 1 model nearly doubles its detections (17,691 to
    32,702) and keeps its crowns.
  - The same model's own epoch 8–12 checkpoints emit about as many
    detections, and they reach an IoU of about 0.285. So roughly two-thirds of
    the IoU drop goes with the extra detections. Most of those detections are
    probably low-scoring, since `map_50` hardly moves. A score cutoff, as in
    the crown comparison with the drone labels (score ≥ 0.5), would remove
    them, but this is not tested.
- **Neither size closes the gap to TOA at ±2 SD.** Every calibrated model
  collapses there (`map_50` at most 0.10). The TOA model keeps 0.32–0.34.
  Borrowed offsets have an RMSE of about 1 SD, so errors of 2 SD should be
  rare, but some will occur.
- **Borrowed-offset chips recover their recall.** The 12 borrowed-offset CV
  chips reach a recall of 0.411 (S = 1) and 0.382 (S = 0.5) at epoch 12,
  against 0.298 and 0.354 for the two calibrated seeds and 0.370 and 0.302 for
  the two TOA seeds. With only 12 chips this is noisy: the calibrated seeds
  alone differ by 0.056. On the 10 same-instrument chips, the paired chip
  bootstrap of S = 1 minus calibrated recall at epoch 12 is +0.055 to +0.172.

**Verdict.**
- **The handoff's criteria are partly met.**
  - Not met: the IoU loss at ±1 SD stays at 0.11 / 0.04, not the ≤ 0.02 asked
    for.
  - Met: CV skill improves, rather than staying within the seed spread.
  - Met: borrowed-chip recall recovers.
- **S = 1 is better than S = 0.5** on nearly every count. Its best epoch is
  17, and its detections thin more slowly with training.
- **The apply run against the drone labels does not confirm it
  (2026-10-29).** This was the deciding test, with 54 borrowed-offset scenes
  against 12 chips in the CV and a score cutoff of 0.5. The epoch-17 final
  model of `config/temporal_cv_20261012_cal_offjit1.sh` makes fewer calls.
  - In the envelope, precision is 0.599 and recall 0.314, against 0.561 /
    0.392 for TOA.
  - Its threshold-free ranking is below both other runs (average precision
    of `pos_frac` 0.268, against 0.292 calibrated and 0.306 TOA).
  - On borrowed-offset scenes it is no better than the calibrated run.

  See [the offset-jitter apply run](#offset-jitter-apply-run-against-the-drone-labels).
- **Worth adding to the sensitivity test:** the detection count and a
  score-thresholded IoU, so that false-detection growth can be told apart
  from lost crowns without deriving them.

## Caveats

- **The epoch choice is slightly optimistic.** E* is chosen on the same pooled
  held-out score that is reported, so that score is mildly optimistic. With
  only nine grid epochs and a broad optimum the bias should be small, but the
  per-bin numbers carry it too.
- **IoU and crown precision and recall depend on detection count.** The CV
  evaluation keeps every detection down to the model's score floor of 0.05,
  so these three metrics change with how many detections a checkpoint emits,
  not only with how well it ranks them. Compare runs on `map_50`, or at
  matched detection counts (`plot_temporal_cv_detections.py`), and not on raw
  IoU or precision at equal epochs.
- **The >30-day bin is outside the envelope.** The 22 chips more than 30 days
  from training data are mostly the sparse 2021 flights. Report them, but do
  not use them to judge interpolation.
- **Held-out chips see the same trees.** This is intended: it measures change
  over time, not transfer across space. The east/west benchmark still answers
  the spatial question.
- **The label sources are mixed.** Phantom chips (2021–24) and mavic chips
  (2024–26) carry different label characteristics: mavic masks halved after
  the color transfer, and median crown fraction is 2.65 % for mavic against
  4.03 % for phantom. A fold dominated by one source is scored against that
  source's labels.
- **Tiling changes the model's input context.** The CV scores fixed 512 × 512
  windows, but deployment predicts on overlapping tiles. The tiling code is
  exact: a single aligned tile reproduces the window prediction, IoU 1.000.
  The model itself, however, is shift-sensitive. With the 20260824 e012
  checkpoint:
  - moving the window by 64 px gives a union-mask IoU of 0.61–0.73 with the
    unshifted prediction;
  - tiled and window predictions agree at IoU 0.44–0.65, with similar total
    positive area.
  
  Individual crown calls in a scene are therefore noisier than a smooth time
  series would suggest. Aggregating over dates per crown, or test-time shift
  averaging, would reduce this.
- **Coregistration fails on cloudy scenes, and is cross-date.** About 60 % of
  scenes failed AROSICS in the training builds. Failed scenes keep raw Planet
  geometry, which has a median offset of 5.3 m and a 90th percentile of 17 m
  over the training chips. Their crown rows can be filtered on `coreg_ok`.
  Matching to an ortho days to weeks away assumes the canopy texture is
  stable over that gap.
- **Event metrics on MPS are not reproducible.** Two runs of
  `compare_maskrcnn_runs.py` on the same checkpoint and chips (Apple MPS)
  gave event TP 168 and 189, with identical IoU and mAP. Use the CUDA numbers
  from gattaca2 for reporting.

## Figure captions

`temporal_cv.png`:

> Held-out performance of the Planet Mask R-CNN under blocked temporal
> cross-validation of the 142 chips of the 20261012 curated set, 2021-01 to
> 2026-01. The set is split into 6 folds of contiguous blocks of at most 14
> days of Planet acquisition dates, and each block is held out with training
> data on both sides. Left: mask mAP at IoU 0.5 against training epoch (log
> scale) for the windows of all six held-out folds pooled together (black,
> two 512 × 512 windows per chip, crowns of at least 64 px, cloud-centered
> predictions removed). Each fold scored on its own is also shown (gray), and
> the dashed line marks the epoch selected for the full-record model. Right:
> the same pooled metric at the selected epoch, split by the number of days
> between a held-out chip's Planet acquisition and the nearest training chip's
> acquisition, with the number of held-out chips in each bin printed above
> its bar.

`temporal_cv_metrics.png`:

> Held-out mask and crown metrics of the Planet Mask R-CNN against training
> epoch (log scale) under the blocked temporal cross-validation of
> `temporal_cv.png` (142 chips of the 20261012 curated set, 2021-01 to
> 2026-01, 6 folds of contiguous blocks of at most 14 days). The four panels
> show mask mAP at IoU 0.5 (top left), binary IoU of the union of predicted
> and labeled crown masks over clear pixels (top right), crown precision
> (bottom left) and crown recall (bottom right). For the last two, a predicted
> crown counts as a true positive when it matches a labeled crown at mask
> IoU 0.5 or more, after greedy matching. Each panel shows the metric for the
> windows of all six held-out folds pooled together (black, two 512 × 512
> windows per chip, crowns of at least 64 px, cloud-centered predictions
> removed), with each fold scored on its own in gray. The dashed line marks
> the epoch selected by pooled mAP@50 (epoch 12).

`temporal_cv_bins.png`:

> Held-out performance of the Planet Mask R-CNN at the selected epoch 12 by
> the number of days between a held-out chip's Planet acquisition and the
> nearest training chip's acquisition, under the blocked temporal
> cross-validation of the 142 chips of the 20261012 curated set (2021-01 to
> 2026-01). The bars in each bin show, from dark to light: mask mAP at IoU
> 0.5, binary IoU of the predicted and labeled crown masks over clear
> pixels, crown precision and crown recall (a match is a mask IoU of at least
> 0.5). All are pooled over every held-out window in the bin. The number of
> held-out chips in each bin is given under its label. The hatched bin
> (more than 30 days) lies outside the 30-day envelope used when the model is
> applied.

`temporal_cv_chips.png`:

> Per-chip held-out binary IoU (top row, predicted and labeled crown masks
> over clear pixels), crown precision (middle) and crown recall (bottom; a
> match is a mask IoU of at least 0.5) of the Planet Mask R-CNN at the
> selected epoch 12, under the blocked temporal cross-validation of the 142
> chips of the 20261012 curated set (2021-01 to 2026-01). Each point is one
> chip, with its left and right 512 × 512 windows summed, colored and shaped
> by the fold in which it was held out. Left: against the number of days to
> the nearest training chip's Planet acquisition. The black segments are the
> values pooled over each distance bin (0–3, 4–7, 8–14, 15–30 and more than
> 30 days), and the dashed line is the 30-day envelope. Right: against the
> chip's Planet acquisition date. The dotted line is the value pooled over all
> held-out chips.

`temporal_cv_season.png`:

> Seasonal variation in the per-chip held-out binary IoU (top, predicted and
> labeled crown masks over clear pixels), crown precision (middle) and crown
> recall (bottom; a match is a mask IoU of at least 0.5) of the Planet Mask
> R-CNN at the selected epoch 12, under the blocked temporal cross-validation
> of the 142 chips of the 20261012 curated set. The x-axis is the chip's
> Planet acquisition day of year, with chips from 2021-01 to 2026-01 shown
> together. Each blue point is one chip, with its left and right 512 × 512
> windows summed. The black segments are the values pooled over each
> calendar month, computed from the TP/FP/FN counts and mask pixels summed
> over that month's chips, and the number of chips in each month is printed
> above the top panel.

`temporal_cv_toa_vs_cal.png`:

> Held-out performance of the Planet Mask R-CNN under the blocked temporal
> cross-validation of `temporal_cv.png` (142 chips of the 20261012 curated
> set, 2021-01 to 2026-01, 6 folds of contiguous blocks of at most 14 days)
> trained on TOA chips with a per-image 0th–99.9th percentile stretch per band
> (blue) and on the same chips as MODIS-calibrated surface reflectance with
> one fixed per-band stretch (green). The first four panels show, against
> training epoch (log scale), mask mAP at IoU 0.5, binary IoU of the union of
> predicted and labeled crown masks over clear pixels, crown precision and
> crown recall (a match is a mask IoU of at least 0.5), each pooled over the
> windows of all six held-out folds (two 512 × 512 windows per chip, crowns of
> at least 64 px, cloud-centered predictions removed); circles mark each run's
> epoch selected by pooled mAP@50 (epoch 12 for both). The right panel gives
> mAP@50 at that epoch by the number of days between a held-out chip's Planet
> acquisition and the nearest training chip's acquisition.

`figs/planet_temporal/temporal_cv_jitter_seed.png`:

> Held-out performance of the Planet Mask R-CNN under the blocked temporal
> cross-validation of `temporal_cv.png` (142 chips of the 20261012 curated
> set, 2021-01 to 2026-01, 6 folds of contiguous blocks of at most 14 days)
> for five training runs, each trained once. Three use TOA chips with a
> per-image 0th–99.9th percentile stretch per band: the original run (blue
> solid), a repeat with `--seed 1` (blue dotted), and a run without the
> training ColorJitter, which scales brightness and contrast by up to ±20 %
> (blue dashed). Two use the same chips as MODIS-calibrated surface
> reflectance with one fixed per-band stretch, with ColorJitter (green solid)
> and without it (green dashed). The first four panels show, against training
> epoch (log scale), mask mAP at IoU 0.5, binary IoU of the union of predicted
> and labeled crown masks over clear pixels, crown precision and crown recall
> (a match is a mask IoU of at least 0.5). Each is pooled over the windows of
> all six held-out folds (two 512 × 512 windows per chip, crowns of at least
> 64 px, cloud-centered predictions removed). Circles mark each run's epoch
> selected by pooled mAP@50 (12, 17, 8, 12 and 17 in the order above). The
> right panel gives mAP@50 at that epoch, by the number of days between a
> held-out chip's Planet acquisition and the nearest training chip's
> acquisition. Its hatching repeats the line styles (dots for the seed repeat,
> diagonals for no jitter).

`figs/planet_temporal/temporal_cv_dinov3.png`:

> Held-out performance under the blocked temporal cross-validation of
> `temporal_cv.png` (142 chips of the 20261012 curated set, 2021-01 to
> 2026-01, 6 folds of contiguous blocks of at most 14 days) for three models.
> All use TOA chips with a per-image 0th–99.9th percentile stretch. The first
> is the COCO-pretrained Mask R-CNN (blue). The other two are a semantic
> segmenter with a frozen DINOv3 ViT-L/16 backbone, pretrained on web images
> (LVD-1689M, orange) or on 0.6 m Maxar satellite tiles (SAT-493M, violet),
> with only its decoder trained. Its instances are the 8-connected components
> of event probability of at least 0.5, scored by their mean probability.
> The first four panels show, against training epoch (log scale), mask mAP at
> IoU 0.5, binary IoU of the union of predicted and labeled crown masks over
> clear pixels, crown precision and crown recall (a match is a mask IoU of at
> least 0.5). Each is pooled over the windows of all six held-out folds (two
> 512 × 512 windows per chip, crowns of at least 64 px, cloud-centered
> predictions removed). Circles mark each run's epoch selected by pooled
> mAP@50 (12 for Mask R-CNN, 40, the last epoch trained, for both DINOv3
> runs). The right panel gives mAP@50 at that epoch, by the number of days
> between a held-out chip's Planet acquisition and the nearest training
> chip's acquisition.

`figs/planet_temporal/radiometric_sensitivity.png`:

> Response of the Planet Mask R-CNN's held-out skill to an offset added to
> every band of the input at test time. The offset is k times the
> across-scene SD of the fitted Planet–MODIS offsets (blue / green / red
> 0.0158 / 0.0149 / 0.0158 in surface reflectance), with the same sign in
> every band, and is added before the model's own input stretch. Two models
> are shown, each the epoch-12 checkpoints of the six folds of the blocked
> temporal cross-validation of `temporal_cv.png` (142 chips of the 20261012
> curated set, 2021-01 to 2026-01). One was trained on TOA chips with a
> per-image 0th–99.9th percentile stretch (blue); its offset is converted to
> radiance counts per chip with the slope of each TOA band against its
> calibrated copy. The other was trained on MODIS-calibrated surface
> reflectance with one fixed per-band stretch (green). The first four panels
> show, against k, mask mAP at IoU 0.5, binary IoU of the union of predicted
> and labeled crown masks over clear pixels, crown precision and crown recall
> (a match is a mask IoU of at least 0.5). Each is pooled over both 512 × 512
> windows of the held-out chips of all six folds (crowns of at least 64 px,
> cloud-centered predictions removed, masks binarized at 0.5, every detection
> scoring 0.05 or more kept). The right panel
> gives the change in pooled binary IoU from k = 0 at k = −1 (solid) and
> k = +1 (hatched), by the number of days between a held-out chip's Planet
> acquisition and the nearest training chip's acquisition.

`figs/planet_temporal/radiometric_sensitivity_offjit.png`:

> Response of the held-out skill of four Planet Mask R-CNN models to an
> offset added to every band of the input at test time. The offset is k times
> the across-scene SD of the fitted Planet–MODIS offsets (blue / green / red /
> NIR 0.0158 / 0.0149 / 0.0158 / 0.0355 in surface reflectance), with the same
> sign in every band, and is added before the model's own input stretch. Each
> model is the checkpoints of the six folds of the blocked temporal
> cross-validation of `temporal_cv.png` (142 chips of the 20261012 curated
> set, 2021-01 to 2026-01) at the epoch its pooled mAP@50 selects. The models
> are: trained on TOA chips with a per-image 0th–99.9th percentile stretch (blue,
> epoch 12), with the offset converted to radiance counts per chip by the
> slope of each TOA band against its calibrated copy; trained on
> MODIS-calibrated surface reflectance with one fixed per-band stretch (green,
> epoch 12); and the same calibrated model trained with a random offset of k
> SDs added to each training sample, k drawn from a normal distribution with
> SD 0.5 (orange, epoch 12) or 1 (violet, epoch 17). The first four panels
> show, against k, mask mAP at IoU 0.5, binary IoU of the union of predicted
> and labeled crown masks over clear pixels, crown precision and crown
> recall (a match is a mask IoU of at least 0.5). Each is pooled over both
> 512 × 512 windows of the held-out chips of all six folds (crowns of at
> least 64 px, cloud-centered predictions removed, masks binarized at 0.5,
> every detection scoring 0.05 or more kept). The right panel gives the
> change in pooled binary IoU from k = 0 at k = −1 (solid) and k = +1
> (hatched), by the number of days between a held-out chip's Planet
> acquisition and the nearest training chip's acquisition.

`figs/planet_temporal/temporal_cv_detections.png`:

> Held-out binary IoU (left, union of predicted and labeled crown masks over
> clear pixels), crown precision (middle) and crown recall (right; a match is
> a mask IoU of at least 0.5) of six Planet Mask R-CNN training runs, each
> against its total number of detections (log scale) over the held-out
> windows. The data are the blocked temporal cross-validation of
> `temporal_cv.png` (142 chips of the 20261012 curated set, 2021-01 to
> 2026-01, 6 folds, 10,107 labeled crowns). Each marker is one training epoch
> (5, 8, 12, 17, 25 and 40, detections falling as training proceeds). Each
> metric is pooled over both 512 × 512 windows of the held-out chips of all
> six folds (crowns of at least 64 px, cloud-centered predictions removed,
> masks binarized at 0.5, every detection scoring 0.05 or more kept). The
> runs are: TOA chips with a per-image 0th–99.9th percentile stretch, seeds 0
> (blue solid) and 1 (blue dotted); MODIS-calibrated surface reflectance with
> one fixed per-band stretch, seeds 0 (green solid) and 1 (green dotted); and
> the calibrated run trained with a random per-sample offset of k SDs of the
> fitted Planet–MODIS offsets, k drawn from a normal distribution with SD 0.5
> (orange) or 1 (violet).

`crown_species_timeseries.png`:

> Share of the crowns of each of the twelve species with the most drone
> event crown-dates that are flowering or deciduous, from 2020 to 2026. Each
> panel is one species, with the number of crowns of at least 64 Planet
> pixels (0.75 m) in the plot. The drone series (black, one point per drone
> flight) counts a crown as an event when its mean classification
> probabilities give 1 − (1 − p_flowering)(1 − p_deciduous) > 0.5. That is
> the rule used to make the training masks, applied to the phantom record to
> 2024-03-18 and the mavic record after it. The Planet series has one point
> per Planet scene between flights. It counts a crown as an event when at
> least 25 % of its clear pixels lie under a detection of the epoch-12
> temporal Mask R-CNN scoring 0.5 or more. It uses only crowns at least 50 %
> clear, and scenes with at least 5 such crowns of the species. Scenes 30 days
> or less from a training chip are blue, and scenes further away gray.

`crown_species_season.png`:

> Seasonal variation in the share of the crowns of each of the twelve species
> with the most drone event crown-dates that are flowering or deciduous, by
> calendar month. The drone flights (black) and the Planet scenes 30 days or
> less from a training chip (blue) both cover 2020-12 to 2026-02. Each month's
> value pools the crown-dates of that month across all years. The drone
> series counts a crown as an event when its mean classification
> probabilities give 1 − (1 − p_flowering)(1 − p_deciduous) > 0.5, the
> training-mask rule. The Planet series counts a crown as an event when at
> least 25 % of its clear pixels lie under a detection of the epoch-12
> temporal Mask R-CNN scoring 0.5 or more, for crowns at least 50 % clear.
> Only crowns of at least 64 Planet pixels (0.75 m) are used, and the number
> of such crowns of each species is in its title.

`crown_species_agreement.png`:

> Crown-level agreement between the Planet Mask R-CNN's event calls and the
> drone classifications, by species. The Planet scenes are 203 coregistered
> scenes 3 to 7 days from the drone flight they were coregistered to and 30
> days or less from a training chip (304,890 crown-scenes, 74 flights,
> 2021-2026). Left: precision (orange, share of Planet event calls that the
> drone also calls an event) and recall (green, share of drone events that
> Planet calls). Right: the share of crown-scenes called an event by the
> drone label (black) and by Planet (blue). A drone event is
> 1 − (1 − p_flowering)(1 − p_deciduous) > 0.5 on the crown's mean
> classification probabilities. A Planet event is at least 25 % of the
> crown's clear pixels under a detection scoring 0.5 or more. Only crowns of
> at least 64 Planet pixels (0.75 m) and at least 50 % clear are used. The
> twelve species with the most drone event crown-dates are shown above the
> rule, with the remaining species and all species pooled below it. The
> number of drone events for each row is given next to its name.

`crown_agreement_toa_vs_cal.png`:

> Crown-level agreement with the drone classifications of the epoch-12
> temporal Planet Mask R-CNN trained and applied on TOA scenes with a
> per-image 0th–99.9th percentile stretch per band (blue), and on the same
> scenes as MODIS-calibrated surface reflectance with one fixed per-band
> stretch (green), by species. Both runs are scored on the same crown-scenes:
> coregistered Planet scenes 3 to 7 days from the drone flight they were
> coregistered to, matched to that flight, 2020-2026. Top row: scenes 30 days
> or less from a training chip (202 scenes, 74 flights). Bottom row: scenes
> more than 30 days from one (48 scenes, 18 flights, mostly 2020 and 2022).
> Left: precision (share of Planet event calls that the drone also calls an
> event). Middle: recall (share of drone events that Planet calls). Right:
> the share of crown-scenes called an event by the drone label (black) and by
> each model. A drone event is 1 − (1 − p_flowering)(1 − p_deciduous) > 0.5
> on the crown's mean classification probabilities. A Planet event is at
> least 25 % of the crown's clear pixels under a detection scoring 0.5 or
> more. Only crowns of at least 64 Planet pixels (0.75 m) and at least 50 %
> clear in both runs are used. The twelve species with the most drone event
> crown-dates are shown above the rule, with the remaining species and all
> species pooled below it. The number of drone events in each row is given
> next to its name.

`crown_agreement_toa_vs_offjit1.png` (in `202610_temporal_apply_cal_offjit1/`
on Earth03):

> Crown-level agreement with the drone classifications of two temporal
> Planet Mask R-CNNs, by species. The first (blue) is the epoch-12 model
> trained and applied on TOA scenes with a per-image 0th–99.9th percentile
> stretch per band. The second (purple) is the epoch-17 model trained and
> applied on MODIS-calibrated surface reflectance with one fixed per-band
> stretch, with a random offset added to each training sample: k times each
> band's calibration-offset SD, with k ~ N(0, 1) shared by the bands. Both
> runs are scored on the same crown-scenes: coregistered Planet scenes 3 to
> 7 days from the drone flight they were coregistered to, matched to that
> flight, 2020-2026. Top row: scenes 30 days or less from a training chip
> (202 scenes, 74 flights). Bottom row: scenes more than 30 days from one
> (48 scenes, 18 flights, mostly 2020 and 2022). Left: precision (share of
> Planet event calls that the drone also calls an event). Middle: recall
> (share of drone events that Planet calls). Right: the share of
> crown-scenes called an event by the drone label (black) and by each model.
> A drone event is 1 − (1 − p_flowering)(1 − p_deciduous) > 0.5 on the
> crown's mean classification probabilities. A Planet event is at least
> 25 % of the crown's clear pixels under a detection scoring 0.5 or more.
> Only crowns of at least 64 Planet pixels (0.75 m) and at least 50 % clear
> in both runs are used. The twelve species with the most drone event
> crown-dates are shown above the rule, with the remaining species and all
> species pooled below it. The number of drone events in each row is given
> next to its name. `crown_agreement_cal_vs_offjit1.png` is the same with the
> calibrated epoch-12 model (green, fixed stretch, no offset augmentation) in
> place of the TOA model.
