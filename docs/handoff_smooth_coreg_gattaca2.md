# Handoff: joint smooth co-registration of the full-resolution global mosaics on gattaca2

Status as of 2026-12-18: the method is tested on 28 flights
([smooth_bundle_coreg.md](smooth_bundle_coreg.md)). The full-resolution
pipeline is written and was tested on Earth03 on one phantom and one mavic
mosaic (see "Tests on Earth03"). It ran on gattaca2 on 2026-12-18 on all 203
mosaics in the `release:C3KW2X` frame and passed the alignment check (see
"Run on gattaca2"). On 2026-12-19 the output frame was changed to the
**median of the PPK mavic flights** (see "Choosing the output frame"), and
`fit` and `warp` were re-run in that frame: 203 mosaics in
`stri/smooth_coreg_global_ppk` (see "Re-run in the PPK mavic frame", which
also records how the frame was built). These are the outputs to use. The
shape check on the Mac is still to do on these outputs. The outline
transform is written and tested with the test fit
([outline_frames.md](outline_frames.md)), but not yet run in the PPK frame.

Read [gattaca2_cluster.md](gattaca2_cluster.md) before submitting anything:
- the default memory is 1 GB, so always pass `--mem`;
- pass `-A tree-monitoring`;
- GPFS is slow for many small reads, and `/local` is node-local.

## Goal

Write one new set of 50 ha mosaics, one per flight, from the **global**
mosaics:
- 90 flights from 24782016 global;
- 16 from C3KW2X global;
- 96 mavic flights from the globus share.

Each mosaic is resampled once with a smooth displacement field per flight.
The fields are cubic B-splines with control points every 100 m, solved
jointly over all pairs of flights. The result should stay put between flights
to about 0.1 m without bending at the scale of one crown. In the test, the
correction stretched the image by at most 0.8% over 6.4 m, against up to 4-6%
for STRI's C3KW2X local alignment. Nothing from the local alignment is used.

## The pipeline

`scripts/smooth_bundle_coreg.py`. Data paths default to `util.data_root()`,
which is `/scratch/tree-monitoring` on gattaca2 (`TREE_DATA_ROOT` overrides).
The field convention is that ground point g appears at g + u_d(g) in flight
d's global mosaic. So the output pixel at g samples the global mosaic at
g + u_d(g).

| Step | What it does | Measured on Earth03 |
|---|---|---|
| `manifest OUT.csv` | Globs the global mosaics under `<data root>/stri`: 24782016 and C3KW2X `BCI_50ha_timeseries_global_alignment/*_global.tif`, `globus/RGB/*_M3M_aligned_global_RGB.tif`, and `C3KW2X_overlap/BCI_50ha_2023_10_24_global.tif` if present (leave it out with `--no-overlap`). Writes `id, date, sensor, release, path`. Ids are the date, except that the second mosaic of a day gets a suffix: `2024-03-06_mavic`, `2024-03-18_mavic`, `2023-10-24_c3kw2x`. Same-day mosaics tie the cameras and releases together | 203 rows on Earth03 |
| `load CACHE --manifest M --index N` | One mosaic: reads it in strips at full resolution, averages to 0.2 m on the common grid (`BOUNDS`, the phantom 50 ha extent), band-passes it, and writes `CACHE/<id>.npz` (~56 MB). Valid pixels: phantom RGB > 0 (band 4 is height); mavic alpha (band 4) at full value. Writes are atomic, so array tasks can share `CACHE/meta.json` | 40-55 s, 0.65 GB; matches the portal-COG cache at r 0.998, offset < 2 cm |
| `measure CACHE OBS.csv --max-gap 5 --jobs J` | Pairs each mosaic with the next 5 in date order and measures patch offsets (25.6 m patches every 12.8 m). Writes one CSV per pair to `OBS.pairs/` (resumable) and leaves out mosaics that failed to load. A pair that errors is logged and skipped | ~9 s per pair per worker, 1.3 GB per worker |
| `fit CACHE OBS.csv FIT --models bs100 --reference SPEC --reference-stat mean\|median` | Solves the fields (Huber IRLS, curvature penalty), with cross-validation over whole pairs (`--folds 0` skips it). `--reference` and `--reference-stat` set the output frame (next section). Writes `coef_<model>.npy`, `fit_summary.csv`, `obs_cv.csv`, and `fit_meta.json` (ids, reference, reference_stat, sources, commit) | 28 flights, all 7 models with CV: 15 min, 2.3 GB |
| `warp FIT OUT --manifest M --index N` | One mosaic: writes `BCI_50ha_<YYYY_MM_DD>_<release>_smoothcoreg.tif` on the **source's own grid**, with the same size, bands, dtype, nodata and color interpretation. Evaluates the field on a 2 m lattice, held constant beyond the fitted extent, then resamples in strips of 512 rows: bilinear for image and height, nearest for mavic alpha. Output is a tiled DEFLATE GeoTIFF with overviews 2-64, tagged with the model, reference, commit and source | phantom 2023-11-27: 2.1 min, 2.5 GB, 0.85 GB out; mavic 2024-04-09: 6.6 min, 3.0 GB, 3.9 GB out |
| `render` | Crops and GIFs for figures. Reads the **portal COGs**, so use it on the Mac | |

`scripts/slurm/smooth_coreg_array.sh load|warp` runs `load` or `warp` as a
Slurm array, with one manifest row per task.

## Choosing the output frame (`--reference`, `--reference-stat`)

The data constrain only differences between flights. Any common smooth field
can be added to every flight, and that choice sets the frame of the output.
`--reference` picks a set of flights and subtracts their mean field
(`--reference-stat mean`, the default) or their per-coefficient median field
(`--reference-stat median`), so that set's mean or median frame becomes the
output frame. Predictions are unchanged; this was checked to 0.0 m on the
test fit, and to 6e-11 m for the median.

| `--reference` | Output frame | Notes |
|---|---|---|
| `all` (default, as in the test) | all flights | Has no meaning of its own: 107 of the 203 flights are phantom, and their frames come from three different chain anchors (below) |
| `release:C3KW2X` | the C3KW2X global flights | Used for the 2026-12-18 run. Closest to the 2024 release, which the dated map and Vicente's phantom tiles derive from. On the 28-flight test it sat (-0.41, -0.79) m from `all` |
| `sensor:mavic` or `release:M3M` | all 96 mavic global flights | The frame AVUELO 2025 was drawn in, but it includes the 13 flights without GNSS correction |
| `antenna:PPK_Emlid` (**chosen**) | the 57 mavic flights with PPK correction | Read from `stri/globus/metadata_all.csv` |
| `antenna:PPK_Emlid,RTK` | the 83 mavic flights with PPK or RTK correction | If the RTK flights agree with the PPK ones (see the re-run) |
| comma-separated ids, or several values after a key | those flights | e.g. `release:24782016,C3KW2X` |

**Decision (2026-12-19): `--reference antenna:PPK_Emlid --reference-stat median`.**
Why:

- **No set of global mosaics carries its own flights' GPS positions.** Both
  teams' global alignment shifts each flight rigidly with AROSICS onto its
  neighbor, in a chain from one anchor flight. STRI's phantom script
  (`ForestLandscapes/LandscapeScripts/50ha_aligment_v2.py`) anchors on index
  69 of the sorted list: 2023-05-23 for 24782016 (onboard GPS only). If the
  2024 release (C3KW2X, 106 dates) ran the same script, its anchor was a
  different flight, which would explain why the two releases sit a rigid
  (+1.24, +4.50) m apart (not confirmed with STRI). The mavic script
  (`pauzca/Drone_Processing_Scripts/align_products/align_missions_globally.py`)
  anchors on the PPK flight 2024-11-12 M3E and skips uncorrected flights as
  links in the chain. So the position of every global mosaic is its anchor's
  position plus the chain's error, and only the mavic anchor had corrected
  GNSS.
- **GNSS correction shows up in shape, which global alignment cannot
  change.** In the 28-flight test fit (`fit_gap5`, bs100), each flight's field
  was compared with its group's median after removing the mean shift. The
  median RMS was 0.06 m for the 5 PPK mavic flights (worst 0.14 m), 0.36 m for
  6 24782016 flights (worst 1.01 m) and 0.76 m for 16 C3KW2X flights (worst
  1.76 m). The one uncorrected mavic flight (2024-04-03) was 0.94 m from the
  PPK median, like a phantom flight. So each phantom flight carries its own
  warp of about 0.4-0.8 m, and the PPK flights share one geometry.
- **The median rather than one flight or the mean.** Single PPK flights were
  0.03-0.17 m RMS (up to 0.48 m) from the PPK median. The mean and the median
  differed by 0.03 m RMS (0.13 m at most), but the median ignores a few bad
  reference flights. Of the 57 PPK flights in the manifest, one (2025-02-24)
  has "No antenna info" in the metadata's processing comment, and it is the
  one PPK flight whose shape is far from the rest (see the re-run). Two other
  PPK missions with that comment, 2024-02-21 and 2024-02-28 ("only 50ha
  flight"), have no global RGB mosaic, so they are not in the manifest.
- **What this does not fix.** The mavic global mosaics all sit where the
  anchor 2024-11-12 M3E sat, so the median fixes the shape of the frame but
  not its absolute position, which is that one flight's PPK position. To check
  it, use the airborne LiDAR in `stri/24782016/aux_files/`, or the per-flight
  `*_coreg_info.pkl` on the Globus share (`Aligned/Product_global/COREG_RESULT/`),
  whose shifts show how well the raw PPK flights agreed before alignment.
  Neither is needed for the frame's shape.

The per-coefficient median is not exactly the pointwise median field, but it
is a valid frame, and on the test it came within 0.06 m of the pointwise
median of the 5 PPK flights. Choosing a different frame later only means
re-running `fit` (without CV) and `warp`.

## Run steps on gattaca2

```bash
cd ~/<repo checkout> && git pull           # the repo root; jobs are submitted from here
source ~/miniconda3/etc/profile.d/conda.sh && conda activate flower
export R=/scratch/tree-monitoring/results/smooth_coreg OUT=/scratch/tree-monitoring/stri/smooth_coreg_global
mkdir -p $R logs
S=scripts/smooth_bundle_coreg.py
```

1. **Manifest.** Run it on a login node and read its summary.

   ```bash
   python $S manifest $R/manifest.csv
   ```

   Expect 90 24782016, 16 or 17 C3KW2X and 96 mavic mosaics: 202, or 203
   with the overlap file. The overlap file was copied from Earth03 to
   `stri/C3KW2X_overlap/` on gattaca2 on 2026-12-18 (md5 matches), so expect
   203. Check that `2024-03-06_mavic`, `2024-03-18_mavic` and
   `2023-10-24_c3kw2x` are listed.
2. **`load`.**

   ```bash
   N=$(( $(wc -l < $R/manifest.csv) - 2 ))
   sbatch -J load -A tree-monitoring -p compute --cpus-per-task=2 --mem=8G \
     --time=1:00:00 --array=0-$N%40 scripts/slurm/smooth_coreg_array.sh load
   ```

   - This reads about 0.5 TB once, and the cache is about 11 GB.
   - Afterwards, count the `.npz` files in `$R/cache` and re-run any task
     that left none.
3. **`measure`, on one node, with the cache on `/local`.**

   ```bash
   sbatch -J measure -A tree-monitoring -p compute --cpus-per-task=32 --mem=96G --time=6:00:00 \
     -o logs/smooth_coreg_measure_%j.out --wrap "
       mkdir -p /local/\$USER/smooth_coreg && rsync -a $R/cache/ /local/\$USER/smooth_coreg/cache/ &&
       python $S measure /local/\$USER/smooth_coreg/cache $R/obs_gap5.csv --max-gap 5 --jobs 32"
   ```

   - That is about 1,000 pairs, which should take well under an hour.
   - Resubmit if it stops: finished pairs are kept in `$R/obs_gap5.pairs/`.
   - Read the log for "failed" pairs.
4. **`fit`.**

   ```bash
   sbatch -J fit -A tree-monitoring -p compute --cpus-per-task=4 --mem=64G --time=12:00:00 \
     -o logs/smooth_coreg_fit_%j.out --wrap "
       python $S fit $R/cache $R/obs_gap5.csv $R/fit --models bs100,tiles --reference <SPEC>"
   ```

   - About 3.4 M patch offsets and 202 × 126 = 25,500 unknowns per component.
     That uses the conjugate-gradient solver, whose time at this size is
     not yet measured.
   - Read `fit_summary.csv`. On held-out pairs, bs100 had a median of
     0.112 m and a 90th percentile of 0.27 m on the test; tiles had 0.32 m
     and 0.81 m.
   - `fit` lists any mosaic without measurements; `warp` skips those.
5. **`warp`.**

   ```bash
   sbatch -J warp -A tree-monitoring -p compute --cpus-per-task=2 --mem=8G \
     --time=1:00:00 --array=0-$N%40 scripts/slurm/smooth_coreg_array.sh warp
   ```

   - Phantom tasks take about 2 min, mavic tasks about 7 min.
   - Disk: about 0.85 GB per phantom mosaic and 3.9 GB per mavic mosaic,
     so about 0.5 TB in all under `$OUT`.
   - Outputs are written to a `.tmp.tif` and renamed when complete, so a
     rerun skips finished mosaics and redoes interrupted ones.

## Tests on Earth03 (2026-12-18)

- **Manifest:** 203 mosaics, with the same-day ids as above.
- **`load` from the original files**, against the 28-flight cache read from
  the portal COGs: r 0.998, offset under 0.1 px (2 cm) on 2023-11-27
  (phantom) and 2024-04-09 (mavic).
- **`fit --reference`** with the 16 C3KW2X flights: the largest change in
  any prediction was 0.0 m, and the reference flights' mean field was 0.
- **`warp` of 2023-11-27 phantom**, with the 28-flight fit
  (`results/smooth_coreg/warp_test/`):
  - same transform, shape, CRS, bands and color interpretation as the
    source; overviews and tags present;
  - matches `render`'s crop of the same flight to 1-1.5 cm;
  - lines up with `render`'s 2023-11-14 crop to 3-14 cm in three 25 m
    windows (the cross-validated median is 0.11 m).
- **`warp` of 2024-04-09 mavic:** same grid, uint16, nodata 0, alpha values
  preserved, overviews readable.

## Run on gattaca2 (2026-12-18)

Outputs: 203 `*_smoothcoreg.tif` in `$OUT` (456 GB; deleted on
2026-12-20, superseded by the PPK-frame outputs); fit in `$R/fit`
(`--models bs100,tiles --reference release:C3KW2X`).

| Step | Job | Result |
|---|---|---|
| `manifest` | login node, 1 min | 203 rows: 90 24782016, 17 C3KW2X, 96 mavic; all paths exist (509 GB) |
| `load` | 20974246 | 203/203; 1.5 min and 85 MB per task; every mosaic ≥ 99.2% valid; cache 11 GB |
| `measure` | 20974480 | 1,000 pairs, none failed, 3.45 M patch offsets; 8.5 min on 32 CPUs, 25 GB. Pair median NCC ≥ 0.42; the lowest are long gaps (2018-05-23 → 2018-11/12, 2021 → 2021-07-02) and 2023-12-05 → 2024-01-09 |
| `fit` | 20974526 | 3.36 M offsets used; 34.5 min, 6.9 GB. bs100: fit median 0.105 m, held-out median 0.108 m, p90 0.266 m (raw 0.578 m); tiles: 0.214 m, p90 0.718 m. No mosaic without measurements. Per-flight held-out medians 0.067-0.183 m; the worst are 2018-2021 phantom flights and 2023-12-05 |
| `warp` | 20976195 | 203/203, at most 7 min and 2 GB per task; every output has its source's transform, shape, bands, dtype and CRS, plus overviews |

**Alignment check** (`$R/check/`: the warped manifest, then `load`,
`measure --max-gap 5` and `fit --models rigid`; jobs 20977428-30): raw
median offset 0.106 m and p90 0.268 m between warped flights, and a rigid
fit removes nothing more (0.106 m). Per-flight medians are 0.067-0.194 m,
the largest 2021-02-25, 2018-04-04 and 2018-12-26. No pair has a median
offset above 0.11 m.

## Re-run in the PPK mavic frame (done 2026-12-19)

The 2026-12-18 cache and patch offsets are reused: a frame change does not
alter any prediction, so the alignment check above holds for the new outputs
too. Only `fit` and `warp` are re-run. Use the same setup as "Run steps on
gattaca2" (`R`, `S`, the `flower` env, a repo checkout at or after the commit
that added `--reference-stat`).

1. **Check that the mavic metadata is on gattaca2.** `antenna:` reads
   `/scratch/tree-monitoring/stri/globus/metadata_all.csv`. If it is missing,
   copy it from Earth03 `flower/stri/globus/metadata_all.csv`.
2. **`fit`, without CV, into a new directory.** CV is unchanged by the frame
   (it was 0.108 m median, 0.266 m p90 for bs100 in the 2026-12-18 run).

   ```bash
   sbatch -J fit_ppk -A tree-monitoring -p compute --cpus-per-task=4 --mem=64G --time=4:00:00 \
     -o logs/smooth_coreg_fit_ppk_%j.out --wrap "
       python $S fit $R/cache $R/obs_gap5.csv $R/fit_ppk --models bs100,tiles --folds 0 \
         --reference antenna:PPK_Emlid --reference-stat median"
   ```

   - The log should say `reference frame: median of 57 flights`.
   - `fit_summary.csv` should match the 2026-12-18 `fit_med` (0.105 m for bs100).
3. **Check the RTK flights against the PPK ones** before warping, to decide
   between `antenna:PPK_Emlid` and `antenna:PPK_Emlid,RTK`. The RTK flights
   are mostly from late 2025 and may use a different base station.

   ```bash
   python - <<'PY'
   import json, sys, numpy as np, os
   sys.path.insert(0, 'scripts'); import smooth_bundle_coreg as sbc
   R = os.environ['R'] + '/fit_ppk'
   m = json.load(open(f'{R}/fit_meta.json')); ids = m['ids']
   coef = np.load(f'{R}/coef_bs100.npy'); f = sbc.Field(*sbc.MODELS['bs100']); b = sbc.BOUNDS
   x, y = np.meshgrid(np.arange(b[0] + 5, b[2], 10.), np.arange(b[1] + 5, b[3], 10.))
   u = sbc.eval_field(ids, f, coef, x.ravel(), y.ravel())
   for a in ('PPK_Emlid', 'RTK', 'none'):
       try:
           k = [ids.index(d) for d in sbc.reference_ids(f'antenna:{a}', ids, m['sources'])]
       except Exception:
           print(f'{a:>9}: no flights'); continue
       d = u[k]; s = d.mean(1); sh = d - s[:, None]
       rms = np.sqrt((sh ** 2).sum(2).mean(1))
       print(f'{a:>9}: n {len(k)}, mean shift ({s[:, 0].mean():+.2f}, {s[:, 1].mean():+.2f}) m, '
             f'shape RMS from the PPK median: median {np.median(rms):.2f}, max {rms.max():.2f} m')
   PY
   ```

   - PPK should be near (0, 0) with a shape RMS near 0.06 m, as on the test;
     `none` should be several times larger.
   - If RTK matches PPK (shift under about 0.1 m, similar shape RMS), re-run
     step 2 with `--reference antenna:PPK_Emlid,RTK`. Otherwise keep PPK only.
   - A PPK flight far from the rest is a bad reference flight. The median
     ignores a few, but note them here.
4. **`warp` into a new directory.** `warp` skips outputs that already exist,
   so do not reuse `$OUT`.

   ```bash
   export FIT=$R/fit_ppk OUT=/scratch/tree-monitoring/stri/smooth_coreg_global_ppk
   N=$(( $(wc -l < $R/manifest.csv) - 2 ))
   sbatch -J warp_ppk -A tree-monitoring -p compute --cpus-per-task=2 --mem=8G \
     --time=1:00:00 --array=0-$N%40 scripts/slurm/smooth_coreg_array.sh warp
   ```

   - `FIT` and `OUT` are read by `smooth_coreg_array.sh` from the environment,
     which `sbatch` passes on.
   - About 456 GB more. Each output's tags should include
     `smoothcoreg_reference=antenna:PPK_Emlid` and
     `smoothcoreg_reference_stat=median`.
   - The C3KW2X-frame outputs in `stri/smooth_coreg_global` were deleted
     on 2026-12-20, after this re-run's checks.
5. **Quick frame check.** Two warped mosaics should differ from the
   2026-12-18 ones by one smooth field, the same for every flight (the change
   of frame): compare one phantom and one mavic flight with `measure` or in
   QGIS. Warped PPK mavic flights should sit within about 0.1-0.2 m of their
   global mosaics, since their fields are close to the PPK median.

### How the frame was built

The frame is a gauge choice made inside `fit`; nothing else in the pipeline
depends on it. With commit `fd8bdbb` (which also made `antenna:` find the
metadata on gattaca2, rather than only on Earth03):

1. **Fields up to a common field.** `fit` solves one bs100 field per flight
   (126 B-spline coefficients per component) from the 3.36 M patch offsets of
   the 2026-12-18 run (`$R/cache`, `$R/obs_gap5.csv`). The offsets only
   constrain differences between flights, so the solution is fixed only up to
   one field added to every flight.
2. **The reference flights.** `--reference antenna:PPK_Emlid` reads
   `stri/globus/metadata_all.csv`, keeps the `rgb` products of drone `M3M`,
   and maps each date to its `antenna` column (blank = `none`). The mavic
   mosaics of the manifest whose date maps to `PPK_Emlid` are the reference:
   57 flights, against 26 `RTK` and 13 `none`. Their ids are listed in
   `$R/fit_ppk/fit_meta.json` (`reference_ids`).
3. **The gauge.** `--reference-stat median` takes, for each coefficient, the
   median over the 57 reference flights and subtracts it from all 203
   flights. The reference flights' median coefficients are then exactly 0, so
   the median PPK flight is undeformed: the output frame is the PPK mavic
   global frame with each flight's own error removed by the median.
   Predictions do not change: `fit_med` is 0.105 m for bs100 and 0.213 m for
   tiles, the same to all printed digits as the 2026-12-18 fit, and the
   change of frame is the same field for every flight (below).
4. **Recorded.** `fit_meta.json` holds `reference`, `reference_ids`,
   `reference_stat` and the commit. Every output carries the GeoTIFF tags
   `smoothcoreg_reference=antenna:PPK_Emlid`,
   `smoothcoreg_reference_stat=median` and `smoothcoreg_fit_commit=fd8bdbb`.

To rebuild the frame, or another one, re-run step 2 with a different
`--reference`/`--reference-stat` and then step 4; the cache and offsets do
not change.

### Results

| Step | Job | Result |
|---|---|---|
| metadata | — | `stri/globus/metadata_all.csv` copied from the Mac on 2026-12-19; `antenna:` selects 57 PPK, 26 RTK and 13 uncorrected flights, as on Earth03 |
| `fit` | 21000897 | No CV; 6.3 min, 7.2 GB. Log: `reference frame: median of 57 flights (antenna:PPK_Emlid)` |
| RTK check | login node | below; decided to keep PPK only |
| `warp` | 21000951 | 203/203, at most 7 min and 2 GB per task, 458 GB in `stri/smooth_coreg_global_ppk`. Every output has its source's transform, shape, bands, dtype, CRS and nodata, plus overviews, and the tags above |
| frame check | 21001174 | below |

**RTK against PPK** (the script of step 3, bs100 fields on a 10 m lattice):

| Flights | n | Mean shift from the PPK median | Shape RMS from the PPK median: median | p90 | max |
|---|---|---|---|---|---|
| PPK | 57 | (+0.00, -0.03) m | 0.08 m | 0.24 m | 1.13 m (2025-02-24) |
| RTK | 26 | (-0.03, -0.20) m | 0.08 m | 0.19 m | 0.33 m (2024-12-03) |
| none | 13 | (-0.12, -0.31) m | 0.75 m | | 1.11 m |

- The RTK flights (2024-11-25 to 2026-01-12) have the shape of the PPK ones
  but sit 0.20 m south of them, past the 0.1 m threshold, so they were left
  out of the reference. Adding them would move the frame about 0.06 m south
  without improving its shape.
- One bad PPK flight: 2025-02-24, 1.13 m RMS from the PPK median in shape
  (as far as an uncorrected flight) and shifted (-0.27, -0.75) m. Its
  metadata says `PPK_Emlid` but its processing comment says "No antenna
  info", so it was probably not corrected. No other PPK flight is above
  0.30 m. The median makes one bad flight harmless; it was not removed.
- The uncorrected flights are about 9 times further in shape than PPK or RTK,
  as expected.

**Frame check.**

- **Against the C3KW2X frame.** The change of frame, the PPK-frame field
  minus the C3KW2X-frame field, is the same for all 203 flights to 4e-15 m,
  as it must be. Features in the PPK-frame mosaics sit on average 1.00 m east
  and 0.38 m south of where they are in the C3KW2X-frame mosaics, with a
  smooth deformation on top (0.90 m RMS after the mean shift, at most 3.0 m
  in all).
- **In the images.** Each new output was loaded and measured against its
  C3KW2X-frame output (`$R/frame_check/`, 128 px patches) for 2023-11-27
  phantom and 2024-04-09 mavic. The measured offsets match the predicted
  change of frame to a median of 0.011 m and 0.009 m (p90 0.020 m and
  0.018 m), with median offsets (+0.83, -0.42) m in both.
- **PPK flights stay near their global mosaics.** In the new frame, a PPK
  flight's field has a median magnitude of 0.18 m over the plot (median over
  flights; p90 0.34 m), so warped PPK mosaics sit within about 0.2 m of their
  global mosaics. The worst is 2025-02-24 at 1.23 m.

The alignment check of the 2026-12-18 run (median 0.106 m between warped
flights) holds for these outputs, since only the frame changed.

The C3KW2X-frame outputs in `stri/smooth_coreg_global` (456 GB) were
deleted on 2026-12-20. Their fit (`$R/fit`, with CV) and the alignment check
(`$R/check/`) are kept; `warp` from `$R/fit` rebuilds them if needed.

## Checks after the run

- **Alignment.** Make a manifest of the warped files: copy
  `$R/manifest.csv` and point each `path` at its file in `$OUT` (`manifest`
  itself only knows the STRI layout). Then run `load` (into a new cache),
  `measure` and `fit --models rigid` on it. The leftover patch offsets should have a median near 0.1 m
  and no flight should stand out. Plot each flight's median residual
  against date to find bad flights: low-correlation dates, clouds and haze,
  or the first mavic flights.
- **Shape.** Copy the warped 2023-11-27 mosaic to the Mac and compare it with
  `figs/20261218_smooth_coreg/local_warp_example1_grid.jpg` at 626567 E,
  1012129 N. The crown should keep its shape and its place among its
  neighbors. Then copy a few flights and flick through them in QGIS.
- **Bending.** Per flight, the field's p95 deviation from its own median was
  0.8-2.6 m in the test. Larger values, or a field that is unconstrained at
  the plot edge, point to a flight with few good pairs. Add longer pairs
  (`--max-gap`) or check that flight by eye.

## After the run: what changes downstream

- **Outlines.** Every outline set is in some flight's frame (see "Which crown
  outlines fit which drone mosaics" in [data_sources.md](data_sources.md)).
  Each needs to be moved into the new frame with the field of the flight it
  was drawn on:
  - the dated map: C3KW2X local, so first C3KW2X local → global, then the
    field;
  - the 2022-09-29 map: 24782016 global 2022-09-29;
  - AVUELO: mavic global. In the PPK mavic frame its field is small, since a
    PPK flight's field has a median magnitude of 0.18 m in that frame (p90
    0.34 m); check its own flight's field before skipping the transform;
  - Vicente's tile polygons: global moved by one translation per tile and
    date.

  A polygon drawn on flight d's global mosaic at x moves to g, where
  g + u_d(g) = x. Iterate g ← x − u_d(g) from g = x; 3 iterations
  converge, since u varies by under 1% per meter. **Written 2026-12-20:**
  `scripts/outline_frames.py`, documented in
  [outline_frames.md](outline_frames.md), with the cube and local-frame
  steps and a `check` subcommand (measure_outline_fit's metrics). Tested
  with the 28-flight fit; the PPK-frame run needs `fit_ppk`'s
  `coef_bs100.npy` and `fit_meta.json` on Earth03.
- **Products to rebuild.** These read the global mosaics or their outlines:
  the drone crown classifications, `crowns_merged_dates.gpkg`, and the
  portal COGs (`make_cogs.py`). The audit in
  [handoff_outline_frame_mismatch.md](handoff_outline_frame_mismatch.md)
  lists every place where outlines meet a raster.
- **Vicente.** Send him the frame and the field coefficients (or the
  vector transform) along with the mosaics, so he can move his verified
  polygons rather than redraw them.

## Open decisions

- Whether to drop 2025-02-24 from the reference set. The median already
  discounts it, so this would change the frame very little.
- Whether to check the frame's absolute position against the airborne LiDAR or
  the mavic `coreg_info.pkl` shifts.
- Control spacing: 100 m was chosen because it is clearly coarser than any
  crown. On held-out pairs, 50 m gained 0.004 m and 25 m gained 0.011 m.
- Whether the outputs replace the global mosaics in the portal and pipeline,
  or sit beside them as another dataset.
