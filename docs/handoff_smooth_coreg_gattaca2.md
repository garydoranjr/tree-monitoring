# Handoff: joint smooth co-registration of the full-resolution global mosaics on gattaca2

Status as of 2026-12-18: the method is tested on 28 flights
([smooth_bundle_coreg.md](smooth_bundle_coreg.md)). The full-resolution
pipeline is written and was tested on Earth03 on one phantom and one mavic
mosaic (see "Tests on Earth03"). It ran on gattaca2 on 2026-12-18 on all 203
mosaics in the `release:C3KW2X` frame and passed the alignment check (see
"Run on gattaca2"). The shape check on the Mac and the outline transform are
still to do.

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
| `fit CACHE OBS.csv FIT --models bs100 --reference SPEC` | Solves the fields (Huber IRLS, curvature penalty), with cross-validation over whole pairs (`--folds 0` skips it). `--reference` sets the output frame (next section). Writes `coef_<model>.npy`, `fit_summary.csv`, `obs_cv.csv`, and `fit_meta.json` (ids, reference, sources, commit) | 28 flights, all 7 models with CV: 15 min, 2.3 GB |
| `warp FIT OUT --manifest M --index N` | One mosaic: writes `BCI_50ha_<YYYY_MM_DD>_<release>_smoothcoreg.tif` on the **source's own grid**, with the same size, bands, dtype, nodata and color interpretation. Evaluates the field on a 2 m lattice, held constant beyond the fitted extent, then resamples in strips of 512 rows: bilinear for image and height, nearest for mavic alpha. Output is a tiled DEFLATE GeoTIFF with overviews 2-64, tagged with the model, reference, commit and source | phantom 2023-11-27: 2.1 min, 2.5 GB, 0.85 GB out; mavic 2024-04-09: 6.6 min, 3.0 GB, 3.9 GB out |
| `render` | Crops and GIFs for figures. Reads the **portal COGs**, so use it on the Mac | |

`scripts/slurm/smooth_coreg_array.sh load|warp` runs `load` or `warp` as a
Slurm array, with one manifest row per task.

## Choosing the output frame (`--reference`)

The data constrain only differences between flights. Any common smooth field
can be added to every flight, and that choice sets the frame of the output.
`--reference` subtracts the mean field of a set of flights, so their
average global frame becomes the output frame. Predictions are unchanged;
this was checked to 0.0 m on the test fit.

| `--reference` | Output frame | Notes |
|---|---|---|
| `all` (default, as in the test) | average of all flights | Simplest; has no meaning of its own |
| `release:C3KW2X` | average of the C3KW2X global flights | Closest to the 2024 release, which the dated map and Vicente's phantom tiles derive from. On the 28-flight test it sat (-0.41, -0.79) m from `all` |
| `sensor:mavic` or `release:M3M` | average of the mavic global flights | The frame AVUELO 2025 was drawn in |
| comma-separated ids | average of those flights | |

**This is your decision.** Note that 24782016 and C3KW2X global differ by
(+1.24, +4.50) m. Choosing a different frame later only means re-running
`fit` (without CV) and `warp`.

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

Outputs: 203 `*_smoothcoreg.tif` in `$OUT` (456 GB); fit in `$R/fit`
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
  - AVUELO: mavic global;
  - Vicente's tile polygons: global moved by one translation per tile and
    date.

  A polygon drawn on flight d's global mosaic at x moves to g, where
  g + u_d(g) = x. Iterate g ← x − u_d(g) from g = x; 3 iterations
  converge, since u varies by under 1% per meter. **Not written yet.**
  Use `measure_outline_fit.py` on the new mosaics to confirm.
- **Products to rebuild.** These read the global mosaics or their outlines:
  the drone crown classifications, `crowns_merged_dates.gpkg`, and the
  portal COGs (`make_cogs.py`). The audit in
  [handoff_outline_frame_mismatch.md](handoff_outline_frame_mismatch.md)
  lists every place where outlines meet a raster.
- **Vicente.** Send him the frame and the field coefficients (or the
  vector transform) along with the mosaics, so he can move his verified
  polygons rather than redraw them.

## Open decisions

- The reference set for the output frame (`--reference`).
- Control spacing: 100 m was chosen because it is clearly coarser than any
  crown. On held-out pairs, 50 m gained 0.004 m and 25 m gained 0.011 m.
- Whether the outputs replace the global mosaics in the portal and pipeline,
  or sit beside them as another dataset.
