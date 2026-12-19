# Handoff: joint smooth co-registration of the full-resolution global mosaics on gattaca2

Status as of 2026-12-18: the method is tested on 28 flights, using the
portal's 8-bit browser copies at 0.2 m ([smooth_bundle_coreg.md](smooth_bundle_coreg.md)).
No full-resolution GeoTIFF has been written yet. Before a gattaca2 run,
`scripts/smooth_bundle_coreg.py` needs the four changes in "Code changes"
below. The run steps after that assume those changes are made.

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

## What exists

`scripts/smooth_bundle_coreg.py` (committed 5e68125, 751b5f1):

| Subcommand | Does | Tested |
|---|---|---|
| `load` | Reads each flight as band-passed luminance at 0.2 m on a common grid (`BOUNDS`, the phantom 50 ha extent) into `cache/<date>.npz` (~56 MB each) | Only from the portal COGs (`COG_DIR`, which has overviews) |
| `measure` | Pairs flights up to `--max-gap` places apart in date order. Takes a rigid whole-plot offset, then patch offsets (25.6 m patches every 12.8 m, about 3,400 per pair) by cross-correlation, in chunks (about 1.3 GB per worker). Writes one CSV per pair to `<out>.pairs/`, so a rerun resumes | Yes, 125 pairs |
| `fit` | Solves the per-flight fields for the listed models: Huber IRLS, curvature penalty `--lam`, sum of fields held at 0. Cross-validates over whole pairs and writes `coef_<model>.npy`, `fit_summary.csv`, `obs_cv.csv` | Yes, 28 flights, 7 models |
| `render` | Writes crops: global, local and warped side by side, plus GIFs | Yes |

The field convention is that ground point g appears at g + u_d(g) in flight
d's global mosaic. So the output pixel at g samples the global mosaic at
g + u_d(g).

## Code changes needed before the run

1. **Read the original mosaics from a manifest.**
   - Replace `COG_DIR` with a CSV, with one row per mosaic: `id, date, sensor,
     path`. `id` must be unique. Use `<date>` for most flights and
     `<date>_mavic` for the two mavic flights on the same day as a phantom
     flight (2024-03-06 and 2024-03-18).
   - Keep both versions of those two days. Same-day pairs tie the cameras
     together better than any other pair. If `C3KW2X_overlap/BCI_50ha_2023_10_24_global.tif`
     is copied to gattaca2, add it too as `2023-10-24_c3kw2x`. The two
     releases' 2023-10-24 global mosaics are the same image moved rigidly,
     so that pair is a near-exact tie between the releases.
   - Key the cache, the pair files and `fit_meta.json` by `id`, not by date.
   - Build the manifest by globbing on gattaca2:
     - `/scratch/tree-monitoring/stri/24782016/BCI_50ha_timeseries_global_alignment/BCI_50ha_*_global.tif`
       (90);
     - `/scratch/tree-monitoring/stri/C3KW2X/BCI_50ha_timeseries_global_alignment/*_global.tif`
       (16; on Earth03 the C3KW2X files are filed by suffix, see its
       `README_local.md`, so check that the 16 dates come out right);
     - `/scratch/tree-monitoring/stri/globus/RGB/BCI_50ha_*_M3M_aligned_global_RGB.tif`
       (96).
   - Don't use `crown_viewer_imagery.drone_file` on gattaca2: through
     `plot_update_figures.py` it hardcodes `/Volumes/Earth03/flower`.
2. **Make `load` read files without overviews.** The originals are not
   cloud-optimized, so a decimated read goes through the whole file
   (1.2 GB phantom, 3-5 GB mavic).
   - Read in row strips at full resolution, block-average to 0.2 m, and
     keep memory under a few GB.
   - Validity: phantom has no alpha (band 4 is height), so use RGB > 0, as
     now. Mavic is uint16 with an alpha band, so use alpha > 0. Luminance
     scale doesn't matter, because the band-pass is normalized.
   - Paths: take `--manifest` and an output directory; default data
     paths should come from `util.data_root()`, which finds
     `/scratch/tree-monitoring`. The same goes for the `STRI` path used by
     `render`.
3. **Choose the reference frame (`fit --reference`).** The data constrain
   only differences between flights. Any common smooth field can be added to
   every flight, and that choice sets the frame of the output.
   - Now: the mean field over all flights is 0, so the frame is the average
     of all the flights' global frames. That average has no meaning of its
     own.
   - Change: after solving, subtract the mean field of a chosen set of
     flights from every flight. That set's average global frame then
     becomes the output frame.
   - Which set is **your decision**. All flights is the simplest. The 16
     C3KW2X flights keep the output closest to the 2024 release, which the
     dated map and Vicente's phantom tiles both derive from. The mavic
     flights match AVUELO 2025. Note that 24782016 and C3KW2X global differ
     by (+1.24, +4.50) m.
4. **Add a `warp` subcommand** that writes the full-resolution GeoTIFFs.
   - Per mosaic: keep its own grid, meaning the same CRS, transform, size,
     bands and dtype. The outputs then drop into the existing pipeline
     (crown classification, `make_cogs.py`) in place of the global
     mosaics.
   - Evaluate u_d on a coarse lattice (every 2 m is ample for a 100 m
     spline) and interpolate bilinearly to each block.
   - Process in strips of about 1,024 rows. Read the source window as the
     strip's footprint plus a margin of max |u_d| + 1 m (|u| reached 5 m in
     the test, so use about 8 m).
   - Resample all bands, including the phantom height band. Use bilinear
     for image and height, and nearest for alpha. Write nodata where the
     sample falls outside the source.
   - Output: tiled GeoTIFF, DEFLATE with a predictor, `BIGTIFF=IF_SAFER`,
     with overviews. Name it `BCI_50ha_<YYYY_MM_DD>_<sensor>_smoothcoreg.tif`.
   - Record the model, reference set and git commit in the GeoTIFF tags.
   - Test it on one flight on the Mac first. Compare a `render` crop with
     the same crop from the warped GeoTIFF; they should match to within
     resampling.

Optionally, add a small `transform-vectors` helper for outlines. A polygon
drawn on flight d's global mosaic at x moves to g, where g + u_d(g) = x.
Iterate g ← x − u_d(g) from g = x; 3 iterations converge, since u varies
by under 1% per meter. This is needed to bring existing outlines (the dated
map, Vicente's polygons) into the new frame (see "After the run").

## Run steps on gattaca2

Paths: `R=/scratch/tree-monitoring/results/smooth_coreg` and
`OUT=/scratch/tree-monitoring/stri/smooth_coreg_global`. Use the `flower`
env (`source ~/miniconda3/etc/profile.d/conda.sh; conda activate flower`).
It needs `scipy`, `rasterio`, `scikit-image`, `pandas` and `click`, which are
all already installed there. Pull the repo there first.

1. **Manifest.** Build it on a login node and check that it has 204 rows: 202
   flights plus the two same-day mavic flights. Add 205 if the C3KW2X
   2023-10-24 global mosaic was copied over.
2. **`load`, as a Slurm array with one task per manifest row.**
   - Resources: `--cpus-per-task=2 --mem=16G --time=1:00:00 -p compute
     -A tree-monitoring --array=0-203%40`.
   - I/O bound: about 0.5 TB is read once. The cache is about 11 GB.
   - Re-run any task that leaves no `.npz`.
3. **`measure`, one job on one node.**
   - `--max-gap 5` gives about 1,000 pairs.
   - Resources: `--jobs 32`, `--cpus-per-task=32 --mem=96G --time=6:00:00`.
   - At about 9 s per pair per worker on the Mac, this should finish within
     an hour.
   - Copy `$R/cache` to `/local` first and point `measure` at the copy.
     Each pair loads two 56 MB files, and GPFS is slow for repeated reads.
   - Resumable: resubmit if it stops.
4. **`fit`, one job.**
   - First `--models bs100` with `--folds 5` and the chosen `--reference`.
     Optionally also `bs50` and `tiles`, for the comparison table.
   - About 3.5 M patch offsets and 204 × 126 = 25,700 unknowns per
     component, so it uses the conjugate-gradient path.
   - Resources: `--cpus-per-task=4 --mem=64G --time=12:00:00`. The
     28-flight fit of all 7 models took 15 min and 2.3 GB.
   - Check `fit_summary.csv`: on held-out pairs, the median should be near
     0.11 m and the 90th percentile near 0.27 m, as in the test. Flights
     far apart in time can have weaker matches, which could raise both
     numbers.
5. **`warp`, as an array with one task per manifest row.**
   - Resources: `--cpus-per-task=4 --mem=24G --time=2:00:00 --array=0-203%40`.
   - A mavic strip of 1,024 × 24,537 px × 4 bands in float32, plus its
     coordinate grids, is about 2 GB.
   - Disk: plan for about the size of the inputs (~0.5 TB) under `$OUT`.
     GPFS has room.

## Checks after the run

- **Alignment.** Run `load` and `measure` again on the warped outputs, with
  a fit of `rigid` only on them. The leftover patch offsets should have a
  median near 0.1 m and no flight should stand out. Plot each flight's
  median residual against date to find bad flights: low-correlation dates,
  clouds and haze, or the first mavic flights.
- **Shape.** Re-run the local-warp example (2023-11-27 at 626567 E,
  1012129 N). The scripts are in
  `/Volumes/Earth03/flower/results/smooth_coreg/local_warp/scripts/`, and
  `render` can work on the new files. The crown should keep its shape and its
  place among its neighbors, as in `local_warp_example1_grid.jpg`.
- **Bending.** Per flight, the field's p95 deviation from its own median was
  0.8-2.6 m in the test. Larger values, or a field that is
  unconstrained at the plot edge, point to a flight with few good pairs.
  Add longer pairs (`--max-gap`) or check that flight by eye.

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

- The reference set for the output frame (code change 3).
- Control spacing: 100 m was chosen because it is clearly coarser than any
  crown. On held-out pairs, 50 m gained 0.004 m and 25 m gained 0.011 m.
- Whether the outputs replace the global mosaics in the portal and pipeline,
  or sit beside them as another dataset.
