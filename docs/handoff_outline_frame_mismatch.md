# Handoff: crown outlines are read in the wrong frame on most drone and Planet products

Status as of 2026-12-15: audited and measured, not fixed. Nothing downstream
has been rebuilt.

## The problem

Each crown outline set was drawn on one mosaic. It lines up only with mosaics
in that mosaic's coordinate frame. The frames and the measured offsets are in
"Which crown outlines fit which drone mosaics" in
[data_sources.md](data_sources.md). In short:

- The **dated map** (`crowns_20240803`, 106 phantom dates) and
  `flowering_dataset.gpkg` were drawn on the **C3KW2X local** mosaics.
- We hold C3KW2X versions only for its 16 new dates (2023-10-31 to
  2024-03-18). The other 90 phantom flights come from the **24782016**
  release, a separate processing. On those flights the dated map is off by a
  different, nearly uniform shift on each flight: 0.7 m (2023-05-23) to
  4.6 m (2023-10-24) on the eight flights measured.
- The **2022-09-29 map** (24784053), which the Planet model uses, was drawn on
  the **24782016 global** mosaic of 2022-09-29. It sits a constant
  (-2.75, +0.55) m from the dated map.
- **Mavic** has only global alignment. The copied 2024-03-18 outlines are off
  by (+1.2, -1.0) m on 2024-12-10.

This handoff lists every place where outlines meet a raster, says which are
consistent and which are not, and gives the fix.

## Audit: where outlines meet rasters

Offsets are the shift the outlines need to fit, (east, north). They are
measured with `scripts/measure_outline_fit.py` unless marked "derived". A
derived value is computed from the constant 2022-map-to-dated-map offset.

### Consistent: no action needed

1. **Drone SegFormer training masks**
   (`generate_drone_image_masks.py` → `vicente_202509/{flower,decid,crown}_masks`).
   - The image chips in `vicente_202509/images/` are not from 24782016.
     Phase-correlated against the 24782016 mosaics of the same flight, they
     sit off by that flight's dated-map offset: about 2.0-2.3 m on
     2021-03-25, 0.8 m on 2023-05-23 and 4.3-5.6 m on 2023-10-24. So they
     were cut from the C3KW2X-frame mosaics.
   - The masks are rasterized from `flowering_dataset.gpkg`, which is in that
     same frame, so masks and images agree.
   - One side effect: the model was trained on C3KW2X local chips and is
     applied to 24782016 imagery on 90 flights. On 2023-10-24 the two
     releases share one orthomosaic (the global mosaics match at r 0.98 after
     a rigid shift), so the domain difference is at most the resampling of
     C3KW2X's local warp. This is outside this handoff.
2. **Drone classification rasters** (`crown_classification.py` +
   `merge_classifications.py` → `results/classifications/*_classifications.tif`).
   - Outlines only place the crop windows. Each window is the polygon's
     bounding box plus 100 px (4.5 m), at least 512 px, and the model's
     output covers the whole window. Overlapping windows are averaged with
     Gaussian weights.
   - So the rasters are in the mosaic's own frame. The only possible gap is
     where an outline is more than 4.5 m off, which can leave crown edges NaN.
   - The configs in `config/` place windows with the 2022 map: about 3 m off
     on C3KW2X (derived) and about 4.2 m on mavic (derived). Nothing records
     which map the January 2026 run on the 90 24782016 flights used. Step 3
     checks the NaN fraction inside crowns.
3. **Planet training chips** (`apply_drone_labels_coreg.py`, 50 ha and AVA).
   - Labels are the classification rasters, and each Planet scene is
     coregistered to the same ortho the raster came from. No outlines are
     involved: the "crown mask" in the chips is the event mask.
4. **Planet detection rasters** (`pred/<scene>.pred.tif`, `pred_coreg.tif`).
   These are pixel-level only.
5. **AVA plot.** `BCI_ava_crownmap_timeseries.gpkg` fits the AVA local mosaics
   at (0.0, 0.0) m (2021-03-25, 2025-01-28). On the AVA global mosaics, which
   its classification run used, it is 0.3-0.85 m off. This is minor; fix it
   only if AVA crown tables are ever used.

### Affected

| # | Product | Outlines | Read over | Error |
|---|---|---|---|---|
| A | `results/crown_classifications.nc4` (`extract_crown_stats_from_masks.py`), 90 of 106 dates | dated map | 24782016 local classification rasters | each flight's dated offset: 0.7-4.6 m on the 8 measured. The 16 C3KW2X dates fit |
| B | `results/crown_classifications_mavic.nc4` | `crowns_mavic_dates.gpkg` | mavic global rasters | about 1.5 m (2024-12-10); other dates not measured |
| C | Planet apply crown rows: `crowns/<scene>.csv` → `crown_timeseries.csv` of every apply run (`202610_temporal_apply_cal`, ...) | 2022 map + the scene's AROSICS shift | Planet scene coregistered to the **nearest drone ortho** (24782016 local, C3KW2X local or mavic global) | the 2022 map's offset on that ortho: e.g. ~4.6 m (2018-11-26), ~0.9 m (2021-03-25), ~6 m (2023-10-24, measured), ~2.8 m on C3KW2X and ~4.2 m on mavic (derived). Planet pixels are 3 m. Scenes that did not coregister (`coreg_ok = false`) are in raw Planet geometry and unaffected by this fix |
| D | Crown pixel series and temporal model: `build_crown_pixel_series.py` → `crown_series_20261029`, `train_crown_pse_ltae.py`, `eval_crown_temporal_cv.py` | as C, shrunk by `--buffer 1` m | as C | inputs as C; labels come from A and B (`load_drone`) |
| E | `plot_spatial_eval.py`, the crown ROC of the head-to-head benchmark | dated map of the chip's flight + the scene's AROSICS shift | ground-truth event masks from the classification rasters | that flight's dated offset. Crown labels (≥ 50 % of pixels in the mask) are noisier than they should be |
| F | `results/crowns_merged_dates.gpkg` (`build_merged_crownmap.py`) | mixed: dated / `flowering_dataset` rows, Paulino rows snapped to the dated map, AVUELO rows (~1.1 m east), 2022-map rows (2.75 m west) | anything that reads it | rows from different sources are in different frames |
| G | Portal: labeling tool outlines, results page outlines, predictions and queues (`build_db.py` reads A and B) | dated map / 2022 map | global COGs | see "What this means" in `data_sources.md` |

Downstream of A-D and needing a rerun after them:
- `drone_planet_phenology.py` (correlations, species heatmaps)
- `individual_phenology.py`
- `plot_planet_drone_timing.py` (paper timing figure; also needs the temporal CV
  crown tables and the `drone_planet_phenology.py fit` tables rebuilt first)
- `plot_crown_species_comparison.py`
- `compare_classifications_to_gt.py` and `plot_drone_classifier_eval.py`: the
  drone classifier's evaluation scores come from A and B
- `make_crown_timeseries_html.py` and `portal/results/build.py`
- every figure and caption built from these

Display only (overlays may look off; fix when convenient):
- `crown_viewer_imagery.py` / `serve_crown_timeseries.py`
- `plot_study_area_figure.py`, `plot_update_figures.py`, `make_update_deck.py`
- the gallery chips of `compare_classifications_to_gt.py`

Not audited, because no current product uses them: `crown_extractor.py`,
`coreg_crown_sequence.py`, `match_crowns_to_labels.py`,
`extract_labeled_crowns.py`.

## How much it matters (product A)

The 2023-10-24, 2022-09-29 and 2023-05-23 classification rasters were read
with the dated map as used now, and again with the map moved by that flight's
measured offset. Means are per crown, over 2,343-2,345 crowns.

| Flight (offset) | Band | r, as used vs moved | crowns > 0.5, as used → moved |
|---|---|---|---|
| 2023-10-24 (4.6 m) | deciduous | 0.771 | 12 → 22 |
| | flowering | 0.876 | 8 → 12 |
| 2022-09-29 (2.3 m) | deciduous | 0.988 | 9 → 12 |
| | flowering | 0.964 | 2 → 8 |
| 2023-05-23 (0.7 m) | deciduous | 0.998 | 158 → 164 |
| | flowering | 0.999 | 28 → 31 |

- Most crowns have no event, so their means barely change: the median
  absolute change is ≤ 0.001.
- **Crowns with an event are the ones misread.** Reading partly off the crown
  dilutes the event with neighboring pixels, so events are undercounted.
- This bias is systematic. It also feeds every evaluation of the drone
  classifier against manual labels on these flights, because the scores come
  from these tables.

The script is in "Reproducing" below.

## Recommended plan

Do this together with
[handoff_drone_probability_readout.md](handoff_drone_probability_readout.md).
Both need the per-crown tables re-extracted, so do it in one pass.

1. **Measure an offset for every mosaic.**
   - Extend `scripts/measure_outline_fit.py`:
     - a `--csv` option that writes the per-tile rows (tile center, dx, dy,
       for both metrics);
     - a batch mode over a list of (mosaic, date) pairs.
   - Run the dated map against:
     - the 90 24782016 local mosaics (A, C, D, E)
     - the 16 C3KW2X local mosaics (expected about 0; confirms the frame)
     - the 96 mavic global mosaics, with `crowns_mavic_dates.gpkg` (B, C, D)
     - for the portal (G), the 90 24782016 and 16 C3KW2X global mosaics
   - Write the results to `results/outline_offsets/` with one row per mosaic:
     median dx, dy and IQR, plus the per-tile CSVs.
   - Cost: about 5 minutes per mosaic on Earth03 (I/O-bound; the mosaics read
     slowly in windows). Run it on gattaca2 against `/scratch/tree-monitoring/stri`
     instead; read [gattaca2_cluster.md](gattaca2_cluster.md) first.
   - A flight whose median sits at `--max-shift` needs a larger search.
2. **Decide rigid versus field.**
   - Within a flight the tile IQR is 0.1-0.9 m against offsets of 1-5 m on
     the flights first measured, so a rigid per-flight shift removes most of
     the error there. **But on 2023-10-24 the east IQR is 1.4-2.0 m** on
     both 24782016 mosaics and on C3KW2X global. That is the C3KW2X local
     warp, which the dated map carries (data_sources.md). Check the IQR on
     every flight before choosing rigid.
   - Where both C3KW2X alignments of a flight are available, the field can be
     measured image to image (C3KW2X local against C3KW2X global, then the
     rigid release shift), which is more precise than fitting outlines.
   - Where the IQR is large (mavic, local-versus-global), interpolate a smooth
     field from the tile medians instead.
   - Either way, write one product: `results/crowns_dated_by_mosaic.gpkg`, the
     dated map moved into each mosaic's frame, with a `mosaic` column. A new
     script, e.g. `scripts/shift_crowns_to_mosaics.py`, should read the
     offsets from step 1.
3. **Re-extract the drone crown tables (A, B)** with
   `extract_crown_stats_from_masks.py` on the moved outlines.
   - Do this in the same pass as the read-out fix.
   - Before trusting a flight, check the NaN fraction inside the moved
     outlines (audit item 2).
   - Write new `.nc4` files; do not overwrite the old ones.
   - Compare old and new: event counts per flight, and the classifier
     evaluation against Vicente's and Paulino's labels.
4. **Planet crown rows (C) without rerunning the model.**
   - `apply_planet_maskrcnn.py crown_rows` and
     `build_crown_pixel_series.py crown_index` already translate the crowns by
     the scene's AROSICS shift. Add the outline offset of the ortho the scene
     was coregistered to: the coreg JSON records the ortho.
   - That offset is the 2022 map's offset on that ortho. Either measure it
     directly or take the dated offset plus (+2.75, -0.55) m.
   - Alternatively, switch both scripts to the moved dated map of that ortho
     (step 2), which also gives per-flight outlines.
   - Extend the `rescore` command to re-score every coregistered scene from
     its saved `pred.tif`. No model runs. Then run `concat`.
   - Leave `coreg_ok = false` scenes unchanged.
5. **Rebuild the crown pixel series and retrain the temporal model (D).**
   Rerun `build_crown_pixel_series.py` (no model), then the PSE-LTAE training
   and temporal CV, with the new labels from step 3
   ([crown_temporal_model.md](crown_temporal_model.md)).
6. **Fix `plot_spatial_eval.py` (E).** Add the flight's offset to the
   translation in `crown_table`, then regenerate its figures.
7. **Make the merged crown map one frame (F).**
   - In `build_merged_crownmap.py`, move the 2022-map rows by (+2.75, -0.55) m
     and the AVUELO rows by their measured field (about (-1.1, 0) m, larger in
     the east) into the dated-map frame.
   - Record the frame in `provenance`.
8. **Portal (G).**
   - `app/export.py files`: write each flight's outlines moved into that
     flight's COG frame (the global offsets from step 1).
   - `results/build.py`: write the 2022 map moved per flight.
   - Saved outline edits were drawn in the COG frame of their flight. Convert
     them back to the dated-map frame (subtract the flight's offset) when they
     are exported for training.
   - Redeploy with `portal/deploy/deploy.sh data` and `code`, only when the
     user approves.
9. **Rerun the downstream analyses**, regenerate the affected figures and
   update `data_sources.md` and the README.

**Alternative for phantom.** Fetch the C3KW2X local versions of the 90 older
flights (about 1.2 GB each, about 110 GB) and run the corrected inference on
them. Phantom outlines would then fit by construction. But every Planet
coregistration against 24782016 orthos (training chips, coreg JSONs) would
have to be redone, and mavic would still need step 1. Moving the outlines
(steps 1-2) changes no model output and keeps all existing coregistrations
valid, so it is the recommended route.

**Options considered and rejected.**

- **Rebuild the portal COGs (and other products) from the 24782016 local
  mosaics instead of the global ones.** This was the first guess: that the
  outlines are "local" and the portal shows "global". It does not help. The
  dated map is in the C3KW2X frame, not the 24782016 local frame, and on 24782016
  flights local and global differ by only 0.3-0.9 m. The dated map is about as
  far off on both: on 2023-10-24 it is (+1.9, +4.2) m on local and
  (+2.1, +4.2) m on global.
- **Move the imagery instead of the outlines.** That would mean resampling
  every mosaic, classification raster and Planet prediction into the
  dated-map frame. It would also break the Planet coregistrations and the
  training chips, which are consistent now. Moving polygons is cheap, loses
  nothing and is easy to undo.
- **Use the 24784053 2022-09-29 map on every 24782016 flight**, since it is in
  the 24782016 global frame. It fits only its own date: the 24782016 flights
  are several meters apart from each other (it is about 6 m off on
  2023-10-24).
- **One shift for all phantom flights.** The per-flight offsets point in
  different directions, from (-2.4, +0.5) m to (+1.9, +4.2) m, so no single
  shift fits them all.

## Verifying a fix

- `measure_outline_fit.py` on the moved outlines should give a median of
  about (0, 0) m per flight, with the IQR no larger than it was before.
- Re-render the release-boundary check: the dated outlines on 2023-10-24
  (24782016) next to 2023-10-31 (C3KW2X). After the fix both should sit on
  their crowns.

## Reproducing

Measure one flight (both metrics; positive dx/dy means move the outlines
east/north):

```bash
S=/Volumes/Earth03/flower/stri
python scripts/measure_outline_fit.py \
    $S/24782016/BCI_50ha_timeseries_local_alignment/BCI_50ha_2023_10_24_local.tif \
    /Volumes/Earth03/flower/crowns_20240803/BCI_50ha_crownmap_timeseries.shp \
    --date 2023_10_24 --max-shift 9
```

Impact on the per-crown table for one flight (the table above):

```python
import numpy as np, geopandas as gpd, rasterio
from rasterstats import zonal_stats
F = '/Volumes/Earth03/flower'
date, dx, dy = '2023_10_24', 1.9, 4.2          # offset from measure_outline_fit.py
g = gpd.read_file(f'{F}/crowns_20240803/BCI_50ha_crownmap_timeseries.shp',
                  where=f"date = '{date}'").dropna(subset=['geometry'])
with rasterio.open(f'{F}/results/classifications/BCI_50ha_{date}_local_classifications.tif') as src:
    for b in (1, 2):
        arr = src.read(b).astype('float32')
        read = lambda geoms: np.array([s['mean'] for s in zonal_stats(
            geoms, arr, affine=src.transform, stats=['mean'], nodata=np.nan)], float)
        a0, a1 = read(g), read(g.translate(dx, dy))
        ok = ~np.isnan(a0) & ~np.isnan(a1)
        print(src.descriptions[b - 1], np.corrcoef(a0[ok], a1[ok])[0, 1],
              (a0[ok] > 0.5).sum(), (a1[ok] > 0.5).sum())
```

Run with the `flower` environment. It takes a few minutes per flight, most of
it reading the raster.
