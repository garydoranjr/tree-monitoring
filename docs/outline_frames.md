# Moving crown outlines into the smooth co-registration frame

`scripts/outline_frames.py` moves crown outlines from the mosaic they were
drawn on into the frame of the smoothly co-registered mosaics
(`*_smoothcoreg.tif`; see [handoff_smooth_coreg_gattaca2.md](handoff_smooth_coreg_gattaca2.md)).
In that frame every flight's crowns sit in the same place to about 0.1 m, so
one outline per crown fits every flight, and an outline moved from one date
can be copied to another.

Status 2026-12-20: written and tested on tile 1_3 and the C3KW2X local
frame against the 28-flight test fit (`results/smooth_coreg/fit_gap5`, with
its test warp of 2023-11-27). Not yet run with the PPK-frame fit, whose
`coef_bs100.npy` and `fit_meta.json` are still only on gattaca2
(`results/smooth_coreg/fit_ppk/`).

## The transforms

The fit gives each flight d a field u_d: ground point g appears at
g + u_d(g) in d's **global** mosaic and at g in its warped mosaic. An outline
vertex at x on the global mosaic therefore moves to the g that solves
g + u_d(g) = x. `SmoothFrame.to_new` finds it by iterating g ← x − u_d(g)
from g = x. u_d changes by under 1% per meter, so 6 iterations converge to
well under 1 mm; a round trip through `to_global` is exact to 1e-10 m. The
field is held constant beyond the plot, as in `warp`. Outlines are moved
vertex by vertex without densifying, since the field bends only at the
scale of its 100 m control spacing.

Outlines drawn on anything other than a global mosaic first need a measured
**offset grid** D from their mosaic to a global one. Every grid follows the
same rule: content at p in the source appears at p + D(p) in the target,
sampled at patch centers in source coordinates and interpolated bilinearly.
D comes from the same band-passed patch cross-correlation as
`smooth_bundle_coreg measure` (0.2 m pixels, NCC ≥ 0.5, peak ratio ≥ 1.3).

| Outlines drawn on | Examples | Steps |
|---|---|---|
| A flight's global mosaic | outline edits saved in the portal (drawn over the global COGs); the 2022-09-29 map (24782016 global 2022-09-29); AVUELO (mavic global) | `move --from global --flight <id>` (or `--flight-col`) |
| One of Vicente's tile cubes on one date | `vicente_20261215/master_gdf_parts` | `cube-offsets` (or `outline-offsets`), then `vicente` |
| STRI's C3KW2X local frame | the dated map `crowns_20240803`; `vicente_202509/flowering_dataset.gpkg`; Vicente's SAM outlines and labels (`vicente_20260618`); `results/crowns_mavic_dates.gpkg` | `local-grid` once, then `move --from local` |

See "Which crown outlines fit which drone mosaics" in
[data_sources.md](data_sources.md) for how each set's frame was found.

## Vicente's tile cubes (`vicente_20261215`)

Each tile on each date is its flight's global mosaic moved by one
translation, so a polygon at p in a cube is at p + s(tile, date) on the
global mosaic. Then it moves into the new frame with that flight's field.

**`cube-offsets CUBE OUT_DIR`** measures s for every date of one cube: the
cube's RGB, reduced to 0.2 m, against the global mosaic of each flight of
that date in the manifest. It uses 25.6 m patches every 12.8 m (about 380
per tile). On a day with two flights it keeps the better match by median NCC.
It writes `OUT_DIR/<tile>.csv` (flight id, median shift, IQR, cells, NCC,
the other flight's NCC, the cube's source file name) and the patch grid as
`OUT_DIR/<tile>/<date>.npz`. Shadows are stored as 0 in the cube, so only
no-data patches wider than 0.5 m count as invalid. It takes about 24 s per
date on the Mac from Earth03, so about 70 min per cube.

Tile 1_3, against the earlier phase-correlation measurements in
data_sources.md:

| Date | Flight chosen | Shift (m) | IQR (m) | Earlier |
|---|---|---|---|---|
| 2020-10-26 | 2020-10-26 (24782016) | (+0.545, −3.741) | 0.005, 0.006 | (+0.55, −3.75) |
| 2022-09-29 | 2022-09-29 (24782016) | (−1.917, −2.048) | 0.006, 0.009 | (−1.9, −2.0) |
| 2023-10-24 | 2023-10-24_c3kw2x (NCC 0.985 against 0.982 for 24782016) | (−0.552, −3.931) | 0.007, 0.006 | (−0.5, −3.9) on C3KW2X |
| 2023-11-27 | 2023-11-27 (C3KW2X) | (−1.745, −2.687) | 0.008, 0.005 | |
| 2024-03-18 | 2024-03-18 phantom (NCC 0.995 against 0.816 for mavic) | (−0.372, −4.228) | 0.003, 0.003 | (−0.4, −4.2) |
| 2025-01-07 | 2025-01-07 (mavic) | (−0.145, −4.165) | **0.32, 0.31** | (−0.2, −4.1) |

The phantom tiles are pure translations to 0.01 m. The mavic tile is not:
its offsets change smoothly across the tile, which fits an affine map with a
−0.26% east-west scale (0.7 m over the 275 m tile), leaving 0.03-0.05 m.
This agrees with the earlier finding that his mavic tiles come from another
export of the same flights. So `vicente --cube-model auto` (the default) uses
the median translation when both IQRs are at most 0.05 m, and otherwise the
patch grid, with a 3 × 3 median filter and gaps filled from the nearest
measured cell.

**`outline-offsets TILE OUT_DIR`** is the fallback for a tile whose cube we
do not hold (as of 2026-12-20, every tile except 1_3). It fits that tile's
own polygons to the global mosaic with `measure_outline_fit`'s contrast
metric in 60 m subtiles at 0.05 m, and writes the median as a translation
in the same table (`method` `outlines`, with the edge metric beside it).
On a day with two flights it takes the flight another tile's cube chose.
On tile 1_3 it differs from the cube measurement by a consistent
(−0.06, +0.11) m (±0.03 m) on the five dates tested. That is the offset of
his polygons on his own cube, (−0.1, +0.1) m, so the fallback places
outlines on the crowns rather than where he drew them. It cannot model the
mavic scale difference, which leaves up to about ±0.35 m at the tile edges
on mavic dates. It takes about 26 s per date.

**`vicente OUT_FILE --fit FIT`** reads every `master_gdf_parts/<tile>/<date>.parquet`.
It moves each polygon from its cube to the global mosaic with that
(tile, date)'s offsets, and then into the new frame. It writes one file
(GeoParquet or GeoPackage, chosen by the suffix) with every original column
plus `flight_id`, `cube_model` (`translation`, `grid` or `outlines`),
`cube_de`/`cube_dn` and the fit's directory, model and reference. A
(tile, date) without a measurement, or whose flight is not in the fit, is
left out and listed: 2025-03-31 has no mosaic in the manifest.

**Test.** Tile 1_3's 2023-11-27 polygons, moved with `fit_gap5`, against
the test warp of 2023-11-27 (`warp_test/BCI_50ha_2023_11_27_C3KW2X_smoothcoreg.tif`),
with `check` (12 tiles of 60 m): contrast (−0.10, +0.10) m, IQR 0.10 and
0.00; edge (−0.10, +0.10) m, IQR 0.00. That is the polygons' own offset on
the cube, at the 0.1 m resolution of the check. Unmoved, the same polygons
are (−1.8, −2.6) m off the global mosaic.

The parquet files need `pyarrow` (added to `environment.yml`, and
pip-installed into the Mac's `flower` env on 2026-12-20). The cubes are read
with `zarr` if it is installed, and otherwise by decoding the zstd chunks
with `imagecodecs`, which `flower` already has.

## The C3KW2X local frame

STRI's local alignment warps each flight crown by crown onto one common
frame, so outlines drawn in it (the dated map) stay put from date to date,
but the warp itself differs by flight. Only the 16 C3KW2X flights
(2023-10-31 to 2024-03-18) have both a local and a global mosaic on Earth03
and gattaca2.

**`local-grid FIT OUT.npz`** measures, for each of them, the local mosaic
against its global mosaic (12.8 m patches every 3.2 m at 0.2 m, about
55,000 cells), composes each grid with that flight's global → new map, and
keeps the per-cell median over flights as one local → new grid. It also
stores the spread (median distance of the flights from the median) and the
number of flights per cell. The per-flight local → global grids are kept in
`local_grids/` beside the output, and they do not depend on the fit, so
re-running with another fit only redoes the composition. Measuring takes
about 3 min per flight.

`move --from local` applies the grid. The grid records the fit it was made
with, and `move` refuses a grid made with a different fit.

**Measured with the test fit** (`fit_gap5`, 2026-12-20). The local
alignment is a different warp on every flight. Against its own global
mosaic, a flight's local mosaic moves a median of under 0.65 m, but the east
component's IQR across the plot is 0.46-0.6 m on six flights (2023-12-05,
2024-01-17, 2024-02-01, 2024-02-08, 2024-02-15 and 2024-01-25 at 0.85 m) and
1.5-2.6 m on the other ten. 83-97% of cells pass the NCC and peak-ratio
tests (2024-02-21 is the lowest). After composing with each flight's field,
the 16 flights agree on local → new to a median of 0.16 m per cell (p90
0.37 m), and every cell has at least 4 flights. The median local → new
shift is (+0.63, +0.86) m.

Tests against the test warps, with `check` (128 tiles of 60 m; shifts the
outlines still need, contrast metric then edge metric, median and IQR in m):

| Outlines | Mosaic | Contrast | Edge |
|---|---|---|---|
| Dated map 2023-11-27, moved with a grid made **without** 2023-11-27 | warped 2023-11-27 | (0.0, −0.1), IQR 0.2, 0.1 | (0.0, 0.0), IQR 0.2, 0.1 |
| Same, not moved | warped 2023-11-27 | (+0.8, +0.8), IQR 1.2, 0.4 | (+0.7, +0.95), IQR 1.2, 0.4 |
| Same, not moved | C3KW2X local 2023-11-27 (the frame it was drawn in) | (0.0, −0.1), IQR 0.1, 0.1 | (0.0, 0.0), IQR 0.0, 0.0 |
| Dated map 2024-03-18, moved | warped **2024-04-09 mavic** | (0.0, 0.0), IQR 0.1, 0.1 | (0.0, 0.0), IQR 0.2, 0.1 |
| Same, not moved | warped 2024-04-09 mavic | (+0.6, +0.9), IQR 1.2, 0.4 | (+0.6, +0.9), IQR 1.1, 0.4 |
| Vicente 1_3 2024-03-18 (phantom), moved | warped 2024-04-09 mavic (12 tiles) | (0.0, +0.15), IQR 0.12, 0.10 | (−0.1, +0.1), IQR 0.53, 0.15 |

So moved outlines fit about as well as on the mosaic they were drawn on,
including on another date and another camera: in the new frame, an outline
from one flight can be used on any other. The remaining 0.1-0.2 m IQR is
about the flight-to-flight spread of the local warp and the field's
residual (0.11 m between warped flights). The local grid has 3.2 m cells
and follows the warp crown by crown, so it squeezes a few small polygons
into self-intersections (11 of 2,345); `move` repairs those with
`buffer(0)`, which keeps their area.

## Checking

`check MOSAIC OUTLINES [--flight ID | --date D] [--bounds x0,y0,x1,y1]` runs
`measure_outline_fit`'s two metrics in 60 m tiles and prints the median and
IQR of the shift the outlines still need. On the flight's warped mosaic,
moved outlines should give a median near 0 with an IQR of about 0.1 m. The
warped mosaics on Earth03 (`stri/smooth_coreg_global_ppk/`: 2018-04-04,
2021-02-25, 2023-11-27, 2024-04-09 mavic, 2025-10-06 mavic) are enough for
spot checks.

## Outputs so far (Earth03 `results/outline_frames/`)

- `local_grids/<id>.npz`: the 16 C3KW2X flights' local → global grids. They
  do not depend on the fit, so `local-grid` with `fit_ppk` reuses them.
- `cube_offsets/1_3.csv` and `1_3/<date>.npz`: tile 1_3 on the five test
  dates; `cube-offsets` resumes from them.
- `test_fit_gap5/`: the test outputs in the test-fit frame (local → new
  grids with and without 2023-11-27, tile 1_3 moved, the dated map on
  2023-11-27 and 2024-03-18 moved). Not for use: that frame is not the
  PPK frame.

## Running it for real

To run it on gattaca2, follow [handoff_outline_frames_gattaca2.md](handoff_outline_frames_gattaca2.md).
On the Mac:

With `R=results/smooth_coreg` and `O=results/outline_frames` under the data root:

1. Copy `$R/fit_ppk/coef_bs100.npy`, `$R/fit_ppk/fit_meta.json` and
   `$R/manifest.csv` from gattaca2 to the same paths on Earth03 (the
   manifest's paths are gattaca2's; on the Mac pass
   `--manifest $R/manifest_earth03.csv`, which has the same ids).
2. Cube offsets for every cube held, and the fallback for the other tiles:

   ```bash
   python scripts/outline_frames.py cube-offsets $VICENTE/1_3/cube.zarr $O/cube_offsets
   for t in 0_0 0_1 0_2 0_3 1_0 1_1 1_2; do
     python scripts/outline_frames.py outline-offsets $t $O/cube_offsets; done
   ```

   About 70 min per cube and 75 min per fallback tile on the Mac; the
   tiles are independent, so on gattaca2 run one task per tile.
3. Move the polygons:

   ```bash
   python scripts/outline_frames.py vicente $O/vicente_20261215_smoothcoreg_ppk.parquet --fit $R/fit_ppk
   ```

4. The local frame, if needed:

   ```bash
   python scripts/outline_frames.py local-grid $R/fit_ppk $O/local_to_new.npz
   python scripts/outline_frames.py move crowns_20240803/BCI_50ha_crownmap_timeseries.shp \
     $O/crownmap_timeseries_smoothcoreg_ppk.gpkg --fit $R/fit_ppk --from local
   ```

5. Check a few flights against the warped mosaics on Earth03 with `check`.

## Not done yet

- The PPK-frame run itself (needs the fit files from gattaca2).
- The other seven cubes. With them, `cube-offsets` replaces the fallback
  and handles the mavic scale difference.
- Portal changes: serving the warped mosaics as COGs, and importing the
  moved outlines in `portal/labeling/build_db.py` and the results page.
- Outline edits already saved in the portal are in each flight's global
  frame, so `move --from global --flight-col date` moves them, after
  exporting them from the store.
