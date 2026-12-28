# Data Source Information

The following publication includes the 2025 crown maps for the BCI 50-ha plot,
as well as the 10-ha plot directly north of it, the AVA plot, the 25-ha plot,
and multiple other large plots within the BCNM. The 2024-2025 drone data
includes the 10-ha plot, the AVA plot, and about half the 25-ha plot in
addition to the 50-ha plot. 
 
> Arauz, F., M. Hernandez, P. Villarreal, P. Ramos, A. Agrazal, M. Perez, M.
> Demarsan, and H. C.  Muller-Landau. 2026. AVUELO: Tropical Forest Crown Maps
> with Tree Species Names, Panama (Version 1). ORNL Distributed Active Archive
> Center. https://doi.org/10.3334/ORNLDAAC/2517 

This is a single, one-time crown map (no per-date geometry): one polygon per
tagged tree, delineated from one orthomosaic per site (for BCI, a Trinity Pro
flight on 2024-07-16) and field-verified 2025-2026. Phenology attributes are a
single observation at each crown's field-visit date (`Census_date_2025`).
 
 
And here are the drone data publications:

> Vásquez, V., M. García, M. Hernández, and H. Muller-Landau. 2024. Barro
Colorado Island AVA Plot Aerial Photogrammetry (2018-2024): Orthomosaics,
Digital Surface Models, Point Clouds, and Raw Images. Smithsonian Research Data
Repository. https://doi.org/10.60635/C3G59D

> Vásquez, V., M. García, M. Hernández, and H. Muller-Landau. 2024. Barro
> Colorado Island 50-ha Plot Aerial Photogrammetry (2018-2024): Orthomosaics,
> Digital Surface Models, Point Clouds, Raw Images, and Globally/Locally Aligned
> Timeseries. Smithsonian Research Data Repository.
> https://doi.org/10.60635/C3KW2X .  (This is an updated version of the 2023
> aligned-timeseries publication available at
> https://doi.org/10.25573/data.24782016)

**Caveat for C3KW2X:** on the download server
(https://smithsonian.dataone.org/datasets/BCI_50ha_drone_products/) the
directory names are swapped relative to the file names:
`orthomosaic_aligned_global/` holds `*_local.tif` and
`orthomosaic_aligned_local/` holds `*_global.tif`. The file suffixes are
correct (verified 2026-10-02: `*_global.tif` is a constant rigid offset from
the unaligned orthomosaic across the plot, while `*_local.tif` varies by up to
~2 m). The 2024 release's files are not pixel-identical to the 2023 (24782016)
versions of the same dates. On 2023-10-24 the global mosaics are the same
image moved (+1.24, +4.50) m, and the local mosaics also differ by C3KW2X's
stronger local warp (see "Which crown outlines fit which drone mosaics").

Earlier (2023) figshare releases that are also used locally:

> Barro Colorado Island 50-ha plot aerial photogrammetry orthomosaics and
> digital surface models for 2018-2023: Globally and locally aligned time
> series. Smithsonian Tropical Research Institute, figshare.
> https://doi.org/10.25573/data.24782016

> Barro Colorado Island 50-ha plot crown maps: manually segmented and instance
> segmented. Smithsonian Tropical Research Institute, figshare.
> https://doi.org/10.25573/data.24784053

> Barro Colorado whole-island aerial photogrammetry products for 2018-2023.
> Smithsonian Tropical Research Institute, figshare.
> https://doi.org/10.25573/data.24757284

## Dataset names

For internal record keeping the 50-ha drone mosaics are grouped by the drone
that flew them:

| Name | Drone / camera | Sources | Dates |
|---|---|---|---|
| **phantom** | DJI Phantom 4 Pro (`FC6310`) | 24782016 (90 dates) + C3KW2X (16 dates), global and local alignments | 2018-04-04 – 2024-03-18 |
| **mavic** | DJI Mavic 3M (M3M) | the STRI Globus share in `stri/globus/RGB/`, global alignment only | 2024-03-06 – 2026-01-20 |

The two overlap on 2024-03-06 and 2024-03-18. These names are used in
code identifiers, configs (`config/pipeline_mavic.sh`,
`config/crown_classification_mavic.yml`, `config/pipeline_phantom_ext_*.sh`),
figure labels and new output directories. Existing on-disk names are **not**
renamed, since coreg logs, checkpoints and docs record them: `stri/globus/`,
`*_M3M_aligned_global_RGB*`, `/scratch/tree-monitoring/results/globus`, and
the `20260915_globus_*` chip sets all refer to the mavic data. "Globus" on its
own still means the transfer service (`scripts/globus_https_sync.py`,
`NOTES.md`). Older figures and the September 2026 deck call phantom "STRI"
and mavic "globus".

## Local copies

Drone data lives under `/Volumes/Earth03/flower/stri/`. Gattaca2 has copies
of some of these directories under `/scratch/tree-monitoring/stri/` (e.g.
`globus/RGB`, `24784053`, `C3KW2X`). `avuelo/` was fetched 2026-10-02 to
Earth03 only. Together, the three 50-ha aligned-timeseries sources cover
2018-04 through 2026-01 (near-monthly flights through early 2023, near-weekly
after; the longest gap in the C3KW2X stretch is 2023-12-12 to 2024-01-03).

| Local directory | Source | Contents |
|---|---|---|
| `stri/24782016/` | doi:10.25573/data.24782016 (2023) | 50-ha global and local aligned 4-band (RGB+DSM) timeseries, 90 dates 2018-04-04 – 2023-10-24; LiDAR and plot outline in `aux_files/` |
| `stri/C3KW2X/` | doi:10.60635/C3KW2X (2024) | Only the 16 aligned dates **not** in 24782016: 2023-10-31 – 2024-03-18, same layout and grid as `24782016/`. Files are filed by suffix, not by the swapped server directory names; see `README_local.md` and `manifest.tsv` there |
| `stri/C3KW2X_overlap/` | doi:10.60635/C3KW2X (2024) | The C3KW2X version of a date that is also in 24782016, for comparing the releases: `BCI_50ha_2023_10_24_local.tif` (fetched 2026-12-17) |
| `stri/globus/RGB/` | STRI Globus share `SI_STRI_ForestLandscapes_Shares:/UAVSHARE/paula_mavic_products/Aligned/Product_global/RGB/` (not a formal publication), fetched with `scripts/globus_https_sync.py` | 96 globally aligned 50-ha M3M mosaics, 2024-03-06 – 2026-01-20 (uint16). Overlaps C3KW2X on 2024-03-06 and 2024-03-18, but from a **different camera** (Mavic 3M, against the Phantom 4 Pro `FC6310` behind 24782016 and C3KW2X) as well as different processing — so the shared dates are not a like-for-like comparison |
| `stri/24784053/` | doi:10.25573/data.24784053 (2023) | 50-ha crown maps for 2020-08-01 and 2022-09-29 (raw and improved) |
| `stri/24757284/` | doi:10.25573/data.24757284 (2023) | Whole-island eBee orthomosaics, DSMs, point clouds, 8 dates 2018-2023 |
| `stri/globus/metadata_all.csv`, `README.md` | Per-mission metadata from the mavic data team, received 2026-10-05 (not part of the Globus share) | One row per product for 102 M3M 50-ha missions. The `antenna` column gives the GNSS correction used for georeferencing: `PPK_Emlid` (60 missions), `RTK` (26), or blank for onboard GNSS only (16). `README.md` records the team's confirmation that only global alignment was ever applied to these products. `measure_chip_local_offsets.py --drone-meta` uses the `antenna` column. Of the 70 Good mavic chips, the 5 from uncorrected flights have the same median within-chip spread as the PPK/RTK chips (0.53 m) |
| `stri/avuelo/` | doi:10.3334/ORNLDAAC/2517 (2026) | Complete dataset: `AVUELO_combined_crownmaps_2025.gpkg` (7,688 crowns, 9 plots; 2,429 in `p50`), the three source orthomosaics, and the user guide. The BCI orthomosaic is stored as uint16 with values 0-255 (nodata 65535) |
| `stri/lutz/` | doi:10.25573/data.10042406.v24 | Lutz tower pyranometers (east and west), 15-minute, 2001 to 2024-03-19, when they were discontinued. Downloaded 2026-12-23 |
| `stri/ava/` | doi:10.60635/C3DG8H (rain) and Smithsonian DataONE `urn:uuid:c9514d31-c7e4-476c-9e18-a9049022d178` (solar), versions of 2026-11-17 | AVA tower at the northwest corner of the 50-ha plot: rain gauge and two pyranometers (north and south), 5-minute, 2011-03 to 2026-11-09. Downloaded 2026-12-23 |
| `stri/zenodo_5001961/` | doi:10.15146/5xcp-0d46, CC0 (Zenodo copy; Dryad refused downloads) | 50 ha plot census, used for the 2015 species list, stem counts and basal area in `score_flora_layer1.py`. Downloaded 2026-12-28; see `SOURCE.txt` there |
| `stri/zenodo_3962350/` | doi:10.15146/R3M97W, CC0 (Zenodo copy) | Panama tree checklist with maximum heights. Downloaded 2026-12-28 |
| `stri/25620870/` | doi:10.25573/data.25620870, CC BY 4.0 | Growth habits of plot species (covers 123 of the 163 canopy species). Downloaded 2026-12-28 |
| `stri/23463254/` | doi:10.25573/data.23463254, CC BY 4.0 | Table pairing four- and six-letter species codes. Downloaded 2026-12-28 |
| `data/flora/` | Transcribed 2026-12-28 from Condit et al. 2000 (doi:10.2307/3236572), Table 2, and Lee et al. 2023 (doi:10.1016/j.isprsjprs.2023.05.022), Table 1 | Deciduous species list and flowering species list, typed in by a coding agent and not rechecked by Gary |
| `stri/clearing/` | Smithsonian DataONE `urn:uuid:ab0b1db3-d41e-4e7f-970e-b7ffe8d57ac0`, version of 2026-12-16 (older copy: doi:10.25573/data.10042463) | Clearing ("El Claro") rain gauges, 1929 to 2026-12-02; `bci_cl_ra_elect.csv` is 5-minute since at least 2018. Downloaded 2026-12-23 |

### STRI weather stations: which to use

Checked 2026-12-23. All records are in local time (UTC-5), stamped at the end of
the interval.

- **Solar: use AVA from February 2019 on, and Lutz before that.** AVA has no data
  from May 2018 to January 2019 (tree fall) or for parts of May and June 2025.
  Over 2019-2024 the two towers agree: AVA's yearly totals for 9:00-14:00 are
  0.98-1.01 of Lutz's, and daily means correlate at 0.98. Keep Lutz for long-term
  seasonal averages.
- **Rain: use AVA, and the Clearing where AVA is missing or bad.** AVA rain from
  2025-07-01 to 2025-12-01 is flagged `Bad` (calibration), with a capital B unlike
  the other flags, so compare flags without case. It reads 17% below the Clearing
  in that stretch.
- Records since late 2025 are flagged `nc` (not yet checked by STRI).

### PlanetScope scenes: what our archive leaves out

Checked 2026-12-23 against Planet's full catalog (`scripts/planet_catalog.py`,
output in `/Volumes/Earth03/flower/observability_model/catalog/`). Counts are for
scenes over the center of the 50-ha plot, 2020-01-01 to 2026-08-11.

**The archive (`planet_clipped/`) is not every image Planet took.** It holds 1,948
of 2,446 scenes in the catalog. The other 498 average 80% cloud:

- **358 "preview" scenes (91% cloud on average).** `config/planet_search.yml` asks
  only for publishing stages `standard` and `finalized`, so scenes still at
  `preview` are omitted. Planet leaves a scene at `preview` when it does not
  finalize it, which here is nearly always because of cloud. All are in quality
  category `test`, have no ground control (so their position is less accurate),
  and do have a 4-band product to download. They are increasingly common: 6 in
  2020, 26 in 2022, 114 in 2024 and 124 in 2025.
- **139 finalized Dove Classic (PS2) scenes (53% cloud).** The search asks only for
  instruments `PS2.SD` and `PSB.SD`; the PS2 scenes we do have came from another
  source. 14 of these have no 4-band orthorectified product.
- **1 other** finalized SuperDove scene.

Only 28 of the 498 have less than 20% cloud by Planet's estimate.

**Before about mid-2023 the catalog itself is missing cloudy images.** In 2020-2022
it has a scene on 22-51% of overcast mornings but 67-91% of clear ones (cloud from
GOES). From 2024 the two are alike (62-80% and 69-79%). Planet gives no record of
images it took but did not publish.

What this means:

- Do not use the archive to say how often Planet passes. Use the full catalog from
  mid-2023 on: the plot has an image on 71% of days, and 98% of gaps are 3 days or
  less.
- Clear fractions averaged over archive scenes are too high as an estimate of the
  sky on all days, because cloudy scenes are missing.
- `planet_clipped/missing_at_planet.csv` lists nothing missing only because it uses
  the same search filters.
- Clear views are little affected, since the omitted scenes are nearly all cloudy.

### Merged crown map and liana/illumination sources

H. Muller-Landau (December 2026) named AVUELO 2025 and the 2022-09-29 map
(24784053) as the best sources of crown outlines, liana load and
illumination. She warned against the **2015 crown map**, which stores "no
liana data" as 0, so it can't be told apart from a liana score of 0. We don't
use it anywhere. The 2022 map leaves missing scores blank (126 liana and 127
illumination scores in the improved map), and AVUELO uses -9999. A 2020 crown
map still needs cleaning. The `stri/24784053/` 2020-08-01 map also has 37
crowns with illumination 0, which is outside the documented 1-5 range, so we
don't use it for these scores.

AVUELO's `Liana` and `Illumination` come from three surveys, recorded in
`Dataset_CrownLightLiana`:
- `Crownmap_2023`: 1,178 crowns in `p50`. These scores are the same as the
  2022-09-29 map for 99.9% of crowns.
- `Crownmap_2025`: 1,223 crowns. These are new scores; only about 57% match
  the 2022 values.
- `Dendrometer_2024`: 28 crowns.

`scripts/build_merged_crownmap.py` writes
`results/crowns_merged_dates.gpkg`: one row per tag and drone date
(2,795 tags × 201 dates, 2018-04-04 to 2026-01-20). Each row's outline is the
first one available, in this order:
1. Paulino's labels (`vicente_202610/latest_paulino_label.gpkg`), skipping
   rows flagged ignore or never checked. These outlines sit about 2.9 m off
   their crowns, so they are shifted by their median offset to the dated map.
2. `vicente_202509/flowering_dataset.gpkg`.
3. The dated map (`crowns_20240803`, then `results/crowns_mavic_dates.gpkg`).
4. AVUELO.
5. The 2022-09-29 map.

AVUELO and the 2022 map have one outline per crown, which is reused on every
date. `geometry_source` names the source of each row's outline.

Species, liana, illumination and DBH are per crown. They come from AVUELO
`p50` where it has a value, and otherwise from the 2022 map. The JSON
`provenance` column records the source (and DOI) of the geometry and of each
attribute. For AVUELO liana and illumination it also records the survey and
census date, so the `Crownmap_2025` re-scores can be singled out. A tag that
belongs to more than one crown in a source is skipped in that source.
`crown_meta()` in `drone_planet_phenology.py` still reads the 2022 map
directly.

Because its sources were drawn on different mosaics (next section),
`crowns_merged_dates.gpkg` mixes coordinate frames. The dated map and
`flowering_dataset.gpkg` rows are in one frame, AVUELO rows sit about 1.1 m
east of them, and 2022-map rows sit 2.75 m west.

### Which crown outlines fit which drone mosaics

Every outline set was drawn on one particular mosaic, and it lines up only with
mosaics in that mosaic's frame. The phantom mosaics come in four frames: two
releases (24782016 from 2023, C3KW2X from 2024), each with a global and a local
alignment. The two releases share the same orthomosaic of a flight but align it
differently, so the same flight sits in a different place in each release, by
up to about 5 m. Measured on 2023-10-24, the one date we hold in both releases
(`stri/C3KW2X_overlap/`, both alignments), with phase correlation in 1,456
tiles of 20 m at 0.1 m:

- **The global mosaics are the same image, moved rigidly.** C3KW2X global
  must move (+1.24, +4.50) m to land on 24782016 global, with a tile spread
  under 0.01 m, and after that shift the pixels correlate at 0.98.
- **C3KW2X's local alignment is a much stronger warp than 24782016's.**
  Against its own release's global mosaic, C3KW2X local moves a median
  (-0.6, +0.3) m, with the east component spanning -1.4 to +0.65 m (IQR)
  across the plot. For 24782016 the same comparison spans only 0.36 m.
  Pixel correlation after aligning 20 m tiles is 0.89 for C3KW2X local
  against either release's other mosaics. For 24782016 local against its
  own global it is 0.96, and two different flights (2023-10-24 against
  2023-10-17) give 0.75. The 0.89 reflects how fine-grained the C3KW2X warp
  is, not different imagery.
- **The dated map is in the C3KW2X local frame**: (0.0, 0.0) m, IQR ≤ 0.1,
  on C3KW2X local. On every other mosaic of this date it needs the inverse of
  that warp. On C3KW2X global (+0.7, -0.2) m, on 24782016 global
  (+2.0, +4.2) m and on 24782016 local (+1.8, +4.25) m, each with an east IQR
  of 1.4-2.0 m and a north IQR of about 0.7 m over 128 tiles of 60 m. So on
  this flight, moving the dated map onto any global mosaic takes a field,
  not one shift.
- The 0.27 correlation quoted earlier (2026-10-02) was measured without
  aligning, so it mostly measured the shift.

Within a release:

- The **global** series moves each flight rigidly (one shift per flight).
- The **local** series also warps each flight crown by crown, so it differs
  from the global one by 0.3-1.5 m. The difference varies across the plot and
  from flight to flight.

We have only the 16 new C3KW2X dates locally (2023-10-31 to 2024-03-18). The
other 90 flights are the 24782016 versions.

Offsets measured on 2026-12-15 with `scripts/measure_outline_fit.py`. Its two
metrics are crown-versus-ring brightness contrast and outline-versus-gradient
edges, and they agree to about 0.1 m. Values are the shift the outlines need
to fit the mosaic (east, north), as the median over 128 tiles of 60 m. The IQR
across tiles shows whether an offset is rigid (small IQR) or a warp.

| Outline set | Drawn in the frame of | Fit on that frame | Offsets on other mosaics |
|---|---|---|---|
| Dated map `crowns_20240803/BCI_50ha_crownmap_timeseries.shp` (106 phantom dates) | **C3KW2X local** | 2024-01-25: (0.0, 0.0) m, IQR ≤ 0.1 m. On 2023-10-31 (C3KW2X) the outlines visibly sit on their crowns, while on 2023-10-24 (24782016) the crowns sit about 4 m north of them. The outlines stay in one fixed frame across dates: a crown's median move between flights is ~0.1 m | C3KW2X global 2024-01-25: (+0.2, +0.2), IQR 0.5-0.9 (warp). **24782016 local, a different near-rigid offset on every flight**: 2018-11-26 (+1.8, +0.7); 2020-10-26 (-1.3, 0.0); 2021-03-25 (-2.0, 0.0); 2022-09-29 (-2.3, +0.4); 2022-10-27 (-2.4, +0.5); 2023-02-28 (+0.8, -0.8); 2023-05-23 (-0.7, -0.2); 2023-10-24 (+1.9, +4.2). 24782016 global, 2023-10-24: (+2.1, +4.2) |
| `vicente_202509/flowering_dataset.gpkg` | C3KW2X local (same polygons as the dated map: median IoU 1.0, zero centroid shift) | as the dated map | as the dated map |
| `results/crowns_mavic_dates.gpkg` (2024-03-18 dated polygons copied to each mavic date) | C3KW2X local | n/a | **mavic global** 2024-12-10: (+1.2, -1.0), IQR 0.8-0.9 |
| 24784053 2022-09-29 map (`*_improved.shp`; also `_cleaned`, `_segmented`) | **24782016 global**, 2022-09-29 | (0.0, 0.0), IQR ≤ 0.1 | 24782016 local 2022-09-29: (+0.5, -0.1). It lies a uniform (-2.75, +0.55) m from the dated map on the same date |
| 24784053 2020-08-01 map | **24782016 global**, 2020-08-01 | (0.0, 0.0), IQR 0.0 | 24782016 local 2020-08-01: (+0.2, 0.0) |
| AVUELO 2025 `p50` | **mavic global** (2024-07-22 tested) | (0.0, 0.0), IQR 0.3-0.6 | C3KW2X local 2024-03-18: (-1.2, +0.1). It lies ~1.1 m east of the dated map, 0.6 m in the west of the plot to 1.3 m in the east |
| Paulino's labels `vicente_202610/latest_paulino_label.gpkg` | Vicente's tile cubes (next row): 7,541 of its 7,630 rows are also in `master_gdf_parts` | n/a | `build_merged_crownmap.py` and `compare_classifications_to_gt.py` move them onto the dated map |
| Vicente's per-date polygons `vicente_20261215/master_gdf_parts/<tile>/<date>.parquet` (2,345 crowns × 176 dates, 8 tiles; 39,649 labeled crown-dates on 314 crowns, of which 32,490 on 310 crowns carry a segmentation-quality rating and 7,159 were edited but never rated) | **Vicente's tile cubes** (`vicente_20261215/<tile>/cube.zarr`): each tile on each date is that flight's **global** mosaic (24782016, C3KW2X or mavic) moved by one translation | His 2024-03-18 polygons on his 1_3 cube: (-0.1, +0.1) m | Cube 1_3 → global mosaic, IQR 0.01-0.02 m (a pure translation): 2019-09-23 (+0.1, -4.1); 2020-10-26 (+0.55, -3.75); 2021-03-25 (-0.9, -4.3); 2022-09-29 (-1.9, -2.0); 2022-10-27 (-1.4, -2.6); 2023-10-24 (+0.7, +0.6), or (-0.5, -3.9) on C3KW2X global; 2024-03-18 C3KW2X (-0.4, -4.2); mavic 2024-10-01 (0.0, -4.05), 2025-01-07 (-0.2, -4.1), 2025-03-10 (-0.2, -4.4). Against local mosaics the IQR is 0.1-0.4 m (the local warp) |

Vicente's cubes and polygons (measured 2026-12-17 on tile 1_3, the only cube
we hold). **What the cube holds.** It is on its own 5 cm grid, against the
mosaics' 4.51 cm (phantom) and 4.88 cm (mavic). Bands 1-3 are RGB with a
contrast change (about 0.46 × source + 50-80). Band 4 is empty, and band 5
is a continuous 0-255 layer only weakly related to brightness (r 0.18),
probably a scaled DSM. In a 100 m window at 5 cm, after the shift, phantom
dates match the **C3KW2X global** mosaic at r 0.997-0.999 per band
(2023-10-24, 2024-03-18). On 2023-10-24 they match 24782016 global at r
0.985-0.993, and on 2020-10-26, where only 24782016 is held, at r
0.984-0.992. So the phantom tiles are most likely cut from the 2024
release's global mosaics, which are the same images as 24782016's moved
rigidly. Mavic (2025-01-07) matches the globus mosaic at only r 0.75-0.87,
with rank correlation no higher, so this is not a tone curve. After a
15 cm blur the match is 0.98, and the shift spread across the tile is
0.2-0.7 m against 0.02 m on phantom. So the mavic tiles are the same flight
but probably a different export or processing of it than the globus files
we hold. He aligns each of his 8 tiles date to date in a chain ("globally
aligned sequentially"), so the translation differs by tile and by date. Every
tile agrees on 2022-09-29: there his polygons sit (-0.5, +2.6) m from the
dated map on all 8 tiles (SD 0.03 m). Away from that date they spread apart,
by up to 1.2 m SD between tiles in 2018 and 2024. These per-tile figures come
from polygon centroids, which are too noisy (IQR 2-3 m per tile and date) to
move outlines with. The image numbers in the table come from FFT phase
correlation of the cube's RGB against the mosaic at 0.1 m in 4 × 4 subtiles
of ~68 m. So his polygons move **exactly** onto the global mosaic of their
flight with one shift per (tile, date). Moving them onto a local mosaic also
needs that flight's local-versus-global warp. No crown appears in more than
one tile. In `master_gdf_parts`, rows whose quality is "Not Checked" (or
"Sin Revisar") and that are not `edited` are unlabeled: they carry the default
values leafing 0 and flowering "No", and must not be read as labels. The
labels mix English and Spanish values (Excelente/Excellent, Sí/si/Yes,
Quizás/Maybe).

**Vicente's two products** (his email of 2026-12-18,
`vicente_20261215/20261218_email.txt`, and his read-only viewer
`vicente_20261215/viewer_light.py`):

- **The locally aligned time series.** This is the dated map in the C3KW2X
  local frame, with the labels from his Forest-Crown-Visualizer
  (`vicente_20260618_labels.csv`, about 85,000 crown-dates) and the mavic
  dates that we appended (`results/crowns_mavic_dates.gpkg`). Its outlines are
  the raw output of the original SAM model and **were never checked by hand**.
  He says the local warp barely affects large crowns but smears the shape of
  small ones.
- **The 8 globally aligned tile cubes** (`aligned_global/<tile>/cube.zarr`
  plus `master_gdf_parts`, the copy we hold as `vicente_20261215/`). These
  include every mavic date. The outlines come from the selvaBOX model, and
  their segmentation was **checked by hand**. His "32K labels" are the 32,490
  crown-dates with a quality rating (32,456 of them Excellent/Excelente).
  Paulino's labels belong to this product. Each tile is aligned
  **separately**, in a sequential chain from date to date, and he confirms
  that this chain accumulates error. He splits the plot into 8 tiles so that
  each tile gets its own shift per date, which keeps small crowns from
  smearing. That explains why the tiles agree on 2022-09-29 and drift apart
  away from it. The viewer reads species and tags from the 2022-09-29 parts
  only, which suggests that this is the chain's reference date (not yet
  confirmed with him). In the viewer, a cube has one affine `transform` for
  all dates, and outlines are drawn in map coordinates. So the per-date
  shift is built into the cube's pixels, not stored with the outlines. A
  crown's `bucket_id` names its tile. The viewer shows bands 1-3 only, and
  nothing in it explains bands 4 and 5.

His plan: (1) realign the tiles with a joint adjustment instead of the chain
(he took the idea from this repo, where `scripts/coreg_global.py` solves one
translation per Planet scene from all pairwise offsets by iterated medians); (2) move his existing
outlines onto the realigned tiles; (3) share the imagery with Simon-Olivier
(U. Montréal), whose segmentation model is built for drone time series and
should give better outlines; (4) move the labels between the locally aligned
series and the improved outlines, in whichever direction works. So the
per-(tile, date) shifts measured above apply to this release only. He has
asked whether the labeler could serve his tiles instead of one orthomosaic,
or serve them as a separate dataset.

What this means for the products that use these outlines:

- **Drone crown tables.** `crown_classifications.nc4` reads the dated map over
  the 24782016 local classifications for 90 of its 106 dates. On those dates
  each crown is read 0.7-4.6 m from where it is (the eight flights
  measured), depending on the flight. The 16 C3KW2X dates fit. `crown_classifications_mavic.nc4` reads the copied
  2024-03-18 outlines over mavic global, about 1.5 m off. These offsets have
  not yet been corrected or tested for their effect on the scores. An earlier
  check (commit 27f322e) found the dated map fitting "at about zero shift" on
  phantom local, phantom global and mavic, but it did not record which flights
  it used. The per-flight measurements above supersede it.
- **Portal labeling tool.** It shows the dated map over global COGs: 24782016
  for 90 phantom flights, C3KW2X for 16, and mavic. Outlines fit only on the 16
  C3KW2X flights, apart from a local-versus-global warp of up to about 1 m. On
  the other phantom flights they are off by that flight's offset in the table.
  On mavic flights they are about 1.5 m off. Outline edits saved in the tool
  were drawn over these global COGs, so each is in its flight's own frame, not
  the dated map's.
- **Portal results page.** It shows the 2022-09-29 map over the same global
  COGs. It fits 2022-09-29 exactly. Because the 2022 map and the dated map are
  a constant (-2.75, +0.55) m apart, on any other flight the 2022 map's offset
  is the dated map's offset in the table plus (+2.75, -0.55) m. That gives
  about 0.4 m on 2022-10-27 (24782016 local), about 6 m on 2023-10-24 and
  about 3 m on the C3KW2X flights. Only the 2023-10-24 value was also
  measured directly: (+4.6, +4.0) m against (+4.8, +3.65) m predicted. So
  the 24782016 flights themselves are several meters apart from each other,
  well beyond the ~0.5 m between global mosaics quoted in
  [mosaic_blur.md](mosaic_blur.md).
- **To make the outlines fit everywhere**, either fetch the C3KW2X local
  versions of the 90 older dates (the frame the dated map was drawn in), or
  move the dated map into each 24782016 flight's frame with a per-flight shift
  measured as above. Mavic needs its own per-flight shift, since it has no
  local alignment.

### Crown classifications of the C3KW2X dates

All 32 C3KW2X mosaics (16 dates x both alignments) were classified on
2026-10-02 into `/scratch/tree-monitoring/results/phantom_ext/`, with
`run_crown_pipeline.sh` and `config/pipeline_phantom_ext_{global,local}.sh`.
Both alignments share that one output directory because each per-date
subdirectory is named from the image stem, which already carries the
`_global`/`_local` suffix. Products per date follow the usual layout:
`<stem>_flower.tif`, `<stem>_decid.tif`, the 2-band
`<stem>_classifications.tif` (band 1 flowering probability, band 2
deciduous), and the `flower/`+`decid/` per-crown tile directories.

Unlike the mavic (globus) mosaics, these need **no `--scaling-config`**: they are
4-band uint8 (23425x12697, EPSG:32617), the same dtype as the 24782016
imagery the SegFormer models were trained on, so they are passed through
untouched. `config/crown_classification_mavic.yml` applies only to the
uint16 mavic rasters.

The 16 local classifications were turned into Planet training chips on
2026-10-02 (`/Volumes/Earth03/flower/20261002_phantomext_label_application_x4_coreg_4band_stretch_stats`:
91 pairs, 46 coregistered). See
[planet_training_chips_50ha.md](planet_training_chips_50ha.md), step 2b.
The merged tifs are also in `/Volumes/Earth03/flower/results/classifications/`;
the per-crown tile directories exist only on Gattaca2.

**Do not read a phenology step at the 2023-10-24 / 2023-10-31 boundary as
biology.** That boundary is where the series crosses from the 2023 release
(24782016) to the 2024 one (C3KW2X), and the two releases align the same orthomosaics differently
(see "Which crown outlines fit which drone mosaics"). The footprints agree to
within 9 mm, but the content does not: on 2023-10-24 the crowns sit about
(+1.2, +4.5) m apart between the two global mosaics, and C3KW2X's local
alignment adds a warp of about 2 m across the plot.

AVA plot imagery used by the pipeline is in `/Volumes/Earth03/flower/ava/`
(aligned `global/` and `local/` orthomosaics, 2018-11-26 – 2026-01-20, plus
`BCI_ava_crownmap_timeseries.gpkg`). It already covers every C3G59D date, so
C3G59D was not downloaded separately. The local copy extends past C3G59D's
2024-03-18 end date and includes aligned products C3G59D does not publish, so
its exact provenance is not recorded here.
