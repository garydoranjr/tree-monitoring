Tree Phenology Monitoring
=========================

_Copyright 2024, by the California Institute of Technology. ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged. Any commercial use must be negotiated with the Office of Technology Transfer at the California Institute of Technology._

---

Research project from Caltech/JPL for analyzing tree flowering and deciduousness patterns using high-resolution drone imagery from Barro Colorado Island (BCI, Panama 50ha forest plot), Planet satellite imagery (4-band and 8-band AnalyticMS), machine learning models (SegFormer, Mask R-CNN) for crown segmentation and classification, and image coregistration with time-series analysis.

## Environment

```bash
conda env create -f environment.yml
conda activate flower
```

Key dependencies: `rasterio`, `xarray`, `geopandas`, `transformers`, `torch`, `arosics`, `planet` SDK, `omnicloudmask`.

Large external data volumes are typically mounted at `/Volumes/Earth03/flower` or `/Volumes/Luna01/flower`.

## Key Workflows

### 1. Planet Imagery Management

```bash
# Download scenes
python scripts/fetch_planet.py <configfile> <year> <month> <outputdir>

# Clip to study area
python scripts/clip_all_planet_images.py <planet_dir> <clipconfig> <outputdir>

# Cloud/shadow masks (OmniCloudMask)
python scripts/cloud_mask_planet.py   # defaults to planet_clipped/4band -> planet_clipped/ocm

# Convert to RGB quicklooks
snakemake -s Snakefile all_planet_rgb
```

Config files in `config/` define search geometry, item type, and product bundle.

### 2. Image Coregistration

Aligns images from different dates to a common reference frame using AROSICS. Results are saved as JSON with pixel shift vectors and success metrics.

```bash
python scripts/drone_coreg.py <imagedir> <outputdir> <configfile> <referenceindex>
python scripts/planet_coreg.py <imagedir> <outputdir> <configfile> <referenceindex>
```

### 3. Crown Segmentation & Classification

```bash
# Train SegFormer (WandB tracking)
python scripts/train_drone_image_segformer.py <img_dir> <mask_dir> <output_dir> [options]

# Inference
python scripts/crown_classification.py <model_path> <image_path> <crownmap_shp> <output_dir>
python scripts/apply_drone_labels.py <model_path> <crownmap_shp> <image_dir> <output_dir>

# Per-crown mean of each mask band -> NetCDF (tag x date, plus species)
python scripts/extract_crown_stats_from_masks.py <crownmap_timeseries> <mask_tifs...> <output_nc>
```

`extract_crown_stats_from_masks.py` needs a timeseries crown map with `tag`, `latin`, and `date` columns, where `date` is a `YYYY_MM_DD` string matching the `_YYYY_MM_DD_` date in each mask filename; crowns whose date matches no mask are silently skipped, so a date-format mismatch yields all-NaN output. `BCI_ava_crownmap_timeseries.gpkg` will not work as-is because its dates are hyphenated (`YYYY-MM-DD`). It needs `rasterstats` (in `environment.yml`).

The per-crown tables in `/Volumes/Earth03/flower/results/` (rebuilt October 2026) are:

| file | crown map | rasters |
|---|---|---|
| `crown_classifications.nc4` | `crowns_20240803/BCI_50ha_crownmap_timeseries.shp` (106 dated maps, 2,345 crowns each) | all 106 phantom `classifications/*_local_classifications.tif`, 2018-04-04 to 2024-03-18 (24782016 and C3KW2X) |
| `crown_classifications_mavic.nc4` | `results/crowns_mavic_dates.gpkg`: the 2024-03-18 dated polygons copied onto each mavic date by `scripts/make_mavic_crown_dates.py` (the dated map ends at the last phantom flight) | all 96 `classifications/*_M3M_aligned_global_RGB_classifications.tif` (3x3 color transfer), 2024-03-06 to 2026-01-20 |
| `older/crown_classifications_mavic_perband.nc4` | as for mavic | the archived per-band mavic run in `older/classifications_mavic_perband/` |

The dated map fits only the C3KW2X mosaics, which it was drawn on. On the 90 24782016 dates in `crown_classifications.nc4`, each crown is read 0.7-4.6 m from where it is, and on mavic about 1.5 m. `scripts/measure_outline_fit.py <mosaic> <outlines>` measures such offsets. See "Which crown outlines fit which drone mosaics" in [docs/data_sources.md](docs/data_sources.md).

`results/crowns_merged_dates.gpkg` (`python scripts/build_merged_crownmap.py <output.gpkg>`) is a merged crown map with one row per tag and drone date.
- Its outlines come from the first available source: Paulino's labels, shifted onto the dated map, then `flowering_dataset.gpkg`, the dated maps, AVUELO 2025 and the 2022-09-29 map.
- Species, liana load, illumination and DBH come from AVUELO, falling back to the 2022 map.
- A JSON `provenance` column names each value's source. See [docs/data_sources.md](docs/data_sources.md).

The January 2026 table (24782016 only, 90 dates) is archived as `older/crown_classifications_24782016_20260118.nc4`; it is the one behind the untracked `reports/` and `reports_w_train/` evaluations. The rebuilt phantom table reproduces it to within 3e-7 on all 90 of its dates, which confirms it was built from the same dated crown map.

`compare_classifications_to_gt.py` scores Vicente's phantom labels (`vicente_20260618/vicente_20260618_labels.csv`) against `crown_classifications.nc4`.
- It joins them through the dated crown map (`--crownmap`), which covers all 2,342 labeled crowns. It drops the 98 crowns whose tag another crown shares, because the nc4 keeps only one of them.
- The June 2026 reports joined through `flowering_dataset.gpkg` and so covered only its 251 crowns; `--crownmap ''` reproduces that join.
- The script reports metrics overall, per species, and per crown-area bin (`--size-bins`, m² of that date's outline), alone and crossed with species.
- `--exclude-train-chips` drops crown-dates inside a same-date training chip.

`compare_classifications_to_gt.py --labels-gpkg <gpkg> --nc4 <nc4>` scores a labeling-tool export that carries the crown `tag` on each crown-date polygon (e.g. `vicente_202610/latest_paulino_label.gpkg`) against any of these tables; `summarize_label_evals.py` puts several such runs side by side. The outlines in `latest_paulino_label.gpkg` sit about 2.9 m north and 0.7 m west of their crowns in every mosaic (phantom local, phantom global and mavic), while the dated crown map fits at about zero shift on the C3KW2X mosaics it was drawn on (but not on the 24782016 ones; see "Which crown outlines fit which drone mosaics" in [docs/data_sources.md](docs/data_sources.md)). The script therefore replaces each label outline with the scored outline of the same tag and date, taken from `--crownmap`; for mavic runs, pass the dated map and `results/crowns_mavic_dates.gpkg` together, comma-separated.

Batch shell scripts: `run_classification_flower.sh`, `run_classification_decid.sh`, `run_merge_flower.sh`, `run_merge_decid.sh`.

### 4. Crown Sequence Analysis

```bash
# Extract coregistered crown sequences
python scripts/coreg_crown_sequence.py \
    <drone_coreg_json> <global_coreg_json> <crownmap_shp> <planet_dir> <output_dir> <crownid>

# Time-series videos
snakemake -s Snakefile all_videos
python scripts/generate_sequence_video.py <crown_dir> <crownid> <config> <output>
```

### 5. Full-Island Orthomosaic Sync

The 13 full-resolution BCI whole-island orthomosaics (856 GB) live in a shared
Google Drive folder and land in `/scratch/tree-monitoring/full_island`.
Authentication is by session cookies read from a browser HAR export, since the
folder is not public and no service account exists for it. The HAR expires
after a while; re-export it and re-run to resume.

```bash
# check what is present / still needed (safe while a sync is running)
python scripts/drive_folder_sync.py --status
python scripts/drive_folder_sync.py --dry-run

# full sync; resumable, so re-running after any interruption is safe
python scripts/drive_folder_sync.py -j 8
```

### 6. NDVI and Phenology Analysis

```bash
python scripts/calculate_ndvi.py <input_image> <output_image>
python scripts/calc_all_ndvi.py <input_dir> <output_dir>
python scripts/crown_ndvi_scores.py <crown_dir> <crownmap_shp> <output_csv>
python scripts/ndvi_sequence_plot.py <sequence_dir> <output_plot>
python scripts/parse_phenology.py <labels_dir> <output_csv>
```

### 7. Visualization

```bash
python scripts/plot_coreg_offsets.py <coreg_json> <output_plot>
python scripts/plot_coreg_residuals.py <coreg_json> <output_plot>
python scripts/plot_coreg_success.py <coreg_json> <output_plot>
python scripts/plot_crown_stats_from_masks.py <stats_csv> <output_dir>
python scripts/crown_size_by_species.py <crownmap_shp> <output_plot>
python scripts/eval_plots.py drone --outdir <dir>    # drone evaluation figures, in the same style as
python scripts/eval_plots.py planet --outdir <dir>   # the PlanetScope ones (--help lists the input tables)
```

## Code Organization

```
scripts/          Python analysis scripts (100+ files)
config/           YAML configs for workflows
portal/           Crown web portal, local version: labeling tool and results viewer (see portal/README.md)
data/             Input data (radiation, crown maps, labels)
example/          Example images
results/          Observability outputs (generated); Planet calibration tables are under the data root, see docs/planet_radiometric_calibration.md
drone_out/        Drone processing outputs
planet_out_*/     Planet processing outputs
```

### Key scripts by function

| Category | Scripts |
|---|---|
| Utilities | `util.py` |
| Data acquisition | `fetch_planet.py`, `select_relevant_planet_images.py` |
| Image processing | `coreg.py`, `planet_coreg.py`, `coreg_ncc.py` (NCC check of Planet-to-drone shifts; see [docs/handoff_rerun_coregistration.md](docs/handoff_rerun_coregistration.md)), `island_coreg.py` (whole-island Planet-to-Planet alignment: translation, affine, local warp, affine + elevation and the recommended model R, which takes the elevation term from each scene's RPC tilt), `island_coreg_diagnose.py` (triangle closure between masters, RPC orthos of basic scenes, drone anchoring, Planet metadata and RPC line-of-sight checks; both in [docs/island_coregistration.md](docs/island_coregistration.md), with Planet's documented geolocation process and the literature in [docs/planet_geolocation_literature.md](docs/planet_geolocation_literature.md)), `island_rpc_ortho.py` (the same correction written into each scene's RPC and the basic scene orthorectified once, from Planet data only; [docs/planet_basic_scene_pipeline.md](docs/planet_basic_scene_pipeline.md)), `rpc_site_fetch.py` and `rpc_site.py` (that pipeline for any site of `config/rpc_sites.yml`, with a per-site reference height, ellipsoidal heights, coarse-to-fine matching and a second pass for steep terrain; run on Death Valley), `calculate_ndvi.py`, `clip_planet_image.py`, `cloud_mask_planet.py` |
| Radiometric calibration | `fetch_modis_opendap.py`, `build_modis_reference.py`, `build_bcnm_water_mask.py`, `calibrate_planet_modis.py`, `evaluate_planet_calibration.py`, `plot_planet_calibration_examples.py`, `fill_planet_calibration.py`, `derive_planet_fixed_stretch.py`, `build_calibrated_chips.py`, `plot_planet_fixed_stretch_examples.py` (Planet SR cross-calibrated to MODIS MCD43A1) — see [docs/planet_radiometric_calibration.md](docs/planet_radiometric_calibration.md) |
| Machine learning | `train_drone_image_segformer.py`, `crown_classification.py`, `deploy_drone_image_segformer.py`, `sam2_segmentation.py` |
| Crown extraction | `measure_outline_fit.py` (how far a set of crown outlines sits from the crowns in a mosaic), `outline_frames.py` (move outlines into the smooth co-registration frame; [docs/outline_frames.md](docs/outline_frames.md)), `crown_extractor.py`, `extract_labeled_crowns.py`, `coreg_crown_sequence.py`, `match_crowns_to_labels.py` |
| Crown temporal model | `build_crown_pixel_series.py` (cloud-free crown pixel sets per Planet scene), `train_crown_pse_ltae.py` (pixel-set encoder + temporal transformer, one event per crown per date), `eval_crown_temporal_cv.py` (temporal CV vs persistence) — see [docs/crown_temporal_model.md](docs/crown_temporal_model.md) and the model survey [docs/temporal_crown_models.md](docs/temporal_crown_models.md) |
| Analysis | `parse_*.py`, `*_analysis.py`, `illumination.py` |
| Visualization | `plot_*.py` |
| Interactive review | `deploy_planet_image_maskrcnn_interactive.py` (layers and predictions), `vet_planet_chips.py` (chip quality rating) — see [VISUALIZATION.md](VISUALIZATION.md) |
| Video | `generate_sequence_video.py`, `crown_timelapse_mosaic.py`, `island_coreg.py video` (aligned whole-island Planet time-lapse) |

### Data flow

1. **Planet imagery** → download → clip to AOI → cloud mask → coregister → RGB conversion
2. **Drone imagery** → coregister to reference → extract crowns → train models
3. **Crown maps** (shapefiles) + **aligned images** → extract windows → classify
4. **Classifications** over time → phenology analysis → statistical summaries
5. **Crown sequences** → NDVI calculation → time series plots → videos

### Key concepts

**Coregistration:** Feature-matching alignment via AROSICS; results stored as JSON with shift vectors and success metrics.

**Crown extraction:** Crown polygon shapefiles define windows extracted from larger images (min 512×512 px, 100 px buffer).

**Classification:** Binary segmentation (flowering vs. non-flowering, deciduous vs. evergreen) using fine-tuned SegFormer on RGB or 4-band imagery.

**Cloud masking:** OmniCloudMask (`scripts/cloud_mask_planet.py`) produces 5-band uint8 GeoTIFFs (argmax class + 4 softmax probability bands) at the native 3 m grid, stored under `planet_clipped/ocm/`. Class encoding: 0=Clear, 1=Thick Cloud, 2=Thin Cloud, 3=Cloud Shadow, 255=NoData.

### Configuration files

- `config/snakemake.yml` — Snakemake workflow paths
- `config/planet_*.yml` — Planet search/download parameters
- `config/crown_video.yml` — Video generation settings
- `config/clip_*.yml` — Clipping AOI definitions

### Shell scripts

- `gen_*.sh` — Generate various outputs
- `run_classification_*.sh` — Classification pipelines
- `run_merge_*.sh` — Merge classification results
- `sam2.sh` — SAM2 segmentation workflow

## Notes

- Geospatial data in UTM projection (typically UTM 17N for BCI)
- Planet imagery: 3 m or 4.7 m resolution, 4-band (BGRN) or 8-band (SuperDove)
- Drone imagery: ~4 cm resolution
- WandB for ML experiment tracking
- Scripts use Click for CLI argument parsing
- No formal test suite; validation via visual inspection, training metrics (Dice/IoU), and comparison with litter trap data
