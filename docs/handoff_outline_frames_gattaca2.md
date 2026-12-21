# Handoff: moving crown outlines into the PPK smooth co-registration frame on gattaca2

Status as of 2026-12-20: `scripts/outline_frames.py` is written and tested
on the Mac against the 28-flight test fit (see
[outline_frames.md](outline_frames.md) for the method and the tests). It has
not been run in the PPK frame. This document lists what is needed to run it
on gattaca2, where the PPK fit (`results/smooth_coreg/fit_ppk`), the 203
global mosaics and the 203 warped mosaics (`stri/smooth_coreg_global_ppk`)
already are.

Read [gattaca2_cluster.md](gattaca2_cluster.md) before submitting anything:
always pass `--mem` (the default is 1 GB) and `-A tree-monitoring`. Update
that file with anything new learned about the cluster.

## Goal

1. Move Vicente's hand-checked polygons (`vicente_20261215/master_gdf_parts`:
   8 tiles, 2,345 crowns, 175-176 dates each) into the PPK frame, in one
   file with every original column.
2. Move the outlines drawn in STRI's C3KW2X local frame, starting with the
   dated crown map (`crowns_20240803`), into the PPK frame.
3. Check the moved outlines against the warped mosaics.
4. Copy the results back to Earth03 for the portal.

## What has to be on gattaca2 first

Paths are under `/scratch/tree-monitoring` (`util.data_root()`), and the
script finds them there by default.

| What | gattaca2 path | Source | Size | Check |
|---|---|---|---|---|
| Repo at or after commit `52e6d50` | `~/<repo checkout>` | `git pull` | | `python scripts/outline_frames.py --help` lists 6 subcommands |
| PPK fit | `results/smooth_coreg/fit_ppk/{coef_bs100.npy,fit_meta.json}` | already there (2026-12-19) | small | `fit_meta.json` has `"reference": "antenna:PPK_Emlid"` |
| Manifest | `results/smooth_coreg/manifest.csv` | already there | | 203 rows, gattaca2 paths. `outline_frames.py` picks it before `manifest_earth03.csv` |
| Vicente's polygons | `vicente_20261215/extracted/master_gdf_parts/<tile>/<date>.parquet` | Earth03 `flower/vicente_20261215/extracted/master_gdf_parts/` (or `master_gdf_parts.zip`, 0.57 GB) | 0.6 GB | 8 tile directories plus `conflicts.csv` |
| Vicente's cube for tile 1_3 | `vicente_20261215/extracted/1_3/cube.zarr` | Earth03 `flower/vicente_20261215/extracted/1_3/` (or `1_3.zip`, 15 GB) | 15 GB | `cube.zarr/.zattrs` lists 175 dates |
| Any further cubes from Vicente | `vicente_20261215/extracted/<tile>/cube.zarr` | Vicente (not yet asked) | ~15 GB each | as above |
| Dated crown map | `crowns_20240803/BCI_50ha_crownmap_timeseries.*` | Earth03 `flower/crowns_20240803/` if not already on `/scratch` | | 2,345 crowns × 106 dates |
| C3KW2X local and global mosaics (16 dates, 2023-10-31 to 2024-03-18) | `stri/C3KW2X/BCI_50ha_timeseries_{local,global}_alignment/` | should already be there (used for the 2026-10-02 classifications) | | 16 `*_local.tif` |
| Measurements already made on the Mac (optional) | `results/outline_frames/{local_grids,cube_offsets}/` | Earth03 `flower/results/outline_frames/` | small | 16 local grids; tile 1_3 on 5 dates |

Copy from the Mac with `rsync -a` (cube.zarr has about 120,000 chunk files;
copying the zip and unzipping on gattaca2 is faster). On GPFS, unzip it into
`/scratch`, not `/local`, because array tasks run on different nodes.

The Mac's measurements were made from Earth03 copies of the same mosaics, so
`local-grid` and `cube-offsets` can reuse them. If you copy them, leave out
`results/outline_frames/test_fit_gap5/`, which holds outputs in the test
frame.

## Environment

The gattaca2 `flower` env differs from `environment.yml` (see
gattaca2_cluster.md). Before running, check:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate flower
python -c "import pyarrow"            # GeoParquet: needed
python -c "import zarr" || python -c "import imagecodecs"   # cube reading: one of the two
python -c "import shapely; print(shapely.__version__)"      # needs >= 2.0 (shapely.transform)
```

Install anything missing with `pip install pyarrow` (or `imagecodecs`), not
`conda install`: a conda solve on that env takes about 25 min and may
upgrade pip-installed packages. Note what was installed in
gattaca2_cluster.md.

## Run steps

```bash
cd ~/<repo checkout> && git pull
source ~/miniconda3/etc/profile.d/conda.sh && conda activate flower
export D=/scratch/tree-monitoring R=/scratch/tree-monitoring/results/smooth_coreg
export O=$D/results/outline_frames V=$D/vicente_20261215/extracted
mkdir -p $O logs
S=scripts/outline_frames.py
```

1. **Cube offsets for each tile with a cube** (now only 1_3). One job per
   cube, reading 175 dates; about 24 s per date on the Mac, probably less
   from GPFS.

   ```bash
   sbatch -J cube_1_3 -A tree-monitoring -p compute --cpus-per-task=2 --mem=8G --time=4:00:00 \
     -o logs/outline_cube_%x_%j.out --wrap "python $S cube-offsets $V/1_3/cube.zarr $O/cube_offsets"
   ```

   - Resumable: dates already in `$O/cube_offsets/1_3.csv` are skipped.
   - Read the CSV. Phantom dates should have IQRs of about 0.01 m. Mavic
     dates have about 0.3 m (the scale difference of his mavic export) and
     are moved with the patch grid.
   - Expect 2025-03-31 to have no flight (not in our manifest), and
     2023-10-24 to choose `2023-10-24_c3kw2x`. A date whose NCC is far
     below 0.95 needs a look.

2. **Fallback offsets for each tile without a cube**, after step 1 (on a
   day with two flights, the fallback uses the flight the cubes chose). One
   array task per tile:

   ```bash
   sbatch -J outl -A tree-monitoring -p compute --cpus-per-task=2 --mem=8G --time=6:00:00 \
     --array=0-6 -o logs/outline_offsets_%A_%a.out --wrap "
       T=(0_0 0_1 0_2 0_3 1_0 1_1 1_2); python $S outline-offsets \${T[\$SLURM_ARRAY_TASK_ID]} $O/cube_offsets"
   ```

   - About 26 s per date on the Mac. Resumable per tile.
   - Each row has the contrast-metric shift (`de`, `dn`), its IQR over
     subtiles and the edge metric's shift (`edge_de`, `edge_dn`). The two
     metrics should agree to about 0.1 m. Look at any date where they do
     not, or where the IQR is over about 0.3 m on a phantom date.
   - On mavic dates this is a translation only; up to ±0.35 m remains at
     tile edges until the cube is measured.

3. **The local frame.** This composes the 16 flights' local → global grids
   with the PPK fields and takes the median.

   ```bash
   sbatch -J localgrid -A tree-monitoring -p compute --cpus-per-task=4 --mem=32G --time=4:00:00 \
     -o logs/outline_localgrid_%j.out --wrap "python $S local-grid $R/fit_ppk $O/local_to_new_ppk.npz"
   ```

   - With the Mac's `local_grids/` copied, this only redoes the composition
     (a few minutes). Otherwise it measures each flight (about 3 min per
     flight on the Mac, about 2 GB for the patch stacks).
   - The last line gives the agreement between flights. With the test fit
     it was a median of 0.16 m and p90 0.37 m. The PPK fit should give
     about the same, since the fields' differences are unchanged by the
     frame.

4. **Move.**

   ```bash
   sbatch -J move -A tree-monitoring -p compute --cpus-per-task=2 --mem=16G --time=2:00:00 \
     -o logs/outline_move_%j.out --wrap "
       python $S vicente $O/vicente_20261215_smoothcoreg_ppk.parquet --fit $R/fit_ppk &&
       python $S move $D/crowns_20240803/BCI_50ha_crownmap_timeseries.shp \
         $O/crownmap_timeseries_smoothcoreg_ppk.gpkg --fit $R/fit_ppk --from local \
         --local-grid $O/local_to_new_ppk.npz"
   ```

   - `vicente` prints the polygons per tile and lists any (tile, date) left
     out. Expect only the 2025-03-31 rows to be missing. Each row records
     `flight_id`, `cube_model` (`translation`, `grid` or `outlines`) and
     the shift used.
   - `move` refuses a local grid made with a different fit.
   - Other local-frame sets (`vicente_202509/flowering_dataset.gpkg`,
     `results/crowns_mavic_dates.gpkg`, the `vicente_20260618` outlines)
     move the same way, if they are copied over.

5. **Check** moved outlines against warped mosaics, which are all on
   gattaca2. Warped file names are
   `stri/smooth_coreg_global_ppk/BCI_50ha_<YYYY_MM_DD>_<release>_smoothcoreg.tif`,
   where `<release>` is `24782016`, `C3KW2X` or `M3M`.

   ```bash
   W=$D/stri/smooth_coreg_global_ppk
   python $S check $W/BCI_50ha_2018_04_04_24782016_smoothcoreg.tif \
     $O/vicente_20261215_smoothcoreg_ppk.parquet --flight 2018-04-04
   python $S check $W/BCI_50ha_2024_04_09_M3M_smoothcoreg.tif \
     $O/crownmap_timeseries_smoothcoreg_ppk.gpkg --date 2024-03-18
   ```

   - Do at least one 24782016, one C3KW2X and two mavic flights for
     Vicente's polygons, and include dates far from 2022-09-29 (his chain's
     likely reference, where the error is largest), such as 2018 and 2025.
   - Use `--bounds` to check one tile at a time: tile 1_3 (cube) against a
     fallback tile shows whether the fallback is good enough.
   - Expect medians within about 0.1 m of 0 and IQRs of 0.1-0.2 m, as on
     the test fit. A median near (−0.1, +0.1) m on a cube tile is the
     polygons' own offset on Vicente's cube, not an error.
   - Dated-map outlines fit every flight in the new frame, not only their
     own date, so also check one 24782016 date that was never measured
     against a local mosaic (such as 2021-02-25).

6. **Copy back** `$O` (without `local_grids/` if it was copied from the
   Mac) to Earth03 `flower/results/outline_frames/`, and record the run
   below.

## If more cubes arrive later

Put each at `$V/<tile>/cube.zarr`. Move the tile's fallback rows aside
first, because `cube-offsets` resumes by date and would skip dates the
fallback already wrote:

```bash
mv $O/cube_offsets/<tile>.csv $O/cube_offsets/<tile>.outlines.csv
python $S cube-offsets $V/<tile>/cube.zarr $O/cube_offsets
```

Then re-run step 4's `vicente` command. Comparing `<tile>.outlines.csv` with
the new `<tile>.csv` also measures how good the fallback was.

## Results

(To fill in: job ids, times, per-tile counts, check results.)

## Open questions

- Whether Vicente will send the other seven cubes, or his per-(tile, date)
  shifts and the name of the mavic export he used.
- Which outlines the portal shows per crown and date: Vicente's moved
  polygons (all crowns, only 314 checked by hand), the moved dated map, or
  his checked polygons over the dated map. In the new frame, outlines can
  also be copied to the 27 flights Vicente's tiles do not cover.
- Outline edits already saved in the portal are in each flight's global
  frame; export them from the store and move them with
  `move --from global --flight-col date`.
