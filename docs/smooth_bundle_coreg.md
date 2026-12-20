# Joint smooth co-registration of the global drone mosaics (test, 2026-12-18)

Script: [`scripts/smooth_bundle_coreg.py`](../scripts/smooth_bundle_coreg.py).
Data and fits: `/Volumes/Earth03/flower/results/smooth_coreg/`. Sample images
for Vicente, with a README: `/Volumes/Earth03/flower/figs/20261218_smooth_coreg/`.

This tests an alternative to Vicente's 8 separately aligned tiles (see
"Vicente's two products" in [data_sources.md](data_sources.md)): one new set
of globally aligned mosaics, co-registered jointly with a field that bends
only at scales larger than single crowns.

To run it on the full-resolution GeoTIFFs on gattaca2, see
[handoff_smooth_coreg_gattaca2.md](handoff_smooth_coreg_gattaca2.md).

```
D=2023-09-19,...,2024-04-29   # 28 flights, see the README
python scripts/smooth_bundle_coreg.py load    $R/cache --dates $D
python scripts/smooth_bundle_coreg.py measure $R/cache $R/obs_gap5.csv --max-gap 5 --jobs 4
python scripts/smooth_bundle_coreg.py fit     $R/cache $R/obs_gap5.csv $R/fit_gap5
python scripts/smooth_bundle_coreg.py render  $R/fit_gap5 $OUT --model bs100 \
    --center 626480,1012110 --size 30 --dates <flights> --name A
```

`measure` takes about 1.3 GB per worker. An earlier version that did not split
patches into chunks needed about 10 GB per worker and ran a 16 GB machine out
of memory with 8 workers.

## Method

The starting point is the globally aligned mosaic of every flight. Nothing
from the local alignment is used.

1. Every flight is compared with the 5 flights after it in date order (125
   pairs). For each pair, the offset between the two mosaics is measured in
   25.6 m patches every 12.8 m across the plot (about 3,400 patches),
   using cross-correlation of band-passed brightness at 0.2 m.
2. Each flight gets a displacement field: a cubic B-spline with control
   points every 100 m. A patch offset between flights i and j is
   u_j(x) - u_i(x), so all 420,000 patch offsets are solved together
   (robust least squares, a curvature penalty, and the mean field over
   flights held at zero). There is no reference flight and no chain, so
   errors do not accumulate.
3. Each mosaic is resampled once with its field. Because the field bends only
   at scales of 100 m and more, a crown is moved but not reshaped.

## Results on the 28 flights

Leftover misalignment between flights, on pairs held out of the fit (5-fold
cross-validation over whole pairs; median, then 90th percentile, of the
patch offset's length):

| Correction per flight | median | 90th pct. |
|---|---|---|
| none (global mosaics as published) | 1.03 m | |
| one translation | 0.73 m | 2.12 m |
| one translation per tile (8 tiles of about 264 x 286 m, solved jointly) | 0.32 m | 0.81 m |
| affine | 0.23 m | 0.75 m |
| smooth field, 200 m control spacing | 0.115 m | 0.28 m |
| **smooth field, 100 m control spacing** | **0.112 m** | **0.27 m** |
| smooth field, 50 m | 0.108 m | 0.26 m |
| smooth field, 25 m | 0.101 m | 0.24 m |

About 0.1 m is close to the noise in measuring offsets between flights taken
on different dates.

How much each warp stretches the image between points 6.4 m apart (about one
small crown):

| Warp | median | 99th pct. |
|---|---|---|
| smooth field, 100 m (all 28 flights) | 0.15% | 0.56% (max 0.77%) |
| STRI local vs global, C3KW2X 2024-01-25 | 0.7% | 6.2% |
| STRI local vs global, C3KW2X 2023-10-31 | 0.6% | 4.0% |
| STRI local vs global, 24782016 2023-10-17 | 0.3% | 1.5% |

The local-warp figures include measurement noise, so they are upper limits.
Across a 6 m crown, the C3KW2X local warp bends the image by up to about
25-35 cm, and the smooth field by under 5 cm.

## Example: a crown moved by the local alignment

At 626567 E, 1012129 N, STRI's local mosaic of 2023-11-27 moves one region
about one crown wide (roughly 10 m) by about 1.5 m relative to the ground
around it: (-1.52, -0.49) m, with the match quality there at 0.8. The global
mosaic of 2023-11-27 places that crown in the same position relative to its
surroundings as the global mosaics of 2023-11-14 and 2023-12-12 do, to within
0.1 m. (Against 2023-12-05 the match is too poor to tell, at 0.34.) So this move is a
distortion added by the local alignment, not a correction of an error in the
global mosaic. On 2023-11-14 and 2023-12-05 the local alignment does not move
the region (under 0.2 m). The same pattern occurs at 626631 E, 1012167 N
(-1.45 m) and 626490 E, 1012173 N (-1.0, -0.9 m) on the same flight.

- `local_warp_example1_pair.jpg`, `local_warp_example1_global_vs_local_1127.gif`:
  the global and local mosaics of 2023-11-27, with the local crop shifted so
  that the surroundings coincide. Outside the magenta circle (10 m across)
  everything lines up. Inside it, the local mosaic has pushed the dark gap
  to the right and stretched the crown to its left.
- `local_warp_example1_grid.jpg`, `local_warp_example1_local.gif`,
  `local_warp_example1_bs100.gif`: 2023-11-14, 11-27 and 12-05 as published
  (global, local) and with the joint smooth field. The smooth field cannot
  bend at the scale of one crown, so the crown keeps its shape and its place
  among its neighbors on every flight.

How it was found: the local-versus-global offset of each of the 16 C3KW2X
flights was measured in 12.8 m patches every 6.4 m. The largest jumps
between neighboring patches were ranked, and plot-edge spots were set aside.
Each candidate was then checked against the global mosaics of the flights
before and after it.

## Caveats

- This test covers 28 flights (2023-09 to 2024-04), not the whole series.
- The output frame is the average of these 28 flights' global frames. The
  full run ties it to a chosen reference instead: the median of the PPK
  mavic flights, for the reasons in "Choosing the output frame" in
  [handoff_smooth_coreg_gattaca2.md](handoff_smooth_coreg_gattaca2.md).
- Offsets were measured on the 8-bit browser copies of the global mosaics,
  with JPEG compression and, for mavic, the drone classifier's color
  transfer. The resampled crops come from the same copies.

The scripts for the local-warp example (`local_strain_map.py`,
`hotspots.py`, `local_example.py`) are kept with their outputs in
`/Volumes/Earth03/flower/results/smooth_coreg/local_warp/scripts/`.
