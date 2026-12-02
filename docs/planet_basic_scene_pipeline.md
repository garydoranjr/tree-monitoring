# Correcting PlanetScope geolocation in the sensor model: a proposal for Planet's rectification and a pipeline from basic scenes

Script: [`scripts/island_rpc_ortho.py`](../scripts/island_rpc_ortho.py). Background:
[planet_geolocation_literature.md](planet_geolocation_literature.md) (where the error comes
from, the literature) and [island_coregistration.md](island_coregistration.md) (the
measurement on Planet's orthos, model R). Outputs:
`/Volumes/Earth03/flower/planet_bci_rpc/` (corrected RPCs, orthos, cloud masks) and
`/Volumes/Earth03/flower/results/island_rpc/` (tables). Run of 2026-12-01.

This document is written so that it can be shared with Planet. It uses only what Planet
has for every scene: the basic (level 1B) image, its RPC, the item metadata and a
reference image. No drone or other outside imagery enters the pipeline; the drone mosaic
appears once, as an independent check.

**Summary.**

- Each PlanetScope frame's delivered RPC has a line of sight that differs from the true
  view direction by a median 1.7° over Barro Colorado Island (BCI), so the ortho product is
  displaced in proportion to terrain height, differently in every frame (3 m per 100 m of
  height at the median, 11 m at the 90th percentile). The cause and the evidence are in
  [planet_geolocation_literature.md](planet_geolocation_literature.md).
- The repair is a change of two numbers per frame and can be written into the RPC
  exactly: corrected(X, h) = delivered(X + t·(h − h₀), h), with t the difference between
  the RPC's line of sight and the one that follows from the spacecraft position. The
  result is a standard RPC with the same offsets and scales. It needs no image matching.
- Applied to 541 scenes from metadata alone, it lowers the misalignment left after one
  shift per scene from 1.93 to 1.39 m (per-scene median tile residual, median over scenes),
  on 97 % of scenes. With an affine fitted afterward the residual is 1.01 m, at the
  matching noise floor (about 1.1 m), against 1.59 m for an affine on Planet's orthos.
- A local pipeline does the whole correction in the sensor model and orthorectifies the
  basic scene once. On 214 scenes its re-measured residual is 0.92 m against 0.97 m for
  our earlier correction of Planet's orthos (model R), and the image is 15 % sharper by a
  gradient measure because it is resampled once and not twice.
- What it does not fix: the absolute frame. Planet scenes agree with one another to about
  5 m per axis (MAD) after the tilt is removed, and their median sits 8.4 m north–south
  from the 2024-10-14 drone mosaic. That offset is shared by the archive and is not
  observable from Planet data.

## What we would change in Planet's rectification

Planet's documented process is: a sensor model from attitude telemetry and ephemeris; a
tie-down that matches each frame to reference imagery and produces the RPC; and
orthorectification of the RPC on an elevation model. The last step is correct (our RPC +
GLO-30 ortho reproduces Planet's to 0.04 m). The error enters in the tie-down, which
leaves the camera free to move where it should only rotate. The changes below are ordered
from the cheapest to the most complete. What Planet's adjustment does internally is not
known to us; the proposals are stated in terms of its inputs and outputs.

**1. Add a check: the RPC's line of sight against the ephemeris.** For each frame, take
the ground position of the frame-center pixel from the RPC at two heights 100 m apart;
the difference is the RPC's line of sight. The direction from that ground point to the
spacecraft's GPS position is the true one. Their difference, the tilt t, should be zero
to within the accuracy of the ephemeris (a 100 m position error is 0.02 m per 100 m of
height). Over BCI it is 3.0 m per 100 m at the median and 10.7 at the 90th percentile,
and it jumps by 2.4° between frames 2 s apart. The check costs one RPC evaluation, needs
no imagery, and would have flagged every frame here. It also gives a quality flag that
means something to users in terrain. We computed it from the reported view angle and
satellite azimuth because the spacecraft position is not in the product
(`island_coreg.py tilts`).

**2. Repair delivered RPCs without re-matching.** The corrected model is

    corrected(X, h) = delivered(X + t·(h − h₀), h)

with X the horizontal ground position, t the tilt in meters per meter of height and h₀
the height at which the tie-down constrained the frame (the mean height of its tie
points, which Planet has). At h₀ nothing moves, so the fit to the tie points is
unchanged to first order; above and below, the ground position follows the true line of
sight. Because X + t·(h − h₀) is an affine function of (longitude, latitude, height), and
the RPC's numerators and denominators are cubic polynomials of those, the corrected model
is again an RPC00B with the same normalization: the 80 coefficients are recomputed and
nothing is approximated. `rpc_reparam` does this by solving for the new coefficients on
sample points (misfit 10⁻¹³). The whole archive could be repaired this way from stored
RPCs and ephemeris, and the orthos regenerated, without touching the tie points.

We do not know h₀, so we pivot at 100 m and let the later shift absorb the difference. The
data give an estimate: the shift that remains at 100 m correlates with the tilt with slope
0.36 ± 0.10, which puts the height where the delivered orthos are right at 64 ± 10 m. The
lake is at 27 m and the island reaches 190 m, so this is a plausible mean height of tie
points around BCI. The correlation is weak (r = 0.22) and the choice of pivot matters
little: it changes the shift by t times the error in h₀.

**3. Fix it in the tie-down: hold the camera at its ephemeris position and solve for
rotation only.** For a field of view of a few degrees over nearly flat tie points, a
rotation of the camera and a shift of its position (or an offset in image space, which
acts as a shift) fit the tie points equally well, but only the rotation leaves the line
of sight pointing at the spacecraft. The published form of this for Planet's SkySat is in
the Ames Stereo Pipeline documentation, and Planet describes attitude-only refinement for
Pelican (Aati et al. 2026). Concretely: parameterize the per-frame correction as three
angles about the GPS position (with the position either fixed or held by a prior at the
ephemeris accuracy), and generate the RPC from that physical model on a grid of points
spanning the full height range of the scene, not from the tie points. This is the
condition under which Fraser and Hanley (2005) show an RPC to be valid in any terrain.

**4. Solve attitude as a smooth function of time along the strip.** As delivered,
consecutive frames of one strip differ by several meters in translation (8 m north, 3.5 m
east at the median), which removing the tilt does not address. A real attitude changes
little in 2 s. A strip-level solution pools tie points across frames, which matters most where a
frame has few (cloud, water: most of a frame around BCI is lake). This addresses the
planar part of the error, which change 2 does not.

**5. Publish what lets users verify.** The spacecraft position per frame (as SkySat's
`frame_index.csv` does), the along-track view angle (only the across-track angle is in the
metadata), and per frame the number, mean height and residual of the tie points. With the
position, the tilt can be computed by anyone; the reported angles we used are rounded
(0.1° in the item metadata, more digits in the XML) and are the largest source of error
in our estimate of t.

**Evidence, for the same scenes with and without change 2.** 541 scenes at least 50 %
clear over the island, Dove Classic (68), Dove-R (49) and SuperDove (424), 2020–2026. The
measure is the per-scene median of the tile displacement left after the stated fit,
against one master scene; the matching noise floor is about 1.1 m.

| Median over scenes / 90th percentile (m) | Delivered RPC (Planet's ortho) | Tilt removed from metadata |
|---|---|---|
| After one shift per scene | 1.93 / 3.93 | 1.39 / 2.74 |
| After an affine per scene | 1.59 / 3.19 | 1.01 / 1.71 |
| After one shift, by generation: Dove Classic / Dove-R / SuperDove | 1.41 / 2.39 / 2.06 | 1.04 / 2.18 / 1.44 |

The tilt accounts for 56 % of the gap between a shift on Planet's orthos (1.93 m) and the
noise floor reached by our full model (1.04 m). The rest is planar: scale, rotation and
shear of a few meters across the island, which change 4 addresses. Dove-R gains least from
the tilt alone and most from the affine.

## The local pipeline

`scripts/island_rpc_ortho.py`, over the island grid of `island_coreg.py` (EPSG:32617, 3 m,
1958 × 1802 px). Inputs per scene: `basic_analytic_4b` (image), its `_RPC.TXT`, the item
metadata (view angle, satellite azimuth; incidence angle from the product XML), the
scene's OmniCloudMask, and the Copernicus GLO-30 elevation model.

| Step | Command | What it does | Needs imagery? |
|---|---|---|---|
| Tilt | `island_coreg.py tilts` | t per scene: RPC line of sight at the frame center minus the reported one | No |
| Reference | `reference` | The master scene (`20230227_145542_89_24be`) orthorectified from its basic image with its own tilt removed | No matching |
| Measure | `measure` | Per scene: rewrite the RPC with the tilt removed, orthorectify red and NIR, match 64 px tiles to the reference (the matcher of `island_coreg.py`), fit the planar part: an affine from 60 distinct tiles, a shift from 10 | Yes |
| Consensus | `consensus` | The master's own planar error, as minus the median of the planar fits over scenes; writes the final reference | No new matching |
| Products | `products` | Per scene: the corrected RPC (tilt + planar fit − consensus) as `_RPC.TXT`, the 4-band ortho in one cubic resampling of the basic pixels, the cloud mask moved by the same correction, and the residual re-measured against the final reference | Re-measurement only |

**The correction as one affine map.** In the convention of `island_coreg.py`, the content
at ground pixel p of the island grid appears at p + d in the uncorrected ortho, with
d = c₀ + c_r·row + c_c·col + c_h·(h − 100 m) for each of dy and dx. The elevation
coefficients are the tilt (dy = −north, dx = east, in pixels per meter) and the planar
ones come from the fit. The corrected RPC is the delivered one evaluated at the ground
point moved by d. The map-space affine is expressed in longitude and latitude through a
linearization of UTM about the island center; against the exact composition the image
position differs by at most 0.001 px for a 33 m test correction. The planar coefficients
are fitted on the island, so a corrected RPC is valid there and not across the rest of
the 25 km frame; the tilt part holds for the whole frame.

**Reference and consensus.** A single Planet scene as reference passes its own error to
every other scene. Its tilt is removed from metadata like any scene's. Its planar error
cannot be measured against the ground without outside data, but it can be measured against
the other scenes: each frame's tie-down error is independent, so the median frame is a
better estimate than any one. Over 542 scenes with an affine fit and at least 300 tiles,
the master sits 2.6 m north and 3.4 m west of the archive median at the island center
(bootstrap SD 0.24 and 0.21 m; scene-to-scene MAD 4.9 and 5.4 m). The final reference is
the master moved to that median, and every scene's correction is its fit minus the median
fit. For Planet the reference role is filled by its own reference imagery; nothing in the
pipeline depends on the reference being a Planet scene. A Landsat or Sentinel-2 reference
was not tested.

**Products.** `planet_bci_rpc/<YYYY>/<scene>_4band.tif` (uint16, the basic scene's TOA
radiance DN; the TOA reflectance coefficients and the eight correction coefficients are in
the file's tags), `<scene>_ocm.tif`, `<scene>_RPC.TXT` (reads in GDAL, Orfeo and the Ames
Stereo Pipeline like Planet's own file), and with `--vrt` a VRT of the basic image that
carries the corrected RPC. Planet has no surface-reflectance basic product, so these are
TOA; the surface-reflectance orthos still need the second warp of `island_coreg.py`, which
applies the same correction.

## Results

**Self-test** (`selftest`, master scene). The rewritten RPC reproduces the composed
function to a coefficient misfit of 10⁻¹³. Our orthorectifier with the delivered RPC
reproduces Planet's ortho to 0.04 m after a constant 0.5 m vector (3,050 tiles), which we
attribute to the height datum of the elevation model and which every later shift absorbs.
`gdalwarp -rpc` with the rewritten RPC reproduces our orthorectifier to 0.002 m (pixel
values correlate at 0.9997).

**Coverage.** 570 scenes at least 50 % clear have a basic image, an RPC and a cloud mask.
543 pass the whole-scene match and get an affine; 27 fail it (correlation peak 0.11 at the
median; all but one of them also failed in `island_coreg.py`) and keep the tilt
correction alone. Products were written for the 216 image-sequence scenes (at least 80 %
clear): 6 GB, 19 s to measure and 25 s to write per scene on one core.

**Fit residuals** are in the evidence table above (541 scenes also fitted by
`island_coreg.py`). With the tilt removed in the RPC, a shift or affine gives 1.01 m
against 1.04 m for model R and 1.03 m for the fitted model H on Planet's orthos: the
three are the same correction.

**Re-measured after correction** (214 scenes; each corrected image matched again to its
reference):

| Per-scene median tile residual (m) | Median over scenes | 90th percentile |
|---|---|---|
| Planet's ortho warped with one shift | 1.93 | 3.64 |
| Planet's ortho warped with model R (`island_coreg.py`) | 0.97 | 1.69 |
| Basic scene through the corrected RPC | 0.92 | 1.61 |
| Same, plateau tiles at 120 m or higher | 0.89 | 1.35 |

The corrected-RPC ortho is better than model R on 97 % of scenes, by a median 0.06 m. The
two differ in the images matched as well as in the geometry (ours and its reference are
resampled once from the basic pixels), so part of the 0.06 m is lower matching noise in a
sharper image and not better alignment. The median vector left after the correction is
0.03 m. By generation the re-measured residual is 0.84 m (Dove Classic, 29 scenes), 0.97 m
(Dove-R, 16) and 0.94 m (SuperDove, 171). 23 % of scenes still have a 90th-percentile tile
above one pixel (28 % under model R).

**Sharpness.** Mean gradient magnitude over the standard deviation of the red band, on
the same clear land pixels: 0.275 for the corrected-RPC ortho against 0.238 for the
twice-resampled model R product, a ratio of 1.15 (median of 214 scenes). Planet's own
ortho has 0.264 on its own clear pixels. The measure does not change with gain or offset,
but the products differ in more than resampling (TOA against surface reflectance; cubic
spline against cubic convolution and bilinear), so it shows that the second resampling
costs detail, not how much of the difference is geometry.

**Check against the drone mosaic** (not used by the pipeline). The correction differs
from the drone-anchored model Ra by a nearly constant vector: 8.4 m north–south and 0.5 m
east–west (the consensus anchor against the drone anchor of `master_abs.json`; 8.9 m at
the median over scenes). East–west, the median of 542 Planet frames and the drone mosaic
agree to half a meter. North–south they do not, and the uncorrected master happens to be
closer to the mosaic (6.4 m) than the archive median is. Either Planet's reference imagery
or the mosaic's georeferencing is off by about 8 m along that axis; these data cannot say
which. Inside either frame the alignment is the same.

## Limits

- The tilt comes from rounded view angles and is good to a median 0.5 m per 100 m of
  height against image matching. With the spacecraft position it would be exact.
- The pipeline needs the basic asset. 1,565 of the 2,177 surface-reflectance scenes have
  one on disk; the 174 fitted SuperDove scenes from late 2024 on do not.
- Scenes too cloudy for the whole-scene match get the tilt correction and no shift. The
  shift tier (10–59 tiles) exists but no scene in this run fell in it.
- The elevation model is GLO-30 (orthometric heights) used as if ellipsoidal. The
  difference is a constant height, which becomes a constant shift and is fitted. `rpc_site.py`
  converts the heights.
- The metadata tilt is applied without a check. At Death Valley two of 53 scenes had
  wrong view metadata that implied a large tilt their images do not show (see below).
- One geometric model per scene: the 0.5–0.7 px offset between NIR and red is untouched.
- The affine is a description of what is left, not a physical model. Under change 3 it
  would be replaced by three angles and should shrink to a shift.
- Developed on one site with 165 m of relief and a lake around it. A second site with
  1.8 km of relief (Death Valley, below) shows almost no tilt, as the literature review
  predicted for tie points that span more relief. A flat, cloud-free site with good
  texture, which would separate few tie points from coplanar ones, is untested.

## A second site: Death Valley

Added 2026-12-02 to test the pipeline away from BCI and in steep terrain. The site is a
12.5 × 26.6 km box that holds Badwater Basin, Dante's View and Zabriskie Point, with
terrain from −117 m to 1,717 m above the ellipsoid (1,833 m of relief against 138 m on
BCI). The scenes are the 53 PlanetScope scenes of 2020–2026 with at most 5 % cloud whose
footprint contains all three places; all are SuperDove, from 48 satellites. Everything is
from Planet data (basic scenes, RPCs, metadata and Planet's own orthos for comparison) and
the Copernicus GLO-30 elevation model.

`scripts/rpc_site.py` is the same correction as `island_rpc_ortho.py` without the ties to
BCI. Differences: the reference height `h0` is the site's median terrain height (396 m)
instead of a fixed 100 m; the elevation model is converted to ellipsoidal heights (the
geoid is −29.3 m here); matching is coarse to fine, so that tens of meters between basin
and summit are found; the elevation term left after the metadata tilt is fitted from the
imagery and is part of the consensus; and a second pass orthorectifies with the corrected
RPC and fits what is left, which removes the error of looking up the elevation model at
the uncorrected position (displacement × slope × view lean).

| Quantity | BCI | Death Valley |
|---|---|---|
| Scenes | 544 with a basic RPC, 718 matched orthos (three generations) | 53 (SuperDove) |
| Tilt of the RPC from metadata, median / 90th percentile, m per 100 m | 3.03 / 10.65 | 0.22 / 0.47 |
| Elevation term measured in Planet's orthos, median, m per 100 m | 3.05 | 0.15 (relative to the master) |
| Shift between scenes, median, m | 7.1 | 1.06 |
| Planet's orthos after a shift / an affine / affine + elevation term, median tile residual, m | 1.96 / 1.64 / 1.03 | 2.13 / 2.00 / 1.91 |
| Corrected product, re-measured, m | 0.92 | 1.90 |
| Own orthorectification with the delivered RPC against Planet's ortho, m | 0.042 | 0.18 (0.15 after a shift) |

What the site shows:

- **The RPCs here are not tilted.** The tilt is 0.22 m per 100 m at the median, the size
  of the rounding of the reported angles, and the term measured in the images is 0.15.
  Across 1,833 m of relief that is still 2.8 m, but it is fourteen times smaller per
  meter of height than on BCI. This is the prediction of the literature review (a
  smaller tilt where tie points are many and span relief), on one site and one
  generation.
- **The correction changes little, as it should.** The corrected product leaves 1.90 m
  against 2.13 m for Planet's ortho after a shift (better on 98 % of scenes, median
  difference −0.23 m), and equals what an affine plus elevation term fitted to Planet's
  ortho leaves (1.91 m).
- **The metadata tilt is at its noise level here.** The image-measured term follows it
  (correlation 0.69 east, 0.74 north, slope 0.56) but removing the metadata tilt leaves a
  term of 0.18 m per 100 m, no smaller than before.
- **Two scenes have wrong metadata, not wrong RPCs.** `20210914_174517_82_2432` reports a
  satellite azimuth of exactly 180.0° and `20230507_174208_02_24bf` a scan azimuth of
  22.6° where the others report about 12°. Their metadata tilts are 11.4 and 8.9 m per
  100 m and their image-measured terms 0.08 and 0.05. The image fit undid the wrong tilt;
  a scene that could not be matched would have been moved by about 100 m at the summits.
  The metadata tilt therefore needs a guard before it is applied without an image fit.
- **The second pass finds nothing to fix.** After pass 1 and the consensus, the remaining
  shift is 0.02 m at the median and the remaining elevation term 0.006 m per 100 m. The
  corrections were about 1 m, so this confirms that one pass is enough here but does not
  stress the case of large corrections on steep slopes.
- **The floor is illumination, not geometry.** The re-measured residual rises with the
  angle between the sun direction of the scene and of the master (Spearman ρ = +0.89):
  1.35 m for the third of scenes with the nearest sun, 2.76 m for the farthest. Shadows
  on steep slopes move with the season and the matcher follows them.
- **The self-test passes.** GLO-30 with ellipsoidal heights and the delivered RPC
  reproduces Planet's ortho to 0.18 m with no elevation term (0.008 m per 100 m), so
  Planet's elevation model does not differ from GLO-30 in a way that matters here.
- **The RPC rewrite stays exact** over 1.8 km of height (largest misfit 9 × 10⁻¹⁴).

Not done at this site: no independent ground reference (the consensus places the master
within 0.3 m of the archive median); no Dove Classic or Dove-R scenes; one master, chosen
automatically (full coverage, mid-range sun elevation, smallest tilt).

Data: `rpc_sites/death_valley/` under the data root (`basic/`, `ortho/`, `dem/`,
`reference/`, `corrected/<YYYY>/<scene>_{4band.tif,clear.tif,RPC.TXT}`, `results/` with
`scenes.csv`, per-stage tables and `summary.log`). Commands:

```bash
python scripts/rpc_site_fetch.py select death_valley   # scenes that contain all named places
python scripts/rpc_site_fetch.py order death_valley    # basic scenes + Planet's orthos (resumable)
for c in dem index selftest delivered measure consensus refine products summary; do
  python scripts/rpc_site.py $c death_valley
done
```

A site is one block of `config/rpc_sites.yml` (bounds, UTM zone, named places, dates).

## Data locations

| What | Where |
|---|---|
| Corrected RPC, 4-band TOA ortho, cloud mask per scene; index | `planet_bci_rpc/<YYYY>/<scene>_{RPC.TXT,4band.tif,ocm.tif}`, `planet_bci_rpc/index.csv` |
| References: master with its tilt removed; master at the archive median | `planet_bci_rpc/reference/provisional/`, `reference/final/` |
| Per-scene tilt-removed fits against the provisional reference | `results/island_rpc/measure.csv` (per scene in `measure/`) |
| Consensus (median planar fit, its bootstrap SD, the drone check) | `results/island_rpc/consensus.json` |
| Final coefficients, re-measured residuals, sharpness | `results/island_rpc/scenes.csv` (per scene in `scenes/`) |
| Joined with `island_coreg` results; printed summary | `results/island_rpc/summary.csv`, `summary.log` |
| RPC tilts (input) | `results/island_coreg/tilts.csv` |

## Commands

```bash
python scripts/island_coreg.py tilts                           # results/island_coreg/tilts.csv (metadata + RPC only)
python scripts/island_rpc_ortho.py selftest                    # needs gdalwarp on PATH
python scripts/island_rpc_ortho.py reference
python scripts/island_rpc_ortho.py measure --min-clear 0.5 --jobs 6    # 570 scenes, ~30 min
python scripts/island_rpc_ortho.py consensus
python scripts/island_rpc_ortho.py products --jobs 6                   # 216 sequence scenes, ~20 min, 6 GB
python scripts/island_rpc_ortho.py summary
```

References are in [planet_geolocation_literature.md](planet_geolocation_literature.md#references).
