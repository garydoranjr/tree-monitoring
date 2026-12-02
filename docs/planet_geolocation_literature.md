# PlanetScope geolocation: Planet's process, published limitations, and what our scenes show

Background and literature for [island_coregistration.md](island_coregistration.md). That
document measured a per-frame displacement proportional to terrain elevation in every
PlanetScope scene over Barro Colorado Island and inferred, without evidence from Planet's
side, that it came from each frame's pointing. This document covers three things: what
Planet documents about how scenes are geolocated and what accuracy it promises; what
independent assessments and other users have found and how they correct it; and four
checks of those explanations against Planet's own metadata and RPCs for our scenes
(`scripts/island_coreg_diagnose.py metadata`, 2026-11-17), with a fifth on consecutive
frames (`adjacent`, 2026-12-01). The section
[Where the error comes from](#where-the-error-comes-from) puts them together.

**Summary.**

- Planet promises less than 10 m RMSE at the 90th percentile, against its own reference
  imagery. It makes no promise about scene-to-scene alignment, and none that the error is a
  rigid shift. Over BCI the delivered scenes are at about twice that figure (20 m at the
  90th percentile against the drone mosaic, 17 m against one master scene).
- Planet's orthorectification is two steps: a per-scene geometric model (RPC) refined
  against reference imagery, then projection of that model onto a 30–90 m elevation model.
  For our scenes the second step is not where the error is: every scene records the same
  elevation model and processor version, and our own RPC + GLO-30 orthorectification
  reproduces Planet's to 0.04 m.
- **The elevation term is the tilt of each frame's RPC.** The line of sight of the RPC at
  the frame center differs from the view direction the satellite reported by a median of
  1.7° (90th percentile 6.1°), and that difference, as meters of ground displacement per
  100 m of height, equals the elevation term we measured from the imagery: slope 0.975,
  97.5 % of the variance, 544 scenes. For the master scene the RPC predicts +2.13 m east,
  +2.36 m north per 100 m, and the drone orthomosaic measured +2.00 and +2.43.
- The term can therefore be predicted from two small metadata files, to a median of 0.5 m
  per 100 m of height on the 544 scenes where image matching could check it. The shift and
  affine parts of the error still need image matching.
- Published work describes the same error class (RPCs "not accurate enough" for subpixel
  registration; "strong relief-related artifacts" in ortho scenes; residual "stereoscopic
  effects" removed with a polynomial that includes elevation) but none we found measures
  the RPC tilt against the reported view direction. A second search (2026-12-01,
  [Has this been identified before?](#has-this-been-identified-before)) found the symptom
  reported by ESA as well, the principle behind it stated for Ikonos in 2002, and the
  upstream fix (hold the camera at its ephemeris position, refine orientation only)
  documented for SkySat in the Ames Stereo Pipeline, but no source that names the RPC's
  height dependence as the cause for PlanetScope, uses this diagnostic, or applies this fix.
- **The correction can be put into the RPC itself** (2026-12-01). Replacing the delivered
  RPC's line of sight with the reported one is an affine change of ground coordinates, so
  the corrected model is again a standard RPC, exactly, and needs only metadata. On 541
  scenes it cuts the residual left after a per-scene shift from 1.93 to 1.39 m with no
  image matching. The proposal for Planet's rectification and a pipeline from basic scenes
  that uses only Planet data are in
  [planet_basic_scene_pipeline.md](planet_basic_scene_pipeline.md).
- **The tilt is not a real pointing error** (check 5, 2026-12-01). It jumps by a median
  2.4° between consecutive frames 2.2 s apart, and the imagery confirms the jumps, while the
  reported view direction changes by 0.01 m per 100 m. It is a free direction of Planet's
  per-frame fit, which does not hold the camera at its known orbital position. Removing it
  needs no information Planet lacks.

## Where the error comes from

Added 2026-12-01. This combines the checks below and is in part our reading of them:
Planet's adjustment and raw telemetry were not available, so the mechanism in step 2 is
inferred from its outputs (RPCs, metadata angles, imagery).

**The chain.**

1. *Attitude knowledge on board is coarse.* "Current pointing error for the satellites is
   of the order of 5 km prior to georectification" (Kääb et al. 2017, with a Planet
   co-author), about 0.6° at 475 km. Position comes from GPS and is far better; altitude
   is part of position.
2. *So every frame is tied to reference imagery.* The tie-down matches each frame to
   ALOS, NAIP, OSM or Landsat imagery, fits a corrected sensor model, and delivers it as
   the RPC. This brings a ~5 km pointing error into the 10 m class of the specification.
3. *Orthorectification adds nothing.* It projects the RPC onto a 30 m elevation model;
   our RPC + GLO-30 projection reproduces Planet's ortho to 0.04 m (check 2).

The delivered error is what step 2 leaves. It has three parts:

| Part | Size over BCI | Source | Status |
|---|---|---|---|
| Elevation term (the RPC tilt) | 3 m per 100 m of height at the median, 10 m at the 90th percentile; 4 m and 14 m across the island's relief | A direction the per-frame fit barely constrains. Over a narrow field of view and nearly flat tie points, a rotation of the camera and a shift of its position fit the tie points almost equally well, and the fit does not hold the camera at its GPS position, so each frame lands at an arbitrary point along that direction. | That it is the RPC tilt: established (check 4). That it is not real attitude: established (check 5). The degenerate fit: our reading. |
| Translation | about 7 m median | Tie-down noise per frame (adjacent frames differ by 8 m north, uncorrelated, and 3.5 m east), plus a shared offset of the reference imagery (the master is 6.5 m from the drone mosaic) | Inferred. It grows with cloud cover (ρ = +0.25), that is with fewer tie points. |
| Affine (scale, rotation, shear) | about 7 m amplitude across the island | As for the translation; a small rotation about the boresight or a scale error left by the tie-down appears this way | Inferred; not separated from the translation. |

**Why the line of sight depends on position and not on attitude.** At a given ground
point the line of sight is the direction from that point to the camera, so it is set by
where the camera is. Attitude only decides which pixel sees which ground point. Once the
tie points pin a frame's footprint to the ground and GPS fixes the camera, the line of
sight is what Planet's metadata reports, whatever the attitude solution. The delivered RPC
instead behaves as if the camera were displaced sideways by about 13 km at the median and
60 km at the 90th percentile. A tie-down that corrects a pointing error with something
that acts as a translation produces this: a position adjustment in a physical model, or
the offset-type bias correction common for RPCs (Grodecki and Dial 2003; Fraser and
Hanley 2005), which amounts to moving the camera. An altitude error cannot produce it:
100 m of altitude changes the line of sight by about 0.001 m per 100 m and the scale by
about 5 m across a 25 km frame, which the affine absorbs.

**Two explanations, and which the data favor.** (a) The tie-down absorbed the real
attitude error as a shift, so the tilt equals the pre-tie-down pointing error. (b) The
per-frame fit is poorly conditioned and settles anywhere along the rotation–shift
direction. Real attitude varies slowly over the 2.2 s between frames; the tilt does not
(check 5), so (a) would need attitude knowledge with 2° of frame-to-frame noise, and the
median tilt (1.7°) is three times the pointing error Kääb et al. give. The data favor (b),
as do the larger tilts of `ground_control` false scenes (median 9.3 m per 100 m against
3.0 m). Planet could separate the two by comparing each frame's tilt with its
pre-tie-down pointing error from telemetry.

**Is it missing information?** For the elevation term, no: Planet has the GPS position,
and the view direction it reports from it agrees with our imagery to 0.5 m per 100 m.
For the translation and affine parts, partly: the per-frame noise could be pooled across a
strip without new information, but the shared offset is set by the accuracy of the
reference imagery (Landsat-class absolute accuracy is about 10 m), which better knowledge
of the spacecraft does not improve, and lake water and cloud leave BCI frames with
uneven tie points.

**What it would take to need no correction.** To georeference from the spacecraft's own
state alone, to 1 m on the ground from 475 km:

| Quantity | Needed for 1 m (for one 3 m pixel) | Present state |
|---|---|---|
| Attitude knowledge | 2 µrad, 0.4″ (1.3″) | about 0.6° (2,000″): roughly 5,000 times short |
| Alignment of the camera to the attitude sensors | the same, and stable through the thermal cycle of an orbit | unknown for Doves; on large satellites it drifts around the orbit and is calibrated against ground control |
| Horizontal position | about 1 m | GPS; Planet publishes no figure that we found |
| Altitude | loose: an error changes only the scale (100 m is about 5 m across a frame) | adequate |
| Image timing | about 0.15 ms (7 km/s ground speed) | probably adequate; an error would be an along-track shift |
| Interior orientation (focal length, distortion, band layout) | about 1 part in 10⁵ of scale (0.25 m across the 6 km island) | calibrated by Planet; not testable from our data |

Even large commercial satellites with high-grade star trackers reach only a few meters
without ground control, so for a 3U cubesat ground control stays part of the process. The
realistic upstream fix makes it well posed:

1. *Hold position at the GPS ephemeris* in the tie-down, altitude included. This removes
   the elevation term and needs no new data.
2. *Refine attitude only, as a smooth function of time across the strip.* This pools tie
   points across frames, reduces the per-frame translation noise and stops consecutive
   frames from disagreeing. Smooth attitude alone would not remove the tilt; holding
   position does.
3. *Use a denser and more accurate reference*, for the shared offset and the affine part.

Planet could check the result directly: the RPC line of sight minus the reported view
direction should be near zero for every frame, and the frame-to-frame jumps of check 5
should disappear. If the RPC is bias-compensated instead of regenerated, the bias needs a
rotation-like term, which in object space is the height-dependent term
X + k·(h − h₀) of model R. Our correction is the after-the-fact version of all three
steps: the RPC tilt stands in for step 1, the master scene for a dense reference and the
drone mosaic for an accurate one.

## What Planet documents

Source: *PlanetScope Product Specifications* (Planet, June 2026) unless noted.

| Step | What the specification says |
|---|---|
| Sensor model | Basic (level 1B) scenes: "Spacecraft-related effects are corrected using attitude telemetry and best available ephemeris data, and refined using GCPs." They ship with rational polynomial coefficients (RPCs) so that users can orthorectify. |
| Tie-down | "The rectification tiedown process wherein tie points are identified across the source images and a collection of reference images (ALOS, NAIP, OSM, Landsat) and RPCs are generated." Feature points come from "OpenCV's STAR keypoint detector and FREAK keypoint extractor"; matching uses "a combination of RANSAC, phase correlation and mutual information." |
| Orthorectification | "The actual orthorectification of the scenes using the RPCs, to remove terrain distortions." The terrain model "is derived from multiple sources (SRTM, Intermap, and other local elevation datasets) which are periodically updated", with a post spacing of 30 to 90 m, and snapshots are archived so the model used for a scene can be identified. |
| Accuracy | Positional accuracy "Less than 10 m RMSE at 90th percentile", for basic and ortho scenes alike. "Ground Control Points (GCPs) are used in the creation of every image and the accuracy of the product will vary from region to region based on available GCPs." |
| Quality flag | `ground_control`: "If the image meets the positional accuracy specifications this value will be true. If the image has uncertain positional accuracy, this value will be false." A Planet product manager stated on the community forum (2025-04-29) that true requires at least 200 ground control points, that the 10 m figure is for cloud-free images, and that cloudier images can be worse. |
| Composite frames | Dove-R (PS2.SD) and SuperDove (PSB.SD) scenes "are produced by an image registration process that involves compositing multiple frames ahead and behind an 'anchor frame'. Band to band alignment is dependent on accurate ground-lock for the anchor frame and can vary according to scene content", with lower yield over "open water, mountainous terrain, or cloudy areas." |
| Metadata | `view_angle` is the "Spacecraft across-track off-nadir viewing angle"; no along-track (pitch) angle is reported. The ortho XML field `elevationCorrectionApplied` names the elevation model used. |

Two further details come from papers rather than the specification. Ghuffar (2018) reports
that "A bundle adjustment type RPC refinement is already performed by Planet [8] for each
individual strip (consecutive images acquired from a single satellite) using reference
imagery." Kääb et al. (2017, with a Planet co-author) give the size of the problem the
tie-down has to solve: "Current pointing error for the satellites is of the order of 5 km
prior to georectification."

**Planet's remedies.** The Orders API Coregister tool aligns items to one anchor item
chosen by the user. Its documentation describes it as "designed to support coregistration
of small areas of interest - contained within a single scene"; it reports one `pixel_shift`
per item (method `imreg_dft`), skips items whose matching score is already 0.8 or higher,
and delivers items it cannot improve unchanged. A single shift per scene is what our
translation model (T) does, and it leaves a median 1.96 m of residual over the island. A
community request (2024-05-02, open) asks for an anchor other than a single scene. Planet
staff also point to a Sentinel Hub post on co-registering temporal stacks (Peressutti 2023),
which we could not retrieve. Basemap mosaics are the other suggested route to consistent
geometry; they are not daily. Mueting and Bookhagen (2024) advise against correlating
the custom multi-scene composites that Planet Explorer can build, and recommend aligning
scenes separately. We have not evaluated basemaps or composites.

## Independent assessments

| Source | Data | Finding |
|---|---|---|
| Semple, Tan and Lin (2023), NASA CSDA | 175 SuperDove scenes at 25 sites against WorldView panchromatic | CE90 13.76 m globally (7.21 m North America, 7.26 m South America, 25.98 m Europe); 3.80 m after removing each site's mean offset. The site means are attributed to "offsets in their internal Ground Control Points (GCPs)/reference imagery". NIR against red: mean 1.13 m, CE90 2.36 m. Sites were cities and airports with "minimal tree cover, low buildings, and no clouds": "a best-case scenario", and teams at "remote locations that are harder to match ... should expect worse". |
| Kääb et al. (2017) | Dove Classic, New Zealand | Specification 10 m RMSE; 6.5 m "according to validation measurements by Planet". Scene-to-scene matching noise 0.2–0.3 px after a polynomial co-registration. |
| Mueting and Bookhagen (2024) | SuperDove, two Andean landslides | Uncorrected ortho pairs show "higher and more variable disparities within the bounds of the < 10 m relative geolocation accuracy"; after correction, zero median and about 0.5 px interquartile range over stable terrain. |
| This project | 718 scenes of all three generations over BCI against one master | Median offset 7.1 m, 90th percentile 17 m; 31 % of scenes beyond 10 m. Against the 2024-10-14 drone mosaic the delivered scenes are 6–13 m off. NIR against red 0.5–0.7 px. |

As delivered, our scenes do not meet the specification over BCI. In its own form
(per-scene RMSE, then the 90th percentile over scenes) the 718 scenes have 9.5 m at the
median and 20.4 m at the 90th percentile against the ground, 7.8 and 17.3 m against the
master scene, and 7.2 and 14.3 m for the 53 scenes at least 90 % clear that were matched
directly to the drone mosaic; 46 % of scenes are above 10 m. The comparison is not exact:
Planet's figure is against its own reference imagery and for cloud-free scenes, ours is
against the drone mosaic (so it includes any offset between the two references) and
includes partly cloudy scenes. NASA's site means of up to tens of meters show the same
kind of reference offset. Beyond the size of the error, the specification does not address
what matters for crown-scale time series: the error differs from frame to frame and is
not a shift. Details in [island_coregistration.md](island_coregistration.md#model-r-the-elevation-term-from-the-rpc).

## Published error sources and how they map onto ours

| Error source | Published evidence | In our scenes |
|---|---|---|
| Reference imagery (absolute offset) | Site-dependent mean offsets of up to tens of meters (Semple et al. 2023) | A constant offset common to all scenes would be invisible in scene-to-master work; the master is 6.5 m from the drone mosaic. |
| Elevation model error × view angle | "the size of which is proportional to the DEM error and the off-nadir viewing angle" (Kääb et al. 2017); the difference in view direction between two scenes "is a robust predictor" of the bias, so pairs are restricted to 0.6° (Mueting and Bookhagen 2024) | Not the cause. One elevation model and processor for all 718 scenes; the term is unrelated to the reported view direction (check 3); at 3.6° median incidence, 1 m of displacement needs 16 m of elevation error. |
| Relief-related artifacts in ortho scenes | "topography-related artifacts should be negligible given the long focal length and quasi-nadir acquisition. However, we observe strong relief-related artifacts. The observed pattern suggests a mixture of artifacts due to the DEM inaccuracies used during the orthorectification process and the change in attitude between the frames when generating the composite scenes" (Aati et al. 2022a) | The same observation. Here it is one tilt per scene, present in Dove Classic (single frames) as well as in the composite generations, and it is in the RPC. |
| Sensor orientation after refinement (RPC error) | Georeferencing errors "from imperfect satellite positions and attitude angles, and their refinement from registering the images to reference images" expected to exceed the elevation-model effect (Kääb et al. 2017); "the RFM models delivered with commercial data are commonly not accurate enough for 3-D extraction, subpixel registration or ground deformation measurements" (Aati and Avouac 2020); a topographic pattern in ortho disparity maps "pointing to inaccuracies in the RPCs" (Mueting and Bookhagen 2024) | **The cause of the elevation term** (check 4): the RPC line of sight is tilted from the reported one, by 1.7° at the median. |
| Unrecorded pitch | An outlying acquisition attributed to "a slightly different satellite pitch angle, which has not been recorded in the metadata" (Mueting and Bookhagen 2024) | The tilt is larger along track (SD 6.3 m per 100 m north against 3.2 m east). But a real pitch would be modeled correctly by the RPC and leave no displacement; ours appears in the imagery, so it is a tilt of the model, not of the satellite. |
| Ramps (shift, rotation, scale between scenes) | "ramp errors are the dominating error source in the offset field", corrected per footprint with polynomials (Feng et al. 2019); first- and second-order polynomials (Kääb et al. 2017, 2019) | The affine part of model H: 7.4 m median amplitude across the island. |
| Sub-frame misalignment (stripes) | About 1 px in SuperDove, mostly north–south, not correctable without level 1A data (Mueting and Bookhagen 2024) | Not isolated. It would be part of the 1.0–1.1 m left after H, which is at the matching noise floor. |
| Band-to-band offset | NIR CE90 2.36 m (Semple et al. 2023) | 0.5–0.7 px NIR against red, up to 1.4 px on some Dove Classic scenes; not corrected by any of our models. |
| Cloud and scarce tie points | Accuracy "will vary from region to region based on available GCPs"; cloudier scenes worse (Planet forum) | Offset correlates with cloud cover (ρ = +0.25); the RPC tilt only weakly (ρ = +0.14). |

## How others correct it

| Approach | Used by | Relation to our models |
|---|---|---|
| One shift per scene (AROSICS, Planet Coregister) | Fitts et al. (2025) for tree crowns of a few pixels in the Sahel, registering to a Maxar mosaic; Dille et al. (2021) as cited by Mueting and Bookhagen | Model T. Fitts et al. note that "minor geolocation shifts (around half a pixel) impact smaller crowns more than larger ones". |
| First- or second-order polynomial per pair or per footprint | Kääb et al. (2017, 2019); Feng et al. (2019) | Model A (first order). |
| Polynomial in position **and elevation** per pair | Mueting and Bookhagen (2024): ramps and stereoscopic effects "can be efficiently modeled through a polynomial fit that takes into account X and Y position and local elevations" | Model H, arrived at independently. They apply it to displacement maps; we apply it to the imagery. |
| Pair only scenes with the same view direction | Mueting and Bookhagen (2024) | Does not apply: our term does not follow the reported view direction. |
| Refine the RPC (bias-compensate or re-fit the rational function model from tie points) and orthorectify the basic scenes | Aati and Avouac (2020): reprojection error 0.38 px for PlanetScope without ground control. Aati et al. (2022a): an affine "pointing error" correction per image from tie points projected at a range of heights. Ghuffar (2018): an affine bias per image; he found the delivered RPC bias "typically less than 0.5 pixels", but that is a residual at tie points in image space and does not test the model's dependence on height. Aati et al. (2022b) develop the approach for other sensors. | Not tried. Check 4 shows which correction is needed (a tilt) and gives its value per scene. |
| Convert the RPC to a frame camera, hold its position at the ephemeris, refine orientation | Ames Stereo Pipeline documentation for SkySat (camera positions from Planet's `frame_index.csv`); Bhushan et al. (2021), who build frame cameras for SkySat by resection from the footprint, with the positions in Planet's metadata "used as an initial estimate for camera position during resection", and then refine position and orientation together in a bundle adjustment; relative height error (per-pixel NMAD) fell from 3.59 m with the delivered RPCs to 0.73 m | The upstream form of our correction. Not available to PlanetScope users, who get no ephemeris; the reported view angles are the substitute. |
| One rotation per image about a camera center derived from the RPC | Marí et al. (2021), SkySat | Attitude only, but about the RPC's own implied center, so a tilt is kept. |
| Rewrite the RPC with the reported line of sight, then fit a shift or affine | This project, [planet_basic_scene_pipeline.md](planet_basic_scene_pipeline.md) | Model R moved into the sensor model; one resampling from the basic scene. |
| No correction | Frazier and Hemingway (2021), reviewing PlanetScope applications: "the majority of studies we reviewed did not report any additional geometric correction, raising questions about the spatial integrity and uncertainty of data used in those applications" | — |
| Orthorectify basic scenes on a newer or self-made elevation model | Mueting and Bookhagen (2024), for terrain that changed after the SRTM mission | No effect here: RPC + GLO-30 reproduces Planet's ortho to 0.042 m. |

## Has this been identified before?

Second literature search, 2026-12-01. In short: the symptom yes, the principle yes, the
cause, the diagnostic and the fix no.

| Element | Status | Closest sources |
|---|---|---|
| Symptom: relief-related misregistration in PlanetScope orthos that differs between dates or frames | Reported several times | Aati et al. (2022a), Mueting and Bookhagen (2024), both above. Saunier (2020), ESA's quality assessment of Dove: "Comparing two different images observed at two different dates, the terrain relief is causing geometric distortions, meaning that each image are not free from non-systematic distortions as it might be expected from a remote sensing image after Ortho processing has been applied", attributed to "residual errors from the geometric adjustment between the consecutive Ortho scenes (frame)". Ghuffar (2018) found that for his PlanetScope elevation models "a shift in 3D was not sufficient for fine registration with the reference DEM" and fitted a 3-D rotation as well, which tilted lines of sight would require; he gives no cause. |
| Cause: the height dependence (line of sight) of the delivered RPC | Not stated for PlanetScope | Mueting and Bookhagen (2024): a topographic pattern "can also be observed in disparity maps derived from L3B data, pointing to inaccuracies in the RPCs", without saying which. Aati and Avouac (2020) describe the basic product as "delivered with RPCs derived from external high resolution DEMs and GCPs extracted from a reference Ortho-images (i.e., using the terrain-dependent approach, Figure 1)" and conclude only that such models need refinement. For SkySat, the Ames Stereo Pipeline documentation says the camera positions in Planet's ephemeris file "are more accurate than what cam_gen can get on its own based on the RPC camera". Bhushan et al. (2021) describe how Planet makes the SkySat RPCs, citing Planet's documentation: "These RPC models are generated using keypoint matches between the individual L1A images and a proprietary reference orthoimage basemap", with heights taken from regional and global elevation models. They add that over relief there are "inconsistencies between the DEM used for SkySat RPC elevation control and that used for orthorectification of the basemap imagery", and conclude that "The bundled RPC models and L1A corner coordinates were not accurate enough to produce usable DEMs", in line with Ghuffar's Dove results. They do not examine the line of sight of the RPCs. |
| Diagnostic: RPC line of sight against the reported view geometry; jumps between consecutive frames | Not found | Two papers derive geometry from Dove RPCs and take it as correct: Ghuffar (2018), "The satellite position is not explicitly mentioned in the metadata of PlanetScope images. Therefore, the B/H ratio was calculated using RPC data", and Noh and Howat (2023), who recover exterior orientation "from the provided RPCs" and use it "to precisely determine stereo geometry parameters, including convergence angle". The Ames documentation expects, for SkySat, "that the spacecraft position and orientation will change in a slow and smooth manner", the test our check 5 applies to the delivered RPCs. |
| Principle: for a narrow field of view, position and attitude errors cannot be told apart, and the usual correction acts as a shift of the camera | Standard since 2002 | Grodecki and Dial (2003): "the in-track and cross-track position errors are almost completely correlated with pitch and roll attitude errors so that they cannot be separately estimated". Dial and Grodecki (2002): "Satellite attitude and ephemeris errors are not independently observable, so their effects are lumped together into these image line and sample biases." Hanley et al. (2002), on the Ikonos bias parameters: "what is taking place is a lateral shift and drift of the sensor platform in two orthogonal directions, i.e. a correction to exterior orientation which, although positional, is more likely in reality to be compensating for sensor attitude errors." Fraser and Hanley (2005): "small attitude or ephemeris errors are equivalent to shifts in image space coordinates". |
| Fix: give the RPC the height dependence of the true view geometry | Not published for PlanetScope | Upstream equivalent for SkySat in the Ames documentation: options that "keep the camera position in place by penalizing any deviations with the given weight, while refining the camera orientation". Marí et al. (2021) refine SkySat RPCs by a rotation only, but about a center taken from the RPC ("The camera center C is derived by regressing a projective model from each RPC model, and it remains fixed during the optimization"), which keeps a wrong implied position. The PlanetScope pipelines we found correct in image space: an affine (Ghuffar 2018), a shift (d'Angelo and Reinartz 2021: "a 2 parameter row and column shift in image space was sufficient"), an image-space correction of the rational function model (Aati and Avouac 2020). |

Three points follow.

- **The principle was stated with a condition that Doves do not meet.** The Ikonos papers
  treat the shift-for-rotation substitution as harmless because the errors are small:
  Grodecki and Dial's method applies to cameras with "accurate a priori exterior
  orientation data" (abstract), and Fraser and Hanley add that "Where parameters beyond
  A0, B0, A1, and B2 are significant, the RPCs must be re-estimated, rather than simply
  corrected." Substituting a shift for a rotation changes the line of sight by the angle
  of the rotation. For Ikonos the errors to absorb were "about one meter for the ephemeris
  and about one or two arc-seconds for attitude" (Grodecki and Dial 2003), and Ikonos RPCs
  were computed from the adjusted physical camera model, not from ground control. Two
  arc-seconds is 10 microradians, a change of the line of sight of 1 mm per 100 m of
  height; for a Dove with a
  pointing error "of the order of 5 km" it is of the order of 0.6°. The last step is our
  arithmetic, not a statement of any source.
- **Whether the RPC's height dependence can be trusted was debated and settled for Ikonos
  on an assumption.** Fraser and Hanley (2005) argue that bias-compensated vendor RPCs are
  safe in any terrain ("It is hard to see how this relative-to-absolute orientation
  process could be influenced by terrain height or ruggedness") and blame doubts on "the
  false association of vendor produced RPCs with those empirically determined by users
  through the use of ground control points". Their argument rests on "the assumption that
  the RPCs do in fact constitute rigorous re-parameterisations of the rigorous sensor
  orientation model." Our tilt is a measurement of how far PlanetScope RPCs are from
  meeting that assumption. For RPCs fitted to ground control directly, Hu et al. (2004)
  state the general weakness: "the solution is highly dependent on the actual terrain
  relief, the distribution and the number of GCPs."
- **A tension that remains.** Elevation models built from delivered PlanetScope RPCs with
  image-space corrections alone reach a few meters (Ghuffar 2018; d'Angelo and Reinartz
  2021, who found the RPCs "already very consistent, the average magnitude of the
  computed corrections was 0.2 pixel"). A line of sight that is off by 1.7° per frame
  should distort the heights of single pairs. Their sites have kilometers of relief, their
  data are Dove Classic (the generation with the smallest tilt here) and they fuse many
  pairs; any of these could reconcile the two, and none was tested. It gives a
  prediction: the tilt should be smaller where tie points span more relief than around
  BCI.

How Planet builds the RPC is not settled by these sources. The specification reads as a
physical model refined with ground control; Aati and Avouac (2020) call it terrain-dependent
without citing Planet; nothing found says the camera position is held at the GPS ephemeris
and nothing says it is not. For SkySat, Bhushan et al. (2021, with an author of the Ames
Stereo Pipeline) state that the RPCs are generated from keypoint matches to a reference
basemap with heights from elevation models, which is the terrain-dependent construction;
the PlanetScope specification describes the same tie-down. Planet's own most recent method paper is for a different
satellite: for the Pelican pushbroom imager "Attitude parameters (roll, pitch, and yaw) are
modeled as low-order polynomials whose coefficients are iteratively optimized to minimize
GCP residuals", a parameterization chosen for "avoiding overfitting, which is essential
given that GCPs are not always densely or evenly distributed across the scene" (Aati et al.
2026), which is the well-posed form proposed in
[planet_basic_scene_pipeline.md](planet_basic_scene_pipeline.md). A JACIE 2024 abstract
(Peters, Planet) announces a "sensor model bundle adjustment pipeline" for all of Planet's
constellations; the slides were not found.

Planet's other alignment products would not remove the term. Analysis-Ready PlanetScope
detects "the global shift between two images with sub-pixel precision" by phase
correlation and states that "it will not correct for mis-alignments within the scene due
to registration issues when creating the scene composite from raw frames". The USGS
system characterization reports for the three Dove generations compare orthos with
Landsat 8 or Sentinel-2 and do not examine relief.

## Checks against our scenes

`python scripts/island_coreg_diagnose.py metadata` joins the fitted terms of the 718 scenes
(`results/island_coreg/scene_models.csv`) with each scene's Planet item properties
(`<scene>_metadata.json`), ortho XML and, for the 544 with a basic asset on disk, RPC, and
writes `results/island_coreg/diagnose/metadata_checks.csv`.

**1. Planet's quality flags.** Six scenes have `ground_control` false. All six are
`quality_category` "test", their offsets from the master are 13–82 m (median 27 m against
7.0 m for the other 712), and their elevation terms are about twice as large. Filtering on
the flag is worthwhile but removes under 1 % of scenes and none of the ordinary error: 30 %
of `ground_control` true scenes are more than 10 m from the master. "Test" scenes (167, all
but 4 SuperDove) are slightly worse than "standard" ones (median translation residual 2.56
against 1.90 m). Offset, affine amplitude and translation residual rise with Planet's
`cloud_cover` (ρ = +0.25, +0.23, +0.22); the elevation term does not (+0.07).

**2. Elevation model.** All 718 ortho XMLs record `elevationCorrectionApplied` =
`FineDEM`, `geoCorrectionLevel` = `Precision Geocorrection` and processor version 4.1.4,
for acquisitions from 2020 to 2026. With the 0.042 m agreement between our RPC + GLO-30
orthos and Planet's, this rules out differences in the elevation model between dates as
the source of scene-to-scene misalignment here. The field names a product, not a dated
snapshot, so a silent update of the model is excluded by the reproduction, not by the XML.

**3. Reported view direction.** Each scene's line of sight, as ground displacement per
100 m of height, is 100·tan(incidence) along the satellite azimuth (median 6.3 m per
100 m; incidence from the XML, median 3.6°). If the term came from elevation error times
view direction, it would be proportional to the difference between a scene's line of sight
and the master's. It is not: slope −0.02, 0.0 % of variance explained (718 scenes).

**4. RPC line of sight.** For each RPC we computed how far the ground position of the
frame-center pixel moves when the assumed height rises by 100 m (from 27 m, lake level).
This is the model's line of sight in the same units as the elevation term. Its difference
from the reported line of sight of check 3 is the tilt of the model.

| Quantity (m per 100 m of height) | Value |
|---|---|
| Tilt, median / 90th percentile (544 scenes) | 3.03 / 10.65 (1.73° / 6.08°) |
| Tilt by generation, median: Dove Classic / Dove-R / SuperDove | 1.88 / 2.75 / 3.45 |
| Share of scenes with tilt above 5 / above 10 | 30 % / 11 % |
| Elevation term measured from imagery, median / 90th percentile | 3.05 / 10.62 |
| Elevation term = c × tilt: c, variance explained | 0.975, 97.5 % |
| Same, Dove Classic (68) / Dove-R (49) / SuperDove (427) | 0.76, 57.8 % / 0.92, 92.7 % / 0.99, 98.8 % |
| Elevation term minus tilt, median / 90th percentile | 0.51 / 1.42 |
| Mean of that difference, east / north | −0.00 / −0.22 |
| Master scene: tilt, east / north | +2.13 / +2.36 |
| Master scene: term measured against the drone, east / north | +2.00 / +2.43 |
| `ground_control` false (6) / true (538), median tilt | 9.29 / 3.02 |

The elevation term here is the absolute one (each scene's term relative to the master plus
the master's term against the drone mosaic), and "variance explained" is for the east and
north components together after removing their means. Three points follow.

- The image-derived term and the metadata-derived tilt are independent measurements. Their
  agreement means the reported view direction is close to the truth and the RPC is not: the
  orthorectification is correct at the height where the tie points constrained it and
  wrong by height × tilt elsewhere. The mechanism proposed in
  [island_coregistration.md](island_coregistration.md) is confirmed, and the master's
  elevation term, until now resting on one drone mosaic, is confirmed to 0.13 m per 100 m.
- The look direction legitimately varies across a frame (median 2.0 m per 100 m between the
  frame center and the island center). That variation explains 0.1 % of the term, so the
  term is the same wherever the island falls in the frame, as a tilt of the whole model
  would be.
- The fit is weaker for Dove Classic, whose tilts are smaller and whose terms are noisier
  (median difference 0.88 m per 100 m, against 0.47 for SuperDove).

Why the refinement leaves a tilt is not something these data show. With a field of view of
a few degrees and tie points on nearly flat ground (around BCI, the lake shore), a tilt of
the camera and a shift of its position have almost the same effect on the tie points, so a
solution can trade one for the other at no cost to its own residuals. That is our reading,
consistent with the term being unrelated to cloud cover; Planet's adjustment was not
examined. The translation and affine parts of the error (7 m and 7 m median) are not
explained by the tilt (ρ = 0.19 and 0.28) and remain attributed to the reference imagery
and tie-point distribution.

**5. Consecutive frames** (`island_coreg_diagnose.py adjacent` →
`diagnose/adjacent_pairs.csv`, 2026-12-01). 390 pairs of consecutive frames of the same
satellite, all in the same strip, a median 2.2 s apart, all with an RPC; 83 of them have
the image-measured elevation term in both frames. Attitude and position change slowly
over 2 s, so a real pointing error would be nearly the same in both frames.

| Quantity | Correlation between adjacent frames, east / north | Median change between adjacent frames | Median value |
|---|---|---|---|
| Reported line of sight (m per 100 m) | 1.00 / 1.00 | 0.012 / 0.011 | 5.7 / 0.8 |
| RPC tilt (m per 100 m) | 0.36 / 0.21 | 1.7 / 2.6 | 1.3 / 1.6 |
| Image-measured elevation term, 83 pairs (m per 100 m) | 0.38 / 0.42 | 1.8 / 2.4 | 1.7 / 1.7 |
| Delivered translation, 83 pairs (m) | 0.56 / −0.03 | 3.5 / 8.2 | 5.7 (magnitude) |

- The tilt vector changes by a median 4.2 m per 100 m between adjacent frames (2.4°, or a
  camera displacement of 20 km at 475 km), against 6.0 between randomly paired scenes:
  consecutive frames are barely more alike than unrelated ones.
- The jumps are in the imagery, not only in the RPC files: between adjacent frames the
  change of the measured term follows the change of the tilt (r = 0.96 east, 0.97 north;
  median difference 0.4 m per 100 m).
- A boresight swinging 2.4° in 2 s or a camera moving 20 km is not physical, so the tilt is
  neither attitude nor position but the fit (explanation (b) in
  [Where the error comes from](#where-the-error-comes-from)). The reported view direction
  was not recomputed from the refined models; it agrees with the true camera position.
  This does not show whether it comes from telemetry before refinement: view and
  incidence angles follow from position and the frame center alone.
- The frames are not tied together in this direction. Ghuffar (2018) describes a "bundle
  adjustment type RPC refinement" for each strip and notes that "this process is only
  performed for each strip independently"; a strip adjustment with smooth attitude would
  make the tilt and the translation smooth along the strip, and neither is.
- By generation: Dove Classic (PS2, 32 pairs) correlation 0.50 / 0.60, median change
  1.8, median tilt 1.7; Dove-R (PS2.SD, 36) 0.62 / 0.34, 7.3, 3.5; SuperDove (PSB.SD,
  322) 0.31 / 0.18, 4.2, 2.7. The single-frame generation is the smoothest; whether the
  compositing of the later generations around an anchor frame is the reason was not
  tested.
- Only 9 runs of three consecutive frames exist in our island-centered archive, too few
  to test smoothness along a strip.

## What this changes

1. **The elevation term can be read from metadata.** It is the RPC line of sight at the
   frame center minus the reported one, good to a median 0.5 m per 100 m of height (0.7 m
   over the island's 138 m of relief). That figure is the disagreement with image matching
   on the 544 scenes that have both, so it bounds the error of the reported view direction
   and the matching noise together; using the tilt on a scene that could not be matched
   assumes the same holds there. The shift and the affine part still have to be measured
   from imagery. Model H currently needs enough clear
   tiles to fit eight parameters; with the term fixed from metadata, cloudy scenes need only
   a shift or an affine. It needs the basic asset's RPC file (on disk for 544 of the 718
   fitted scenes; the files are a few kB each).
2. **It reaches the 50ha plot.** The plot is on the plateau, roughly 95–135 m above the
   lake, so the term appears there as a shift of about 1.15 times its value: 3 m at the
   median and 11 m at the 90th percentile, different for each frame. Part of what the
   Planet-to-drone registration at the plot measures as a rigid shift is this, and for
   scenes that fail to register it could be predicted.
3. **Re-orthorectifying with a different elevation model will not help**, and neither will
   pairing scenes by view angle. Correcting the RPC would: the published route is RPC
   refinement on the basic scenes (Aati and Avouac 2020), for which check 4 supplies the
   dominant correction directly. Upstream, in Planet's tie-down, the fix is to hold
   position at the ephemeris and refine attitude only (revised 2026-12-01; see
   [Where the error comes from](#where-the-error-comes-from)).
4. **Filter `ground_control` false scenes.** It costs six scenes and removes the worst
   offsets.

Done since (2026-11-17): the metadata-derived term is model R in `island_coreg.py`. It
matches the fitted model H (re-measured 1.04 against 1.03 m) with two fewer fitted
parameters per scene and is the recommended correction; see
[island_coregistration.md](island_coregistration.md#model-r-the-elevation-term-from-the-rpc).
Done 2026-12-01: RPC refinement, as an exact rewrite of each scene's RPC and an
orthorectification of the basic scene (`scripts/island_rpc_ortho.py`,
[planet_basic_scene_pipeline.md](planet_basic_scene_pipeline.md)).
Not done: testing it at the plot against the Planet-to-drone registration beyond the
cross-check there; Planet's Coregister tool and basemaps on our scenes;
getting the RPC files of the 174 scenes that lack one.

## Figures (`figs/20261117_updates/`)

From `python scripts/make_island_alignment_figures.py geometry | tilt | rpcmap | model3d`;
each static figure has a `<name>_caption.md`.

1. `island_rpc_geometry` — one scene (2021-03-05, tilt 7.0°): the reported and the RPC line
   of sight from orbit (camera positions 61 km apart at 496 km), at the 50ha plot (a crown
   on the plateau placed 17 m away) and in map view with the measured elevation term.
2. `island_rpc_tilt` — all 544 scenes: reported and RPC lines of sight in map view, the
   elevation term against the tilt, and the distribution of the tilt in degrees.
3. `island_rpc_map` — the same scene over the island: elevation-related displacement
   measured by image matching, predicted from RPC and metadata, and their difference
   (median 2.4, 2.4 and 0.7 m).
4. `island_rpc_model.html` — a self-contained interactive 3-D page of the geometry at
   three scales (orbit, island, one tree crown) for the master scene, the example, a
   median scene of each generation and a 90th-percentile scene (template
   `scripts/island_rpc_model.html`).

## Reading status

Read in the relevant sections, with quotations checked against the library text: Mueting
and Bookhagen (2024; the library copy is the discussion version), Kääb et al. (2017, 2019),
Feng et al. (2019), Ghuffar (2018), Aati and Avouac (2020), Aati et al. (2022a), Frazier
and Hemingway (2021), Fitts et al. (2025), and the Planet specification and NASA
assessment from their PDFs. Aati et al. (2022b) and Huang et al. (2022) were only searched
for their treatment of PlanetScope RPCs: the first is not specific to PlanetScope and the
second does not discuss the RPCs beyond using them. The Planet forum posts and the
Coregister documentation were read through a text summary of the pages. Not retrieved:
Planet's quarterly L1 data quality reports and the Sentinel Hub post.

Second search (2026-12-01), by a search agent with three quotations re-checked by hand
against the library (Aati and Avouac's "terrain-dependent", Fraser and Hanley's
"re-estimated", Marí et al.'s camera center). Checked against the library text: Fraser and
Hanley (2005), Ghuffar (2018), Mueting and Bookhagen (2024), Aati and Avouac (2020), Marí et
al. (2021), Noh and Howat (2023), d'Angelo and Reinartz (2021). Read from text extracted
from the public PDF or web page, not checked against a library copy: Saunier (2020; only
pages 62–81 of 81 yielded text, so the section behind its conclusion was not read), Dial
and Grodecki (2002), Hanley et al. (2002), Hu et al. (2004), Aati et al. (2026), the JACIE
abstract, the Ames Stereo Pipeline documentation and the Analysis-Ready PlanetScope
specification. Abstract only: Grodecki and Dial (2003). Not retrieved: Bhushan et al.
(2021), Tao and Hu (2001), Toutin (2004), Fraser, Dial and Grodecki (2006), the JACIE
slides; two patents on RPC refinement by rotation and on orthorectified mosaics were found
by title only.

Third pass (2026-12-02), after the remaining papers were added to the library. Now read in
the library, with the quotations above checked against its text: Grodecki and Dial (2003,
full text), Bhushan et al. (2021), Aati et al. (2026) and Hu et al. (2004; the library
record has no authors or year). Marí et al. (2022, the L1B+ product) and Marí et al.
(2021, stockpile monitoring) were searched for their treatment of RPCs: both correct SkySat
RPCs by a rotation about a camera center estimated from the RPC, as in Marí et al. (2021,
IPOL), and the first regenerates an RPC from the corrected models on a grid of points
localized over a range of heights. Neither examines the height dependence of the delivered
RPC. The second paper's library title is its conference version (IGARSS 2021).

## References

Library ids are Scholium ids (tag `planet-geolocation`).

- Aati and Avouac 2020, *Optimization of Optical Image Geometric Modeling, Application to
  Topography Extraction and Topographic Change Measurements Using PlanetScope and SkySat
  Imagery*, Remote Sensing 12, 3418, doi:10.3390/rs12203418 — library id `b8507bacd2da1bf7`
- Aati et al. 2022a, *Potential and Limitation of PlanetScope Images for 2-D and 3-D Earth
  Surface Monitoring With Example of Applications to Glaciers and Earthquakes*, IEEE TGRS
  60, doi:10.1109/TGRS.2022.3215821 — `dac863ee158e9835`
- Aati et al. 2022b, *A new approach for 2-D and 3-D precise measurements of ground
  deformation from optimized registration and correlation of optical images and ICA-based
  filtering of image geometry artifacts*, Remote Sensing of Environment 277, 113038,
  doi:10.1016/j.rse.2022.113038 — `5f3b405778fb5a87`
- Aati et al. 2026, *Operational Band-to-Band Correction and Attitude Refinement of
  Pelican-2: Dual-Panchromatic Attitude Restitution and Selective Bundle Adjustment with
  Preliminary Application to Earthquake Displacement and DEM Generation*, ISPRS Annals
  XI-1-2026, 45–52, doi:10.5194/isprs-annals-XI-1-2026-45-2026 — `30e09cad7dcd9bed`
- Ames Stereo Pipeline documentation, *SkySat Stereo and Video data*,
  <https://stereopipeline.readthedocs.io/en/latest/examples/skysat.html>
- Bhushan et al. 2021, *Automated digital elevation model (DEM) generation from very-high-
  resolution Planet SkySat triplet stereo and video imagery*, ISPRS Journal of
  Photogrammetry and Remote Sensing 173, doi:10.1016/j.isprsjprs.2020.12.012 — `0f8b75543d8da400`
- d'Angelo and Reinartz 2021, *Digital elevation models from stereo, video and
  multi-view imagery captured by small satellites*, ISPRS Archives XLIII-B2-2021, 77–82,
  doi:10.5194/isprs-archives-XLIII-B2-2021-77-2021 — `735cb45bab8f4889`
- Dial and Grodecki 2002, *IKONOS accuracy without ground control*, ISPRS Archives XXXIV
  part 1, <https://www.isprs.org/proceedings/XXXIV/part1/paper/00042.pdf>
- Feng et al. 2019, *A Block Ramp Errors Correction Method of Planet Subpixel Offset:
  Application to the 2018 Mw 7.5 Palu Earthquake, Indonesia*, IEEE Access 7,
  doi:10.1109/ACCESS.2019.2956198 — `459fdc3620d702c7`
- Fitts et al. 2025, *Using PlanetScope NDVI time series to detect the phenology of
  individual trees in the Sahel*, Remote Sensing of Environment,
  doi:10.1016/j.rse.2025.114650 — `d98cdadd7f56c243`
- Fraser and Hanley 2005, *Bias-compensated RPCs for Sensor Orientation of
  High-resolution Satellite Imagery*, Photogrammetric Engineering & Remote Sensing 71,
  909–915, doi:10.14358/PERS.71.8.909 — `a425ec95d407fe3c`
- Frazier and Hemingway 2021, *A Technical Review of Planet Smallsat Data: Practical
  Considerations for Processing and Using PlanetScope Imagery*, Remote Sensing 13, 3930,
  doi:10.3390/rs13193930 — `0f9e161642c24bc2`
- Ghuffar 2018, *DEM Generation from Multi Satellite PlanetScope Imagery*, Remote Sensing
  10, 1462, doi:10.3390/rs10091462 — `3fd70d5970ac0b01`
- Grodecki and Dial 2003, *Block Adjustment of High-Resolution Satellite Images Described
  by Rational Polynomials*, Photogrammetric Engineering & Remote Sensing 69, 59–68,
  doi:10.14358/PERS.69.1.59 — `27b02fb615bed870`
- Hanley, Yamakawa and Fraser 2002, *Sensor orientation for high-resolution satellite
  imagery*, ISPRS Archives XXXIV part 1,
  <https://www.isprs.org/proceedings/xxxiv/part1/paper/00090.pdf>
- Hu, Tao and Croitoru 2004, *Understanding the rational function model: methods and
  applications*, ISPRS Archives XXXV,
  <https://www.isprs.org/proceedings/XXXV/congress/comm4/papers/423.pdf> — `b5421c83cbc0bbc7`
- Huang et al. 2022, *An evaluation of PlanetScope images for 3D reconstruction and change
  detection – experimental validations with case studies*, GIScience & Remote Sensing 59,
  doi:10.1080/15481603.2022.2060595 — `fbd1f2555c15ce2c`
- Kääb et al. 2017, *Coseismic displacements of the 14 November 2016 Mw 7.8 Kaikoura, New
  Zealand, earthquake using the Planet optical cubesat constellation*, NHESS 17, 627–639,
  doi:10.5194/nhess-17-627-2017 — `ce4ba4496ad7e07c`
- Kääb et al. 2019, *River-ice and water velocities using the Planet optical cubesat
  constellation*, HESS 23, 4233–4247, doi:10.5194/hess-23-4233-2019 — `3e1b2c4d370257d2`
- Marí et al. 2021, *A Generic Bundle Adjustment Methodology for Indirect RPC Model
  Refinement of Satellite Imagery*, Image Processing On Line 11, 344–373,
  doi:10.5201/ipol.2021.352 — `17cbda85c81a7ae6`
- Mueting and Bookhagen 2024, *Tracking slow-moving landslides with PlanetScope data: new
  perspectives on the satellite's perspective*, Earth Surface Dynamics 12, 1121–1143,
  doi:10.5194/esurf-12-1121-2024 — `121e9860ad8b16f3`
- Noh and Howat 2023, *Analysis of PlanetScope Dove Digital Surface Model Accuracy Using
  Geometrically Simulated Images*, Remote Sensing 15, 3496, doi:10.3390/rs15143496 —
  `5844c64f88477009`
- Planet, *Analysis-Ready PlanetScope technical specification*,
  <https://docs.planet.com/data/imagery/arps/techspec/>
- Saunier 2020, *Technical Note on Quality Assessment for PlanetScope (DOVE)*, ESA EDAP,
  EDAP-REP-007 v1.2,
  <https://earth.esa.int/eogateway/documents/20142/1305226/EDAP-REP-007-TN-on-Quality-Assessment-for-PlanetScope-DOVE-v1.2.pdf>
- Scheffler et al. 2017, *AROSICS: An Automated and Robust Open-Source Image
  Co-Registration Software for Multi-Sensor Satellite Data*, Remote Sensing 9, 676,
  doi:10.3390/rs9070676 — `232aca1025303b16`
- Semple, Tan and Lin 2023, *SuperDove Geometric Quality Assessment Summary*, NASA CSDA
  Program, issue 1.0, 2023-11-13,
  <https://www.earthdata.nasa.gov/s3fs-public/2024-05/NASA-PlanetSuperDoveGeometricAssessment-04092024%20Report.pdf>
- Planet 2026, *PlanetScope Product Specifications*, June 2026,
  <https://assets.planet.com/docs/Planet_PSScene_Imagery_Product_Spec_letter_screen.pdf>
- Planet, *Orders API tools: Coregister*,
  <https://docs.planet.com/develop/apis/orders/tools/#coregister>
- Planet Community 2025, *Slight spatial misalignment in PlanetScope/RapidEye imagery*,
  <https://community.planet.com/planetscope-76/slight-spatial-misalignment-in-planetscope-rapideye-imagery-6172>
- Planet Community 2024, *Improve co-registration tool in APIs for higher average
  positional accuracy*,
  <https://community.planet.com/ideas/improve-co-registration-tool-in-apis-for-higher-average-positional-accuracy-5860>
- Peressutti 2023, *How to Co-Register Temporal Stacks of Satellite Images*, Sentinel Hub
  blog, <https://medium.com/sentinel-hub/how-to-co-register-temporal-stacks-of-satellite-images-5167713b3e0b>
