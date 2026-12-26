# Observability of canopy events at any site

How likely is Planet to see an event of a given length and date at least *n* times, at a place
where we have no Planet images? The model takes geostationary cloud data and Planet's catalog and
answers for an average year. Status 2026-12-24: tested at
BCI and 15 other sites, each predicted from a fit to the others (see the results below).

It is a candidate to replace the table of crown views behind Fig. 4 (`plot_ocm_observability.py`),
which exists only for BCI.

## Steps

| Script | Does | Output in `/Volumes/Earth03/flower/observability_model/` |
|---|---|---|
| `scripts/planet_catalog.py` (`flower` env) | lists every catalog scene, no filters | `catalog/<site>.csv` |
| `scripts/fetch_nsrdb.py` | cloud type and sunlight, 08:30-12:30 local | `nsrdb/<site>.npz` |
| `scripts/fetch_ceres.py` | CERES cloud amount and sunlight | `ceres/<site>.csv` |
| `scripts/site_observability.py calibrate` | fits weather to clear crown views at BCI | `calibration.json` |
| `scripts/site_observability.py validate` | compares with crown views at BCI | `bci_validation.csv` |
| `scripts/site_observability.py curves` | all sites, every day of year | `site_curves.csv` |
| `scripts/site_observability.py predict` | one event | printed |
| `scripts/fetch_site_planet.py` (`flower` env) | orders the scenes of every site for water years 2024-2026, makes their cloud masks and deletes the images | `validation/` |
| `scripts/site_clear_fraction.py` (`flower` env) | clear share of each masked scene, by the same rule as at BCI | `validation/clear_fraction.csv` |
| `scripts/site_observability.py sites`, `plot` | compares the model with those shares | `validation/test_*.csv`, `test_season.png` |
| `scripts/site_observability.py cross-validate` | predicts each site from a fit to the others | `validation/cross_validation.csv` |
| `scripts/site_observability.py ablate` | leaves out a weather term | `validation/ablation.csv` |
| `scripts/site_observability.py reliability` | calibration of the held-out predictions | `validation/reliability*.png`, `.csv` |
| `scripts/observability_model.py check` | Monte Carlo test of the probabilities | printed |

Sites are 9 x 9 km boxes, the same size everywhere, in `config/observability_sites.yml`: BCI and the
other Gigante sites (Reserva Ducke and Fazenda Vera Cruz in Brazil, Dja in Cameroon, Danum Valley in
Malaysia), plus Lope in Gabon. Except for BCI they are areas in or around each reserve, not the
project's own plots.

Ten more were added on 2026-12-24 to widen the range of cloud climates for the leave-one-site-out
test. They were picked from 38 research sites by their late-morning CERES cloud and clearness index
(2018-2025) and location: Kirindy (Madagascar) and Chamela (Mexico), clear dry forests; Huai Kha Khaeng
(Thailand), Mudumalai (India) and Ngel Nyaki (Nigeria), strong seasons; Luki and Yangambi (DR Congo),
candidate landscapes of NASA's PANGEA campaign; Yasuni (Ecuador), very cloudy; Wanang (Papua New
Guinea); and Robson Creek (Australia). Luquillo (Puerto Rico) was left out because its CERES cell is
mostly ocean. Boxes were checked against ESA WorldCover (2021): Chamela was moved 8 km inland of the
station, whose box is 75% ocean, and Ngel Nyaki and Yangambi were moved 4 km toward forest. All
16 sites were masked and measured by 2026-12-24.

Predictions for the ten were saved before any of their images arrived, in
`config/observability_site_orders/predictions_2026-12-24.csv` (chance that a pass is clear by day of
year, from NSRDB and CERES, with the BCI fit and with a fit to historical averages at all six measured
sites). They range from 0.12 at Luki to 0.67 at Kirindy (NSRDB, six-site fit).

**Six more sites, ordered 2026-12-24 (3,661 scenes, not yet masked; no results below include them).**
Luquillo (Puerto Rico), Daintree (Australia), Palanan (Philippines), Linhares (Brazil), Korup
(Cameroon) and Xishuangbanna (China). The first four are there mainly to find out why Robson Creek is
predicted too clear: Daintree is in the same region, and the others are coastal, trade-wind or mountain
forests. NSRDB covers Luquillo and Linhares through 2025, so cloudier test years can be told apart from
a fault of the place. Three boxes were moved 4-5 km toward forest (Daintree, Palanan, Linhares); tree
cover is now 0.87-1.00 (ESA WorldCover, 2021). Luquillo had been left out because of its CERES cell,
which no longer matters. Their predictions were saved before any image was downloaded, in
`config/observability_site_orders/predictions_2026-12-24_six_more.csv` (NSRDB clearness only; mean over
the year with the 16-site fit): Korup 0.11, Palanan 0.24, Xishuangbanna 0.32, Daintree 0.34, Linhares
0.40, Luquillo 0.42.

## Model

1. **Chance of a clear view in one pass.** Logistic regression on the box's NSRDB clearness index
   (sunlight at the ground over sunlight at the top of the atmosphere) at that moment, the only
   predictor since 2026-12-24 (see "Form of the clear-view model"). Applied to every morning on record, then averaged by day of year over all years
   (15-day running mean): only this historical average is used to predict, since the weather of future
   years is unknown. The target is the share of BCI crowns with all of their pixels clear in
   OmniCloudMask. Catalog scenes we do not hold get the mean of archive scenes with a similar
   `cloud_cover`, since dropping them would bias the fit toward clear sky.
2. **Passes per day.** Chance of at least one pass by day of year (yearly and half-yearly cycle) from
   the full catalog since July 2023, when cloudy scenes stopped being left out (`data_sources.md`).
   Passes count separately if at least an hour apart. No site had two such passes in a day in
   2024-2025, so passes are now yes or no; the model still allows more.
3. **Clear views per day.** Given *k* passes, beta-binomial with correlation 0.36 between passes on
   the same day (40 dates at BCI, so uncertain). With one pass this is a Bernoulli trial.
4. **Views per event.** The exact distribution of the sum over the event's days, which are treated as
   independent. Weather years need not match Planet's.

## Tests

- **Probabilities:** 161 comparisons with Monte Carlo (100,000 events each) differ by at most 0.004,
  as expected from chance.
- **Weather to clear views,** each year predicted from the others: monthly means correlate at
  0.99 with a typical error of 0.03.
- **Form of the model:** fitted to Planet data alone and tested on years left out, it predicts crown
  views slightly better than the BCI table does (RMSE 0.34 against 0.37 for one view in 7 days).
- **Whole chain at BCI,** against crown views from July 2023 to December 2025, mean over the year:

| Event | Views | Actual | Model |
|---|---|---|---|
| 7 days | 1+ | 0.67 | 0.72 |
| 7 days | 3+ | 0.18 | 0.17 |
| 14 days | 1+ | 0.85 | 0.90 |
| 14 days | 3+ | 0.45 | 0.48 |
| 28 days | 1+ | 0.94 | 0.98 |
| 28 days | 3+ | 0.76 | 0.81 |

  By day of year the typical difference is 0.05-0.10, partly because the actual values rest on 2.5
  years. This is not independent of the fit, which used the same scenes.
- **Independent days:** real weather comes in spells. Placing events on real past dates instead
  (`nsrdb_sequence` in `bci_validation.csv`; a check, not used to predict) lowers the chance of one
  view by up to 0.02 at BCI and 0.03 at the other sites.

## Planet images at the other sites

Every scene of three water years (2023-10-01 to 2026-09-30) that covers at least 90% of a site's box,
cloudy and preview scenes included: 9,019 in all, 443 to 697 per site. BCI is included so that it is
measured exactly as the other sites are.

    export KMP_DUPLICATE_LIB_OK=TRUE
    python scripts/fetch_site_planet.py process   # start, or go on after a stop
    python scripts/fetch_site_planet.py status
    python scripts/fetch_site_planet.py pause

It can be stopped at any point and started again. Images are deleted once masked; only the masks
stay. Images wait for their mask on the internal disk (`~/.cache/observability_site_images`, about 2 GB),
because passing them through the external hard drive took most of the time.

To keep the images (about 720 GB), `fetch_site_planet.py images --dest DIR` downloads them
from the same orders and makes no masks. It needs only `selection.csv` and `orders.json` from
`validation/` (copies in `config/observability_site_orders/`), so it can run on another machine,
and it can be stopped and repeated too. For gattaca2, see
[handoff_site_images_gattaca2.md](handoff_site_images_gattaca2.md).

### Form of the clear-view model

Decided 2026-12-24: NSRDB only, clearness index only, at BCI too. Each site was predicted from a fit to
the other 15 (`ablate`); means over the 15 sites other than BCI:

| Weather | Terms | Error of the site mean | Monthly error |
|---|---|---|---|
| NSRDB | clearness + cloud share | 0.045 | 0.087 |
| NSRDB | **clearness only (in use)** | 0.040 | 0.085 |
| NSRDB | cloud share only | 0.051 | 0.090 |
| CERES | clearness + cloud amount | 0.039 | 0.080 |
| CERES | clearness only | 0.038 | 0.091 |
| CERES | cloud amount only | 0.038 | 0.079 |

With NSRDB the monthly differences from clearness only are not significant (sign-flip p = 0.46 and
0.65). The tests of other forms below were interim, with nine or ten sites, and were not repeated.

Curves inside the logistic function were tried in the same way, over the first eight sites other than BCI.
A quadratic or a bend changed the monthly error by less than 0.001 (0.077). Replacing the clearness
index with a clear-sky index (sunlight over what a clear sky would give at that sun height, Haurwitz
formula), with no curve, gave 0.076, and lowered Kirindy, where the winter sun is low, from 0.121 to
0.105. Matching single scenes to their weather at the four sites where NSRDB overlaps the images, the
monthly error was 0.076 for clearness, 0.071 with a quadratic, and 0.070 for the clear-sky index with
no curve. A logit of the index was rejected because it needs an arbitrary upper limit for the index.

**Clear-sky index from NSRDB's own clear-sky sunlight: tested and not used.** With ten sites (Luki
added), over the nine other than BCI:

| Predictor | Error of the yearly mean | Monthly error |
|---|---|---|
| clearness index (in use) | 0.023 | 0.075 |
| clear-sky index, NSRDB | 0.054 | 0.100 |
| clear-sky index, Haurwitz formula | 0.021 | 0.073 |

NSRDB's version is worse at seven of the nine sites (sign-flip p = 0.04). Whenever NSRDB sees no cloud
the index is exactly 1, but Planet then finds 0.70 of the box clear at BCI and Ducke, 0.89 at Chamela
and 0.96 at Vera Cruz. The clearness index still varies in those scenes (clear share 0.72 in the lowest
quarter, 0.98 in the highest), probably because it also falls with humidity and haze. The Haurwitz
version, which corrects only for the height of the sun, helps at Kirindy (0.105 against 0.124) but not
reliably elsewhere (better at five of nine, p = 0.64). The model stays a straight line in the
clearness index.

### Pass times and weather hours

Planet passes at 10:18-10:45 solar time (site medians, July 2023 on), but between 9:54 (Vera Cruz) and
11:47 (Chamela) by the clock, because sites sit differently in their time zones. Each site uses the
weather at its own middle 90% of pass times (in tests, those of each test year; see below). Until 2026-12-24 the NSRDB files stopped at 11:30, which
missed 72% of Chamela's passes, 12% at Huai Kha Khaeng, 8% at Mudumalai and 5% or less elsewhere. They
now run to 12:30, and the code stops if the weather does not cover the pass times. With twelve sites
this changed little: Chamela's predicted clear share went from 0.622 to 0.632 (0.594 measured) and its
monthly error from 0.062 to 0.067; no other site's prediction moved by more than 0.003. Earlier
results on this page used the shorter hours. 

**Pass times of each test year (since 2026-12-24).** Passes are getting later: at every site the median
moved 37-65 minutes between water years 2024 and 2026 (BCI 10:18, 11:05 and 11:18). All tests and fits
to several sites therefore give each scene the long-term average weather at the pass times of its own
water year. The weather itself is still the average over all NSRDB years, never that year's. With 16
sites this made no real difference (15 sites other than BCI, each predicted from the others):

| Weather window | Error of the site mean | Monthly error | Error, one view in 14 days |
|---|---|---|---|
| one per site, all passes since July 2023 | 0.0398 | 0.0850 | 0.0661 |
| one per site and water year | 0.0402 | 0.0850 | 0.0670 |

None of the differences is significant (sign-flip p of 0.49 or more). `predict` and `curves`, which are not tied to a
year, still use all passes since July 2023. The result tables below were made with one window per site;
with yearly windows no site's predicted mean moves by more than 0.006. The predictions saved before the
images arrived also used one window and are left as they were.

### Calibration

`site_observability.py reliability` pools everything given a similar chance and compares it with how
often it happened, with each site predicted from a fit to the others (three water years). The outcome
is a clear share of the box, not yes or no. Its mean is still the chance that a random place in the box
is clear, so it should equal the prediction however the clear part is spread among scenes. Places in
one scene share clouds and scenes share weather, so error bars resample whole months of each site.

| Chance of | Predicted, mean | Measured, mean | Mean gap over bins | Slope (ideal 1) |
|---|---|---|---|---|
| a clear view in one pass | 0.337 | 0.325 | 0.030 | 1.11 (0.94-1.24) |
| 1+ views in 14 days | 0.770 | 0.717 | 0.057 | 0.75 (0.59-0.91) |
| 3+ views in 14 days | 0.348 | 0.319 | 0.041 | 0.87 (0.77-1.01) |

The slope is that of measured on predicted log odds, with 95% ranges from resampling sites: above 1,
predictions are too timid; below 1, too extreme. Single passes are well calibrated, apart from being
too low where the sky is clearest (0.84 predicted, 0.91 measured). One view in 14 days is too
confident: 0.85 predicted, 0.76 measured. Pooling can hide errors of opposite sign at different sites.

BCI alone, fitted on the other 15 sites (`reliability --site bci`): the means are close (one pass 0.265
predicted, 0.287 measured; 1+ views in 14 days 0.751 and 0.816; 3+ views 0.287 and 0.309), but the
seasons are too strong (slopes 0.61, 0.63 and 0.64): February 0.48 predicted, 0.36 measured; July 0.09 predicted, 0.17 measured; August 0.12 predicted, 0.25 measured.

Figure `validation/reliability.png`: Measured share against predicted chance of a clear view in one
Planet pass (left), of at least one clear view in 14 days (middle) and of at least three (right), at
sites left out of the fit. Blue points are means over all sites within predicted-chance bins 0.1 wide,
with 95% ranges from resampling months within sites; gray points are the same means for single sites
(at least 20 scenes or dates); the gray line marks perfect calibration. Measured shares are the
fraction of a 9 km box that was clear, or that had the views, in Planet cloud masks from October 2023
to September 2026; predictions use NSRDB averages by day of year.

### Year-to-year variation (tried, not used)

Tested 2026-12-24 with ten sites and left out of the model for now. Each season of each year gets its
own clear chance, drawn from a Beta distribution around the long-term mean with variance
rho x mean x (1 - mean); clear views are then counted given that chance.

- **Size:** rho, the correlation between two days of the same season and year, is 0.022 within a month
  and 0.043 within 14 days from 5-18 years of NSRDB (mean over sites, pooled fit). Three years of
  Planet masks give 0.035 (standard error 0.010) and 0.058 (0.021), so the two agree.
- **Monthly errors at the nine sites other than BCI,** each predicted from the others (actual 0.078
  over all site-months):

| Uncertainty included | Expected error | Months in 80% range | Months in 95% range |
|---|---|---|---|
| sampling | 0.043 | 48% | 73% |
| + year-to-year, and the few NSRDB years | 0.061 | 67% | 87% |
| + lasting model error (rho 0.013, fitted on the other sites) | 0.077 | 79% | 93% |

  With sites resampled, the 95% figure ranges from 85% to 98%.
- **One view in 14 days:** the mean error falls from 0.064 to 0.045, but the cloudiest sites stay too
  high (Luki 0.50 against 0.39 measured, Dja 0.57 against 0.44).
- **To redo it:** the sampling term must allow for partly clear boxes, whose clear share varies about
  half as much as a clear-or-cloudy outcome would. The test scripts were not kept in the repository.

### Results (16 sites, three water years)

**Leave one site out** (`cross-validate`): each site predicted from a fit to historical NSRDB averages
at the other 15, sites weighted equally. Clear share of a pass, typical error of a month, sampling
error of a month (what three years of scenes give by chance), correlation over months, and chance of
one view in 14 days (measured / predicted):

| Site | Measured | Predicted | Predicted, BCI fit | Monthly error | Sampling error | Monthly r | One view in 14 days |
|---|---|---|---|---|---|---|---|
| Luki | 0.08 | 0.12 | 0.15 | 0.050 | 0.026 | 0.80 | 0.39 / 0.51 |
| Dja | 0.12 | 0.16 | 0.18 | 0.070 | 0.045 | 0.74 | 0.44 / 0.59 |
| Lope | 0.13 | 0.15 | 0.18 | 0.045 | 0.036 | 0.76 | 0.46 / 0.52 |
| Yasuni | 0.14 | 0.17 | 0.18 | 0.047 | 0.041 | 0.92 | 0.59 / 0.68 |
| Danum | 0.22 | 0.23 | 0.27 | 0.071 | 0.050 | 0.50 | 0.69 / 0.73 |
| Yangambi | 0.24 | 0.23 | 0.26 | 0.069 | 0.053 | 0.02 | 0.73 / 0.73 |
| Wanang | 0.25 | 0.31 | 0.32 | 0.101 | 0.062 | 0.76 | 0.72 / 0.79 |
| Robson Creek | 0.27 | 0.45 | 0.40 | 0.190 | 0.067 | 0.85 | 0.76 / 0.95 |
| Ducke | 0.27 | 0.29 | 0.29 | 0.065 | 0.052 | 0.93 | 0.79 / 0.85 |
| BCI | 0.29 | 0.26 | 0.28 | 0.063 | 0.051 | 0.91 | 0.82 / 0.75 |
| Huai Kha Khaeng | 0.37 | 0.35 | 0.34 | 0.094 | 0.047 | 0.95 | 0.71 / 0.78 |
| Ngel Nyaki | 0.41 | 0.37 | 0.37 | 0.084 | 0.056 | 0.98 | 0.72 / 0.77 |
| Mudumalai | 0.43 | 0.40 | 0.39 | 0.090 | 0.058 | 0.95 | 0.78 / 0.74 |
| Vera Cruz | 0.58 | 0.52 | 0.47 | 0.104 | 0.051 | 0.98 | 0.96 / 0.97 |
| Chamela | 0.59 | 0.61 | 0.54 | 0.057 | 0.057 | 0.97 | 0.96 / 0.97 |
| Kirindy | 0.67 | 0.64 | 0.56 | 0.136 | 0.061 | 0.92 | 0.94 / 0.98 |

Mean over the 15 sites other than BCI. The error of the site mean is the size of the gap between
measured and predicted averages over all scenes of a site, so seasonal errors can cancel in it:

| Fit | Error of the site mean | Monthly error | Error, one view in 14 days |
|---|---|---|---|
| BCI only | 0.059 | 0.103 | 0.097 |
| BCI, level refitted | 0.064 | 0.106 | 0.101 |
| **all other sites** | 0.040 | 0.085 | 0.066 |
| none (mean of other sites) | 0.162 | 0.240 | 0.197 |

- **Fitting on many sites beats fitting on BCI alone:** better at 14 of 15 sites for the site mean
  (sign-flip p = 0.013), 12 for the monthly error (p = 0.03) and 11 for one view in 14 days (p = 0.002).
- **Robson Creek is the one clear failure:** 0.27 measured, 0.45 predicted. Without it the means are
  0.030, 0.078 and 0.057. Our masks are not unusual there compared with Planet's `cloud_cover`. CERES
  shows more cloud in the test years than in 2016-2020, the years NSRDB covers (0.58 against 0.53),
  which could explain about half; the rest is unexplained. The next largest bias is at Wanang (+0.06),
  also in the Australia-New Guinea region. It is not a matter of hemisphere: the other southern sites
  have no common bias.
- **Not smaller cloud patches** (`site_cloud_patches.py`, all 12,680 masks of the 22 sites, on
  gattaca2, 2026-12-25). In partly cloudy scenes (0.2-0.8 of the box under cloud or shadow), Robson
  Creek has 0.70 patches per km2 (median), against 0.51-1.08 at the other sites and 1.08 at BCI. 0.003 of
  its cloud area is in patches under 0.01 km2 (0.002-0.005 elsewhere), and 0.13 of its clear pixels are
  within 30 m of cloud (0.09-0.18). Seen 9 m blocks are 0.972 of the class-0 pixels (0.961-0.981), so
  the one-pixel margin round clouds costs no more there than elsewhere. What sets Robson Creek apart is
  how often a scene is all cloud: 0.48 of scenes are more than 95% obscured, against 0.27-0.40 at the
  sites predicted about as clear (Huai Kha Khaeng, Ngel Nyaki, Mudumalai, Linhares and Luquillo,
  0.35-0.42) and as often as at the cloudier Ducke (0.46) and Yangambi (0.48). So the miss is in how
  often the whole box is overcast, which the clearness index does not catch there, not in the size of
  the clouds.
- **Overcast when the sunlight says partly clear** (`site_clear_given_weather.py`, 2026-12-26). NSRDB
  ends in 2020 over Australia, so each of the 12,680 test scenes was matched to the CERES hour that
  holds it (clearness index = surface over top-of-atmosphere sunlight, about 110 km). At the same
  clearness, Robson Creek is overcast more often and less clear than the other sites pooled: at
  0.45-0.55, 0.77 of its scenes are more than 95% obscured against 0.62, and 0.04 of its blocks are
  seen against 0.11; at 0.55-0.65, 0.39 against 0.28 and 0.17 against 0.30. It ranks second-lowest of
  22 sites in both bins. Over all its scenes it is 0.27 clear against 0.34 for other sites at the same
  CERES clearness, a gap of -0.08. So part of the miss is the step from sunlight to clear views, as
  suspected. That is about 0.08 of the 0.18 miss; the cloudier test years (CERES cloud 0.58 against
  0.53 in 2016-2020, above) could account for most of the rest. Robson Creek is not alone: Luquillo (-0.23), Daintree (-0.20) and Palanan
  (-0.08) are larger or as large, while Vera Cruz (+0.15), Mudumalai (+0.13) and Kirindy (+0.11) are
  clearer than their sunlight. Three of the four with the largest negative gaps are on mountain or
  coastal slopes facing the trade winds (Luquillo, Daintree, Robson Creek), where low cloud over the
  hills may fill a 9 km box but not a 110 km CERES cell. Not tested with finer weather data.
- **Seasons are too flat at the clearest sites** (Kirindy and Vera Cruz stay near 0.8 when 0.9 or more
  of passes are clear), and one view in 14 days is overpredicted at the cloudiest (Luki, Dja, Yasuni).
- The fitted weight of the clearness index stays between 31 and 38 whichever site is left out. It is
  fitted to averages, not single scenes, so it should only be applied to averages.
- Results for the first six sites with the earlier model (cloud share as well, and CERES) are in the
  git history of this page (commit 9483e8a).

Figure `validation/test_season.png`: Chance that a Planet pass over a 9 km box is clear at each of the
16 sites, as measured (black, monthly mean share of 9 m blocks clear in Planet cloud masks, with
standard errors) and as predicted by day of year from NSRDB with the model fitted at all other sites
(dark blue) and at BCI alone (light blue). Predictions are averages over the NSRDB years (2018-2025 in
the Americas, 2005-2022 in Africa, 2016-2020 in Asia and Australia), smoothed with a 15-day running
mean; masks cover October 2023 to September 2026, and n is the number of scenes.

**Where the error comes from.** With the measured monthly clear share put in, the model gives the
chance of one view in 14 days within 0.04 at each of the first six sites, so passes and independent days are not the
problem; the step from weather to clear views is. In the 2024-2025 scenes, a clearness index of
0.7-0.8 meant a clear share of 0.64 at BCI, 0.68 at Ducke and 0.91 at Vera Cruz (NSRDB), so Vera Cruz
is the odd one out, not BCI. NSRDB overlaps the images only at the GOES sites.

**Are the masks right?** Checked by eye on 2026-12-24 for 30 scenes, mostly ones where OmniCloudMask and
Planet's `cloud_cover` disagree. At Robson Creek (16 scenes) the masks follow the visible cloud and haze,
and Planet's estimate misses haze. One real error: two fully overcast, solid-white scenes (Yangambi and
Ngel Nyaki) were labeled entirely clear. Of 2,592 scenes with `cloud_cover` of at least 0.9, three came
out more than 0.2 clear; setting them to cloudy would change a site mean by at most 0.003. Not corrected.
Thin cloud counts as not clear; it covers 0.03 of the area at Robson Creek and 0.14 at Yangambi. The masks
look slightly generous between small clouds, which has not been measured.

**Crowns or pixels?** A crown counts as seen if all of its pixels are clear (90% until 2026-12-24;
the 3 x 3 blocks used at every site always needed all nine). Over 1,861 archive scenes and 2,278
crowns, the mean share of crowns seen is 0.381, against 0.382 with the 90% rule and 0.386 for the share
of clear pixels in the same crowns. The gap to pixels grows with size but stays small: 0.373 against
0.386 for crowns of 300-500 m2, and 0.364 against 0.382 above 500 m2 (65 crowns, up to 1,866 m2). Cloud
edges are already widened by one pixel. Square patches in 296 BCI scenes give 0.274 for one pixel,
0.271 at 9 m, 0.262 at 30 m, 0.234 at 100 m and 0.084 at 1 km, so size matters for plots, not crowns.

**Does BCI's different processing matter?** Little on average. In the 312 scenes that have both, the
crowns are clear 0.35 of the time, the 50 ha plot in the new masks 0.37 and the whole 9 km box 0.38
(standard errors of the differences from the crowns 0.010 and 0.016). The share for the plot follows
the crowns scene by scene (r = 0.88) better than the box does (0.72), so most of the disagreement in a
single scene is the larger area. The 138 other scenes that the calibration filled in from
`cloud_cover` were given 0.055 but measure 0.024, a small error in the opposite direction.

**Fewer passes since July 2025 at Dja, Lope and Danum.** Counting every catalog scene over the box
center, previews included and with no filter on quality or cloud, July 2025-June 2026 has 0.48, 0.50
and 0.57 times as many as the year before, on about half as many days. Preview scenes fell too (0.61-0.62
times), as did scenes at least 90% cloudy (0.55-0.60) and, by as much or more, scenes under 20% cloudy
(0.11, 0.33 and 0.61). Leaving out cloudy scenes would have kept the clear ones and lowered the mean
cloud cover, which instead rose at Dja (0.71 to 0.82) and Lope (0.70 to 0.76) and stayed at 0.56 at
Danum. So the catalog has fewer images there for a reason other than cloud; Planet has not confirmed
why. At BCI, Ducke and Vera
Cruz the ratio is 1.02-1.10. `pass_chance` averages July
2023 to November 2026, so `predict` and `curves` overstate current viewing chances at those three
sites; the tests above use the same period for passes and views and are not affected in this way.

The drop is regional. Catalog counts at 39 land points (all PSScene items touching each point; ratio
of July 2025-June 2026 to the year before) are 0.90-1.21 at all 11 points in the Americas, 1.01-1.25
in Europe, Turkey, the Middle East and eastern China, and 0.89-1.00 in Thailand, Vietnam and Sumatra,
but 0.42-0.79 at all 11 in Africa, 0.59 in central Borneo, 0.58 in Papua New Guinea, 0.71 in India and
0.50 in Kazakhstan. The same satellites are involved: 98-100% of those that imaged Dja, Lope or Danum
that year also imaged BCI, Ducke or Vera Cruz. Orbits and cloud cannot produce such a pattern, so it
is probably a choice of where to image. Planet's support page on solar activity says that orbital
drift can reduce the power for imaging, but we found no Planet statement on regional changes. For a
tropics-wide map, pass rates must therefore be taken place by place and for a stated period.

**Does the drop affect the fit?** The fitted quantity is P(clear view | image acquired), from historical
averages of the weather by season, so the number of images cancels out as long as acquisition does not
depend on cloud. Checked with CERES (model chance of clear sky on days with an image minus days
without, within the same month): from July to December 2025 (where our CERES data end) no site differs
(-0.017 to 0.006, all p >= 0.30). From October 2023 to June 2025, Dja does (0.055, p < 0.01), which
raises its average by only about 0.01 because 77% of days had an image; the others are -0.005 to
0.035 (p >= 0.07). Clear shares given the CERES weather of the moment did not change detectably at
any site either. Two things are not controlled for: the chance of at least n views needs the pass
rate, which is a separate input, and median pass time moved about 25 minutes later, which matters
where cloud builds up through the morning.

Open question for Planet support (on hold): did collection priorities change around July 2025 for
Africa, Borneo and New Guinea, and will coverage return?

**More years.** The catalog keeps cloudy scenes only from about July 2023. Scenes from 2020 to mid-2023
lack many cloudy ones and would bias the fit toward clear sky.

`calibration.json` and `predict` still use the BCI fit.

## Coverage for wall-to-wall maps

`scripts/nsrdb_coverage.py` (`fetch` in the base env, `plot` in `flower`) reads the pixel coordinates
of every NSRDB product. NSRDB covers all land between 30S and 30N, so CERES is not needed there. From
75S to 75N only Antarctica and a wedge of central Siberia (about 80-103E, 52-60N) need CERES, 4% of
the land. At 60 sampled places in each product, all late-morning cloud values were usable.

| Finest source | Pixel | Step | Years | Land, 30S-30N | Land, 75S-75N |
|---|---|---|---|---|---|
| GOES | 2 km | 10 min | 2018-2025 | 27.3% | 25.1% |
| Himawari-8 | 2 km | 10 min | 2016-2020 | 23.6% | 22.0% |
| Meteosat | 4 km | 15 min | 2005-2022 | 47.3% | 31.4% |
| Meteosat Indian Ocean | 4 km | 15 min | 2017-2019 | 1.8% | 6.0% |
| Polar orbiters | 2 km | 60 min | 2002-2025 | 0 | 11.3% |
| CERES | 1 degree | 60 min | 2001 on | 0.0% | 4.1% |

Figures: `figs/20270105_updates/solar_coverage_tropics` and `solar_coverage_75S_75N`. Caption: Finest
source of cloud and sunlight data for each 0.1 degree cell of land, among NSRDB's GOES (blue),
Himawari-8 (orange), Meteosat (green), Meteosat Indian Ocean (dark red) and polar-orbiter (purple)
products and CERES SYN1deg (dark gray, shown only where NSRDB has no pixels). The legend gives the
typical pixel spacing within the map, the time step and the years on record. Where two products have
the same pixel size, the one with more years is shown. White circles are the six sites with Planet
cloud masks. Ocean is left white, although CERES covers it.

## Limits

- The calibration comes from one site and does not hold fully elsewhere; fitting on several sites
  helps somewhat.
- It runs slightly high for the chance of a single view, by 0.04-0.05 for events of 7 to 28 days.
- NSRDB is a different product in each region: GOES (2 km, 10 min, 2018-2025), Himawari-8 (2 km,
  10 min, 2016-2020) and Meteosat (4 km, 15 min, 2005-2022). CERES is 1 degree (about 110 km), hourly,
  2001 on, and with the BCI fit gives higher chances of clear sky than NSRDB at every site.
- It says whether the crown can be seen, not whether the event would be detected.
