# Observability of canopy events at any site

How likely is Planet to see an event of a given length and date at least *n* times, at a place
where we have no Planet images? The model takes geostationary cloud data and Planet's catalog and
answers for an average year. Status 2026-12-25: tested at
BCI and 21 other sites, each predicted from a fit to the others (see the results below).

It is a candidate to replace the table of crown views behind Fig. 4 (`plot_ocm_observability.py`),
which exists only for BCI.

## Steps

| Script | Does | Output in `/Volumes/Earth03/flower/observability_model/` |
|---|---|---|
| `scripts/planet_catalog.py` (`flower` env) | lists every catalog scene, no filters | `catalog/<site>.csv` |
| `scripts/fetch_nsrdb.py` | cloud type and sunlight, 08:30-12:30 local, whole 4 km cells | `nsrdb_4km/<site>.npz` |
| `scripts/fetch_ceres.py` | CERES cloud amount and sunlight | `ceres/<site>.csv` |
| `scripts/site_observability.py calibrate` | fits weather to clear crown views at BCI | `calibration.json` |
| `scripts/site_observability.py fit` | fits the model in use at all 22 sites (needs the cloud masks) | `calibration.json` |
| `scripts/site_observability.py validate` | compares with crown views at BCI | `bci_validation.csv` |
| `scripts/site_observability.py curves` | all sites, every day of year | `site_curves.csv` |
| `scripts/site_observability.py predict` | one event | printed |
| `scripts/fetch_site_planet.py` (`flower` env) | orders the scenes of every site for water years 2024-2026, makes their cloud masks and deletes the images | `validation/` |
| `scripts/site_clear_fraction.py` (`flower` env) | clear share of each masked scene, by the same rule as at BCI | `validation/clear_fraction.csv` |
| `scripts/site_observability.py sites`, `plot` | compares the model with those shares | `validation/test_*.csv`, `test_season.png` |
| `scripts/site_observability.py cross-validate` | predicts each site from a fit to the others | `validation/cross_validation.csv` |
| `scripts/site_observability.py plot-fits` | the fit to BCI alone against the fit to all sites | `validation/compare_fits.png` |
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
16 sites were masked and measured by 2026-12-24, and six more were then added (below).

Predictions for the ten were saved before any of their images arrived, in
`config/observability_site_orders/predictions_2026-12-24.csv` (chance that a pass is clear by day of
year, from NSRDB and CERES, with the BCI fit and with a fit to historical averages at all six measured
sites). They range from 0.12 at Luki to 0.67 at Kirindy (NSRDB, six-site fit).

**Six more sites, ordered 2026-12-24 (3,661 scenes, masked the same day).**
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

1. **Chance of a clear view in one pass.** We put all the weather data on the same 4 km grid. For each
   cell we use the average clearness and how much it varies while Planet is likely to pass over.
   - *Clearness index:* sunlight at the ground over sunlight at the top of the atmosphere (NSRDB), at
     each time step, averaged over the cells of the box.
   - *Variance:* that of the clearness index over one day's usual pass times (the middle 90%, about 1-1.5 h),
     within each cell, then averaged over cells. It is high under small, scattered clouds, which take
     little sunlight from a cell but hide much of the forest.
   - *Grid:* Meteosat's, 0.04 degrees. The 2 km cells of GOES and Himawari-8 fit it exactly, four to a
     cell, so nothing is interpolated. Every cell with its center in the box is used, 4-6 per site.

   Both go into a logistic regression, chance = logistic(-13.08 + 20.23 x clearness - 7.41 x 100 x variance),
   in use since 2026-12-25. It is applied to every morning on record, then averaged by day of year over
   all years (15-day running mean): only this historical average is used to predict, since the weather of
   future years is unknown. It is fitted to the clear shares of the 9 km boxes in Planet's cloud masks at all
   22 sites, weighted equally (`fit`). A fit to BCI crowns alone is kept for comparison (`calibrate`): the
   share of crowns with all of their pixels clear in OmniCloudMask, scene by scene, with weather of the
   moment and the variance of that morning. Catalog scenes we do not hold get the mean of archive scenes
   with a similar `cloud_cover`, since dropping them would bias the fit toward clear sky.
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
- **Weather to clear views** (BCI fit), each year predicted from the others: monthly means correlate at
  0.99 with a typical error of 0.03.
- **Form of the model:** fitted to Planet data alone and tested on years left out, it predicts crown
  views slightly better than the BCI table does (RMSE 0.34 against 0.37 for one view in 7 days).
- **Whole chain at BCI,** against crown views from July 2023 to December 2025, mean over the year:

| Event | Views | Actual | Model in use (all sites) | BCI fit |
|---|---|---|---|---|
| 7 days | 1+ | 0.67 | 0.60 | 0.73 |
| 7 days | 3+ | 0.18 | 0.11 | 0.17 |
| 14 days | 1+ | 0.85 | 0.79 | 0.90 |
| 14 days | 3+ | 0.45 | 0.34 | 0.48 |
| 28 days | 1+ | 0.94 | 0.93 | 0.98 |
| 28 days | 3+ | 0.76 | 0.62 | 0.81 |

  **At BCI the model in use predicts too few views**, most for several views of one event; the fit to BCI
  crowns is closer, but runs slightly high for one view. By day of year the typical difference is
  0.06-0.15 and 0.05-0.10. The actual values rest on 2.5 years, and neither fit is independent of them. For
  BCI, `predict bci --fit bci` uses the BCI fit.
- **Independent days:** real weather comes in spells. Placing events on real past dates instead
  (`all_sequence` in `bci_validation.csv`; a check, not used to predict) lowers the chance of one
  view in 3 to 28 days by up to 0.02 at BCI and up to 0.07 at the other sites (most at Robson Creek, 7 days).

## Planet images at the other sites

Every scene of three water years (2023-10-01 to 2026-09-30) that covers at least 90% of a site's box,
cloudy and preview scenes included: 12,680 in all, 443 to 697 per site. BCI is included so that it is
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

Decided 2026-12-25: NSRDB only, the clearness index and its variance within 4 km cells. (From 2026-12-24
it was the clearness index alone.) Each site was predicted from a fit to the other 21 (`ablate`); means over
the 21 sites other than BCI:

| Weather | Terms | Error of the site mean | Monthly error |
|---|---|---|---|
| NSRDB | **clearness + variance (in use)** | 0.038 | 0.077 |
| NSRDB | clearness only | 0.055 | 0.093 |
| NSRDB | variance only | 0.054 | 0.098 |
| NSRDB | cloud share only | 0.062 | 0.099 |
| NSRDB | clearness + cloud share | 0.058 | 0.096 |
| NSRDB | all three | 0.038 | 0.077 |
| CERES | clearness only | 0.057 | 0.103 |
| CERES | cloud amount only | 0.058 | 0.096 |
| CERES | clearness + cloud amount | 0.059 | 0.097 |

Both terms are needed, and the share of cloudy pixels adds nothing to them. CERES is hourly, so it has no
variance within the pass times. Scene by scene at BCI the variance hardly matters (years left out: monthly
error 0.028 with and without it; coefficient -0.23 against -7.41 at all sites), so its weight comes from
differences among places and seasons, not from single mornings at BCI. The tests of other forms below were interim,
with nine or ten sites and clearness alone, and were not repeated.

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
clearness index, now with the variance beside it.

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
year, still use all passes since July 2023. The result tables on this page use yearly windows; this comparison itself was made with
clearness alone. The predictions saved before the
images arrived also used one window and are left as they were.

### Calibration

`site_observability.py reliability` pools everything given a similar chance and compares it with how
often it happened, with each site predicted from a fit to the others (three water years). The outcome
is a clear share of the box, not yes or no. Its mean is still the chance that a random place in the box
is clear, so it should equal the prediction however the clear part is spread among scenes. Places in
one scene share clouds and scenes share weather, so error bars resample whole months of each site.

| Chance of | Predicted, mean | Measured, mean | Mean gap over bins | Slope (ideal 1) |
|---|---|---|---|---|
| a clear view in one pass | 0.304 | 0.298 | 0.025 | 1.03 (0.87-1.15) |
| 1+ views in 14 days | 0.743 | 0.709 | 0.048 | 0.71 (0.63-0.81) |
| 3+ views in 14 days | 0.318 | 0.303 | 0.043 | 0.81 (0.71-0.91) |

The slope is that of measured on predicted log odds, with 95% ranges from resampling sites: above 1,
predictions are too timid; below 1, too extreme. Single passes are well calibrated, apart from being
too low where the sky is clearest (0.75 predicted, 0.85 measured). One view in 14 days is too
confident: 0.85 predicted, 0.78 measured. Pooling can hide errors of opposite sign at different sites.
With clearness alone the mean gaps were 0.035, 0.059 and 0.052.

BCI alone, fitted on the other 21 sites (`reliability --site bci`): the means are too low (one pass
0.233 predicted, 0.287 measured; 1+ views in 14 days 0.718 and 0.816; 3+ views 0.239 and 0.309), and the
seasons are too strong (slopes 0.67, 0.73 and 0.66), with the rainy season predicted too cloudy.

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

### Results (22 sites, three water years)

**Leave one site out** (`cross-validate`): each site predicted from a fit to historical NSRDB averages
at the other 21, sites weighted equally. Clear share of a pass, typical error of a month, sampling
error of a month (what three years of scenes give by chance), correlation over months, and chance of
one view in 14 days (measured / predicted):

| Site | Measured | Predicted | Predicted, BCI fit | Monthly error | Sampling error | Monthly r | One view in 14 days |
|---|---|---|---|---|---|---|---|
| Luki | 0.08 | 0.11 | 0.15 | 0.046 | 0.026 | 0.73 | 0.39 / 0.47 |
| Dja | 0.12 | 0.15 | 0.19 | 0.050 | 0.045 | 0.88 | 0.44 / 0.55 |
| Lope | 0.13 | 0.14 | 0.18 | 0.034 | 0.036 | 0.85 | 0.46 / 0.48 |
| Korup | 0.14 | 0.17 | 0.19 | 0.064 | 0.034 | 0.96 | 0.44 / 0.50 |
| Yasuni | 0.14 | 0.14 | 0.18 | 0.022 | 0.041 | 0.95 | 0.59 / 0.59 |
| Palanan | 0.18 | 0.22 | 0.26 | 0.070 | 0.036 | 0.87 | 0.66 / 0.75 |
| Daintree | 0.19 | 0.30 | 0.34 | 0.133 | 0.055 | 0.80 | 0.56 / 0.79 |
| Danum | 0.22 | 0.17 | 0.27 | 0.081 | 0.050 | 0.56 | 0.69 / 0.60 |
| Yangambi | 0.24 | 0.26 | 0.27 | 0.042 | 0.053 | 0.81 | 0.73 / 0.77 |
| Wanang | 0.25 | 0.30 | 0.33 | 0.093 | 0.062 | 0.73 | 0.72 / 0.78 |
| Linhares | 0.26 | 0.33 | 0.37 | 0.101 | 0.044 | 0.51 | 0.86 / 0.91 |
| Robson Creek | 0.27 | 0.36 | 0.40 | 0.113 | 0.067 | 0.86 | 0.76 / 0.91 |
| Ducke | 0.27 | 0.26 | 0.30 | 0.050 | 0.052 | 0.96 | 0.79 / 0.80 |
| Luquillo | 0.28 | 0.23 | 0.35 | 0.072 | 0.040 | 0.15 | 0.85 / 0.82 |
| BCI | 0.29 | 0.23 | 0.29 | 0.072 | 0.051 | 0.92 | 0.82 / 0.72 |
| Xishuangbanna | 0.32 | 0.34 | 0.33 | 0.093 | 0.061 | 0.89 | 0.75 / 0.73 |
| Huai Kha Khaeng | 0.37 | 0.36 | 0.35 | 0.087 | 0.047 | 0.95 | 0.71 / 0.77 |
| Ngel Nyaki | 0.41 | 0.38 | 0.38 | 0.065 | 0.056 | 0.98 | 0.72 / 0.73 |
| Mudumalai | 0.43 | 0.41 | 0.40 | 0.094 | 0.058 | 0.93 | 0.78 / 0.77 |
| Vera Cruz | 0.58 | 0.50 | 0.48 | 0.113 | 0.051 | 0.99 | 0.96 / 0.96 |
| Chamela | 0.59 | 0.58 | 0.54 | 0.058 | 0.057 | 0.97 | 0.96 / 0.97 |
| Kirindy | 0.67 | 0.63 | 0.57 | 0.136 | 0.061 | 0.91 | 0.94 / 0.98 |

Mean over the 21 sites other than BCI. The error of the site mean is the size of the gap between
measured and predicted averages over all scenes of a site, so seasonal errors can cancel in it:

| Fit | Error of the site mean | Monthly error | Error, one view in 14 days |
|---|---|---|---|
| BCI only | 0.065 | 0.101 | 0.111 |
| BCI, level refitted | 0.063 | 0.099 | 0.089 |
| **all other sites** | 0.038 | 0.077 | 0.055 |
| none (mean of other sites) | 0.133 | 0.204 | 0.185 |

- **Fitting on many sites beats fitting on BCI alone:** better at 19 of 21 sites for the site mean, 18 for
  the monthly error and 20 for one view in 14 days (sign-flip p < 0.001 for each).
- **Better than clearness alone** (2 km cells, in use until 2026-12-25: 0.054, 0.093 and 0.067): at 16 of 21
  sites for the site mean (p = 0.02) and for the monthly error (p = 0.004), and at 15 for one view in 14
  days (p = 0.09).
- **Still predicted too clear:** Daintree (+0.12), Robson Creek (+0.10) and Linhares (+0.07). Luquillo is
  now 0.05 too low instead of 0.12 too high. The five trade-wind sites (Palanan included) have errors of
  0.075, 0.098 and 0.110; the other 16 have 0.027, 0.070 and 0.037.
- **Predicted too cloudy:** Vera Cruz (-0.08), where the dry season is too flat, BCI and Danum (-0.05 each).
- **What got worse:** monthly errors at Xishuangbanna (0.067 to 0.093), Korup (0.049 to 0.064), Danum (0.068
  to 0.081), BCI (0.063 to 0.072) and Wanang (0.085 to 0.093).
- Whichever site is left out, the weight of the clearness index is between 18 and 22 and that of the variance
  (in hundredths) between -6 and -9. They are fitted to averages, not single scenes, so they should only be
  applied to averages.
- **The six added sites against predictions saved before their images arrived** (16-site fit, clearness alone): Luquillo
  0.42 predicted, 0.28 measured; Daintree 0.35 and 0.19; Palanan 0.24 and 0.18; Linhares 0.40 and 0.26;
  Korup 0.13 and 0.13; Xishuangbanna 0.34 and 0.32.

**Trade-wind coasts (why the variance was added).** With clearness alone, four sites were predicted 0.12-0.16
too clear: Robson Creek, Daintree, Linhares and Luquillo. They are on or near east-facing coasts with onshore trade winds, and
Palanan, also such a site, leans the same way (0.18 measured, 0.22 predicted). The likely cause is small,
scattered cloud, which takes little sunlight from a 2 km cell but hides much of the forest, itself or by
its shadow:

- With NSRDB matched to the scenes (to 2025; a diagnosis, not used to predict), a clearness index above
  0.75 means a clear share of 0.54 at Linhares and 0.54 at Luquillo, against 0.97 at Vera Cruz and 0.96
  at Chamela.
- In scenes with an index above 0.7, 0.81 of those at Linhares and 0.97 at Luquillo are partly clear
  (0.1-0.9 of the box), against 0.18 at Vera Cruz. Shadow covers 0.11 of both boxes over all scenes, the most of any
  site.
- Images show the same: four of six random bright scenes at Linhares have scattered or broken cloud, and the masks
  follow it.
- It is not the choice of years at Linhares and Luquillo: the index at the scenes was 0.588 and 0.598,
  against long-term averages of 0.582 and 0.616 for the same dates. At the two Australian sites NSRDB does not overlap the images, so
  the cause there is inferred. CERES cloud in the test years was above 2016-2020 by 0.06 at Robson Creek
  and 0.02 at Daintree, which may explain part of the error there (see Limits).
- It is not one satellite: Linhares and Luquillo use GOES, the Australian sites Himawari-8, and Danum, Huai
  Kha Khaeng, Mudumalai and Xishuangbanna, also Himawari-8, are not predicted too clear.
- **Not smaller cloud patches at Robson Creek** (against the clearness-alone fit; `site_cloud_patches.py`, all 12,680 masks of the 22 sites, on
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
  suspected. That is about 0.08 of the 0.18 miss of the clearness-alone fit (0.45 predicted); the cloudier test years (CERES cloud 0.58 against
  0.53 in 2016-2020) could account for some of the rest (see Limits). Robson Creek is not alone: Luquillo (-0.23), Daintree (-0.20) and Palanan
  (-0.08) are larger or as large, while Vera Cruz (+0.15), Mudumalai (+0.13) and Kirindy (+0.11) are
  clearer than their sunlight. Three of the four with the largest negative gaps are on mountain or
  coastal slopes facing the trade winds (Luquillo, Daintree, Robson Creek), where low cloud over the
  hills may fill a 9 km box but not a 110 km CERES cell. Not tested with finer weather data.

More sites would not have fixed this with one weather term. The variance cuts the error at Linhares
(0.12 to 0.07) and Luquillo (0.12 to 0.05, now too low) but less so at the Australian sites, so chances on such coasts
should still be marked as uncertain and probably too high.

Figure `validation/test_season.png`: Chance that a Planet pass over a 9 km box is clear at each of the
22 sites, as measured (black, monthly mean share of 9 m blocks clear in Planet cloud masks, with
standard errors) and as predicted by day of year from NSRDB with the model fitted at all other sites
(dark blue) and at BCI alone (light blue). Predictions are averages over the NSRDB years (2018-2025 in
the Americas, 2005-2022 in Africa, 2016-2020 in Asia and Australia), taken at the pass times of each of
the three test years, smoothed with a 15-day running mean and averaged over the three; masks cover October 2023 to September 2026, and n is the number of scenes.

Figure `validation/compare_fits.png`: Predictions of the model fitted to BCI crowns alone (orange) and to
all sites (blue), compared with Planet images. Top, at BCI by day of year: chance that a crown is clear in one
pass, and that it has at least one or at least three clear views in 14 days, from NSRDB averages over 2018-2025
smoothed with a 15-day running mean; the blue fit includes BCI. Black points are monthly means measured from
crowns with all pixels clear, July 2023 to December 2025, with cloudy scenes missing from the archive filled in from
Planet's cloud cover for single passes. Bottom, at the 21 other sites: predicted minus measured chance that a 9 km box
is clear in one pass (left) and that a place in it has at least one clear view in 14 days (right), averaged
over October 2023 to September 2026. Here the blue fit leaves out the site being predicted. Positive values mean
predicted too clear, and mean errors are averages of absolute values over the 21 sites.

**Fig. 4 with this model** (`plot_ocm_observability.py species "Dipteryx oleifera" --model nsrdb-bci`, 2026-12-27).
A candidate, not in the paper. With the same events, the mean chance of observing a flowering event is 0.81,
against 0.74 from the crown views of 2020-2025 (leafless 1.00 and 0.99). Two known reasons why it may be higher: it uses
the pass rate since July 2023, and the BCI fit runs slightly high for one view.

Figure `figs/20270105_updates/observability_nsrdb_bci_dipteryx`: Modeled chance of observing *Dipteryx oleifera*
events in PlanetScope imagery, by date and duration. Left: gray shading gives the chance of at least one clear view
(black, 0; white, 1) in a window centered on a given day of year and lasting a given time. It comes from a logistic
model of cloud-free crowns, fitted to 2020-2025 images of BCI alone, applied to NSRDB sunlight averaged by day of
year over 2018-2025 (15-day running mean), and from the rate of PlanetScope passes in July 2023-November 2026. Points are
recorded flowering events (red circles, larger for more events; 187 from litter traps, September 2020-September
2024) and leafless events (brown squares; 27 from the leaf-cover series, October 2014-September 2015); events longer than 10 weeks
are drawn at the top edge. Right: number of events by chance of being observed, with dashed lines at the means (0.81 flowering,
1.00 leafless).

**Choosing the term for scattered cloud (2026-12-24, with weather on each satellite's own cells).** One extra term, from the same NSRDB
sunlight and averaged over the same years, was added to the clearness index. Leave one site out, means
over the 21 sites other than BCI:

| Extra term | Error of the site mean | Monthly error | Error, one view in 14 days | Site mean, five trade-wind sites |
|---|---|---|---|---|
| none | 0.054 | 0.093 | 0.067 | 0.117 |
| share of cells cloudy, 4p(1-p) | 0.047 | 0.082 | 0.072 | 0.063 |
| spread among the four quadrants of the box | 0.043 | 0.080 | 0.069 | 0.058 |
| spread among all cells | 0.043 | 0.080 | 0.069 | 0.061 |
| mean change in 30 minutes | 0.039 | 0.079 | 0.060 | 0.072 |
| SD over the pass-time window, within each cell | 0.038 | 0.076 | 0.058 | 0.060 |
| SD over the window, within each quadrant | 0.038 | 0.077 | 0.056 | 0.065 |
| variance over the window, within each cell | 0.033 | 0.074 | 0.055 | 0.048 |
| variance over the window, within each quadrant | 0.034 | 0.075 | 0.052 | 0.058 |

The variance is that of the clearness index over one day's pass-time window (about 1-1.5 h), averaged over cells
and years. Its coefficient is negative: at the same mean clearness, more variable sunlight means fewer clear
views. Against clearness only, the quadrant version is better at 16 of 21 sites for the site mean (sign-flip
p = 0.02) and for the monthly error (p = 0.004); for one view in 14 days p = 0.07. These p values are not
corrected for having tried eight terms. Quadrants are comparable between satellites (cells are 2 km for GOES and
Himawari-8, 4 km for Meteosat), and the two variance versions do not differ significantly. Fitted without any
of the five trade-wind sites (Palanan included), the quadrant term lowers their error from 0.137 to 0.090, so
part of the gain carries over to such coasts unseen and part needs them in the fit. BCI gets worse. The test
scripts were not kept in the repository.

**The same on one common grid (2026-12-25; now the model in use).** Variance within a cell depends on the
cell's size: averaging 2 km cells to about 4.5 km removes 26-50% of it, most where clouds are small. So
all sites were put on Meteosat's 4 km grid (0.04 degrees), into which the 2 km cells of GOES and Himawari-8 fit
exactly, four to a cell. Every 4 km cell with its center in the box is used (4-6 per site; the 2 km cells
missing at the box edge were fetched too; the older files, `nsrdb/`, are no longer used). Both terms come from these cells: the mean clearness
index, and its variance over a day's pass-time window within each cell, averaged over cells and years. Leave
one site out:

| Model on the 4 km grid | Error of the site mean | Monthly error | Error, one view in 14 days | Site mean, five trade-wind sites |
|---|---|---|---|---|
| clearness | 0.055 | 0.093 | 0.070 | 0.117 |
| clearness + variance within cells | 0.038 | 0.077 | 0.055 | 0.075 |

The variance term is better at 16 of 21 sites for the site mean (sign-flip p = 0.02) and for the monthly error
(p = 0.003), and at 13 for one view in 14 days (p = 0.04). Biases left: Daintree +0.12, Robson Creek +0.10,
Linhares +0.07, Vera Cruz -0.08, BCI -0.05 (monthly error 0.072 against 0.063 without the term), Danum
-0.05. Meteosat's steps are 15 minutes and the others' 10; variance rises by about 20% when the step is
doubled, and raising that of the 10-minute sites by 10% to match changes no error by more than 0.001.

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

`predict` and `curves` use the fit to all 22 sites since 2026-12-25 (before, the BCI fit). `calibration.json` holds both;
`calibrate` rewrites it, so run `fit` after it.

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

- At a site it has not seen, expect errors of about 0.04 in the average chance of a clear pass, 0.08 in a
  month's and 0.05 in the chance of one view in 14 days, and more on trade-wind coasts.
- At BCI it predicts too few views (14 days: 0.79 against 0.85 for one, 0.34 against 0.45 for three).
- Real cloudy spells lower the chance of one view by up to 0.07, which the model leaves out.
- NSRDB is a different product in each region: GOES (2 km, 10 min, 2018-2025), Himawari-8 (2 km,
  10 min, 2016-2020) and Meteosat (4 km, 15 min, 2005-2022). CERES is 1 degree (about 110 km), hourly,
  2001 on, and is used only in `ablate` and to diagnose errors. The 4 km grid removes the difference in cell size, not those in time
  step or years.
- At the Himawari-8 sites the averages come from only five years (2016-2020), none of them shared with the
  Planet images (July 2023 on). CERES, at the usual pass hours and the scenes' times of year, shows that
  water years 2024-2026 were cloudier than 2016-2020 at Robson Creek (cloud 0.59 against 0.53, clearness
  index 0.568 against 0.602) and Daintree (0.52 against 0.50, 0.580 against 0.600). Adding the CERES change
  in clearness to the model (all-sites fit, both sites included) moves the predicted clear share from 0.35
  to 0.22 at Robson Creek (measured 0.27) and from 0.30 to 0.22 at Daintree (measured 0.19), so the
  different years may explain some of the error there. This is not proof: over all eight Himawari-8 sites
  the same step raises the mean absolute error from 0.045 to 0.050, because Danum, Huai Kha Khaeng and
  Mudumalai get clearly worse. CERES clearness falls at seven of the eight, and so, slightly, does its
  clear-sky sunlight, so part of the change may be drift in CERES.
  The change is used only for this diagnosis, not in the model.
- It says whether the crown can be seen, not whether the event would be detected.

## Clear-view thresholds

`clear_view_thresholds.py` (2026-12-28) gives the days an event needs for a
chance of at least one clear view, by start date. At BCI the BCI fit is applied
to real past dates. An 80% chance needs 4 days in February (90% interval 3-7)
and 17 in June (11-30); crowns give 4 (3-5) and 24 (11-32). Fitted without BCI,
the model needs 33 in June. The error at held-out sites is the largest source of
uncertainty. In the crown record, spells and unusual seasons lower the 7-day
chance from 0.729 to 0.706. At the 21 other sites (independent days), the 90%
intervals hold 63-74% of measured monthly chances for events up to 28 days, so
they are too narrow. It needs `calibrate`, `fit`, `cross-validate` and
`reliability` to have run first. Outputs: `figs/20261228_clear_view_thresholds`
on Earth03/flower.
