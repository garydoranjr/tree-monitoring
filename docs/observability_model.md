# Observability of canopy events at any site

How likely is Planet to see an event of a given length and date at least *n* times, at a place
where we have no Planet images? The model takes geostationary cloud data and Planet's catalog and
answers for an average year. Status 2026-12-23: built at BCI and tested there and
at five other sites, where it is too flat (see the results below).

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
station, whose box is 75% ocean, and Ngel Nyaki and Yangambi were moved 4 km toward forest. **The
results below are for the first six sites;** the images of the other ten (5,656 scenes) are being
masked.

Predictions for the ten were saved before any of their images arrived, in
`config/observability_site_orders/predictions_2026-12-24.csv` (chance that a pass is clear by day of
year, from NSRDB and CERES, with the BCI fit and with a fit to historical averages at all six measured
sites). They range from 0.12 at Luki to 0.67 at Kirindy (NSRDB, six-site fit).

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

For the first six sites, every scene of three water years (2023-10-01 to 2026-09-30) that covers at least 90% of the site's
box, cloudy and preview scenes included: 3,363 in all (BCI 591, Ducke 620, Vera Cruz 697, Dja 519,
Lope 443, Danum 493). All were delivered, masked and measured by 2026-12-24. BCI is included so that
it is measured exactly as the other sites are.

    export KMP_DUPLICATE_LIB_OK=TRUE
    python scripts/fetch_site_planet.py process   # start, or go on after a stop
    python scripts/fetch_site_planet.py status
    python scripts/fetch_site_planet.py pause

It can be stopped at any point and started again. Images are deleted once masked; only the masks
stay. Images wait for their mask on the internal disk (`~/.cache/observability_site_images`, about 2 GB),
because passing them through the external hard drive took most of the time.

To keep the images (about 515 GB), `fetch_site_planet.py images --dest DIR` downloads them
from the same orders and makes no masks. It needs only `selection.csv` and `orders.json` from
`validation/` (copies in `config/observability_site_orders/`), so it can run on another machine,
and it can be stopped and repeated too. For gattaca2, see
[handoff_site_images_gattaca2.md](handoff_site_images_gattaca2.md).

### Form of the clear-view model (interim, nine sites)

Decided 2026-12-24: NSRDB only, clearness index only, at BCI too. Each of nine sites (the first six,
Kirindy, Chamela and Huai Kha Khaeng) was predicted from a fit to the other eight (`ablate`):

| Weather | Terms | Error of the yearly mean | Monthly error |
|---|---|---|---|
| NSRDB | clearness + cloud share | 0.023 | 0.080 |
| NSRDB | clearness only | 0.022 | 0.077 |
| NSRDB | cloud share only | 0.040 | 0.091 |
| CERES | clearness + cloud amount | 0.047 | 0.087 |
| CERES | clearness only | 0.052 | 0.101 |
| CERES | cloud amount only | 0.044 | 0.085 |

Curves inside the logistic function were tried in the same way, over the eight sites other than BCI.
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
weather at its own middle 90% of pass times. Until 2026-12-24 the NSRDB files stopped at 11:30, which
missed 72% of Chamela's passes, 12% at Huai Kha Khaeng, 8% at Mudumalai and 5% or less elsewhere. They
now run to 12:30, and the code stops if the weather does not cover the pass times. With twelve sites
this changed little: Chamela's predicted clear share went from 0.622 to 0.632 (0.594 measured) and its
monthly error from 0.062 to 0.067; no other site's prediction moved by more than 0.003. Earlier
results on this page used the shorter hours. Passes are also getting later (BCI median 9:59 in late
2023, 11:19 in 2026), which one window per site does not follow.

### Calibration (interim, eleven sites)

`site_observability.py reliability` pools everything given a similar chance and compares it with how
often it happened, with each site predicted from a fit to the others (three water years). The outcome
is a clear share of the box, not yes or no. Its mean is still the chance that a random place in the box
is clear, so it should equal the prediction however the clear part is spread among scenes. Places in
one scene share clouds and scenes share weather, so error bars resample whole months of each site.

| Chance of | Predicted, mean | Measured, mean | Mean gap over bins | Slope (ideal 1) |
|---|---|---|---|---|
| a clear view in one pass | 0.360 | 0.355 | 0.021 | 1.12 (0.98-1.25) |
| 1+ views in 14 days | 0.769 | 0.721 | 0.054 | 0.79 (0.65-0.96) |
| 3+ views in 14 days | 0.385 | 0.365 | 0.033 | 0.88 (0.78-1.01) |

The slope is that of measured on predicted log odds, with 95% ranges from resampling sites: above 1,
predictions are too timid; below 1, too extreme. Single passes are well calibrated, apart from being
too low where the sky is clearest (0.85 predicted, 0.91 measured). One view in 14 days is too
confident: 0.84 predicted, 0.71 measured. Pooling can hide errors of opposite sign at different sites.

BCI alone, fitted on the other eleven sites (`reliability --site bci`, twelve sites): the yearly means
agree (one pass 0.277 predicted, 0.287 measured; 1+ views in 14 days 0.761 and 0.816; 3+ views 0.305
and 0.309), but the seasons are too strong (slopes 0.60, 0.61 and 0.63). July and August are too low
(one pass 0.10 and 0.13 predicted, 0.17 and 0.25 measured) and February too high (0.50 and 0.36).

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

### Results (2026-12-24, three water years)

These tables were made with the earlier model, which also used the cloud share, and with CERES.

Clear share of a pass against the historical average, and the typical error of a month (the sampling
error is what three years of scenes would give by chance). The model is the one fitted on BCI crowns,
so BCI is not an independent test. The other sites' predictions were made before any of their images
were downloaded.

| Site | Actual | NSRDB | CERES | Monthly error, NSRDB / CERES | Sampling error |
|---|---|---|---|---|---|
| BCI | 0.29 | 0.28 | 0.30 | 0.043 / 0.043 | 0.051 |
| Ducke | 0.27 | 0.29 | 0.34 | 0.073 / 0.096 | 0.052 |
| Vera Cruz | 0.58 | 0.46 | 0.53 | 0.181 / 0.123 | 0.051 |
| Dja | 0.12 | 0.19 | 0.23 | 0.082 / 0.118 | 0.045 |
| Lope | 0.13 | 0.19 | 0.20 | 0.069 / 0.076 | 0.036 |
| Danum | 0.22 | 0.26 | 0.32 | 0.069 / 0.111 | 0.050 |

At BCI the error is no larger than sampling error. Elsewhere the model is too flat: too high where it
is cloudy and too low where it is clear. Timing of the seasons is right (monthly r 0.80-0.98) except
at Danum (0.55 NSRDB, 0.41 CERES), where seasons are weak. A third year changed no conclusion drawn
from the first two (2024-2025, five sites). Figure: `validation/test_season.png`.

**Leave one site out** (`cross-validate`): each site predicted from a fit to historical averages at
the other five, sites weighted equally, all measured over the 9 km box. Mean over the five sites other
than BCI:

| Weather | Fit | Error of the yearly mean | Monthly error | Error, one view in 14 days |
|---|---|---|---|---|
| NSRDB | BCI only | 0.060 | 0.095 | 0.109 |
| NSRDB | BCI, level refitted | 0.074 | 0.106 | 0.117 |
| NSRDB | all other sites | 0.051 | 0.090 | 0.081 |
| CERES | BCI only | 0.079 | 0.105 | 0.155 |
| CERES | BCI, level refitted | 0.060 | 0.090 | 0.104 |
| CERES | all other sites | 0.043 | 0.071 | 0.086 |
| none | mean of other sites | 0.155 | 0.223 | 0.219 |

- The 14-day chance improves at all five sites with both sources, and the monthly error at all five
  with CERES. With NSRDB the monthly error clearly improves only at Lope.
- Predicting BCI from the other five gives a monthly error of 0.071 (NSRDB) and 0.083 (CERES), so
  the pooled fit is worse there than BCI's own.
- With NSRDB, Vera Cruz stays 0.13 low. No other site is as clear, so it is an extrapolation.
- The pooled NSRDB fits respond about three times as steeply to the clearness index as the BCI fit
  (coefficient 19-34 against 11). They are fitted to averages rather than single scenes, so they
  should only be applied to averages, and they are uncertain outside the range of these sites.
- **Significance** (2,000 resamples of half-month blocks within each month). The BCI fit's error in
  the yearly mean differs from zero at four of five sites with NSRDB (not Ducke) and at all five with
  CERES. The gain from pooling is not established for new sites: with five sites the smallest possible
  two-sided sign-flip p is 0.0625, reached for the 14-day chance with both sources and for the monthly
  error with CERES (p = 0.31 for the other two with NSRDB, 0.125 for the yearly mean with CERES).

**Where the error comes from.** With the measured monthly clear share put in, the model gives the
chance of one view in 14 days within 0.04 at every site, so passes and independent days are not the
problem; the step from weather to clear views is. In the 2024-2025 scenes, a clearness index of
0.7-0.8 meant a clear share of 0.64 at BCI, 0.68 at Ducke and 0.91 at Vera Cruz (NSRDB), so Vera Cruz
is the odd one out, not BCI. NSRDB overlaps the images only at the GOES sites.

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
