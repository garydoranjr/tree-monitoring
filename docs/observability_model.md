# Observability of canopy events at any site

How likely is Planet to see an event of a given length and date at least *n* times, at a place
where we have no Planet images? The model takes geostationary cloud data and Planet's catalog and
answers for an average year. Status 2026-12-23: built and tested at BCI; first tests
at three other sites done, Vera Cruz and Lope to follow.

It is a candidate to replace the table of crown views behind Fig. 4 (`plot_ocm_observability.py`),
which exists only for BCI.

## Steps

| Script | Does | Output in `/Volumes/Earth03/flower/observability_model/` |
|---|---|---|
| `scripts/planet_catalog.py` (`flower` env) | lists every catalog scene, no filters | `catalog/<site>.csv` |
| `scripts/fetch_nsrdb.py` | cloud type and sunlight, 08:30-11:30 local | `nsrdb/<site>.npz` |
| `scripts/fetch_ceres.py` | CERES cloud amount and sunlight | `ceres/<site>.csv` |
| `scripts/site_observability.py calibrate` | fits weather to clear crown views at BCI | `calibration.json` |
| `scripts/site_observability.py validate` | compares with crown views at BCI | `bci_validation.csv` |
| `scripts/site_observability.py curves` | all sites, every day of year | `site_curves.csv` |
| `scripts/site_observability.py predict` | one event | printed |
| `scripts/fetch_site_planet.py` (`flower` env) | orders 2024-2025 scenes of the other five sites, makes their cloud masks and deletes the images | `validation/` |
| `scripts/site_clear_fraction.py` (`flower` env) | clear share of each masked scene, by the same rule as at BCI | `validation/clear_fraction.csv` |
| `scripts/site_observability.py sites`, `plot` | compares the model with those shares | `validation/test_*.csv`, `test_season.png` |
| `scripts/observability_model.py check` | Monte Carlo test of the probabilities | printed |

Sites are 9 x 9 km boxes, the same size everywhere, in `config/observability_sites.yml`: BCI and the
other Gigante sites (Reserva Ducke and Fazenda Vera Cruz in Brazil, Dja in Cameroon, Danum Valley in
Malaysia), plus Lope in Gabon. Except for BCI they are areas in or around each reserve, not the
project's own plots.

## Model

1. **Chance of a clear view in one pass.** Logistic regression on the box's clearness index
   (sunlight at the ground over sunlight at the top of the atmosphere) and share of cloudy pixels at
   that moment. Applied to every morning on record, then averaged by day of year over all years
   (15-day running mean): only this historical average is used to predict, since the weather of future
   years is unknown. The target is the share of BCI crowns with at least 90% of their pixels clear in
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
- **Weather to clear views,** each year predicted from the others: monthly means correlate at 0.98
  with a typical error of 0.02 (NSRDB), or 0.98 and 0.04 (CERES).
- **Form of the model:** fitted to Planet data alone and tested on years left out, it predicts crown
  views slightly better than the BCI table does (RMSE 0.34 against 0.37 for one view in 7 days).
- **Whole chain at BCI,** against crown views from July 2023 to December 2025, mean over the year:

| Event | Views | Actual | NSRDB | CERES |
|---|---|---|---|---|
| 7 days | 1+ | 0.67 | 0.72 | 0.76 |
| 7 days | 3+ | 0.18 | 0.17 | 0.18 |
| 14 days | 1+ | 0.85 | 0.89 | 0.93 |
| 14 days | 3+ | 0.45 | 0.47 | 0.53 |
| 28 days | 1+ | 0.94 | 0.98 | 0.99 |
| 28 days | 3+ | 0.76 | 0.79 | 0.87 |

  By day of year the typical difference is 0.05-0.10, partly because the actual values rest on 2.5
  years. This is not independent of the fit, which used the same scenes.
- **Independent days:** real weather comes in spells. Placing events on real past dates instead
  (`nsrdb_sequence` in `bci_validation.csv`; a check, not used to predict) lowers the chance of one
  view by up to 0.02 at BCI and 0.03 at the other sites.

## Planet images at the other sites

Ordered 2026-12-23: 1,977 scenes from 2024-2025 (Ducke 413, Vera Cruz 473, Dja 386, Lope 322, Danum
383), every one that covers at least 90% of the site's box, cloudy and preview scenes included.

    export KMP_DUPLICATE_LIB_OK=TRUE
    python scripts/fetch_site_planet.py process   # start, or go on after a stop
    python scripts/fetch_site_planet.py status
    python scripts/fetch_site_planet.py pause

It can be stopped at any point and started again. Images are deleted once masked; only the masks
stay.

To keep the images (113.6 GB, 1,977 files), `fetch_site_planet.py images --dest DIR` downloads them
from the same orders and makes no masks. It needs only `selection.csv` and `orders.json` from
`validation/` (copies in `config/observability_site_orders/`), so it can run on another machine,
and it can be stopped and repeated too. For gattaca2, see
[handoff_site_images_gattaca2.md](handoff_site_images_gattaca2.md).

### First results: Ducke, Dja and Danum (interim, 2026-12-23)

The predictions were saved before any of these images were downloaded. Clear share of a pass, from
OmniCloudMask, against the historical average; the sampling error is what two years of scenes would
give by chance:

| Site | Actual | NSRDB | CERES | Monthly error, NSRDB | Sampling error | Monthly r, NSRDB |
|---|---|---|---|---|---|---|
| Ducke | 0.27 | 0.29 | 0.34 | 0.064 | 0.065 | 0.95 |
| Dja | 0.13 | 0.19 | 0.23 | 0.077 | 0.059 | 0.89 |
| Danum | 0.21 | 0.26 | 0.32 | 0.082 | 0.055 | 0.49 |

- NSRDB works at Ducke. It runs 0.05 high at Dja and Danum, and CERES 0.07-0.11 high at all three.
- At Danum the seasons are weak, and a constant at the measured mean (error 0.073) does better than
  the predicted seasonal curve.
- One clear view in 14 days, actual against NSRDB: Ducke 0.80 and 0.87, Dja 0.52 and 0.69, Danum
  0.73 and 0.82, using the passes of the ordered scenes only.
- NSRDB ends in 2022 for Dja and 2020 for Danum, so only at Ducke could it be compared at the moment
  of each pass (r = 0.82 over 413 scenes).

## Limits

- The calibration comes from one site. Whether it holds elsewhere is what the next images must show.
- It runs slightly high for the chance of a single view, by 0.04-0.05 for events of 7 to 28 days.
- NSRDB is a different product in each region: GOES (2 km, 10 min, 2018-2025), Himawari-8 (2 km,
  10 min, 2016-2020) and Meteosat (4 km, 15 min, 2005-2022). CERES is 1 degree (about 110 km), hourly,
  2001 on, and gives higher chances of clear sky than NSRDB at every site.
- It says whether the crown can be seen, not whether the event would be detected.
