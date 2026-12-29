# Upcoming work for the phenology-from-space papers

Analyses and figure changes still to do for the papers. Edits to the text are
kept as `\TODO` notes in the paper's `main.tex`. Items marked "Antonio" come
from Gary's discussion with Antonio, noted 2026-12-22.

## To do: Gary

- [x] **Lutz tower solar radiation files:** downloaded 2026-12-23 to
  `stri/lutz` on Earth03/flower (Paton 2019, version 24, CC BY 4.0,
  doi:10.25573/data.10042406.v24). The record ends on 2024-03-19 because the
  sensors were discontinued. The AVA tower at the corner of the 50 ha plot
  continues to November 2026 and is now in `stri/ava` (see
  [data_sources.md](data_sources.md)).

## Two papers

Gary and Antonio's plan (2026-12-22): the work has grown too large for one
paper, so split it in two.

- **Observability paper** (the current Overleaf draft). Focuses on the
  observability framework. It refers to the drone and Planet classification
  models without much detail on how they were built or evaluated.
- **Data and methods paper** (new; not started). Describes the labeled datasets,
  to be released publicly, and the analysis code. Reports performance in detail,
  by species, season, crown size and so on. For a venue geared more toward data
  scientists; the venue is still to be found.

**Proposed division** (Claude's suggestion, for Gary and Antonio to change):

| Content of the current draft | Observability paper | Data and methods paper |
|---|---|---|
| Framework, clouds, event durations, chance of a clear view (Figs. 2-5) | Main | Not needed |
| Measured sunlight comparison | Main | Not needed |
| Drone labels, label protocol, active learning | Short summary | Main |
| Label transfer, co-registration, calibration | Short summary | Main |
| Drone and Planet model training, cross-validation | Short summary | Main |
| Precision-recall, drone and Planet (Figs. 7, 10) | A few numbers | Main |
| By species, crown size and season (Figs. 11, 12, and drone versions) | What the framework needs: detection by species and crown size | Main |
| Separate or merged event classes, score cutoff | Final choice only | Main |
| Species passing every layer (Fig. 13, Table 1) | Main | Not needed |
| Timing and correlation between drone and Planet (Figs. 14, 15, new table) | Main | Perhaps the held-out details |

Most of the new evaluation figures listed below would go to the data and
methods paper.

**To settle**

- **Venue** for the data and methods paper. Candidates to look into (Claude's
  suggestions, not checked): *Scientific Data*, *Earth System Science Data*, the
  NeurIPS datasets and benchmarks track. Check scope and deadlines.
- **What can be released.** Labels, outlines and code are the likely core.
  PlanetScope images are licensed, so check with Planet what can be shared; so
  far only hosting for signed-in collaborators is confirmed. Check with STRI
  about the drone images, crown maps and labels.
- **Order of publication.** The observability paper relies on the other for its
  methods, so that one should be citable first, at least as a preprint.
- **Schedule.** The dates below were given for a set of drafts. Two drafts by
  late February is a lot more writing than one.
- **Authors** of the data paper, and their order. The observability draft lists
  Gary, then Antonio, then the others alphabetically (Gary, 2026-12-23).
- **Title** of the observability paper. The repository title asked only about
  flowering; the draft says "phenology" because the leafless results are the
  stronger half.

## Where the drafts live

- **Observability paper:** the Overleaf draft, and a copy of its text in the
  Google Doc tab "Observability paper (Overleaf mirror)". Gary works in Overleaf;
  collaborators edit and comment in the Google Doc.
- **Data and methods paper:** outline in the tab "Data and methods paper
  (outline)" of the same Google Doc. No Overleaf project yet.

To sync, build the paper, save the Google Doc with the connector's `read_doc`,
and run `scripts/paper_to_gdoc.py compare`, which lists every paragraph that
differs. To tell which side changed, compare the tab with the paper commit it
was last synced to. `update` then writes the requests that
bring the tab up to date. It changes only the words that differ, so comments
stay attached, and it places the figures as PNG images (its docstring says how to
get image URLs). Table 1 and the reference list are only in Overleaf, and italics
are not carried over.

Last synced: 2026-12-23, `phenology-from-space` commit `7a93870`.

## Plan for the next few months

From Gary, 2026-12-22. The steps run in this order; most items below wait on
step 5 or 6.

1. **Realigned images (in progress, Gary and Vicente).** Create the new set of
   globally aligned drone images
   ([smooth_bundle_coreg.md](smooth_bundle_coreg.md)).
2. **Upload to the portal.** Work with Vicente to upload the new images and the
   segmentations warped into the new frame
   ([handoff_outline_frames_gattaca2.md](handoff_outline_frames_gattaca2.md)).
3. **Active learning in the portal: more flowering labels.** Use the previous
   round of classifications to find crowns the model calls flowering that nobody
   has labeled as flowering by hand, above all in species with few labels.
4. **Active learning in the portal: check disagreements.** Where the human label
   and the model differ, correct the human label if it is wrong, or confirm that
   the model was wrong.
5. **Retrain the drone models** on the new labels, and rerun the full set of
   drone experiments, possibly with spatial and temporal cross-validation over
   several splits.
6. **Rerun the Planet experiments** with the labels from the retrained drone
   models. First try to tell flowering and leaf loss apart; if that doesn't
   work, combine them into a single event type.

**Target schedule** (Gary, 2026-12-22; approximate):

| When (2027) | Milestone | Steps |
|---|---|---|
| Last week of January, or first week of February | New labels done | 1-4 |
| The following couple of weeks | Experiments rerun | 5-6 |
| Mid to late February | Set of paper drafts ready, updated with the new results | |
| Late February to March | Co-authors give feedback | |
| Late March | Nearly final drafts | |

Writing continues in the meantime. The tight spot (Claude's note): if labels
finish on February 7 and the reruns take two weeks, results arrive around
February 21, leaving about a week to update the drafts by the end of the month.
Having the scripts, folds and shared plotting code ready before the labels
are done would protect that week.

The portal's label queues are described in
[active_learning_labeling_design.md](active_learning_labeling_design.md).

**Settle before the reruns** (Claude's suggestions), so they happen only once:

- **Before step 3: a test set that active learning doesn't touch.** Labels chosen
  because the model called them flowering are not a fair sample, so scores on
  them would mislead. Test on the random part of the queue (10% in the design)
  and on the eastern 20% holdout, which can be labeled but never trained on.
- **Before step 4: review some agreements too.** Checking only disagreements
  moves the labels toward the model and leaves errors they share.
- **Before step 5:** the date blocks for cross-validation, shared by the drone
  and Planet models; and separate, joint or generic event models.
- **Before step 6:** what counts as "doesn't work" for two Planet event classes, so the switch to one class follows a rule set in advance; the detection score cutoff; and keeping low-scoring detections for the full precision-recall curve.
- **For step 6 with held-out dates:** label each Planet test date with a drone
  model that was not trained on that date.

**Still open and not waiting for labels:** ask the drone team for flight logs and
their weather rule, a random option in `make_temporal_folds.py`, and one shared
plotting module for the drone and Planet evaluation figures.

## What can be done now, and what needs a full rerun

Listed 2026-12-28. Work that does not have to wait for the new labels (steps
1-4 above). "Full rerun" says whether the result has to be remade once the new
outlines and labels exist and the drone models are retrained (steps 5-6):

- **Yes:** the result depends on the drone labels, outlines or classifications.
  Build and test it now on the small set given, then rerun it in full.
- **Partly:** only the named part depends on them.
- **No:** final as soon as it is done.

Tick "Built" when the script runs on the small set, and "Rerun" when it has
been run on the new labels. For "No" items, tick "Built" when done.

| # | Analysis | Paper TODO or section | Test now on | Full rerun after new labels? | Built | Rerun |
|---|---|---|---|---|---|---|
| 1 | Degrade drone images of confirmed flowering crowns to 0.5, 1, 2 and 3 m, and measure when flowering can be told apart | "Measure all of observability", "Support the future-sensor claims" | Hand-labeled *Dipteryx oleifera* and *Jacaranda copaia* crowns, on flights whose outlines are in the mosaic's frame | **Yes.** More flowering labels in more species, corrected outlines, realigned mosaics | [x] | [ ] |
| 2 | Held-out year (2025), observed half: chance of a clear view fitted on earlier years, against the clear views of that year's drone episodes | "Test observability and detection on a held-out year" | *Dipteryx oleifera* episodes from the current classifications | **Yes.** Episodes come from the drone classifier. The detected half cannot be run until the Planet detector is retrained with 2025 held out | [x] | [ ] |
| 3 | Event duration needed for a given chance of a clear view (say 80%), by season, with uncertainty, from the NSRDB model | "Turn these into defensible thresholds" | Everything: uses cloud masks and weather only | **Partly.** The clear-view thresholds are final. The crown size and detection thresholds wait for the reruns | [x] | [ ] |
| 4 | *Handroanthus guayacan* event length: days that crowns stay yellow, over more crowns; split trap events by gaps | "Check the *Handroanthus* event length" | Crowns checked by eye in the Planet and drone images | **Partly.** Trap splitting and crowns checked by eye are final. Any part that picks events from drone classifier calls is not | [x] | [ ] |
| 5 | Score layer 1 for the plot's flora: species that flower at the crown surface, species that are deciduous | "Score layer 1 for the BCI flora" | Everything: published tables and crown maps | **Partly.** The canopy and leaf-loss counts are final. The flowering count uses hand labels of flowering, so it is remade | [x] | [ ] |
| 6 | Name all 79 trap codes in `trap_latin()` from Table 4 of the trap metadata | Trap durations (Fig. durations) | Everything | **No** | [x] | n/a |
| 7 | Hidden Markov smoothing of the weekly classifier probabilities, in place of the bridge and trim rules | "Estimate flowering durations from the drone record" | *Dipteryx oleifera*, *Jacaranda copaia* and *Zanthoxylum ekmanii* flowering; leaf loss in *Luehea seemannii*, *Ceiba pentandra* and *Cordia alliodora* | **Yes.** Input is the classifier's probabilities, which also still carry the read-out error | [x] | [ ] |
| 8 | Random option in `make_temporal_folds.py` and a runner for repeated splits, with date blocks shared by the drone and Planet models | "Repeat the temporal splits" | Two or three repeats of the Planet cross-validation on current labels | **Yes.** The code is final; the repeats themselves are steps 5-6 | Code only | [ ] |
| 9 | Hold out crowns and dates together for the Planet detector, to measure how much skill is memory of the crown | "Measure how much skill is memory of the crown" | One six-fold run on current labels (2-3 h on gattaca2) | **Yes.** Planet training labels come from the drone model | Code only | [ ] |
| 10 | West/east split on all 142 chips, and with the halves swapped | "Rerun the spatial split on all 142 chips" | One run each way on current labels | **Yes**, as for 9 | Code only | [ ] |
| 11 | One plotting module for the drone and Planet evaluation figures | "Use matching evaluation figures", "Draw ... in one style" | Current result tables | **Yes.** The code is final; every figure it draws is remade | [x] | [ ] |
| 12 | Remake figures and Table 1 with crowns required to be 100% clear | "Decide whether to require fully clear crowns" | Everything | **Partly.** Clear-view figures and the clear-view column of Table 1 are final. Detection rates are remade | [x] | [ ] |
| 13 | Put the updated sunlight figure and numbers, and the redrawn satellite timeline, in the draft | "Extend the comparison with sunlight" | Everything | **No** | [x] | n/a |

**Status notes** (one per row, added as each is built):

- **Row 3, built 2026-12-28** (`scripts/clear_view_thresholds.py`, commit
  `f442d31`; `figs/20261228_clear_view_thresholds`). An 80% chance of at least
  one clear view at BCI needs an event of 4 days starting in February (90%
  interval 3-7) and 17 days starting in June (11-30); crown views give 4 (3-5)
  and 24 (11-32). A 7-day event has a 0.91-0.94 chance in January-March and
  about 0.50 in June-July, so the draft's rule that events shorter than a week
  need drones is too strong for January-March. The model is too optimistic in
  May-July (July, 7 days: 0.50 against 0.41 from crowns), and its 90% intervals
  at the 21 other sites hold only 63-74% of measured monthly chances. The BCI
  fit used the same crown views, so the agreement at BCI is not an independent
  test. No rerun is needed after the new labels; the crown-size and detection
  thresholds still wait for retraining. Not yet in the paper.

- **Row 1, built 2026-12-28** (`scripts/degrade_flowering_crowns.py`, commit
  `dedfa95`; `figs/20261228_degrade`, with captions in `captions.txt`). Drone
  images were converted to linear light, blurred and area-averaged to 0.5, 1,
  2, 3, 5 and 10 m. The score is the AUROC between hand-labeled flowering
  crowns and other crowns of the same species on the same flight, from a
  logistic regression on crown colors cross-validated by crown (95% intervals
  from resampling crowns). **Flowering is as separable at 3 m as at native
  resolution:** *Dipteryx oleifera* 0.93 [0.90, 0.97] native and 0.93 [0.89,
  0.97] at 3 m (28 crowns, 14 flights, 126 flowering and 131 other
  crown-dates); *Jacaranda copaia* 0.95 [0.92, 0.98] and 0.96 [0.93, 0.98]
  (122 crowns, 10 flights, 201 and 421). At 10 m they are 0.92 and 0.92. For
  crowns under 25% in flower at 3 m: 0.81 and 0.93. *Jacaranda copaia* crowns
  under 100 m2 at 3 m: 0.96; *Dipteryx oleifera* has too few small crowns to
  say. Pixel noise of 3% or an outline error of 1 m changes little. So for
  these two species, 3 m pixels alone do not hide flowering in a known crown,
  and the misses of the PlanetScope detector have to come from elsewhere.
  **This is an upper bound:** drone RGB bands, no atmosphere, view angle or
  measured blur of the PlanetScope optics, and the crown and species are
  given. Both species have showy purple or pink flowers, so it does not
  extend to others. All 24 flights are 24782016 mosaics, whose outlines were
  moved by locally measured shifts (18 of 897 crown-dates skipped). Some
  crowns labeled "not in flower" visibly carry flowers. After the new labels:
  rerun with `--species all`, small *Dipteryx oleifera* crowns and the Mavic
  flights (that code path ran on only 9 crown-dates).

- **Row 2, observed half built 2026-12-28**
  (`scripts/held_out_year_observability.py`, commit `4c54e93`;
  `figs/20261228_held_out_observability`). In 2025, 25 of 28 *Dipteryx
  oleifera* flowering episodes had a fully clear view between the first and
  last positive flight (0.89; estimated 0.90 from crown views of 2020-2024 and
  0.92 from the NSRDB model fitted to BCI before 2025), and 22 of 26 leafless
  episodes (0.85; estimated 0.96 by both, a shortfall with p of about
  0.01-0.02). Between the flanking negative flights the shares are 0.93 and
  0.96. Across all 2025 windows, estimates of 0.99 came true 0.86 of the time.
  Weak test: one species, five earlier years, no episode has a hand label
  inside, and two flowering episodes are single flights. Only the BCI fit can
  be cut at 2025; the 22-site fit cannot as it stands, and the model's form
  was chosen with later data. Five April-August 2025 scenes under 75% cloud
  are missing from our archive. The figure places windows by start date,
  while `plot_ocm_observability.py` centers them (see the Fig. 4 wording note
  below). The `--detections` option for the detected half was tried only with
  made-up detections. Still to do: check the 2025 episodes by hand; rerun
  after retraining with `--nc4`, `--crown-series` and `--detections`.

- **Row 5, built 2026-12-28** (`scripts/score_flora_layer1.py`, commit
  `5f9d937`; `results/20261228_flora_layer1`). Of 299 species alive in the
  2015 census, 163 reach the canopy (a stem of at least 30 cm DBH, 137
  species, or a mapped crown, 148). Of the 163, 42 pass layer 1 for leaf loss
  (32 fully and 10 partly deciduous, from Condit et al. 2000 and the Park
  series; 32% of basal area and 48% of AVUELO crown area), 91 are not
  deciduous (63 of them only because Condit et al. do not list them) and 30
  are unknown. 20 pass for flowering, meaning hand-labeled as flowering in at
  least three crowns (the agent's threshold); 25 more have one or two such
  crowns. 13 pass both. Of the 20, flowering falls mostly on leafless dates
  in 3 (*Cavanillesia platanifolia*, *Tabebuia rosea*, *Cordia alliodora*).
  Against Table 1: 12 of the 13 leafless species above 0.5 pass
  (*Quararibea asterolepis* does not: peak leaf loss 37% against a limit of
  40%), and 2 of the 4 flowering species (*Jacaranda copaia*, *Tachigali
  panamensis*). ***Cordia bicolor* has no crown labeled as flowering out of
  43, so its Table 1 row needs checking**; *Luehea seemannii* has two. Hand
  labels call 25% of crowns of evergreen species leafless, so they were not
  used to set leaf class. Not obtained: Condit, Hubbell & Foster 1995
  Appendix 3 (the Smithsonian repository refused the download; habits from
  doi:10.25573/data.25620870 cover 123 of the 163), Park's Dryad tables, and
  flower position by species (Croat 1978 unread; ask BCI botanists). The
  flowering count changes with new labels, so the row is now "Partly".

- **Row 6, done 2026-12-28** (commit `f50e893`; `config/trap_species_codes.csv`
  holds all 577 rows of Table 4, and `scripts/trap_species.py` provides
  `trap_latin()` for the three scripts that each had a copy).
  `trap_latin()` now names all 79 trap codes with flowering events (5,235 of
  5,235 events; before, 43 codes and 3,472 events). Of the 36 added, 3 are
  trees and 33 are lianas, vines or mistletoes with no mapped crowns (1,669
  events), named as in Table 4 and not checked for synonyms; their growth
  form was assigned by the agent and needs a botanist's check. `MASN` and
  `MASO` share one name in Table 4. Trap species with mapped crowns rise from
  42 to 45 (*Protium tenuifolium* 18 crowns, *Inga acuminata* 2, *Garcinia
  recondita* 1). Fig. durations, the trap-drone comparison and Table 1 do not
  change. Median event length is 21 days for trees and 14 for lianas. For the
  paper: the Fig. durations caption says "the ten species with the highest
  shares", which holds only among species with at least 3 mapped crowns and
  15 trap-years; add that condition. Outputs: `figs/20261228_trap_names`.

- **Row 9, code built 2026-12-28; not yet trained**
  (`scripts/crown_date_holdout.py`, commit `683e682`; design in
  [planet_temporal_generalization.md](planet_temporal_generalization.md);
  evidence tables in `figs/20261228_crown_memory`). Each of the six temporal
  folds is trained twice, on the west or the east windows only (12 runs,
  about 3-4 GPU hours). Each model scores both halves of its held-out dates
  and of one fold of its training dates, so new dates, new crowns and both
  are compared on the same crown-dates with the same training size; the 85
  crowns touching both halves are dropped. Weaknesses: seen minus new crowns
  measures memory of the ground, an upper bound on memory of the crown;
  species learned in one half carry over; each model has half the training
  windows. Tested locally on 4 chips, 2 folds and 1 epoch. **Evidence from
  saved runs, without training:** the draft's 0.54 against 0.35 compares
  different measures (overlap between two flights' drone labels, against the
  detector's pixel IoU). On the same 143,475 crown-dates and the same
  measure, persistence and the detector overlap the labels equally (0.49 and
  0.50), with AUROC 0.80 and 0.86, **so that paper sentence needs
  rewording.** Recall is 0.81 (leafless) and 0.53 (flowering) when the crown
  was an event on the nearest training date, and 0.21 and 0.08 when it was
  never an event in training (133 and 188 crown-dates). False alarms are 0.32
  higher on crowns that were events on the nearest training date; a saved
  west-trained model that never saw those crowns shows 0.20, leaving an
  excess of 0.12 (95% interval 0.01-0.22). That model reaches a crown AUROC
  of 0.82 on new crowns and new dates, against 0.85 on crowns it had seen.
  This suggests memory explains only part of the skill, but cannot settle
  it: the two models differ in training size and the west model's training
  dates are at least 76 days away.

- **Row 10, code built 2026-12-28; not yet trained**
  (`scripts/spatial_halves.py`, `scripts/compare_spatial_temporal_tests.py`,
  commit `6b41439`; split in `config/spatial_halves/split_20261012.csv`;
  design in
  [planet_temporal_generalization.md](planet_temporal_generalization.md)).
  **Why 56 against 142:** an older chip set, not a filter. The 56 are the
  chips rated Good from the 2020-2023 Phantom flights; the 142 are the same
  files plus 70 Mavic and 16 later Phantom chips. The new split is at easting
  626,281.5, tests on the temporal test's own 284 windows, and keeps training
  windows 96 m from the line, so no pixel or scored crown is on both sides.
  Train west: 765 training crowns, 277 in the buffer, 735 test crowns (3,202
  leafless and 772 flowering crown-dates); train east: 762, 267 and 728
  (3,017 and 1,127). The drone classifier's held-out eastern 20% covers 37%
  of the east test width and 62% of the east training width; `collect`
  reports the two parts separately. Three tasks, about 1.5 GPU hours. Tested
  locally on 6 chips for 1 epoch with a reduced model. **Comparison from
  saved runs, at a score of 0.5:** temporal test on all 142 chips, precision
  0.50 and recall 0.41; temporal models on the older test's 56 east windows,
  0.47 and 0.36; the west/east model on those windows, 0.32 and 0.26. So the
  chip set explains 0.03 of the 0.17 gap in precision and 0.05 of the 0.15
  gap in recall. The rest is not space against time alone: the west/east
  model trained on 56 windows, a temporal fold on about 236.

- **Row 11, built 2026-12-28** (`scripts/eval_plots.py`, commit `a87a67d`;
  `figs/20261228_matching_eval`, with captions in `captions_drone.md` and
  `captions_planet.md`). One command per scale (`eval_plots.py drone`,
  `planet`, then `check`) draws matching figures: precision-recall and ROC,
  by species, by crown size, by season and by validation split, as
  `drone_eval_*` and `planet_eval_*`. The older figure scripts are untouched.
  Of 2,973 values, 2,948 match the older figures; 19 differ because
  `planet_eval_crown_size` puts bin edges in the upper bin and ranks by the
  highest detection score, and 6 belong to crowns with no species name, now
  left out. New: drone recall by season is 0.84 dry and 0.73 wet for leafless
  crowns (Planet 0.74 and 0.56), and 0.46 and 0.57 for flowering (Planet 0.36
  and 0.16). **The drone has no held-out-date panel:** 81% of the June 2026
  labels are on dates with training labels. Choices to know: species need at
  least 10 positive crown-dates on at least 4 crowns (31 species for drone
  leafless curves, against the paper's 34); intervals resample crowns, not
  flights, so they differ from the older ones; the Planet species, size and
  season figures keep the paper's rule (detections of at least 0.05 covering
  half the crown), with `_box` versions that score mapped crowns at 0.5,
  closer to the drone. After retraining, pass the new tables (`--labels`,
  `--nc4`, `--mavic-nc4`, `--planet-materials`); small code edits are needed
  for a drone held-out-date split, Mavic hand labels and a two-class
  detector. Not yet in the paper.

- **Row 12, done 2026-12-28** (tree-monitoring commit `29fe925`, paper commit
  `8985276`, not yet pushed to Overleaf or mirrored to the Google Doc;
  `figs/20261228_paper_clear100`). A crown now counts as seen only when all
  its pixels are clear, throughout the paper: 18 figures and Table 1 were
  remade, and the paper compiles. Not every script had defaulted to 100%:
  the held-out crown table and the event-layer summary used 90%, and the
  full-record peak dates used 50%, which the paper did not say. All now use
  100%. **Final:** the three `ocm_observability` figures, panels a and b of
  the durations figure, and Table 1's clear column. The mean chance of a
  clear view is 0.74-1.00 (was 0.75-1.00); in Table 1 only *Dipteryx
  oleifera* changes (flowering 0.75 to 0.74, leafless 1.00 to 0.99); clear
  dates per crown 117 to 116. **Remade again after retraining:** the
  temporal, spatial, sweep, species-detection, timing, peak and correlation
  figures and panel c of the durations figure. Detection stays at 73%
  (leafless) and 33% (flowering) with 3.3% false alarms; 11 cells of Table
  1's "one view" and "event" columns change by 0.01. Peak dates moved more,
  since they had used 50%: within 21 days, leaf loss 18 of 24 to 19 of 25
  species and flowering 3 of 7 to 4 of 7 (one species, *Luehea seemannii*,
  so fragile). The paper TODO is now "Test a stricter cloud margin": a wider
  margin and thin cloud the mask misses are untested.

- **Row 7, built 2026-12-28; the smoothing does not help**
  (`scripts/hmm_event_episodes.py`, commit `a989263`;
  `figs/20261228_hmm_episodes`). A two-state hidden Markov model per crown
  (continuous time, species rates shrunk to a pooled rate, labels allowed to
  be wrong) was scored on 38,912 labels not used to train the classifier, in
  5 folds by crown. Precision / recall on labeled crown-flights, flowering
  then leafless: threshold 0.21 / 0.47 and 0.63 / 0.50; bridge of one flight
  0.20 / 0.48 and 0.62 / 0.50; HMM posterior 0.31 / 0.30 and 0.64 / 0.42;
  runs of two or more flights 0.27 / 0.39 and 0.65 / 0.48. At the threshold's
  recall the HMM's precision is lower (0.13 and 0.45). It removes
  single-flight episodes (58% of flowering episodes to 3%) and more of its
  episodes are confirmed by a label inside (flowering 0.21 to 0.42, leafless
  0.64 to 0.85), but only by dropping events. It does not shorten *Dipteryx
  oleifera* flowering against hand labels (35 days to 35.5, labels 21.5) or
  raise the rank correlation with the leaf-cover series (0.51 over 248 crowns
  to 0.48 over 119). Split episodes explain part of the short leafless
  durations in *Cordia alliodora* only (60 days; 77 when seasons are not cut
  on July 1, since it is leafless about May-August; 91 with gaps filled). In
  *Ceiba pentandra* and *Luehea seemannii* the classifier misses 24% and 53%
  of labeled leafless flights outside any run, which smoothing cannot repair.
  **Recommendation (the agent's; Gary to decide):** keep the 0.5 threshold
  without bridging or trimming; for flowering durations drop single-flight
  runs, except in species with short displays such as *Handroanthus
  guayacan*; cut leafless seasons by species, not on July 1. Caveats: the
  transition variants and the two-flight rule were chosen after seeing the
  scores, labels are noisy (a flowering label repeats a week later one time
  in five), and the read-out error remains. Rerun after retraining:
  `--nc4`, `--labels`, `--train-gpkg`.

- **Row 8, code built 2026-12-28; no repeat trained yet**
  (`scripts/make_temporal_folds.py --seed`, `scripts/temporal_repeats.py`,
  `scripts/slurm/planet_temporal_repeats.sh`; fold files for seeds 1-3 in
  `config/temporal_repeats`). gattaca2 could not be reached from the Mac, so
  nothing was submitted and the Slurm script is untested on the cluster.
  `--seed` deals whole date blocks to random folds balanced on chips,
  instances and wet-season chips, and writes a block table shared by the
  drone and Planet models; without it the fold file is byte-identical to the
  committed one. For seeds 1-3, no chip's flight date is in the training
  split of its drone model. `temporal_repeats.py` queues, resumes and
  tabulates repeats within the two-GPU limit; tested with a stub `sbatch` and
  on 5 chips, 2 folds and 1 epoch, and its collector reproduces the published
  73% / 33% / 3.3%. **To run:** push, `git pull` on gattaca2, then
  `source config/temporal_cv_20261012.sh` and
  `python scripts/temporal_repeats.py submit --seeds 1,2,3` (`--dry-run`
  first); the commands to copy back and collect are in
  [planet_temporal_generalization.md](planet_temporal_generalization.md).
  Compare the spread with the two-seeds-same-folds difference (mAP@50 0.022,
  precision 0.026, recall 0.020). **Drone classifier gap:** the trainer
  already reads split files, but it still needs a job for 12 trainings per
  repeat, a seed, an option to run without wandb, a rule for the number of
  epochs, a wrapper that picks the held-out model for each flight, and a
  decision on the eastern 20%.

- **Row 13, done 2026-12-28** (paper commit `a6688a9`, not yet pushed to
  Overleaf or mirrored to the Google Doc; reruns in
  `figs/20261228_sunlight_timeline`). The draft now has the average-year
  sunlight figure with the Lutz tower and then the AVA tower, January 2020 to
  August 2026 (two-week means r = 0.82, was 0.75; per scene 0.48 over 1,850
  scenes, was 0.44 over 1,232; median sunlight 75% when clear and 55% when
  cloudy), the AVA citation (doi:10.60635/C3191Q), and the full-catalog
  satellite timeline with its counts confirmed. The 100% clear-crown rule
  does not affect the sunlight figure, which uses the share of plot pixels
  that are clear. The data section now says that 53% is the share of days
  with a scene we used (of 2,415 days from 2020-01-01), and adds the 529
  unused scenes and 71% of days since July 2023. "Daily" and "near-daily"
  were reworded in the abstract, introduction, layer 2 and discussion (for
  example "an image on most days"); **Gary to check these wording changes.**
  STRI has not quality-checked AVA solar records after early July 2025, and
  AVA has no usable record on 25 days in May-June 2025; both are stated in
  the paper. Still open: whether to draw sunlight with Fig. 4.

- **Row 4, built 2026-12-28** (`scripts/yellow_display_length.py`, commit
  `b9bb226`; `figs/20261228_guayacan_display_length`, with captions in
  `captions.md`). A yellow index on fully clear PlanetScope crown views found
  23 displays on 9 of the 15 mapped *Handroanthus guayacan* crowns; the agent
  viewed all 23 and 24 non-display days, and judged 21 real and 2 uncertain
  (one reader, who had seen the index values). **A display lasts about 3 days,
  plausibly 2-4**: mean 1.9 days (90% interval 1.4-3.0) for strong yellow, 3.1
  (2.2-3.9) for a middle threshold and 4.0 (3.7-4.7) by eye; the longest span
  seen is 4 days. Cloud leaves the upper bound above 7 days or open for 10 of
  the 21. This reconciles the sources: "1-2" and "two days" fit strong yellow,
  "2-3" the middle definition; use 2-4 in Fig. durations b. Crowns are partly
  in step: 11 bursts in 2021-2024 with 1-5 of up to 14 viewed crowns yellow,
  and a display seen in 18 of 99 crown-years. **The paper's 0.49 is the chance
  of detection, not of a clear view (0.86).** With a 3-day display the chance
  of a clear view is 0.60 from crowns (0.49-0.71) and 0.61 from the weather
  model, and of detection 0.23; for 1, 2 and 4 days the clear-view chances
  are 0.19, 0.45 and 0.71. **Trap events split at empty censuses:** *H.
  guayacan* barely changes (36 to 42 events, median 7 days both ways), so
  merging is not its problem. Over all species the median falls for 62 of 79
  (*Tachigali panamensis* 91 to 14 days, *Anacardium excelsum* 84 to 10.5,
  *Hura crepitans* 52.5 to 7), and Table 1 detection would fall for *Dipteryx
  oleifera* (0.44 to 0.33) and *Hura crepitans* (0.36 to 0.20); splitting at
  one empty census may over-split sparse catches. **To decide (Gary):**
  whether to adopt the split, and with one or two empty censuses. Not adopted
  in the pipeline or the paper. Rerun after new labels: the detection column
  only.

**Cluster runs on current labels (rows 8-10), 2026-12-28.** The Mac could not
reach gattaca2, so the jobs were sent through the Wigwag channel jpl #flower
to the agent on the JPL machine, which pulls this repo's `origin` as its
`public` remote. Row 8: train array 21205928 (18 tasks) and score array
21205929, submitted 2026-12-28; the first folds trained cleanly at about 55 s
per epoch, so about 6 h in all. Rows 9 and 10 were requested in messages 7 and
9 of that channel, to queue after it. Outputs go to
`~/Documents/tree-flowering/202610_temporal_{repeats,crownholdout,spatialhalves}`
on gattaca2 and have to be copied to Earth03/flower (without `*.pth`) before
each script's `collect` step can run on the Mac. **Not yet collected.**

**State at close of 2026-12-29 05:53 UTC (rows 8-10 still not collected).**
The record is in jpl #flower, threads 1, 7 and 9.

- Row 8 (repeats): done on the cluster, all 3 seeds trained and scored
  (arrays 21205928, 21205929).
- Row 9 (crown-and-date holdout): done, 12 of 12 runs (array 21207175), each
  with `done.json`, `metrics.jsonl`, `scores_e012.npz` and `scores_e025.npz`.
- Row 10 (west/east split): **failed** (array 21207432, 0 of 3 tasks). A GPFS
  outage on gattaca2 that evening left 140 of the 711 files of the chip set on
  `/scratch/tree-monitoring` unreadable (Input/output error), including 43 of
  the 142 chips. It needs a rerun, about 1.5 GPU h: either restore the chip set
  on `/scratch` from Earth03 first, or run on gn03, whose `/local` copy was
  complete. Nothing is queued on the cluster.
- `scripts/slurm/stage_chips.sh` used to carry on after a failed copy, which
  is how the row 10 tasks got as far as training with a partial chip set; it
  now stops the job (fixed on the Mac after the failure, not yet run on the
  cluster).

Next steps, from the Mac when gattaca2 is reachable:

```
F=/Volumes/Earth03/flower
rsync -a --exclude '*.pth' gattaca2:Documents/tree-flowering/202610_temporal_repeats/ $F/202610_temporal_repeats/
rsync -a --exclude '*.pth' gattaca2:Documents/tree-flowering/202610_temporal_crownholdout/ $F/202610_temporal_crownholdout/
python scripts/temporal_repeats.py collect --runs $F/202610_temporal_repeats --seeds 1,2,3 \
    --reference unseeded=$F/202610_temporal/temporal_cv.json,$F/figs/20261103_presentation/materials/temporal_eval_cache.npz \
    --reference seed1=$F/202610_temporal_seed1/temporal_cv.json
python scripts/crown_date_holdout.py collect --runs $F/202610_temporal_crownholdout \
    --six-fold-cache $F/figs/20261228_paper_clear100/materials/temporal_eval_cache.npz
```

Then rerun row 10 (`source config/spatial_halves_20261012.sh; python
scripts/spatial_halves.py submit`), copy `202610_temporal_spatialhalves` the
same way, and run `python scripts/spatial_halves.py collect --runs
$F/202610_temporal_spatialhalves` (and again with `--epoch 20`). Record the
three results in the status notes above and change "Code only" to `[x]`.

For the "Yes" items, write each script so that the full rerun is one command:
take the classification table, label table and outline set as arguments, and
keep the small-set choice (species, flights) as an option, not in the code.

## Experiments

### Flowering event durations from drone classifications (Antonio)

**Status:** first look done 2026-12-27 with the current classifications and
outlines (results below). To repeat after the new outlines and retraining.

**Question.** Can the drone classifications give the durations of flowering
events for individual crowns, to use as the likely event durations in the
observability analysis in place of the litter-trap durations?

**Why.** Two problems with the trap durations:

- A trap collects from several trees. Events are defined by species, trap and
  year, so one event can combine the flowers of more than one tree.
- Flowers and other parts can fall from the canopy after they were present on
  the crown, so dates in the trap don't match dates on the tree one to one.

**Idea.** Classify flowering in the drone images, for example in *Dipteryx
oleifera*, then measure how long each flowering event lasts in each individual
of a species. Use the spread of durations across individuals as the basis for
likely event durations.

**Depends on** the updated crown outlines, which Gary is working on with
Vicente (in progress as of 2026-12-22). The current ones are off by 0.7-4.6 m
on 90 of 106 Phantom flights and by about 1.5 m on Mavic flights
([data_sources.md](data_sources.md)).

**Time resolution is not a drawback.** Weekly flights have about the same
resolution as the weekly trap censuses, so switching sources changes little
there. This holds for the weekly flights (roughly 2023 on); earlier flights
were roughly monthly.

**Things to settle** (Claude's suggestions, not from the discussion):

- **Count durations the same way as the traps**, so the two compare directly,
  and start with the weekly flights. A flight sees only that day, while a trap
  collects all week, so displays that fall between flights are missed.
- **Classifier errors change the durations.** A missed flight splits an event
  in two, and a false alarm creates or lengthens one. Flowering average
  precision was 0.30 on crown-dates at their natural frequency, so check the
  events by eye or against labels before using them.
- **Compare with the traps** for the same species and years, to see how much
  longer the trap durations are.
- **Then rerun** the observability probabilities with the new durations, and
  update `observability_methodology.md` and the `Snakefile` if this becomes
  part of the pipeline.

**First look, 2026-12-27** (`scripts/drone_event_durations.py`; figures and
tables in `figs/20261227_drone_durations` on Earth03/flower). It uses the
current classifications, so the outline offsets and the sigmoid read-out
([handoff_drone_probability_readout.md](handoff_drone_probability_readout.md))
are still in them. It covers leaf loss as well as flowering.

- **Record.** 147 weekly flights, 2023-01-30 to 2026-01-20: three flowering
  seasons and three dry seasons. An episode is a run of flights on which a
  crown is called flowering (or leafless), P > 0.5. Its length lies between
  the span of its positive flights and the span between the negative flights
  on either side, 14 days apart for a run of one flight. To compare with the
  traps, a crown's duration in a season is 7 days times its positive flights.
- ***Dipteryx oleifera* flowering is measured well.** All 28 crowns flower.
  A crown is called flowering for a median of 42 days in a season (middle
  half 35-49; 72 crown-seasons), and only 6% of crown-seasons have a single
  flight. Onset is in late June in all three years (medians June 21, 24 and
  24), and 80% of crowns start within about five to seven weeks of each other.
  The species as a whole flowers for 9-11 weeks (middle 80% of crowns), about
  twice as long as one crown.
- **The traps do not give longer events than the crowns, they give more
  variable ones.** For *Dipteryx oleifera* the trap events have a median of
  21 days (middle half 7-56; 187 trap-years) and 29% last one census. A trap
  under the edge of a crown, or far from one, catches flowers in few weeks;
  a trap near several crowns catches them for longer than any one crown
  flowers. For *Jacaranda copaia* the two agree better (drone 21 days, traps
  28).
- **Against hand labels, the runs are about one flight too long at each
  end.** In crown-seasons with both, the classifier's span is 35 days and the
  labels' 21 for *Dipteryx oleifera* flowering, with the start a median of 8
  days earlier and the end 7 days later. Which is right is not known: the
  labels are not on every flight, and "yes" may need a stronger display than
  the classifier does.
- **For most other species the flowering episodes are mostly false alarms.**
  58% of closed flowering episodes are a single flight, and of the
  single-flight episodes with a hand label inside, only 9% are confirmed
  (26% for two or three flights, 41% for four or more). Flowering calls have
  a precision of 0.21 and a recall of 0.47 on labeled crown-flights that were
  not used for training. Usable now: *Dipteryx oleifera*, *Jacaranda
  copaia*, and perhaps *Zanthoxylum ekmanii* and *Tabebuia rosea*. The rest
  wait for the new labels.
- **Leaf loss works for more species.** Precision 0.63 and recall 0.50
  overall; 80% of episodes of four or more flights with a label inside are
  confirmed. Median days called leafless per crown and dry season, with the
  2014-2015 leaf-cover series in parentheses: *Dipteryx oleifera* 56 (61),
  *Hura crepitans* 42 (43), *Zanthoxylum ekmanii* 28 (27), *Tabebuia rosea*
  126 (165), *Cavanillesia platanifolia* 105 (157), *Cordia alliodora* 60
  (147), *Luehea seemannii* 21 (80), *Ceiba pentandra* 14 (49). Across the
  248 crowns in both, the rank correlation is 0.51. The drone is much
  shorter for the last three species, probably because the classifier
  misses flights and splits one event into several; this is not yet
  checked.
- **Clear Planet views, counted directly.** Of 79 closed *Dipteryx oleifera*
  flowering episodes on crowns in the Planet series, 77% have a fully clear
  view between the first and last positive flight and 90% between the
  flanking negative flights. The estimates in the paper are 0.74 (crown
  views with trap events) and 0.81 (NSRDB model). For its leafless episodes
  the shares are 87% and 96%.

Still to settle: the rule for joining runs split by one missed flight
(`--bridge 1` lengthens *Zanthoxylum ekmanii* from 15 to 27 days but barely
changes *Dipteryx oleifera*); whether to trim a flight from each end; and a
species list fixed by label agreement before the durations are used.

**Published durations to compare with** (literature search 2026-12-27; each
number was read in the source by a search agent, not rechecked by Gary):

- No paper gives per-tree flowering durations from repeated images for BCI
  species. Lee et al. 2023 (doi:10.1016/j.isprsjprs.2023.05.022) say their
  monthly flights cannot give onset, end or duration.
- Per-tree leafless durations exist for one year only: Park et al. 2025
  (doi:10.1111/1365-2435.70240), 48 species and 897 trees in 2014-2015,
  length = days with deciduousness above 40%, from 0 to 168.5 days
  (*Tabebuia rosea*). This is the leaf-cover series already used here.
- *Handroanthus guayacan* flowers for 2-3 days per tree (Sánchez-Azofeifa et
  al. 2011, doi:10.3390/s110403831; Wright et al. 2019,
  doi:10.1111/1440-1703.1017). *Jacaranda copaia* flowers for up to four
  weeks per tree and 3-4 months per population in Brazil (Maués et al. 2008,
  doi:10.1590/S0100-84042008000300015). *Dipteryx oleifera* flowers May to
  July on BCI as a population (Bonaccorso et al. 1980).
- Methods worth borrowing: a hidden Markov model over the classifier's
  probabilities, which removes single-flight flips (Taylor & Browning 2022,
  doi:10.3390/rs14020286); a state-space model with observation error for
  weekly status data (Clark et al. 2014, doi:10.1111/1365-2435.12309).

**Which plot species can be seen from above** (search 2026-12-27):

- Species list: the plot taxonomy of Condit et al. (doi:10.15146/R3FH61),
  328 accepted names; `data/Condit_ValidBCITaxa.tab` is this table.
- Stature: growth-form codes for 205 species in Condit, Hubbell & Foster 1995
  (doi:10.2307/2963497, Appendix 3: large tree, mid-sized tree, treelet,
  shrub), and maximum height in the Panama tree checklist (data
  doi:10.15146/R3M97W).
- Seen in drone images: the 2020 and 2022 crown maps (doi:10.25573/data.24784053;
  131 and 111 named species), and the AVUELO crown maps
  (doi:10.3334/ORNLDAAC/2517), which record flowering and leaf loss per crown.
- Leaf loss: Condit et al. 2000 (doi:10.2307/3236572) censused 139 canopy
  species and found 39 deciduous; they say understory species are seldom
  deciduous.
- No source lists flower position by species. Shrubs and treelets flower
  below the canopy by stature (for example *Hybanthus prunifolius*, *Faramea
  occidentalis*, *Psychotria*, *Piper*). Croat 1978 is the likely source for
  trunk-borne flowers and was not read.

**Trap locations.** The trap metadata (`data/METADATA BCI SEED RAIN
20210412.pdf`) describes where traps are but gives no coordinates: traps
1-200 are 13.5 m apart on alternating sides of 2.7 km of trails, 4-10 m from
the trail; traps 300-349 are in tree-fall gaps of 2002-2004. Coordinates
would be needed to match each trap to the crowns above it; ask Joe Wright.
Table 4 of the same PDF maps every trap code to the plot's six-letter code;
since 2026-12-28 `trap_latin()` names all 79 trap codes with flowering events
from it (see row 6 above).

**Traps and drone side by side (2026-12-28).** `drone_event_durations.py trap-compare`
draws, for one species, the censuses with flowers in each trap and the flights
called flowering for each crown on one time axis (2023-01-30 to 2024-09-16, the
overlap of the weekly flights and the trap record), the share of traps or crowns
with flowers on each visit, and the days with flowers per trap-year or crown-year.
Over the same two years: *Dipteryx oleifera* traps 21 d (IQR 14–52, 87 trap-years,
23% on one census) against crowns 42 d (28–49, 47 crown-years, 9% on one flight);
*Jacaranda copaia* traps 28 d (7–44, 76) against crowns 21 d (14–28, 126). The
population curves rise together; the traps keep catching flowers 3–6 weeks after
the last crown is called flowering. Figures: `trap_vs_drone_<species>.png`.

**Removing the trap lag (2026-12-28): a forward model fits, the correction does not
hold up.** `drone_event_durations.py trap-kernel` models the weekly share of traps
with flowers as the share of crowns called flowering, smeared by a geometric lag and
moved by a whole number of weeks, and inverts it. Fitted to 2023 and 2024 together
it describes the trap curve well (R² 0.89 for *Dipteryx oleifera*, 0.90 for
*Jacaranda copaia*, against 0.73 and 0.61 for a rescaled crown curve). *J. copaia*:
mean lag 14 d, no shift, so flower parts keep arriving about two weeks after the
crowns. *D. oleifera*: mean lag 34 d with the whole curve moved 28 d earlier, i.e.
the trap curve is wider than the crown curve on both sides, not only late. Fitting
one year and correcting the other fails: the parameters change between years
(*D. oleifera* 32 d / −28 d from 2023, 23 d / −14 d from 2024; *J. copaia* 14 d / 0
from 2023, 28 d / −35 d from 2024, when few crowns were called), and the corrected
curves are jagged. Two seasons are too few; a correction would need more overlap
years or traps matched to crowns. Figure: `trap_lag_kernel.png`.

The trap counts do not offer a way round this (checked 2026-12-28, not scripted).
Flower quantity in the trap file is recorded in steps (1, 10, 100) and at least
90% of *D. oleifera* flower records since 2023 are the lowest step, so late
trickles cannot be told from peak catches. Dropping censuses below 10% of a trap's
yearly peak moves the late edge of the *D. oleifera* trap record two weeks earlier
(90th-percentile date 2023-08-07 to 2023-07-24, drone 2023-07-26; 2024-08-19 to
2024-08-05, drone 2024-07-29) but cuts the median trap duration from 21 to 14 d,
further from the drone's 42 d. For *J. copaia* it moves the edge one week in 2023
and not at all in 2024.

What would make a correction possible: (1) the trap record after 2024-09-16, since
the weekly flights run to 2026-01-20 and would add the 2025 season; (2) trap
coordinates, to compare each trap with the crowns above it (see "Trap locations").
Until then, trap durations and end dates should be reported as trap quantities,
not converted to crown flowering.

### Test observability and detection on a held-out year (Antonio)

**Status:** not started. Waits for the new labels and outlines and for
retraining, and builds on the drone durations above.

**Question.** Do the estimated chances of observing an event match what happens
in a year that the estimate has not seen, and how many of the observed events
are then detected?

**Plan**

1. Take event dates and durations from drone classifications of single crowns,
   not from the litter traps.
2. Estimate the probability of a clear PlanetScope view, by start date and
   duration, from the years before the held-out year.
3. Take the drone events of the held-out year and check which had at least one
   clear view (observed). Compare that share with the estimate.
4. Of the observed events, check which the detector flagged (detected), and
   report detected events out of all events.

**Figure.** Like the *Dipteryx oleifera* figure (Fig. 4), with only the held-out
year's drone events drawn over the estimated probabilities: a circle around each
event that was observed, and a square around each that was also detected. It
shows observability and detectability, and how they relate, in one plot.

**Which year.** Gary first suggested 2026, and 2025 if 2026 is incomplete. Use
2025: the drone record used in the paper ends on 2026-01-20.

**Things to settle** (Claude's suggestions, not from the discussion):

- **Hold the year out of the detector too**, not only out of the probabilities.
  The present six folds hold out blocks of dates, so this needs its own run.
- **Number of events.** *Dipteryx oleifera* has 28 mapped crowns, so one year
  gives few events. Give intervals, and consider pooling several species.
- **Events at the ends of the year** need drone flights before and after, or
  their durations are cut short.
- The drone calls serve as the truth, so false flowering calls would count as
  missed events. Check the held-out year's events by hand.

### Clear fraction against measured sunlight (Antonio)

**Status:** done 2026-12-23 with `scripts/plot_sunlight_comparison.py`
(`sunlight_comparison`), and in the paper draft. It uses the OmniCloudMask clear
fraction and total sunlight as a share of the top-of-atmosphere value, so it
avoids the diffuse-only clear-sky value of `illumination.py`.

**Changed later on 2026-12-23** (Gary): the figure now shows only the average
year, without the panel matching each scene to its exact 15 minutes, and the
sunlight continues past the end of the Lutz record (2024-03-19) with the AVA
tower. In the paper since 2026-12-28 (row 13 of the table above).

- Average year, two-week means, January 2020 to August 2026: r = 0.82 (0.75 with
  Lutz alone).
- Sunlight is averaged over 9:49-11:21, which holds 90% of the scenes. The median
  pass is at 10:31, but it moved from 10:00 in 2023 to 11:19 in 2026. Averaging
  over 10:30-11:30 gives r = 0.87, but holds only 49% of the scenes (23% in
  2022).
- Averaging smooths the daily values a little: their standard deviation is 0.19
  over 9:49-11:21 and 0.20 over 10:30-11:30, against 0.22 for a single 15
  minutes.
- Scene by scene (not in the figure): r = 0.48 with the same 15 minutes and 0.50
  with that day's mean, over 1,850 scenes.
- Median sunlight is 0.75 of the top-of-atmosphere value when at least 90% of
  the plot is clear, and 0.55 when at most 10% is.

Still open: the paper's text, and the option of drawing the series behind Fig. 4.
The notes below are the original plan.

**Question.** Is cloud the main reason the canopy can't be seen? If so, the
clear fraction over the 50 ha plot should follow the sunlight measured on the
ground at the local time of the Planet overpasses.

**What exists.** `scripts/illumination.py` makes `solar_radiation_comparison.pdf`
(Step 6 of [observability_methodology.md](observability_methodology.md)). It
compares 10 am radiation from the Lutz Tower sensors (2001 to March 2024), as a
share of the expected clear-sky value, with the number of clear Planet
observations per day (2022-2023), and reports their correlation. Both are
averages by day of year with 10-day smoothing, so it tests whether the seasons
match, not whether individual days do.

**To do**

- Replace the old visibility classifier's counts with the OmniCloudMask clear
  fraction over the plot, and use the latest Planet scenes.
- Put it in the paper: method, result, figure and a citation for the sensor data.
- Possibly draw the sunlight series in the background of the *Dipteryx oleifera*
  observability figure (`ocm_observability_dipteryx`, Fig. 4 as of 2026-12-22,
  from `scripts/plot_ocm_observability.py`; figure chosen by Gary). Its
  background is already a gray heat map, so the series may need to be a thin
  line over it or a strip above it (Claude's note).
- Update `observability_methodology.md` and the `Snakefile` together.

**Things to settle** (Claude's suggestions, not from the discussion):

- **Add a same-day comparison.** Match each scene to the sensor reading nearest
  its acquisition time, over the period both cover. This tests the idea more
  directly than two seasonal averages, which can agree just because both follow
  the wet and dry seasons.
- **Check the clear-sky value.** The script divides by pysolar's
  `diffuse_underclear`, which by its name is the diffuse part only, while the
  sensors measure incoming solar radiation. Confirm which is right before
  calling the ratio a share of clear-sky radiation.

### Separate flowering from leaf loss (Antonio)

**Status:** not started.

**Now.** The drone imagery has separate flowering and deciduous classifiers.
Their probabilities are merged as `1 - (1 - p_flower)(1 - p_decid)`, and a crown
above 0.5 is an event. The Planet Mask R-CNN is trained on that one merged
class, so it can't say which event it found.

**Planet imagery (order decided by Gary, 2026-12-22).** Try to tell the two
events apart first. If that doesn't work, combine them into a single event type;
a single model for a generic event in the drone imagery may then make sense too.

**Drone imagery.** Gary's view from the discussion: keep training the two events
separately. We have separate labels for each, and it lets us evaluate each task
on its own, even if the two are merged into one event when labels are
transferred to Planet.

**Merging.** There may be a way to combine the events inside the drone model
itself, in place of the probabilistic OR.

**Possible experiments** (Claude's suggestions, not from the discussion):

1. **Planet, two classes.** Train the Mask R-CNN with flowering and leafless
   classes on the same temporal folds as the merged model. Compare detection of
   any event with the merged model, then measure how often the two are confused.
   Decide how to treat crowns that are flowering and leafless at once. Flowering
   is the rarer and harder class, so it may need reweighting.
2. **Drone, one model with two outputs.** A shared encoder with a flowering and
   a leafless output, trained on both label sets and skipping whichever label is
   missing. It keeps the separate evaluation Gary wants.
3. **Merging inside the model.** Add an "any event" output to (2), or predict
   four states (neither, flowering, leafless, both) and sum the last three.
4. **Drone, generic event only**, as the comparison for (2) and (3).

Compare all of them on the same held-out labels, against the present rule. That
rule treats the two events as independent, which they are not: some species
flower while leafless. It can also turn two weak scores into an event (0.3 and
0.3 give 0.51).

### Bootstrap the train/test splits, drone and Planet (Antonio)

**Status:** not started. What exists now:

| | Spatial test | Temporal test | Repeated splits |
|---|---|---|---|
| **Drone classifier** | One split: trained on the rest, tested on the eastern 20% (`geo_folds.csv`) | None by design. The June 2026 labels are an incidental check | No |
| **Planet Mask R-CNN** | One split: west for training, east for testing (56 chips) | 6 folds of whole date blocks (43 blocks of up to 14 days, 142 chips) | No. One fold assignment, two training seeds for some versions |

The Planet intervals we do have resample the test chips or scenes of a fixed
set of trained models. They miss the variation from training: two runs that
differ only in seed came out "significantly" different
([planet_temporal_generalization.md](planet_temporal_generalization.md)).

**To do**

- **Planet, temporal:** repeat the cross-validation over several random
  assignments of date blocks to folds, and report the spread.
- **Drone, temporal:** add an explicit temporal cross-validation, holding out
  dates, then repeat it the same way. So far we have only applied the models to
  newer images after training on an earlier set.
- **Spatial:** no bootstrap over splits. There is only one way to halve the
  50 ha plot into two nearly square parts. Say this in the paper.

**Things to settle** (Claude's suggestions, not from the discussion):

- **Keep date blocks whole** when reassigning folds, so neighboring dates stay
  on the same side. Avoid plain resampling with replacement of chips, which can
  put copies of one date in both training and test.
- **`make_temporal_folds.py` needs a random option.** It deals blocks in time
  order and has no seed.
- **Cost.** One six-fold Planet run took about 2-3 h with our two-GPU limit, so
  10 repeats would take about 20-30 h. The drone cost is not known yet.
- **The June 2026 labels are not a clean temporal test.** Only crown-dates
  inside a same-date training chip were dropped, so the same crowns may appear
  in training on other dates.
- **Spatial uncertainty is still possible in part.** Swap the halves (train
  east, test west) for a second estimate, and resample blocks of crowns within
  the test half for an interval.
- **Use the same date blocks for both models**, so that drone labels for a
  Planet test date never come from a drone model trained on that date.

### Choose the Planet detection score cutoff

**Status:** on hold; Gary is not deciding yet. Found 2026-12-22, after Gary noticed
that the dot in Fig. 10 sat at the end of the curve.

- **The dot was a bug.** `plot_temporal_eval.py` and `plot_spatial_eval.py` drew
  it at the last point of the curve (score 0.05), not at 0.5. Fixed, and the
  figures redrawn 2026-12-23. At 0.5, detection precision and recall are 0.50 and
  0.41 on held-out dates, and 0.32 and 0.26 on the held-out east.
- **The crown-level results also use 0.05.** `pred_frac` in `crown_table` counts
  every returned detection, though the script and the paper said 0.5. The text
  is corrected. The reported numbers are right for 0.05.
- **Effect of using 0.5**, from the saved crown table. The table has only each
  crown's highest score, so detection at 0.5 can be lower than shown, not higher:

| | 0.05 (now) | 0.5 |
|---|---|---|
| Leafless crown-dates detected | 73% | at most 65% |
| Flowering crown-dates detected | 33% | at most 24% |
| False alarms on crown-dates without an event | 3.3% | at most 1.6% |
| Flagged crown-dates that are events | 53% | about 67% |
| Median species correlation, leaf loss / flowering | 0.68 / 0.18 | about 0.70 / 0.16 |

- **Where 0.05 came from** (history searched 2026-12-22). It is torchvision's
  Mask R-CNN default. Commit `fce2639` (2026-05-12) made it an option and kept
  the default, while changing the overlap (0.5 to 0.3) and maximum-detections
  (100 to 300) settings. No commit or doc gives a reason such as too few
  positives at 0.5. The evaluation then kept every detection, which suits mAP
  and precision-recall curves, since those need the low scores.
- **We already use 0.5 elsewhere.** `apply_planet_maskrcnn.py` counts only
  detections scoring 0.5 or more in its crown statistics (`--det-thresh`), so
  the held-out results and the full-record series do not use the same rule.
- **Too few positives at 0.5?** On the held-out crown-dates, 7,922 are events.
  The detector flags 9,579 at 0.05 and at most 6,581 at 0.5, so 0.05 flags too
  many and 0.5 too few.
- If the cutoff changes, rerun the species, layers, timing and season figures
  and Table 1. A cutoff tuned on the training folds is a third option.

### Full precision-recall sweep for the Planet detector (Antonio)

**Status:** done 2026-12-23 on the existing fold models, with
`scripts/planet_pr_sweep.py`, and in the paper's supplement. Rerun it after
retraining.

- **All detections kept** (option 1): recall ends at 0.54 with precision 0.06, so
  46% of event crowns are never outlined at an IoU of 0.5.
- **Every mapped crown scored** (option 2, from its bounding box): the curve runs
  to a recall of 1, with average precision 0.58 and AUROC 0.89. At a score of 0.5,
  precision is 0.76 and recall 0.42.
- `temporal_eval_crowns.csv` repeats a crown within a window in 3,112 of 146,850
  rows (more than one outline with the same tag). The sweep keeps one of each;
  overall averages barely change.

**Problem.** The Planet precision-recall curve (Fig. 10 as of 2026-12-22,
`temporal_eval`) stops at a recall of 0.48, so it can't be compared with the
drone curves, which run to 1.

**Why** (from the code): `build_model` in `train_planet_image_maskrcnn.py` drops
detections scoring below 0.05 (`score_thresh`), removes overlapping ones
(`nms_thresh` 0.3) and keeps at most 300 per window. A crown with no detection
has no score, so it can't be ranked: 22% of event crown-dates have none. A
detection also has to match its crown at a mask IoU of 0.5.

**Options** (Claude's suggestions, not from the discussion):

1. **Lower the score cutoff to 0 and raise the detection cap.** These are
   settings at prediction time, so this can be tried on the existing fold
   models without retraining. The curve will go further, but probably not to a
   recall of 1, since some crowns may never be proposed or matched.
2. **Score every mapped crown.** Pass each crown's outline to the detector as a
   box, in place of its own proposals, so every crown-date gets a score. This
   gives a full curve on the same unit as the drone figure (crown-dates). It
   measures classification of known crowns, not finding them, so report it next
   to the detection curve.

## Questions for the team

- **Do the drones fly when it's raining or cloudy?** (Antonio; for the team that
  flies the drones.) **Status:** answered from the data 2026-12-23. They fly
  under cloud, but not in rain, and rain delays or postpones flights.
  Still to ask the team: is there a written weather rule, and can they share
  flight logs or photo times for the C3KW2X and mavic flights?
  - Source: `scripts/flight_weather.py`, with results in
    `results/flight_weather` on Earth03/flower. It compares STRI rain gauges and
    pyranometers at flights with the same clock time on days without a flight
    within 15 days. Sunlight is a share of a modeled clear sky.
  - **While flying** (90 phantom flights with photo times, 2018-04 to 2023-10):
    sunlight averaged 0.75, against 0.71 on other days (95% interval of the
    difference -0.01 to 0.07). One flight, 2019-11-28, had real rain (5.6 mm), and
    its photos stop from 10:05 to 11:00, around the rain. Six others had a single
    gauge tip (0.25 mm) at one of two gauges.
  - **Late starts:** 11 of the 90 flights started at 11:00 or later. Sunlight at
    8:30-10:30 averaged 0.35 on those days, against 0.78 on the others
    (p < 0.001), and 5 of the 11 had rain then, against 8 of 79 (p = 0.008).
  - **Postponed flights** (since 2023-02): of the days exactly a week after a
    flight, 8 of 9 with at least 1 mm of rain between 9:00 and 12:00 had no
    flight, against 29 of 91 with no rain. The rain difference remains when days
    are compared only within the same quarter (p = 0.03). Most skipped days (29 of
    41) were dry, so weather is not the main reason for a skip. 26 of the 41
    skipped flights were flown the next day.
  - What it means for the papers (Claude's note): the usual delay is a day or
    two, which is small against the weekly spacing, so weather should have little
    effect on the drone record's chances of observing an event or on flowering
    durations. Thick cloud during flights is rarer than on other days, but light
    still varies a lot from flight to flight.
  - This replaces an earlier note that the data showed no sign of a weather
    effect. That check used whole-day sunlight on 86 flight days and the median
    gap between flights, which hide delays of hours or a day.

## Figures

### General rule: matching drone and Planet evaluation plots

As much as possible, make the same set of performance plots for the drone and
the Planet data, in matching styles, so that a reader can easily compare the two
scales (Gary, 2026-12-22). Crown size is one example. Where things stand:

| Plot | Drone | Planet |
|---|---|---|
| Precision-recall and ROC | Fig. 7 and supplement | Fig. 11; full curve in the drone style in the supplement |
| By species | Supplement (June 2026 labels) | Fig. 11, left |
| By crown size | Supplement, same bins as Planet | Fig. 11, top right, and supplement |
| By season | None found | Fig. 11, bottom right, and Fig. 12 |
| Held-out dates | No designed test yet | Figs. 10-12 |
| Held-out area | Eastern 20% (Fig. 7, test split) | East of the plot (supplement) |

To make them comparable (Claude's suggestions): use the same unit (crown-dates),
bins, species order, colors (one for flowering, one for leafless), axis ranges
and names for measures; state each score cutoff; and draw both from one shared
plotting module. The two are scored against different truths, hand labels for
the drone and drone labels for Planet, so say that in the captions.

### Changes to single figures

The method that may replace it is in `observability_model.md` (built 2026-12-23, not yet
tested outside BCI).

**Satellite timeline (`planet_timeline`, supplement): redrawn 2026-12-23, in the
paper since 2026-12-28.** It now shows every scene in Planet's catalog, not only those we
used, because our search left out "preview" and most PS2 scenes (see
`data_sources.md`). New file in `figs/20261223_paper/`. When it goes in:

- Caption: PlanetScope scenes of the 50 ha plot by satellite and date, 2020-01-01
  to 2026-08-11. Each row is one satellite and each mark one scene, dark if used
  here and light if only in Planet's catalog: 395 scenes (240 used) from 68 PS2
  satellites (purple), 160 (148 used) from 22 PS2.SD satellites (green), and 2,120
  (1,758 used) from 296 PSB.SD satellites (orange). Bottom rows mark the days with
  at least one scene of any kind (blue, 1,566 of 2,415 days) and with at least one
  we used (black, 1,271 days).
- Data section: "1,271 of the 2,414 days (53%)" describes the scenes used, not how
  often the satellites pass. Since July 2023 there is an image on 71% of days.
- "Near-daily" in the introduction and discussion should be checked against this.

**Fig. 4 wording (`ocm_observability_dipteryx`): on hold, 2026-12-23.** The
methods, the Fig. 4 caption and the *Jacaranda copaia* supplement caption say
that windows start on the day of year shown. The code centers them on it. Hold
off fixing this, because the method may change (Gary). If the current method
stays:

- Change "starting on" to "centered on" in those three places.
- State the uncertainty. Crowns share the same clouds, so the 28 crowns x 6 years
  are worth about 6 independent years: a standard error of about 0.13 for 7-day
  windows, 0.07 for 14 days and 0.03 for 28 days.
- In `individual_trap_analysis.py`, move flowering events that last an odd number
  of weeks about 3 days earlier, since traps collect flowers from the week before
  each census. This changes species means by at most 0.06.

The calculation itself was recomputed independently and matches.

**Done 2026-12-23** (outputs in `figs/20261223_paper` on Earth03, and in the paper
draft): rotated monthly tiles; share of leafless episodes seen on one weekly
flight, by species (Fig. durations c); drone performance by species and crown size
(`plot_drone_eval_by_species.py`, with per-species precision-recall curves); and
the species correlation table and examples on held-out dates
(`plot_species_correlation_table.py`). Remake them after retraining. The notes
below are the original plans.

**Requiring 100% clear crowns** in place of 90% changes nothing that matters:
chances of a clear view fall by at most 0.005 in Table 1, and detection rates by
less than 0.1 percentage points. Decided 2026-12-24: use 100%. Done in the paper 2026-12-28 (row 12 of the
table above).

- **Rotate the monthly image tiles** (Antonio). In the right panel of the
  seasonal cloud cover figure (`planet_cloud_seasonality`, from
  `scripts/plot_study_area_figure.py`), put months along the horizontal axis
  and stack each month's tiles vertically, so it reads as an upright histogram.
  Clearest tiles go at the bottom and scene counts at the top of each column
  (confirmed by Gary).
- **Per-species precision-recall curves** (Antonio). The drone classifier figure
  (Fig. 7 as of 2026-12-22, `drone_classifier_pr`, from
  `scripts/plot_drone_classifier_eval.py`) pools all species. Keep those curves
  and add one per species in the background, thinner and lighter. Claude's
  notes:
  - Set a minimum number of positive crown-dates per species. The new labels
    have only 228 flowering positives over all species, and the test split 106,
    so few species may qualify for flowering.
  - Draw species curves for the new labels first; the test-split curves are
    nearly perfect, so species lines would overlap there.
  - Precision depends on how often a species is in an event, so differences
    between species are not all due to the classifier. List each species'
    positive rate next to its average precision in a table.
- **Same style for the two performance figures** (Antonio). Fig. 7
  (`drone_classifier_pr`, `scripts/plot_drone_classifier_eval.py`) and Fig. 10
  (`temporal_eval`, `scripts/plot_temporal_eval.py`) show similar things in
  different styles. Give them the same panels, axes, colors and labels. Claude's
  notes: put the shared plotting code in one place; the bar panel in Fig. 10 has
  no match in Fig. 7 and could become a table; the drone ROC curves are now in
  the supplement, while the Planet ROC curve is in Fig. 10.
- **Drone classification performance by species** (Antonio). Make a figure of
  how well the drone classifier does on each species, for flowering and for
  leaflessness. The numbers come from `scripts/compare_classifications_to_gt.py`,
  which writes `gt_vs_ml_report.html` and, in newer runs, `gt_vs_ml_by_species.csv`.
  Claude's notes:
  - **Use a current run, not the local HTML.** The copies in `reports/` and
    `reports_w_train/` are from 2026-06-29 and matched only 251 crowns. The
    held-out one has 1,817 flowering crown-dates, against 68,968 in Fig. 7. Its
    overall flowering precision is 0.70, against 0.18 in the larger set, so its
    species values would look too good.
  - **Few species qualify** at the report's minimum of 10 positives: 2 for
    flowering and 7 for leaflessness in the held-out June report. The current
    run should have more.
  - **Check *Cavanillesia platanifolia* and *Tachigali panamensis* flowering.**
    In the October held-out run (commit `659b786`) neither had any call above
    0.5, though crowns were still ranked fairly well (AUROC 0.87 and 0.76). The
    June report that includes training crown-dates also has none of the 27
    *Cavanillesia* flowering crown-dates detected.
  - Suggested form: precision and recall per species with intervals and the
    number of positives, matching the Planet species figure
    (`planet_species_detection`) so the two can be read side by side.
- **Correlations between the drone and Planet time series** (Antonio). Antonio
  liked the plots of timing differences (`planet_drone_peaks`), so keep those,
  and add the correlations:
  - **Main figure:** the table of correlations by species, as in the interactive
    page `phenology_corr_interactive.html` (`individual_phenology.py scales-html`),
    where clicking a cell shows the plots behind it.
  - **Example figure:** the plots from the page's right-hand side (scatter plot
    and time series) for a few cells.

  Claude's notes:
  - **Static versions exist** from `scripts/individual_phenology.py`:
    `phenology_corr_species_pearson` (the table, from `scales`), and
    `species_corr_scatter` and `species_corr_examples` (from `examples`). The
    latest set is in `figs/20261215b_updates` on Earth03 (5-day pairing).
  - **They are not held out.** They use a detector trained on chips from the
    whole period, while the correlations in Fig. 14 are held out. Remake the
    table from the held-out dates (62), or label it clearly. With few dates,
    the season-only columns may have too little data.
  - **Leave out the "All crowns" row.** Gary asked for species or individual
    level only.
  - **Fewer columns for print.** The page has nine; flowering, leaf loss and
    either event over all flights may be enough, with the rest in the supplement.
  - **Pick examples that show the range:** strong leaf loss (*Dipteryx
    oleifera*), the one good flowering case (*Jacaranda copaia*), and a failure
    (*Handroanthus guayacan* flowering).
  - Fig. 14 already shows four species' series and the spread of correlations,
    so decide which of its panels these would replace.
- **Clearer axes in the Planet species figure** (Fig. 11 as of 2026-12-22,
  `planet_species_detection`; from Gary's questions). Its axes, "share of clear
  crown-dates detected" and "detected", are recall per crown-date for the red
  and brown series, and the false alarm rate for the black and gray ones.
  Claude's suggestion: label them that way when the figure is redrawn. This
  recall (0.64 over both events) is not the 0.48 of Fig. 10, which is per
  detected outline and needs a mask IoU of 0.5 with the crown. Consider moving
  all 33 qualifying species to a supplementary figure.
- **Drone classification performance by crown size** (Antonio). Make the drone
  version of the top right panel of Fig. 11.

  **The analysis exists** (2026-10-13, commit `659b786`):
  `compare_classifications_to_gt.py --size-bins` writes metrics by crown size
  and a figure, `gt_vs_ml_by_size`, in
  `figs/20261013_updates/vicente_phantom_eval/heldout` on Earth03. Phantom
  flights, held-out labels:

  | Crown area | < 60 m² | 60-110 | 110-200 | >= 200 |
  |---|---|---|---|---|
  | Leafless, average precision | 0.43 | 0.51 | 0.68 | 0.83 |
  | Flowering, average precision | 0.20 | 0.28 | 0.32 | 0.34 |

  AUROC was 0.94-0.98 for leaflessness and about 0.9 for flowering in every bin.
  The smallest bin has only 15 flowering positives.

  **To do** (Claude's suggestions):
  - Plot recall, precision and false alarms with the same bins as the Planet
    panel (36, 50, 100, 200, 400, 800, 1600 m²), so the two can sit side by side.
  - Rerun after the crown outlines are corrected. A shift of 1-5 m misses much
    more of a small crown than of a large one, so part of the size effect may
    come from the outlines, not the classifier.
  - Report the share of positives per bin: average precision depends on it, and
    AUROC does not, which may explain why only one of them changes.
  - Add the Mavic flights.
