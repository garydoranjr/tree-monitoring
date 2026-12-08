# BCI crown portal (local version)

One site with a landing page and two apps on shared serving:

- **Labeling** (`/labeling/`): label flowering and leaf cover on tree crowns in
  the BCI 50 ha drone mosaics and correct crown outlines, with queues chosen
  from the drone classifier's predictions.
- **Review results** (`/results/`): compare, crown by crown, the drone
  classifier, the temporal Planet model and the labels made by eye, over the
  drone mosaics and the Planet scenes.

The design, including the hosted (AWS) version and the retraining loop on
gattaca2, is in
[docs/active_learning_labeling_design.md](../docs/active_learning_labeling_design.md).
This directory is the local version, for developing the pages before anything
is deployed. One Flask process stands in for the hosted services:

| Hosted | Local |
|---|---|
| S3 + CloudFront: the site | `static/`, served at `/`, `/labeling/`, `/results/`, `/shared/` |
| S3 + CloudFront: imagery and data | `<data-dir>/cogs/`, `planet/`, `results/`, served with range requests to signed-in users |
| API Gateway + Lambda | `/api/labeling/...` (`labeling/api.py`) |
| DynamoDB | `portal/data/portal.db` (SQLite, not in git) |
| Cognito with Google sign-in | a name typed on the sign-in screen |

Everything the results viewer shows is a static file, so hosted it needs no
compute; only the labeling tool has an API. Both apps read the same drone
mosaics from cloud-optimized GeoTIFFs in the browser, as they will from S3.

## Running it

In the `flower` environment, with `/Volumes/Earth03` mounted:

```sh
python portal/make_cogs.py            # once: browser copies of the mosaics (resumable)
python portal/labeling/build_db.py    # once: crowns, outlines, labels, predictions, queues
python portal/results/build.py        # once: results data and Planet layers (resumable)
python portal/server.py               # http://127.0.0.1:8060
```

The pages load OpenLayers, geotiff.js and plotly.js from a CDN, so they need
an internet connection. Edits to `static/` show on reload; the server restarts
itself when its Python files change.

The data directory is `/Volumes/Earth03/flower/portal/` (`--data-dir`): 46 GB
of drone COGs, 0.2 GB of Planet layers and the results data. The database is
kept on the local disk, in `portal/data/` (`--db`), because queries stall when
it shares the busy external drive. The first person to sign in becomes the
admin.

## Layout

| Path | Purpose |
|---|---|
| `server.py` | The shared server: pages, sign-in, imagery and data files, and the mount point of each app's API |
| `make_cogs.py` | Converts each flight's mosaic to an 8-bit RGB JPEG COG (quality 92) at native pixel size with overviews. Mavic mosaics go through the classifier's fixed color transfer (`config/crown_classification_mavic_mkl.yml`). One COG per flight date: phantom up to 2024-03-18, mavic after, global alignment. Used by both apps |
| `static/index.html` | The landing page |
| `static/shared/` | What every page uses: `shell.css` (colors, controls, header, the map / sidebar / bottom-panel layout), `shell.js` (sign-in, header and app links, dialog, the JSON helper, series colors), `map.js` (projection, drone COG sources, outline styles, scale readout) |
| `labeling/api.py` | The labeling API |
| `labeling/build_db.py` | Imports STRI's dated crown map, Vicente's and Paulino's labels, and the deployed classifier's per-crown predictions; then builds the queues. Re-running keeps labels and outline edits made in the tool |
| `labeling/task_queue.py` | The three queues (events to label, outlines to check, and disagreements between existing labels and the model) and task leases |
| `labeling/db.py` | Table definitions |
| `static/labeling/` | The labeling page |
| `results/build.py` | Writes the results viewer's static files: `results/<run>/data.json` (series, labels, scenes and outlines, from `scripts/make_crown_timeseries_html.py`) and one RGB, detection-score and cloud image per Planet scene (`planet/<run>/<scene>/`, rendered by `scripts/crown_viewer_imagery.py`) |
| `static/results/` | The results page |

To add an app: put its page in `static/<name>/`, list it in `APPS` in
`server.py` and in `Shell.APPS` in `static/shared/shell.js`, and call
`Shell.init('<name>')` from its script.

Series colors are fixed across the apps: flowering blue, leafless orange,
Planet aqua (`COLORS` in `shell.js`).

## Labeling notes

- **Crowns** are keyed by STRI's `GlobalID`. Predictions are keyed by stem
  tag, so crowns that share a tag with another crown have none.
- **Outlines** are stored per crown per flight, simplified to 0.15 m so they
  can be edited by hand (STRI's have several hundred points each). The outline
  in force on a flight is the newest version at the latest flight on or before
  it, so mavic flights, which have no outlines of their own, inherit the last
  phantom outline until someone saves one.
- **Labels** use the columns of `vicente_20260618_labels.csv`
  (`isFlowering`, `floweringIntensity`, `leafing`, `segmentation`) plus
  "not visible" and "dead or gone" flags. Saving again retires the earlier row
  rather than overwriting it.
- **Disagreement queue**: crown-dates that already have a label from a person
  (Vicente's or Paulino's) where the model's probability is at least 0.5 away
  from it, served largest gap first, to find wrong labels. A quarter each are
  "labeled flowering, model says no" and "labeled not flowering, model says
  yes"; half are leaf cover. The reviewer's answer is saved as a new label
  beside the original, never over it, and "Existing label is right" (A)
  saves the original values as the reviewer's own. The model was trained on
  most of these labels, so it tends to agree with them even when they are
  wrong; the queue will miss some errors outside the test area.
- **Holdout**: crowns east of the 80th-percentile easting of the training
  chips (the split of `scripts/vicente_dataset_geo_split.py`) are flagged as
  test data.
- A crown opens directly from a link: `/labeling/#tag=<stem tag>&date=<flight>`.

## Results notes

- The viewer is the per-crown page of `scripts/serve_crown_timeseries.py`
  rebuilt on the portal's shell. That script rendered image layers on request;
  here they are files, so the page works from S3.
- **Result sets ("runs")**: `build.py --run <name> --apply-dir ...` adds one
  and lists it in `results/runs.json`; the page shows a chooser when there is
  more than one. The default run, `cal`, is `202610_temporal_apply_cal` (the
  temporal Planet model on MODIS-calibrated scenes).
- **Drone layer**: the globally aligned mosaics of the labeling tool. The
  per-crown drone probabilities were computed on the locally aligned phantom
  mosaics, so an outline can sit a little differently on the image than it did
  when the crown was scored.
- **Outlines** are STRI's single 2022 crown map, the one the Planet model was
  applied with, not the per-flight outlines the labeling tool shows.
- **Planet layers** are registered to the drone mosaic by the build, scene by
  scene (`results/align.py`: masked cross-correlation of the Planet scene with
  the nearest flight's mosaic over clear pixels). The run's own coregistration
  (`scene_summary.csv`) accepted only 543 of 792 scenes and left the rest in
  raw Planet geometry, tens of meters off. `planet/<run>/align.json` records
  how far each scene was moved; a scene too cloudy to register stays where the
  run put it; the warning icon beside the date says "not aligned".
- **Planet crown scores are not corrected.** The apply run scored crowns on
  the scenes it could not coregister with no shift, so those scores (open
  circles, and a warning icon beside the date) were read away from the crown even
  though the image layers now line up.
- **Manual labels** come from the label files, not from the labeling tool's
  database, so labels made in the tool do not appear until that is wired up.
- A crown opens directly from a link: `/results/#<stem tag>`.

## Not built yet

Google sign-in, double-labeling for agreement, reviewer workflow, splitting
and merging crowns, adding a crown that is not on the map, label export for
gattaca2, prediction upload, results from labels made in the tool, and the
AWS deployment. See the design doc's build phases.
