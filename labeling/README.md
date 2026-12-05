# Crown labeling tool (local version)

A browser tool for labeling flowering and leaf cover on tree crowns in the BCI
50 ha drone mosaics and for correcting crown outlines, with label queues
chosen from the drone classifier's predictions. The design, including the
hosted (AWS) version and the retraining loop on gattaca2, is in
[docs/active_learning_labeling_design.md](../docs/active_learning_labeling_design.md).

This directory is the local version, for developing the interface before
anything is deployed. One Flask process stands in for the hosted services:

| Hosted | Local |
|---|---|
| S3 + CloudFront (site and imagery) | `static/` and `<data-dir>/cogs/`, served with range requests |
| API Gateway + Lambda | the `/api` routes in `server.py` |
| DynamoDB | `labeling/data/labeling.db` (SQLite, not in git) |
| Cognito with Google sign-in | a name typed on the sign-in screen |

The browser reads the mosaics directly from cloud-optimized GeoTIFFs, as it
will from S3, so imagery behaves the same in both versions.

## Running it

In the `flower` environment, with `/Volumes/Earth03` mounted:

```sh
python labeling/make_cogs.py     # once: browser copies of the mosaics (resumable)
python labeling/build_db.py      # once: crowns, outlines, labels, predictions, queues
python labeling/server.py        # http://127.0.0.1:8060
```

The page loads OpenLayers and geotiff.js from a CDN, so it needs an internet
connection. Edits to `static/` show on reload; the server restarts itself when
its Python files change.

The COGs live in `/Volumes/Earth03/flower/labeling/cogs/` (`--data-dir` on
each command). The database is kept on the local disk, in `labeling/data/`
(`--db`), because queries stall when it shares the busy external drive. The first person to sign in becomes the admin.

## Files

| File | Purpose |
|---|---|
| `make_cogs.py` | Converts each flight's mosaic to an 8-bit RGB JPEG COG (quality 92) at native pixel size with overviews. Mavic mosaics go through the classifier's fixed color transfer (`config/crown_classification_mavic_mkl.yml`). One COG per flight date: phantom up to 2024-03-18, mavic after, global alignment |
| `build_db.py` | Imports STRI's dated crown map, Vicente's and Paulino's labels, and the deployed classifier's per-crown predictions; then builds the queues. Re-running keeps labels and outline edits made in the tool |
| `task_queue.py` | The three queues (events to label, outlines to check, and disagreements between existing labels and the model) and task leases |
| `db.py` | Table definitions |
| `server.py` | The API and static file server |
| `static/` | The page: `index.html`, `style.css`, `app.js` |

## Data model notes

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

## Not built yet

Google sign-in, double-labeling for agreement, reviewer workflow, splitting
and merging crowns, adding a crown that is not on the map, label export for
gattaca2, and prediction upload. See the design doc's build phases.
