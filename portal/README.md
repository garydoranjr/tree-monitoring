# BCI crown portal

One site, at **https://crownphenology.org** and runnable locally, with a
landing page and three tools on shared serving:

- **Review results** (`/results/`): compare, crown by crown, the drone
  classifier, the temporal Planet model and the labels made by eye, over the
  drone mosaics and the Planet scenes.
- **Labeling** (`/labeling/`): label flowering and leaf cover on tree crowns in
  the BCI 50 ha drone mosaics and correct crown outlines, with queues chosen
  from the drone classifier's predictions.
- **Admin** (`/admin/`): add people by email address and choose which tools
  each of them can open.

The design, including the retraining loop on gattaca2, is in
[docs/active_learning_labeling_design.md](../docs/active_learning_labeling_design.md).

## Access

Only people an admin has added can sign in, and each person has a set of
tools: Review results, Labeling, Admin. New people get Review results unless
the admin ticks more. The header, the landing page and the links between
tools show only what the person may open (no "Open this crown in the labeling
tool" without Labeling), and the server enforces the same: the labeling and
admin APIs check the tool, and the imagery and results files need Review
results or Labeling. A change to someone's tools applies on their next page
load; removing someone signs them out.

## Hosted and local

The same server code (`app/`) runs in both places:

| | Hosted (AWS, us-east-1) | Local |
|---|---|---|
| Pages (`static/`) | S3 behind CloudFront, public (they hold no data) | Flask, port 8060 |
| Imagery and results (`cogs/`, `planet/`, `results-data/`) | The same private bucket; CloudFront serves them only to browsers holding signed cookies, which the function issues at sign-in for 24 hours | Flask, to signed-in users |
| `/api/*`, `/auth/*` | One Lambda function (`crownphenology-api`) behind CloudFront | Flask |
| Labels, outline edits, queue, users | DynamoDB table `crownphenology` | `portal/data/store.db` (SQLite, not in git) |
| Reference data (imported labels and outlines, predictions) | `labeling-data/` in the bucket, read by the function | `<data-dir>/labeling-data/` |
| Sign-in | Cognito: the admin console creates the account and Cognito emails a temporary password. Google sign-in can be added to the same pool | An email address typed on the sign-in screen; the first becomes the admin |

## Running it locally

In the `flower` environment, with `/Volumes/Earth03` mounted:

```sh
python portal/make_cogs.py            # once: browser copies of the mosaics (resumable)
python portal/labeling/build_db.py    # once: crowns, outlines, labels, predictions, queues
python portal/results/build.py        # once: results data and Planet layers (resumable)
```

Then, in the portal's own environment (`python -m venv portal/.venv &&
portal/.venv/bin/pip install flask boto3 apig-wsgi rsa`):

```sh
portal/.venv/bin/python portal/app/export.py files                    # once: labeling reference files
portal/.venv/bin/python portal/app/export.py seed --admin you@x.org   # once: queues and the admin
portal/.venv/bin/python portal/app/main.py                            # http://127.0.0.1:8060
```

The pages load OpenLayers, geotiff.js and plotly.js from a CDN, so they need
an internet connection. Edits to `static/` show on reload; `--debug` restarts
the server when its Python files change.

The data directory is `/Volumes/Earth03/flower/portal/` (`--data-dir`): 43 GB
of drone COGs, 0.2 GB of Planet layers, the results data and 0.6 GB of
labeling reference files.

## Deploying

`deploy/deploy.sh` (AWS CLI, default profile, account 685150756655) is
re-runnable; each step changes only what differs. Everything except DNS is in
the CloudFormation stack `crownphenology` (`deploy/template.yaml`).

```sh
portal/deploy/deploy.sh code     # after changing app/ or static/: function + pages
portal/deploy/deploy.sh data     # after rebuilding cogs, results or the labeling files
portal/deploy/deploy.sh seed     # after rebuilding the queues (build_db.py)
```

First-time order: `secrets`, `cert` (then the two validation records at
Cloudflare), `stack`, `site`, `data`, `seed` and `invite` with
`ADMIN_EMAIL=...`.

- **DNS** is at Cloudflare, not in the stack: `crownphenology.org` and `www`
  are CNAMEs to the CloudFront name, with Cloudflare's proxy off, plus the
  certificate's two validation records. `www` redirects to the bare domain.
- **Secrets** are in SSM Parameter Store under `/crownphenology/`: the session
  key, the key that signs the data cookies, and the header value CloudFront
  sends so that nothing else can call the function's URL.
- **Publishing a rebuilt queue**: `build_db.py` then `deploy.sh seed` replaces
  the open tasks; labels, outline edits, finished tasks and users are kept.
  The page's "rebuild queues" button is local-era and is hidden.
- **New predictions or imported labels**: `export.py files` then
  `deploy.sh data`. The function caches reference files for 5 minutes.
- **Backups**: the table has point-in-time recovery (35 days). The bucket and
  table are kept if the stack is deleted.
- **Google sign-in, later**: add Google as an identity provider on the user
  pool and to the app client's `SupportedIdentityProviders`; access is still
  decided by the people list, by email address.

## Layout

| Path | Purpose |
|---|---|
| `app/main.py` | The server: builds the app for Lambda (`cloud_app`) or for local use (`local_app`, which also serves the pages and data files) |
| `app/auth.py` | Sign-in (Cognito hosted page, or a typed email locally), the session cookie, the signed cookies for data files, and the per-tool access check |
| `app/labeling.py` | The labeling API: reference files overlaid with what people have saved |
| `app/i18n.py` | The server's own messages (API errors, sign-in pages) in Spanish; the language comes from the `portal_lang` cookie the pages set, else Accept-Language |
| `app/admin.py` | The admin API: people and their tools; creates and removes Cognito accounts |
| `app/store.py` | The key-value store, with the same interface over DynamoDB and SQLite |
| `app/export.py` | Turns the build database into the reference files (`files`) and the store's queues and first admin (`seed`) |
| `deploy/` | `template.yaml` (CloudFormation) and `deploy.sh` |
| `make_cogs.py` | Converts each flight's mosaic to an 8-bit RGB JPEG COG (quality 92) at native pixel size with overviews. Mavic mosaics go through the classifier's fixed color transfer (`config/crown_classification_mavic_mkl.yml`). One COG per flight date: phantom up to 2024-03-18, mavic after, global alignment. Used by both apps |
| `static/index.html` | The landing page |
| `static/shared/` | What every page uses: `shell.css` (colors, controls, header, the map / sidebar / bottom-panel layout), `shell.js` (sign-in, header and app links, dialog, the JSON helper, series colors), `map.js` (projection, drone COG sources, outline styles, scale readout), `i18n.js` with `strings.en.js` and `strings.es.js` (the pages' text in English and Spanish; see Languages) |
| `tools/check_strings.py` | Checks that the English and Spanish strings match each other and the pages |
| `labeling/build_db.py` | Imports STRI's dated crown map, Vicente's and Paulino's labels, and the deployed classifier's per-crown predictions into the build database (`portal/data/portal.db`); then builds the queues. `app/export.py` publishes the result |
| `labeling/task_queue.py` | The three queues (events to label, outlines to check, and disagreements between existing labels and the model) and task leases |
| `labeling/db.py` | Table definitions |
| `static/labeling/` | The labeling page |
| `results/build.py` | Writes the results viewer's static files: `results/<run>/data.json` (series, labels, scenes and outlines, from `scripts/make_crown_timeseries_html.py`) and one RGB, detection-score and cloud image per Planet scene (`planet/<run>/<scene>/`, rendered by `scripts/crown_viewer_imagery.py`) |
| `static/results/` | The results page |
| `static/admin/` | The admin console |

To add a tool: put its page in `static/<name>/`, list it in `TOOLS` in
`app/auth.py`, `PAGES` in `app/main.py` and `Shell.APPS` in
`static/shared/shell.js`, and call `Shell.init('<name>')` from its script,
which returns nothing when the person lacks the tool.

Series colors are fixed across the apps: flowering blue, leafless orange,
Planet aqua (`COLORS` in `shell.js`).

## Languages

The portal is in English and Spanish. A page shows the language chosen in
the menu at the top right (the person icon), else the first of the browser's
languages the portal has, else English. The choice is kept in the browser
(`localStorage`) and, once signed in, on the account (`lang` on the user's
item, through `POST /api/prefs`), so it follows the person to other devices;
the account's choice wins. Before signing in, the sign-in box has its own
English | Español switch. *Automatic (browser)* goes back to following the
browser.

Not translated: species names, tags, dates (ISO), run titles from
`runs.json`, the model name, label source keys in the Progress dialog, and
Cognito's sign-in page (the classic hosted UI has no Spanish; the sign-in box
says so). The invitation email is in English and then Spanish
(`InviteMessageTemplate` in `deploy/template.yaml`).

To add or change text:

- In HTML, give the element a key: `data-i18n="key"` for its text,
  `data-i18n-html` for text with markup, `data-i18n-title`,
  `data-i18n-placeholder`, `data-i18n-aria-label`. Keep the English in the
  HTML too.
- In JS, use `t('key', {name: value})`. `{name}` is filled from the values.
  A string given as `{one: ..., other: ...}` is chosen by the value `n`.
- Add the key to both `static/shared/strings.en.js` and `strings.es.js`, then
  run `python portal/tools/check_strings.py`. It must report no problems.
- Server messages: wrap the English in `_()` (`app/i18n.py`) and add the
  Spanish to `ES` there.

The Spanish uses *usted*. Its terms follow the Spanish labeling tool Paulino
used, which mapped answers to Sí / No / Quizás and Sin revisar
(`scripts/compare_classifications_to_gt.py`), and STRI usage:

| English | Spanish |
|---|---|
| crown | copa |
| tag (stem tag) | placa |
| label (noun / verb) | etiqueta / etiquetar |
| flowering; flowering: yes / maybe / no | floración; en flor: sí / quizás / no |
| leaf cover | cobertura de hojas |
| leafless | sin hojas |
| outline | contorno |
| outline fit: good / okay / bad | calidad del contorno: buena / aceptable / mala |
| flight; drone | vuelo; dron |
| Planet scene; clear | escena de Planet; despejada |
| event / no event | evento / sin evento |
| queue (Event queue, Outline queue) | cola (Eventos, Contornos) |
| Review results; Labeling; Admin | Revisar resultados; Etiquetado; Administración |
| sign in / sign out | iniciar / cerrar sesión |

A native speaker (Paulino or Vicente) has not yet reviewed the Spanish.

## Labeling notes

- **Crowns** are keyed by STRI's `GlobalID`. Predictions are keyed by stem
  tag, so crowns that share a tag with another crown have none.
- **Outlines** are stored per crown per flight, simplified to 0.15 m so they
  can be edited by hand (STRI's have several hundred points each). The outline
  in force on a flight is the newest version at the latest flight on or before
  it, so mavic flights, which have no outlines of their own, inherit the last
  phantom outline until someone saves one.
- **Outlines and images are in different frames on most flights.** The
  imported outlines (STRI's dated map) were drawn on the C3KW2X local mosaics.
  The COGs are global mosaics: C3KW2X for the 16 flights from 2023-10-31 to
  2024-03-18, which fit to within about 1 m; 24782016 for the 90 earlier
  flights, which are off by 0.7-4.6 m depending on the flight; and mavic,
  about 1.5 m off. Outline edits are saved in the frame of the COG they were
  drawn on. See "Which crown outlines fit which drone mosaics" in
  [docs/data_sources.md](../docs/data_sources.md).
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
  per-crown drone probabilities were computed on the 24782016 locally aligned
  phantom mosaics with the dated map, which was drawn on the C3KW2X local
  mosaics, so the scored crown can be 1-5 m from the outline shown.
- **Outlines** are STRI's single 2022 crown map, the one the Planet model was
  applied with, not the per-flight outlines the labeling tool shows. It was
  drawn on the 24782016 global mosaic of 2022-09-29 and fits that flight
  exactly. On other flights it is off by however far that flight's mosaic
  sits from 2022-09-29: under 1 m near 2022, about 3 m on the C3KW2X flights,
  about 6 m on 2023-10-24. See "Which crown outlines fit which drone mosaics"
  in [docs/data_sources.md](../docs/data_sources.md).
- **Planet layers** are registered to the drone mosaic by the build, scene by
  scene (`results/align.py`: masked cross-correlation of the Planet scene with
  the nearest flight's mosaic over clear pixels). The run's own coregistration
  (`scene_summary.csv`) accepts 588 of 792 scenes (543 before the 45
  re-registered scenes were re-scored on 2026-12-08) and leaves the rest in
  raw Planet geometry, often tens of meters off. `planet/<run>/align.json` records
  how far each scene was moved; a scene too cloudy to register stays where the
  run put it; the warning icon beside the date says "not aligned".
- **Planet crown scores are not corrected.** The apply run scored crowns on
  the scenes it could not coregister with no shift, so those scores (open
  circles, and a warning icon beside the date) were read away from the crown even
  though the image layers now line up.
- **Manual labels** come from the label files, not from the labeling tool's
  store, so labels made in the tool do not appear until that is wired up.
- A crown opens directly from a link: `/results/#<stem tag>`.

## Not built yet

Google sign-in, double-labeling for agreement, reviewer workflow, splitting
and merging crowns, adding a crown that is not on the map, label export for
gattaca2 (labels made in the tool are only in DynamoDB so far), and results
from labels made in the tool. See the design doc's build phases.
