# Active-learning labeling tool for BCI 50 ha drone crowns: design

## 1. What exists today (from the repo)

| Item | Current state |
|---|---|
| Imagery | 106 Phantom mosaics (2018-04 to 2024-03, about 1.2 GB each, 4.5 cm) and 96 Mavic mosaics (2024-03 to 2026-01, 3.1-4.9 GiB each, 4.7 cm). Global-aligned set is about 507 GB, on Earth03 and on gattaca2 `/scratch/tree-monitoring/stri`. Not cloud-optimized (no overviews) |
| Crowns | STRI maps only; no segmentation model is trained here. Dated map: 2,345 crowns x 106 dates, persistent `GlobalID`, ForestGEO `tag`, `latin`. Mavic dates reuse the 2024-03-18 polygons (`scripts/make_mavic_crown_dates.py`) |
| Event model | Two SegFormer-b0 models (flowering, deciduous), 15 MB each; `scripts/train_drone_image_segformer.py`, deployed by `scripts/crown_classification.py` through `run_crown_pipeline.sh` as Slurm arrays on CPU, about 2.2 crowns/s (about 18.5 min per mosaic per model, 4 CPUs, 16 GB) |
| Labels | 85,025 crown-date labels (`isFlowering` yes/no/maybe, `leafing` 0-100, `floweringIntensity`, `segmentation` good/okay/bad); only 691 flowering "yes". 1,543 training chips with an eastern-20% geographic holdout (`geo_folds.csv`) |
| Tooling | Read-only Flask crown viewer; Vicente's labeling app is outside the repo; Labelbox access is gone. No active-learning, Docker, or cloud code |

The candidate pool is about 474,000 crown-dates (2,345 crowns x 202 dates), of
which about 80,000 are labeled.

## 2. Goals and non-goals

Goals
- Label flowering and leafing per crown per date, in the existing schema, so
  the 85k existing labels import unchanged and the current mask and training
  scripts keep working.
- Edit crown outlines per date, starting from the automatic outline.
- Prioritize what to label by model uncertainty (active learning).
- Re-train, evaluate, and re-deploy over all dates on gattaca2, with one
  command to pull labels and one to publish results.
- 5-20 users, Google log-in, an allowlist, and labeler / reviewer / admin roles.
- Hosting cost of a few dollars a month, and nothing extra per retrain.

Non-goals (phase 1)
- Retraining a crown segmentation model (phase 2, section 9).
- Planet imagery, the AVA plot, and whole-island mosaics.
- Public or volunteer access.
- Any model training or inference in the cloud.

## 3. Architecture

```
            ONLINE (AWS, serverless)                     OFFLINE (gattaca2)

Browser (SPA: OpenLayers + polygon editor)
   |  Google log-in via Cognito
   v
CloudFront --- S3 static site
   |       \-- S3 browser imagery (JPEG COGs) <------ push: new COGs
   v
API Gateway --> Lambda (Python) --> DynamoDB
                   |
                   |-- nightly label export --> S3 ---> pull: label snapshot
                   |                                      |
                   |                                      v
                   |                            Slurm: cut chips, train,
                   |                            evaluate + gate, infer all dates
                   |                                      |
                   \-- on upload: load predictions, <--- push: per-crown predictions,
                       rebuild label queue                model metrics
```

The two halves share only files in one S3 bucket. The tool never calls
gattaca2 and gattaca2 never calls the tool's API, so labeling keeps working
when the cluster is down or the queue is long; the label queue just stays on
the previous model's predictions until the next push.

Online side

- **Imagery: cloud-optimized GeoTIFFs read directly by the browser.** Each
  mosaic is converted once, on gattaca2, to an 8-bit RGB JPEG COG with
  overviews (about 100-200 MB each, about 35 GB total) and uploaded.
  OpenLayers reads windows with range requests through CloudFront, so there
  is no tile server. Mavic mosaics get the existing fixed color transfer
  (`config/crown_classification_mavic_mkl.yml`) at conversion time.
- **The original mosaics are not uploaded.** Training and inference read them
  from `/scratch/tree-monitoring/stri` as they do now.
- **Database: DynamoDB (on-demand).** The data is small (under 1 GB) and
  access is by key (crown, date, task). Conditional writes give task locking.
  Alternative: Aurora Serverless v2 with PostGIS, if you want SQL and spatial
  queries; it pauses when idle but costs more and takes about 15 s to wake.
- **Auth: Cognito user pool with Google as identity provider.** A pre-sign-up
  Lambda rejects emails not on the allowlist. Cognito groups hold the roles.
- **Infrastructure as code:** AWS CDK (Python), in a new `infra/` directory.

Offline side

- A new `scripts/labeling_sync.py` with `pull` and `push` subcommands, using
  an AWS access key limited to reading the export prefix and writing the
  imagery and predictions prefixes.
- The existing Slurm pipeline, extended as in section 7.
- Assumption to verify: gattaca2 can reach S3 over HTTPS (it already pulls
  from Google Drive with `scripts/drive_folder_sync.py`). If only the login
  node can, the sync steps run there and the Slurm jobs stay offline.

## 4. Data model

| Table | Key | Contents |
|---|---|---|
| `crowns` | `GlobalID` | tag, species, centroid, holdout flag (eastern 20%) |
| `mosaics` | date | sensor, COG path, alignment status |
| `outlines` | `GlobalID` + date, versioned | polygon (GeoJSON, EPSG:32617), source (STRI / propagated / edited), author, parent version |
| `labels` | `GlobalID` + date + user, versioned | `isFlowering`, `floweringIntensity`, `leafing`, `segmentation`, "not visible" / "dead or gone" flags, notes, time spent |
| `predictions` | `GlobalID` + date + model version | flowering and deciduous probability, uncertainty score |
| `tasks` | queue + priority | crown-date, reason selected, lease owner and expiry, status |
| `models` | task + version | label snapshot used, holdout metrics, deployed flag, date published |

Labels and outlines are append-only: an edit writes a new version, so every
training run can name the exact label snapshot it used and edits can be undone.

A nightly Lambda writes a dated snapshot of labels (CSV in the
`vicente_20260618_labels.csv` column layout) and outlines (GeoParquet) to S3.
That snapshot is both the backup and what gattaca2 pulls.

## 5. Labeling interface

- **Crown view (main):** the selected crown as a strip of chips across dates
  with the model's probability time series beneath it. Labelers can set labels
  for one date or a run of dates with keyboard shortcuts.
- **Outline editing:** drag vertices, redraw, copy the outline from the
  previous or next date, shift the whole outline (for mosaic misalignment),
  split, merge, and mark a crown dead or absent. A corrected outline is offered
  as the starting point for later dates until it is edited again.
- **Map view:** the full mosaic for a date with outlines colored by prediction
  or label status, for context and for finding unmapped crowns.
- **Multi-user:** a task is leased to one user for 15 minutes; about 5% of
  tasks go to two users to measure agreement; reviewers resolve disagreements
  and "maybe" labels.
- **Admin:** queue composition, per-user progress, the deployed model version
  with its metrics, and the number of new labels since that model was trained
  (the cue to run a retrain).

## 6. Active learning

The unit is one crown on one date. Each time predictions are published the
queue is rebuilt as a mix, with adjustable shares:

| Share | Selection | Purpose |
|---|---|---|
| 40% | Probability nearest the decision threshold, per model | Classic uncertainty sampling |
| 20% | Highest-probability unlabeled flowering | Flowering is rare (0.8% of labels); confirms positives and finds false alarms |
| 15% | Temporal outliers: a probability spike or dip that neighboring dates do not share | Catches errors a single-date score hides |
| 15% | Stratified by species and sensor, favoring under-labeled ones | Diversity; Mavic dates have few verified labels |
| 10% | Uniform random | Unbiased estimate of accuracy, never used to pick a threshold |

Outline tasks get their own queue, ordered by low STRI `iou`/`score`,
`segmentation` marked bad or okay, and propagated (never-checked) Mavic
outlines.

A third queue re-checks existing labels: labeled crown-dates ranked by the
gap between the label and the model's probability, to find wrong human labels
and confirm real model errors. The second opinion is stored beside the
original label. Because the deployed model has seen most of these labels, the
ranking is sharpest in the holdout; out-of-fold predictions from the retrain
loop would make it sharper everywhere.

Crowns in the eastern-20% holdout can be labeled but never enter training.

Because the loop is offline, the queue is sized to outlast a cycle: with
474,000 candidates and a few thousand labels per cycle, a stale queue costs
little as long as labeled items are removed from it immediately, which the
tool does on its own.

## 7. Re-train and re-deploy loop (gattaca2)

Run by hand, or by a scheduled job on the login node if the cluster allows it.

1. **Pull:** `labeling_sync.py pull` downloads the latest label and outline
   snapshot to `/scratch/tree-monitoring/labeling/<snapshot>/`.
2. **Cut chips and masks** with the existing
   `scripts/generate_drone_image_masks.py` logic, using the edited per-date
   outlines.
3. **Train** both SegFormers with `scripts/train_drone_image_segformer.py`
   (one GPU each, within the 2-GPU-per-user limit), logging to the existing
   WandB project.
4. **Evaluate** on the geographic holdout and the random-sample labels with
   `compare_classifications_to_gt.py`.
5. **Gate:** continue only if AUROC and average precision do not regress
   against the deployed model; otherwise stop and report.
6. **Infer** over all mosaics with `run_crown_pipeline.sh` (classify, merge,
   concat), using the per-date outlines.
7. **Push:** `labeling_sync.py push` uploads the per-crown prediction table
   and the model's metrics. An S3 upload event starts a Lambda that loads the
   predictions and rebuilds the label queue.

Steps 2-6 chain as Slurm job dependencies, so one submission runs the cycle.

New flights: convert to COG on gattaca2, propagate outlines from the previous
date, run inference for that date only, and push the COG with its predictions.

Changes needed to existing code
- Accept per-date outlines instead of the single 2022 map.
- Save checkpoints as weights (`state_dict`) rather than whole-model pickles,
  which today tie deployment to `transformers<5`.
- The new sync script, and a COG conversion script.
- Record what is learned about S3 access from the cluster in
  `docs/gattaca2_cluster.md`.

## 8. Cost estimate

Prices are us-east-1 list prices as I know them, not looked up today; confirm
in the AWS Pricing Calculator before budgeting. An institutional (JPL or
Caltech) account may have different rates.

### AWS (per month)

| Item | Size | Cost |
|---|---|---|
| Browser COGs, S3 Standard ($0.023/GB) | about 35 GB | $0.80 |
| Label snapshots, prediction tables, site files | under 5 GB | $0.10 |
| DynamoDB, API Gateway, Lambda, Cognito, CloudFront | 20 users | under $2 (mostly within free tiers) |
| Logs, DNS zone | | about $1.50 |
| **Total** | | **about $4/month** |

- Per retrain cycle: effectively $0. The pull is a few MB and the push is free.
- Growth: about 4.4 new Mavic flights a month adds under 1 GB of COGs, or
  about $0.02 more each month.
- Labelers' image traffic (tens of GB a month) is within CloudFront's free
  1 TB.
- One-time: uploading 35 GB is free and takes under an hour.
- Optional off-site copy of the 507 GB of originals in S3 Glacier Deep
  Archive: about $0.50/month. Not needed for the tool.

For comparison, running training and inference on AWS as well (Batch on
Fargate and GPU instances, with the originals in S3) would cost about
$19/month fixed plus about $33 per cycle ($11 on spot).

### gattaca2 (per cycle, no dollar cost)

| Step | Basis | Resource |
|---|---|---|
| Inference, all 202 mosaics x 2 models | Measured 18.5 min per task | 404 array tasks, about 125 task-hours at 4 CPUs / 16 GB |
| Training, 2 models | **Estimated** 1-4 h each; the repo records no training time | 2 GPUs in parallel |
| Chips, evaluation, merge | | A few CPU-hours; merge peaks at 7.3 GB |
| One-time COG conversion | 202 mosaics | CPU array, minutes per mosaic |

What you give up: cycle time is set by the Slurm queue (waits of hours to
days per `docs/gattaca2_cluster.md`) and someone, or a scheduled job, has to
start each cycle. A weekly cadence is realistic; same-day feedback is not.

## 9. Phase 2: outline model

- Train a crown segmentation model (detectree2, which STRI used, or a
  SAM-based model) on gattaca2 from the corrected per-date outlines, and use
  it to propose outlines for new flights.
- Add click-to-segment in the editor: precompute SAM image embeddings per
  crown chip on gattaca2, upload them, and run the small mask decoder in the
  browser, so no GPU endpoint is needed. Embeddings add storage (to be
  measured; likely tens of GB, a dollar or two a month).

## 10. Build phases

1. COGs in S3; log-in; read-only crown and map views with existing labels and
   predictions imported.
2. Event labeling, task queue with leases, roles, nightly snapshots.
3. Outline editing with per-date versions and propagation.
4. Sync script and the gattaca2 retrain loop with the evaluation gate.
5. Active-learning queue mix and admin dashboard.
6. Phase 2 outline model.

## 11. One portal, several apps

The same site also serves a results viewer, so the hosting is shared rather
than built twice. The site's domain is `crownphenology.org` (registered
2026-12-07), with the apps at paths under it (`/labeling/`, `/results/`) as
in the local version. A landing page links to:

- **Labeling** (sections 4-6), the only app with an API and a database.
- **Review results**: the per-crown comparison of the drone classifier, the
  temporal Planet model and the manual labels
  (`scripts/serve_crown_timeseries.py`), rebuilt so that everything it shows
  is a static file.

| Shared piece | Used by labeling | Used by results |
|---|---|---|
| Static site bucket + CloudFront | page | page |
| Drone COGs (46 GB) | map, thumbnails | drone image layer |
| Cognito sign-in and allowlist | yes | yes |
| Page shell (header, sign-in, styles, map helpers) | yes | yes |
| API Gateway + Lambda + DynamoDB | yes | no |

What the results viewer adds to the bucket, built on gattaca2 or a laptop by
`portal/results/build.py` and uploaded with the predictions:

| Item | Size | Cost per month |
|---|---|---|
| Per-crown data, one JSON per result set | 17.5 MB (served compressed) | under $0.01 |
| Planet layers: RGB, detection scores and cloud mask for each of 792 scenes | 0.2 GB | under $0.01 |

So the second app adds essentially nothing to the $4/month estimate. Two
things change in the design:

- **Static files need the sign-in too.** With only the labeling tool, the
  API checked the Cognito token and the imagery could sit behind an
  unguessable path. A results viewer made only of files needs CloudFront
  itself to require a signed-in user: CloudFront signed cookies issued by a
  small Lambda after the Cognito log-in (or a Lambda@Edge token check). The
  local server mirrors this by serving imagery and data only to signed-in
  sessions.
- **Results follow the retrain loop.** The push step of section 7 also
  uploads a rebuilt results data file, so the viewer shows the deployed
  model. Manual labels in the viewer should then come from the label
  snapshot rather than the original label files.

### As deployed (2026-12-07)

The portal is live at https://crownphenology.org, built from `portal/` (see
`portal/README.md` for the layout and the deploy steps). It differs from the
sketch above in these ways:

- **Three tools, with access per person.** An Admin console sits beside
  Labeling and Review results. An admin adds people by email address and
  ticks which tools each may open; new people get Review results only. This
  replaces the labeler / reviewer / admin roles of section 2 for now.
- **Sign-in is Cognito with email and password**, accounts created only from
  the admin console (Cognito emails a temporary password). Google can be
  added to the same user pool later; access stays decided by the people list.
- **No API Gateway.** One Lambda function with a function URL sits behind
  CloudFront, which adds a secret header so the URL cannot be called
  directly. The function issues the CloudFront signed cookies at sign-in.
- **Reference data is files, not table rows.** Imported labels, imported
  outlines and predictions (0.6 GB of JSON per flight and per crown) are in
  the bucket; DynamoDB holds only what people do in the tools (labels,
  outline edits, task leases, users, counters), laid over the files when a
  page asks. Publishing new predictions is a file upload, with no load step.
- **CloudFormation and a shell script** (`portal/deploy/`) instead of CDK.
- **Not yet built:** the nightly label export and the gattaca2 sync
  (section 7), so labels made in the hosted tool are only in DynamoDB
  (with 35-day point-in-time recovery).

## 12. Open questions

1. Which AWS account: a JPL or Caltech institutional account (different
   pricing, security review, possibly restrictions on Google log-in) or a
   personal or project one?
2. Does STRI's data-sharing arrangement allow hosting reduced-quality copies
   of the Mavic mosaics in a private AWS bucket for outside labelers?
3. Can gattaca2 compute or login nodes reach S3, and are scheduled jobs
   allowed on the login node?
4. Should this replace Vicente's labeling app, or interoperate with it (its
   export has `edited`, `IoU`, `quality`, `bucket_id` columns)?
5. Is the Google allowlist individual addresses or a whole domain?
6. Resolved (2026-12-05): the Planet license allows hosting scene-derived
   images for signed-in collaborators, so the results viewer keeps its
   Planet image layer. The images must stay behind the sign-in.
