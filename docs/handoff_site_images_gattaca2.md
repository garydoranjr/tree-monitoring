# Handoff: download the Planet images of 16 forest sites to gattaca2

Status as of 2026-12-24: ten sites were added, so the list is now 16 sites and 9,019 images. The first
40 orders (3,363 images, six sites) are ready to download. The 61 orders of the new sites
(5,656 images) were placed on 2026-12-24 and Planet may still be preparing them. The command was
tested on the Mac (interrupt, resume, double start).

**On gattaca2, the first six sites are done** (2026-12-24): all 3,363 images (180 GiB) are in
`/scratch/tree-monitoring/observability_sites/images/`, MD5-checked, with no `.part` files left. They
were fetched by two runs on compute nodes (cn009 on 2026-12-23, then Slurm job 21097326 on cn005, which
waited until Planet had finished the orders). The 5,656 images of the ten new sites have not been
fetched yet.

**If you already downloaded some of the images,** pull and run the same command again: it skips those
and fetches only the rest. If it is still running, stop it (Ctrl-C or `scancel`), pull, and start it
again, because it reads the list only at the start. To fetch only some sites, add `--site KEY`
(repeatable) with the names in the table.

## Goal

Keep a copy of all 9,019 PlanetScope images (about 515 GB) used to test the observability model at
BCI and 15 other sites ([observability_model.md](observability_model.md)), in
`/scratch/tree-monitoring/observability_sites/images/<site>/<scene>_4band.tif`. The Mac makes the
cloud masks and deletes its images, so this is the only copy we keep.

| Site | Images | GB (about) |
|---|---|---|
| bci | 591 | 34 |
| ducke | 620 | 35 |
| vera_cruz | 697 | 40 |
| dja | 519 | 30 |
| lope | 443 | 25 |
| danum | 493 | 29 |
| kirindy | 540 | 31 |
| chamela | 605 | 35 |
| huai_kha_khaeng | 681 | 39 |
| mudumalai | 588 | 34 |
| ngel_nyaki | 495 | 28 |
| luki | 533 | 31 |
| yangambi | 476 | 27 |
| yasuni | 625 | 36 |
| wanang | 466 | 27 |
| robson_creek | 647 | 37 |

Everything needed is in the repo. The scenes and order ids are in
`config/observability_site_orders/`. **Do not run `order`** (it could place new orders) **or
`process`** (it deletes images after masking). Use only `images`.

Planet keeps finished orders for a limited time, so start within a few weeks of 2026-12-24.

## Before starting

1. **Planet key.** `PL_API_KEY` must be set in the environment. The user sets it themselves, before
   starting Claude Code or tmux:

       read -rs PL_API_KEY; export PL_API_KEY

   Never print it, write it to a file in the repo, or put it on a command line or in a chat. To check
   that it is set: `[ -n "$PL_API_KEY" ] && echo set`.
2. **Environment.** This should print nothing. If a package is missing, install it with `pip`; a
   `conda install` takes about 25 minutes there.

       source ~/miniconda3/etc/profile.d/conda.sh; conda activate flower
       python -c "import shapely, click, numpy, pandas, requests, yaml"

3. **Space.** Check that `/scratch/tree-monitoring` has at least 600 GB free (`df -h`, and any quota).
4. **Where to run.** It needs internet access, little CPU and memory, and no GPU. Compute nodes
   reach the internet (2026-12-23), so run it in a Slurm job on a compute node
   (`-p compute -A tree-monitoring --mem=8G -c 4`, with a `--time`) rather than the login node.

## Run

From the top of the repo, inside tmux or a Slurm job. First five images:

    python -u scripts/fetch_site_planet.py images \
        --outdir config/observability_site_orders \
        --dest /scratch/tree-monitoring/observability_sites/images --limit 5

Then the same command without `--limit 5` for all of them.

- It can be stopped at any point (Ctrl-C, `scancel`, a lost connection) and run again. Finished
  images are skipped and partial ones (`.part`) resume.
- An image gets its final name only after its MD5 matches Planet's manifest.
- A second copy started on the same folder stops with "already running".
- Orders that Planet has not finished are checked again every few minutes until they are.
- "will try again" is normal after network trouble. The command keeps going until all are done.
- "not in the finished orders (expired?)" means Planet no longer offers those files. Stop and ask
  the user; do not order again.

## Check at the end

The last line should be `all done`. Then the counts should match the table (9,019 in total) and the
second command should print nothing:

    cd /scratch/tree-monitoring/observability_sites/images
    for s in *; do echo "$s $(ls $s/*_4band.tif | wc -l)"; done
    find . -name '*.part'

Afterwards, update the status at the top of this file and the note in `gattaca2_cluster.md`, and
commit.
