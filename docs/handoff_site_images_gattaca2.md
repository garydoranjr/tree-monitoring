# Handoff: download the Planet images of six forest sites to gattaca2

Status as of 2026-12-24: **done.** The list covers three water years (2023-10-01 to 2026-09-30) and
includes BCI. All 40 orders (3,363 images) were ready, the Mac has masked every image, and all 3,363
images (180 GiB) are on gattaca2 in `/scratch/tree-monitoring/observability_sites/images/`. Every
image is MD5-checked, the per-site counts match the table below, and no `.part` files are left. The
first 1,977 were downloaded on 2026-12-23 in about 20 minutes on a compute node (cn009). The other
1,386 were downloaded on 2026-12-24 by Slurm job 21097326 on cn005, which waited until Planet had
finished the orders, then took about 12 minutes. The command was also tested on the Mac (interrupt,
resume, double start). The rest of this file is kept as a record of how it was done.

**If you already downloaded the first 1,977 images,** pull and run the same command again: it skips
those and fetches only the new ones. If it is still running, stop it (Ctrl-C or `scancel`), pull, and
start it again, because it reads the list only at the start.

## Goal

Keep a copy of all 3,363 PlanetScope images (about 195 GB) used to test the observability model at
BCI and five other sites ([observability_model.md](observability_model.md)), in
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

3. **Space.** Check that `/scratch/tree-monitoring` has at least 250 GB free (`df -h`, and any quota).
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

The last line should be `all done`. Then the counts should match the table (3,363 in total) and the
second command should print nothing:

    cd /scratch/tree-monitoring/observability_sites/images
    for s in *; do echo "$s $(ls $s/*_4band.tif | wc -l)"; done
    find . -name '*.part'

Afterwards, update the status at the top of this file and the note in `gattaca2_cluster.md`, and
commit.
