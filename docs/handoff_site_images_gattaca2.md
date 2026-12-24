# Handoff: download the Planet images of five forest sites to gattaca2

Status as of 2026-12-23: **done.** All 1,977 images (106 GiB = 113.6 GB) are in
`/scratch/tree-monitoring/observability_sites/images/`, every one MD5-checked, with the per-site counts
in the table below and no `.part` files left. The run took about 20 minutes (~100 images a minute) in a
Slurm job on a compute node (cn009). The rest of this file is kept as a record of how it was done.

## Goal

Keep a copy of all 1,977 PlanetScope images (113.6 GB) used to test the observability model outside
BCI ([observability_model.md](observability_model.md)), in
`/scratch/tree-monitoring/observability_sites/images/<site>/<scene>_4band.tif`. The Mac makes the
cloud masks and deletes its images, so this is the only copy we keep.

| Site | Images | GB |
|---|---|---|
| ducke | 413 | 23.5 |
| vera_cruz | 473 | 26.9 |
| dja | 386 | 22.2 |
| lope | 322 | 18.5 |
| danum | 383 | 22.4 |

Everything needed is in the repo. The scenes and order ids are in
`config/observability_site_orders/`. **Do not run `order`** (it could place new orders) **or
`process`** (it deletes images after masking). Use only `images`.

Planet keeps finished orders for a limited time, so start within a few weeks of 2026-12-23.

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

3. **Space.** Check that `/scratch/tree-monitoring` has at least 150 GB free (`df -h`, and any quota).
4. **Where to run.** It needs internet access, little CPU and memory, and no GPU. Not known: whether
   compute nodes reach the internet, and whether hours-long downloads are allowed on the login node.
   Try the five-image test on a compute node first (`-p compute -A tree-monitoring --mem=8G -c 4`,
   with a `--time`). If it cannot connect, ask the user before running for hours on the login node.
   Record the answer in [gattaca2_cluster.md](gattaca2_cluster.md).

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
- "will try again" is normal after network trouble. The command keeps going until all are done.
- "not in the finished orders (expired?)" means Planet no longer offers those files. Stop and ask
  the user; do not order again.

## Check at the end

The last line should be `all done`. Then the counts should match the table (1,977 in total) and the
second command should print nothing:

    cd /scratch/tree-monitoring/observability_sites/images
    for s in *; do echo "$s $(ls $s/*_4band.tif | wc -l)"; done
    find . -name '*.part'

Afterwards, update the status at the top of this file and the note in `gattaca2_cluster.md`, and
commit.
