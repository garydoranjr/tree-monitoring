#!/usr/bin/env python
"""Clear share of each observability site's box in every masked Planet scene.

Reads the OmniCloudMask rasters written by fetch_site_planet.py and writes clear_fraction.csv, which
`site_observability.py sites` compares with the weather-based model. Clear means what it did when the
model was calibrated on BCI crowns (build_crown_pixel_series.py): class 0 and more than one pixel from
any cloud or shadow, and a crown is seen if at least 90% of its pixels are clear. Blocks of 3 x 3
pixels (9 m) stand in for crowns, whose median there is 6 pixels.

Columns: site, scene, valid (share of the box with data), pixel (share of valid pixels that are
clear), block (share of whole blocks seen), thick, thin and shadow (shares of the other classes), and
grid_valid and grid_seen (whether each of 20 x 20 evenly spaced blocks has data and is seen, as
packed bits in hexadecimal). Safe to stop and repeat: scenes already measured are skipped, so it can
run while masks are still arriving. Needs the `flower` conda environment.

    python scripts/site_clear_fraction.py
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import click
import numpy as np
import pandas as pd
import rasterio

from build_crown_pixel_series import clear_mask
from fetch_site_planet import DEFAULT_OUT, mask_path

COLUMNS = ['site', 'scene', 'valid', 'pixel', 'block', 'thick', 'thin', 'shadow', 'grid_valid',
           'grid_seen']

BLOCK = 3
DILATE = 1  # as in crown_series_20261029
GRID = 20


def measure(job):
    site, scene, path = job
    # the masks have one strip per row: read the file whole, or a shared hard drive seeks for each
    with rasterio.MemoryFile(path.read_bytes()) as m, m.open() as f:
        a = f.read(1)
    ok = a != 255
    clear = clear_mask(a, np.float32(1), ok, 0, DILATE)
    h, w = (n // BLOCK * BLOCK for n in a.shape)
    blocks = lambda x: (x[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)  # noqa: E731
                        .sum(axis=(1, 3)))
    whole, seen = blocks(ok) == BLOCK ** 2, blocks(clear) >= 0.9 * BLOCK ** 2
    n = np.bincount(a.ravel(), minlength=256)
    valid = max(n[:4].sum(), 1)
    i, j = (((np.arange(GRID) + 0.5) / GRID * m).astype(int) for m in whole.shape)
    bits = lambda x: np.packbits(x[np.ix_(i, j)]).tobytes().hex()  # noqa: E731
    return (site, scene, valid / a.size, clear.sum() / valid, seen[whole].mean() if whole.any() else 0,
            n[1] / valid, n[2] / valid, n[3] / valid, bits(whole), bits(seen))


@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_OUT,
              show_default=True)
@click.option('--workers', default=4, show_default=True)
def main(outdir, workers):
    sel = pd.read_csv(outdir / 'selection.csv')
    out = outdir / 'clear_fraction.csv'
    if not out.exists():
        out.write_text(','.join(COLUMNS) + '\n')
    d = pd.read_csv(out)
    done = set(zip(d.site, d.scene))
    jobs = [(r.site, r.scene, mask_path(outdir, r.site, r.scene)) for r in sel.itertuples()
            if (r.site, r.scene) not in done and mask_path(outdir, r.site, r.scene).exists()]
    with ProcessPoolExecutor(workers) as pool, open(out, 'a') as f:
        for i, job in enumerate(as_completed([pool.submit(measure, j) for j in jobs]), 1):
            f.write(','.join(f'{x:.5f}' if isinstance(x, float) else str(x) for x in job.result())
                    + '\n')
            f.flush()
            if i % 200 == 0:
                click.echo(f'{i:,} of {len(jobs):,}')
    d = pd.read_csv(out)
    click.echo(f'{len(jobs):,} scenes measured, {len(d):,} of {len(sel):,} in all')
    click.echo(d.groupby('site')[COLUMNS[2:8]].mean().assign(n=d.groupby('site').size())
               .round(3).to_string())


if __name__ == '__main__':
    main()
