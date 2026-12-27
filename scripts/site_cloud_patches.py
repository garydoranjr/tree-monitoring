#!/usr/bin/env python
"""Size of the cloud patches in each observability site's masked Planet scenes.

Asks whether a site's clouds come in many small patches, which hide more ground than their area for
the same weather: the clear share counts a 9 m block as seen only if it is clear and more than one
pixel from any cloud or shadow (site_clear_fraction.py), while the clearness index that predicts it
measures sunlight, which small clouds dim little.

Obscured means OmniCloudMask thick cloud, thin cloud or shadow. Patches are 8-connected obscured
pixels. Columns: site, scene, valid (share of the box with data), clear0 (share of valid pixels of
class 0), block (share of whole 9 m blocks seen, as in site_clear_fraction.py), obscured, patches
(obscured patches per km2 of valid area), small, medium, large (share of the obscured area in patches
under 0.01 km2, 0.01-1 km2 and over 1 km2), near30 and near100 (share of class-0 pixels within 30 m
and 100 m of an obscured pixel). Safe to stop and repeat: scenes already measured are skipped.

    python scripts/site_cloud_patches.py --masks /scratch/tree-monitoring/observability_sites \\
        --out /scratch/tree-monitoring/observability_sites/cloud_patches.csv --workers 32
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import click
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from build_crown_pixel_series import OCM_CLEAR, OCM_OBSCURED, clear_mask
from fetch_site_planet import mask_path
from site_clear_fraction import BLOCK, DILATE

COLUMNS = ['site', 'scene', 'valid', 'clear0', 'block', 'obscured', 'patches', 'small', 'medium',
           'large', 'near30', 'near100']
SIZES_KM2 = (0.01, 1)
EIGHT = np.ones((3, 3), bool)


def measure(job):
    site, scene, path = job
    with rasterio.MemoryFile(path.read_bytes()) as m, m.open() as f:
        a = f.read(1)
        px = abs(f.transform.a)
    ok = a != 255
    n_ok = max(ok.sum(), 1)
    clear = clear_mask(a, np.float32(1), ok, 0, DILATE)
    h, w = (n // BLOCK * BLOCK for n in a.shape)
    blocks = lambda x: (x[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)  # noqa: E731
                        .sum(axis=(1, 3)))
    whole, seen = blocks(ok) == BLOCK ** 2, blocks(clear) == BLOCK ** 2
    obscured = np.isin(a, OCM_OBSCURED)
    clear0 = a == OCM_CLEAR
    labels, n = ndimage.label(obscured, EIGHT)
    area = np.bincount(labels.ravel())[1:] * px ** 2 / 1e6  # km2
    total = max(area.sum(), 1e-12)
    small, large = (area[area < SIZES_KM2[0]].sum() / total, area[area > SIZES_KM2[1]].sum() / total)
    if obscured.any() and clear0.any():
        dist = ndimage.distance_transform_edt(~obscured) * px
        near = [(dist[clear0] <= d).mean() for d in (30, 100)]
    else:
        near = [0.0, 0.0]
    return (site, scene, ok.mean(), clear0.sum() / n_ok, seen[whole].mean() if whole.any() else 0,
            obscured.sum() / n_ok, n / (n_ok * px ** 2 / 1e6), small, 1 - small - large, large, *near)


@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path),
              default=Path('config/observability_site_orders'), show_default=True,
              help='Holds selection.csv.')
@click.option('--masks', type=click.Path(file_okay=False, path_type=Path), required=True,
              help='Masks are in MASKS/ocm/<site>/.')
@click.option('--out', type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option('--site', 'sites', multiple=True, help='Default: all.')
@click.option('--limit', type=int, help='At most this many scenes per site.')
@click.option('--workers', default=4, show_default=True)
def main(outdir, masks, out, sites, limit, workers):
    sel = pd.read_csv(outdir / 'selection.csv')
    if sites:
        sel = sel[sel.site.isin(sites)]
    if limit:
        sel = sel.groupby('site', sort=False).head(limit)
    if not out.exists():
        out.write_text(','.join(COLUMNS) + '\n')
    d = pd.read_csv(out)
    done = set(zip(d.site, d.scene))
    jobs = [(r.site, r.scene, mask_path(masks, r.site, r.scene)) for r in sel.itertuples()
            if (r.site, r.scene) not in done and mask_path(masks, r.site, r.scene).exists()]
    with ProcessPoolExecutor(workers) as pool, open(out, 'a') as f:
        for i, job in enumerate(as_completed([pool.submit(measure, j) for j in jobs]), 1):
            f.write(','.join(f'{x:.5f}' if isinstance(x, float) else str(x) for x in job.result())
                    + '\n')
            f.flush()
            if i % 500 == 0:
                click.echo(f'{i:,} of {len(jobs):,}')
    click.echo(f'{len(jobs):,} scenes measured')


if __name__ == '__main__':
    main()
