#!/usr/bin/env python
"""Convert the 50 ha drone orthomosaics to browser copies for the labeling tool.

Each flight becomes one 8-bit RGB cloud-optimized GeoTIFF (JPEG, quality 92,
512 px tiles, averaged overviews) at the mosaic's native pixel size, named
<YYYY-MM-DD>.tif. The browser reads these directly with HTTP range requests,
so no tile server is needed, locally or on S3.

- phantom mosaics (uint8): bands 1-3 are copied; band 4 (height) is dropped.
- mavic mosaics (uint16): converted with the fixed color transfer the drone
  classifier uses (config/crown_classification_mavic_mkl.yml), so the
  labelers see the colors the model sees. Pixels outside the mosaic (alpha 0)
  are written black.

One mosaic is written per flight date, as crown_viewer_imagery.drone_file
picks it (phantom up to 2024-03-18, mavic after), in the global alignment.
Existing outputs are skipped, so the command can be re-run to resume.

    python labeling/make_cogs.py                       # every flight
    python labeling/make_cogs.py --dates 2021-11-24 --dates 2025-01-28
"""
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import click
import numpy as np
import pandas as pd
import rasterio
from rasterio.shutil import copy as rio_copy
from rasterio.windows import Window

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'scripts'))

DATA_DIR = Path('/Volumes/Earth03/flower/labeling')
SCALING = REPO / 'config/crown_classification_mavic_mkl.yml'
ROWS_PER_CHUNK = 2048


def convert(src_path, out_path, scaling_config, quality):
    """Write one browser COG; returns its size in bytes."""
    from crown_classification import load_scaling, to_uint8
    out_path = Path(out_path)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        staged = Path(tmp) / 'rgb8.tif'
        with rasterio.open(src_path) as src:
            is16 = src.dtypes[0] == 'uint16'
            scaling = load_scaling(scaling_config) if is16 else None
            profile = dict(driver='GTiff', width=src.width, height=src.height,
                           count=3, dtype='uint8', crs=src.crs,
                           transform=src.transform, tiled=True,
                           blockxsize=512, blockysize=512,
                           compress='DEFLATE', zlevel=1, photometric='RGB',
                           BIGTIFF='IF_SAFER')
            with rasterio.open(staged, 'w', **profile) as dst:
                for row in range(0, src.height, ROWS_PER_CHUNK):
                    win = Window(0, row, src.width,
                                 min(ROWS_PER_CHUNK, src.height - row))
                    data = src.read([1, 2, 3], window=win)
                    if is16:
                        # Band 4 is the alpha band on the mavic products.
                        outside = src.read(4, window=win) == 0
                        data = to_uint8(data, scaling)
                        data[:, outside] = 0
                    dst.write(data, window=win)
        partial = Path(tmp) / 'cog.tif'
        rio_copy(staged, partial, driver='COG', compress='JPEG',
                 quality=quality, blocksize=512,
                 overview_resampling='average', num_threads=2)
        os.replace(partial, out_path)
    return out_path.stat().st_size


@click.command()
@click.option('--out-dir', default=str(DATA_DIR / 'cogs'), show_default=True)
@click.option('--alignment', default='global', show_default=True,
              type=click.Choice(['global', 'local']),
              help='Phantom alignment (mavic exists in global only).')
@click.option('--dates', multiple=True,
              help='Flight dates (YYYY-MM-DD) to convert; default all.')
@click.option('--quality', default=92, show_default=True)
@click.option('--scaling-config', default=str(SCALING), show_default=True)
@click.option('--jobs', default=3, show_default=True)
def main(out_dir, alignment, dates, quality, scaling_config, jobs):
    import crown_viewer_imagery as cv
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flights = [pd.Timestamp(d) for d in (dates or cv.flight_dates())]
    todo = []
    for d in flights:
        src = cv.drone_file(d, alignment)
        out = out_dir / f'{d:%Y-%m-%d}.tif'
        if out.exists():
            continue
        if not Path(src).exists():
            click.echo(f'missing source for {d:%Y-%m-%d}: {src}', err=True)
            continue
        todo.append((str(src), str(out)))
    click.echo(f'{len(flights)} flights, {len(todo)} to convert')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(convert, s, o, scaling_config, quality): o
                for s, o in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            size = fut.result()
            click.echo(f'[{i}/{len(todo)}] {Path(futs[fut]).name} '
                       f'{size / 1e6:.0f} MB', nl=True)
    total = sum(p.stat().st_size for p in out_dir.glob('*.tif'))
    click.echo(f'{len(list(out_dir.glob("*.tif")))} COGs, '
               f'{total / 1e9:.1f} GB in {out_dir}')


if __name__ == '__main__':
    main()
