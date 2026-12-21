#!/usr/bin/env python
"""Measure how far a set of crown outlines sits from the crowns in a drone mosaic.

The mosaic is cut into square tiles. In each tile, every outline that touches it
is rasterized, and the shift that best places the outlines on the image is found
by FFT cross-correlation, with two independent metrics:

- contrast: mean brightness inside the outlines minus mean brightness in a 1 m
  ring just outside them (crowns are bright, the gaps between them dark);
- edge: rasterized outline boundaries against the image's gradient magnitude.

The two agree to about 0.1 m on the 50 ha mosaics. The reported shift is the move
the outlines need in order to fit: positive dx is east, positive dy north. A
median near zero with a small IQR means the outlines were made in this mosaic's
frame; a large median with a small IQR is a rigid offset; a large IQR is a warp.
See docs/data_sources.md, "Which crown outlines fit which drone mosaics".

    python scripts/measure_outline_fit.py \\
        /Volumes/Earth03/flower/stri/C3KW2X/BCI_50ha_timeseries_local_alignment/BCI_50ha_2024_01_25_local.tif \\
        /Volumes/Earth03/flower/crowns_20240803/BCI_50ha_crownmap_timeseries.shp --date 2024_01_25
"""
import click
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.geometry import box


def best_shift(img, kern, max_px, res):
    """(dx east, dy north) in m that moves `kern` onto `img`, searched within max_px."""
    n = img.shape[0]
    cc = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(img) * np.conj(np.fft.fft2(kern)))))
    c = n // 2
    sub = cc[c - max_px:c + max_px + 1, c - max_px:c + max_px + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    return (ix - max_px) * res, -(iy - max_px) * res


def outline_shifts(src, g, tile=60.0, res=0.1, max_shift=6.0, min_crowns=6, bounds=None):
    """Per-tile shifts (dx east, dy north, m) that move outlines `g` onto the
    open raster `src`, by the contrast and edge metrics: {'contrast': (n, 2),
    'edge': (n, 2), 'center': (n, 2)}. Tiles cover `bounds` (default: the
    outlines' extent less 10 m) and are skipped when over 5% empty or with
    fewer than min_crowns outlines."""
    x0, y0, x1, y1 = bounds if bounds is not None else g.total_bounds + np.array([10, 10, -10, -10])
    n = int(round(tile / res))
    max_px = int(round(max_shift / res))
    ring_px = int(round(1.0 / res))
    out = {'contrast': [], 'edge': [], 'center': []}
    for tx in np.arange(x0, x1 - tile, tile):
        for ty in np.arange(y0, y1 - tile, tile):
            b = (tx, ty, tx + tile, ty + tile)
            a = src.read([1, 2, 3], window=from_bounds(*b, transform=src.transform),
                         out_shape=(3, n, n), boundless=True, fill_value=0,
                         resampling=Resampling.average).astype(np.float32)
            if (a.sum(0) == 0).mean() > 0.05:
                continue
            sel = g[g.intersects(box(*b))]
            if len(sel) < min_crowns:
                continue
            bright = ndimage.gaussian_filter(a.mean(0), 1.0)
            tr = rasterio.transform.from_bounds(*b, n, n)
            inside = rasterize(((p, 1) for p in sel.geometry), out_shape=(n, n),
                               transform=tr).astype(bool)
            ring = ndimage.binary_dilation(inside, iterations=ring_px) & ~inside
            kern = inside / inside.sum() - ring / max(ring.sum(), 1)
            out['contrast'].append(best_shift(bright - bright.mean(), kern - kern.mean(), max_px, res))
            line = rasterize(((p, 1) for p in sel.boundary), out_shape=(n, n), transform=tr,
                             all_touched=True).astype(np.float32)
            line = ndimage.gaussian_filter(line, 1.0)
            gm = np.hypot(ndimage.sobel(bright, 0), ndimage.sobel(bright, 1))
            out['edge'].append(best_shift((gm - gm.mean()) / gm.std(), line - line.mean(), max_px, res))
            out['center'].append((tx + tile / 2, ty + tile / 2))
    return {k: np.array(v).reshape(-1, 2) for k, v in out.items()}


def summarize(shifts):
    """One line per metric: tile count, median and IQR of the shifts."""
    lines = []
    for metric in ('contrast', 'edge'):
        v = shifts[metric]
        if not len(v):
            lines.append(f'{metric:8s} tiles=0')
            continue
        iqr = np.subtract(*np.percentile(v, [75, 25], axis=0))
        lines.append(f'{metric:8s} tiles={len(v)}  median dx={np.median(v[:, 0]):+.2f} '
                     f'dy={np.median(v[:, 1]):+.2f} m  IQR dx={iqr[0]:.2f} dy={iqr[1]:.2f} m')
    return '\n'.join(lines)


@click.command()
@click.argument('mosaic')
@click.argument('outlines')
@click.option('--date', help="Keep outlines whose `date` column equals this (e.g. 2024_01_25).")
@click.option('--tile', default=60.0, show_default=True, help='Tile size (m).')
@click.option('--res', default=0.1, show_default=True, help='Working pixel size (m).')
@click.option('--max-shift', default=6.0, show_default=True,
              help='Largest shift searched (m). A median at this limit means the offset is larger.')
@click.option('--min-crowns', default=6, show_default=True)
def main(mosaic, outlines, date, tile, res, max_shift, min_crowns):
    g = (gpd.read_parquet(outlines) if str(outlines).endswith('.parquet')
         else gpd.read_file(outlines))
    if date:
        # dates are 'YYYY_MM_DD' strings in the dated map and real dates in the AVA map
        key = g['date'].astype(str).str[:10].str.replace('-', '_')
        g = g[key == date.replace('-', '_')]
        if g.empty:
            raise click.ClickException(f'no outlines dated {date} in {outlines}')
    src = rasterio.open(mosaic)
    g = g.to_crs(src.crs)
    g = g[g.geometry.notna() & g.is_valid]
    click.echo(summarize(outline_shifts(src, g, tile, res, max_shift, min_crowns)))


if __name__ == '__main__':
    main()
