#!/usr/bin/env python
"""Move crown outlines into the frame of the smoothly co-registered mosaics.

The smooth co-registration (smooth_bundle_coreg.py) gives each flight d a
field u_d: ground point g appears at g + u_d(g) in d's global mosaic, and at
g in d's warped (`*_smoothcoreg.tif`) mosaic. All warped mosaics share one
frame, the "new" frame. An outline drawn on some other mosaic is moved there
in up to two steps:

  source frame --(measured offset grid D)--> global mosaic of flight d
               --(inverse of u_d)----------> new frame

Source frames:
  global   a flight's global mosaic (the portal's outline edits, the 2022-09-29
           map on its own flight, AVUELO on a mavic flight). Only the second
           step.
  cube     one of Vicente's tile cubes on one date (vicente_20261215): that
           flight's global mosaic moved by one translation per (tile, date),
           which `cube-offsets` measures from the cube's pixels.
  local    STRI's C3KW2X locally aligned frame (the dated crown map, Vicente's
           SAM outlines and labels, flowering_dataset.gpkg,
           crowns_mavic_dates.gpkg). One frame for every date. `local-grid`
           measures it against the 16 C3KW2X flights that have both
           alignments and keeps the median over flights of the composite map.

Offset grids follow one convention: content at p in the source appears at
p + D(p) in the target, with D sampled on a regular grid of source
coordinates and interpolated bilinearly (held constant beyond the grid).

Subcommands:
  cube-offsets  measure each date of a tile cube against its flight's global
                mosaic: a translation per (tile, date) and the patch grid.
  local-grid    measure C3KW2X local against global on the 16 C3KW2X flights
                and write one local -> new offset grid.
  move          move a vector file (gpkg, shp, parquet) from a source frame.
  vicente       move Vicente's master_gdf_parts (every tile and date) with the
                cube offsets.
  check         fit outlines to a mosaic (measure_outline_fit's contrast and
                edge metrics) in tiles, to confirm that moved outlines fit.

Data paths default to util.data_root() (Earth03 on the Mac,
/scratch/tree-monitoring on gattaca2). The fit directory is a
smooth_bundle_coreg `fit` output (coef_<model>.npy, fit_meta.json); use the
one the mosaics were warped with (2026-12-19: results/smooth_coreg/fit_ppk).
See docs/outline_frames.md.
"""
import json
import sys
from pathlib import Path

import click
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smooth_bundle_coreg as sbc  # noqa: E402
from util import data_root  # noqa: E402

DATA = data_root()
R = DATA / 'results/smooth_coreg'
VICENTE = DATA / 'vicente_20261215/extracted'


# --------------------------------------------------------------------------
# the new frame
# --------------------------------------------------------------------------
class SmoothFrame:
    """The fitted fields of a smooth_bundle_coreg fit, per flight id."""

    def __init__(self, fit_dir, model='bs100'):
        self.fit_dir = Path(fit_dir)
        self.meta = json.load(open(self.fit_dir / 'fit_meta.json'))
        self.ids = sbc.meta_ids(self.meta)
        self.model = model
        self.field = sbc.Field(*sbc.MODELS[model])
        self.coef = np.load(self.fit_dir / f'coef_{model}.npy')
        assert len(self.coef) == len(self.ids), 'coefficients and ids differ in length'

    def describe(self):
        return dict(fit_dir=str(self.fit_dir), model=self.model,
                    reference=self.meta.get('reference', 'all'),
                    reference_stat=self.meta.get('reference_stat', 'mean'),
                    fit_commit=self.meta.get('commit', ''))

    def u(self, fid, x, y):
        """u_fid at (x, y): (n, 2) east, north in m. Held constant beyond the
        fitted extent, as in smooth_bundle_coreg.warp."""
        x = np.clip(np.asarray(x, float), sbc.BOUNDS[0], sbc.BOUNDS[2] - 1e-6)
        y = np.clip(np.asarray(y, float), sbc.BOUNDS[1], sbc.BOUNDS[3] - 1e-6)
        k = self.ids.index(fid)
        return sbc.eval_field([fid], self.field, self.coef[k][None], x, y)[0]

    def to_global(self, fid, x, y):
        """New frame -> fid's global mosaic: g + u(g)."""
        u = self.u(fid, x, y)
        return np.asarray(x) + u[:, 0], np.asarray(y) + u[:, 1]

    def to_new(self, fid, x, y, n_iter=6):
        """fid's global mosaic -> new frame: the g with g + u(g) = x, by
        fixed-point iteration g <- x - u(g). u changes by under 1% per meter,
        so each iteration gains about two digits; 6 reach well under 1 mm."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        gx, gy = x.copy(), y.copy()
        for _ in range(n_iter):
            u = self.u(fid, gx, gy)
            gx, gy = x - u[:, 0], y - u[:, 1]
        return gx, gy


# --------------------------------------------------------------------------
# offset grids
# --------------------------------------------------------------------------
class OffsetGrid:
    """D on a regular grid: content at p in the source appears at p + D(p)
    in the target. cx increases (west to east), cy decreases (north to
    south), D is (ny, nx, 2) in m (east, north), NaN where not measured."""

    def __init__(self, cx, cy, D, **extra):
        self.cx, self.cy, self.D = np.asarray(cx, float), np.asarray(cy, float), np.asarray(D, float)
        self.extra = extra

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z['cx'], z['cy'], z['D'], **{k: z[k] for k in z.files if k not in ('cx', 'cy', 'D')})

    def save(self, path):
        np.savez_compressed(path, cx=self.cx, cy=self.cy, D=self.D, **self.extra)

    def filled(self, median_size=3):
        """A copy with NaN cells filled from the nearest measured cell, after
        a median filter of median_size cells over the measured ones (0: none)."""
        from scipy import ndimage
        D = self.D.copy()
        bad = ~np.isfinite(D[..., 0])
        if bad.all():
            raise ValueError('offset grid has no measured cells')
        if median_size:
            for c in range(2):
                # nan-aware median of the measured neighbors
                D[..., c] = ndimage.generic_filter(D[..., c], np.nanmedian, size=median_size,
                                                   mode='nearest')
            D[bad] = np.nan
            bad = ~np.isfinite(D[..., 0])
        if bad.any():
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            D = D[idx[0], idx[1]]
        return OffsetGrid(self.cx, self.cy, D, **self.extra)

    def __call__(self, x, y):
        """D at points, bilinear, constant beyond the grid. Needs no NaN."""
        from scipy.ndimage import map_coordinates
        x, y = np.asarray(x, float), np.asarray(y, float)
        j = (x - self.cx[0]) / (self.cx[1] - self.cx[0])
        i = (y - self.cy[0]) / (self.cy[1] - self.cy[0])
        return np.stack([map_coordinates(self.D[..., c], [i, j], order=1, mode='nearest')
                         for c in range(2)], axis=1)

    def apply(self, x, y):
        d = self(x, y)
        return np.asarray(x) + d[:, 0], np.asarray(y) + d[:, 1]


def transform_geoms(geoms, fn):
    """Apply fn(x, y) -> (x', y') to every vertex of a GeoSeries or array of
    shapely geometries, in one call. A polygon that was valid and is not
    after the move (a small self-intersection where a crown-scale grid
    squeezes two vertices past each other: 11 of 2,345 dated-map outlines
    on the local grid) is repaired with buffer(0), which keeps its area."""
    import shapely

    def f(xy):
        nx, ny = fn(xy[:, 0], xy[:, 1])
        return np.column_stack([nx, ny])
    arr = np.asarray(geoms)
    out = shapely.transform(arr, f)
    broke = shapely.is_valid(arr) & ~shapely.is_valid(out)
    if broke.any():
        out[broke] = shapely.buffer(out[broke], 0)
    if hasattr(geoms, 'index'):
        import geopandas as gpd
        return gpd.GeoSeries(out, index=geoms.index, crs=getattr(geoms, 'crs', None))
    return out


# --------------------------------------------------------------------------
# reading imagery on a common grid
# --------------------------------------------------------------------------
def read_gray(path, bounds, shape, alpha_band=None):
    """Mean RGB of a GeoTIFF over bounds (x0, y0, x1, y1) as `shape` pixels
    (average resampling), and its valid mask (alpha at full value if
    alpha_band, else any RGB > 0)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    bands = [1, 2, 3] + ([alpha_band] if alpha_band else [])
    with rasterio.open(path) as src:
        arr = src.read(bands, window=from_bounds(*bounds, transform=src.transform),
                       out_shape=(len(bands), *shape), boundless=True, fill_value=0,
                       resampling=Resampling.average).astype(np.float32)
        if alpha_band:
            dt = np.dtype(src.dtypes[alpha_band - 1])
            full = np.iinfo(dt).max if dt.kind == 'u' else 1
            valid = arr[3] >= full * 0.999
        else:
            valid = arr[:3].max(axis=0) > 0
    return arr[:3].mean(axis=0), valid


class Cube:
    """One of Vicente's tile cubes (zarr v2: time, band, row, col, uint8).
    Reads with zarr if it is installed, otherwise decodes the chunks with
    imagecodecs (zstd) directly."""

    def __init__(self, path):
        from affine import Affine
        self.path = Path(path)
        self.attrs = json.load(open(self.path / '.zattrs'))
        self.zarray = json.load(open(self.path / '.zarray'))
        self.times = [t[:10] for t in self.attrs['time']]
        self.transform = Affine(*self.attrs['transform'][:6])
        self.shape = self.zarray['shape']                     # t, b, h, w
        self.res = self.transform.a

    def bounds(self):
        _, _, h, w = self.shape
        T = self.transform
        return (T.c, T.f + h * T.e, T.c + w * T.a, T.f)

    def read_rgb(self, t):
        """(3, h, w) uint8 of time index t."""
        try:
            import zarr
            return np.asarray(zarr.open(str(self.path), mode='r')[t, 0:3])
        except ImportError:
            pass
        import imagecodecs
        za = self.zarray
        comp = (za.get('compressor') or {}).get('id')
        if comp not in ('zstd', None) or za.get('filters'):
            raise click.ClickException(f'{self.path}: compressor {comp!r} needs the zarr package')
        _, nb, h, w = self.shape
        _, cb, ch, cw = za['chunks']
        dt = np.dtype(za['dtype'])
        sep = za.get('dimension_separator', '.')
        out = np.full((nb, h, w), za.get('fill_value') or 0, dt)
        for bi in range(-(-nb // cb)):
            for i in range(-(-h // ch)):
                for j in range(-(-w // cw)):
                    f = self.path / sep.join(map(str, (t, bi, i, j)))
                    if not f.exists():
                        continue
                    raw = f.read_bytes()
                    if comp == 'zstd':
                        raw = imagecodecs.zstd_decode(raw)
                    a = np.frombuffer(raw, dt).reshape(cb, ch, cw)
                    b0, r0, c0 = bi * cb, i * ch, j * cw
                    hh, ww, bb = min(ch, h - r0), min(cw, w - c0), min(cb, nb - b0)
                    out[b0:b0 + bb, r0:r0 + hh, c0:c0 + ww] = a[:bb, :hh, :ww]
        return out[:3]

    def grid(self, res):
        """Bounds and shape of the working grid at res (an integer multiple
        of the cube's pixel), anchored at the cube's top-left corner."""
        f = int(round(res / self.res))
        _, _, h, w = self.shape
        H, W = h // f, w // f
        x0, y1 = self.transform.c, self.transform.f
        return (x0, y1 - H * f * self.res, x0 + W * f * self.res, y1), (H, W), f

    def read_gray(self, t, res):
        _, (H, W), f = self.grid(res)
        from scipy import ndimage
        rgb = self.read_rgb(t)[:, :H * f, :W * f].astype(np.float32)
        # Deep shadows are stored as 0 too: only no-data patches wider than
        # about 0.5 m are invalid.
        k = max(3, int(round(0.5 / self.res)) | 1)
        valid = ~ndimage.binary_opening(rgb.max(axis=0) == 0, structure=np.ones((k, k), bool))
        g = rgb.mean(axis=0).reshape(H, f, W, f).mean(axis=(1, 3))
        v = valid.reshape(H, f, W, f).all(axis=(1, 3))
        return g, v


# --------------------------------------------------------------------------
# measuring
# --------------------------------------------------------------------------
def measure_grid(a, va, b, vb, bounds, res, patch_px, stride_px, min_valid=0.98,
                 min_ncc=0.5, min_ratio=1.3, rigid=True):
    """Patch offsets of a (source) in b (target), both band-passed on the
    same grid: content at p in a appears at p + D(p) in b. Returns an
    OffsetGrid (patch centers) with ncc and ratio per cell; cells below
    min_ncc or min_ratio, or with too few valid pixels, are NaN."""
    h, w = a.shape
    ry = rx = 0
    if rigid:
        r = sbc.rigid_offset(a, va, b, vb, res)
        ry, rx = int(round(r[0])), int(round(r[1]))
    ys = np.arange(0, h - patch_px + 1, stride_px)
    xs = np.arange(0, w - patch_px + 1, stride_px)
    A, B, keep = [], [], []
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            y2, x2 = y + ry, x + rx
            if not (0 <= y2 <= h - patch_px and 0 <= x2 <= w - patch_px):
                continue
            if (va[y:y + patch_px, x:x + patch_px].mean() < min_valid
                    or vb[y2:y2 + patch_px, x2:x2 + patch_px].mean() < min_valid):
                continue
            A.append(a[y:y + patch_px, x:x + patch_px])
            B.append(b[y2:y2 + patch_px, x2:x2 + patch_px])
            keep.append((iy, ix))
    D = np.full((len(ys), len(xs), 2), np.nan)
    C = np.full((len(ys), len(xs)), np.nan)
    Q = np.full((len(ys), len(xs)), np.nan)
    if A:
        off, ncc, ratio = sbc.xcorr_offsets(np.stack(A), np.stack(B))
        for (iy, ix), o, c, q in zip(keep, off, ncc, ratio):
            C[iy, ix], Q[iy, ix] = c, q
            if c >= min_ncc and q >= min_ratio and np.isfinite(o[0]):
                D[iy, ix] = ((o[1] + rx) * res, -(o[0] + ry) * res)
    cx = bounds[0] + (xs + patch_px / 2) * res
    cy = bounds[3] - (ys + patch_px / 2) * res
    return OffsetGrid(cx, cy, D, ncc=C, ratio=Q)


def bandpass(gray, valid, res):
    """smooth_bundle_coreg's band-pass (0.2 and 2 m sigmas) at any res."""
    return sbc.bandpass(gray, valid, 0.2 / res, 2.0 / res)


def default_manifest():
    for name in ('manifest.csv', 'manifest_earth03.csv'):
        if (R / name).exists():
            return R / name
    return R / 'manifest.csv'


def alpha_band(row):
    return 4 if row['sensor'] == 'mavic' else None


def robust_shift(D):
    """Median translation of a grid's measured cells, its IQR per component
    and the number of cells."""
    d = D.reshape(-1, 2)
    d = d[np.isfinite(d[:, 0])]
    if not len(d):
        return np.full(2, np.nan), np.full(2, np.nan), 0
    q75, q25 = np.percentile(d, [75, 25], axis=0)
    return np.median(d, axis=0), q75 - q25, len(d)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
@click.group()
def cli():
    pass


@cli.command('cube-offsets')
@click.argument('cube', type=click.Path(exists=True, path_type=Path))
@click.argument('out_dir', type=click.Path(path_type=Path))
@click.option('--manifest', 'manifest_csv', type=click.Path(path_type=Path), default=None,
              help='smooth_bundle_coreg manifest (global mosaic of each flight id). '
                   'Default: results/smooth_coreg/manifest.csv, else manifest_earth03.csv.')
@click.option('--tile', default=None, help='Tile name (default: the cube\'s parent directory).')
@click.option('--dates', default=None, help='Only these dates, comma-separated.')
@click.option('--res', default=0.2, show_default=True,
              help='Working pixel size (m): a multiple of the cube\'s 0.05 m. The peak-ratio '
                   'test (second peak beyond 3 px) is tuned for 0.2 m.')
@click.option('--patch-m', default=25.6, show_default=True)
@click.option('--stride-m', default=12.8, show_default=True)
def cube_offsets(cube, out_dir, manifest_csv, tile, dates, res, patch_m, stride_m):
    """Measure every date of one tile CUBE (cube.zarr) against the global
    mosaic of its flight. Writes OUT_DIR/<tile>.csv (one row per date: the
    flight id, median translation, IQR, cells, median NCC, and the NCC of
    any other flight of the same day) and OUT_DIR/<tile>/<date>.npz (the
    patch grid). Resumable: dates already in the CSV are skipped."""
    cube = Cube(cube)
    tile = tile or cube.path.parent.name
    man = sbc.read_manifest(manifest_csv or default_manifest())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / tile).mkdir(exist_ok=True)
    csv = out_dir / f'{tile}.csv'
    done = set(pd.read_csv(csv, dtype=str).date) if csv.exists() else set()
    bounds, shape, _ = cube.grid(res)
    want = set(dates.split(',')) if dates else None
    patch, stride = int(round(patch_m / res)), int(round(stride_m / res))
    for t, d in enumerate(cube.times):
        if (want and d not in want) or d in done:
            continue
        cands = man[man.date == d]
        if cands.empty:
            click.echo(f'{tile} {d}: no flight of this date in the manifest, skipped')
            row = dict(tile=tile, date=d, t=t, flight_id='', sensor='', release='', de='', dn='',
                       iqr_e='', iqr_n='', n_cells=0, ncc='', n_cand=0, other='', source_file='',
                       method='cube', edge_de='', edge_dn='')
            pd.DataFrame([row]).to_csv(csv, mode='a', header=not csv.exists(), index=False)
            continue
        g, v = cube.read_gray(t, res)
        a = bandpass(g, v, res)
        results = []
        for _, r in cands.iterrows():
            gb, vb = read_gray(r.path, bounds, shape, alpha_band(r))
            b = bandpass(gb, vb, res)
            grid = measure_grid(a, v, b, vb, bounds, res, patch, stride)
            med, iqr, n = robust_shift(grid.D)
            results.append((np.nanmedian(grid.extra['ncc']), r, grid, med, iqr, n))
        results.sort(key=lambda z: -np.nan_to_num(z[0], nan=-1))
        ncc, r, grid, med, iqr, n = results[0]
        grid.extra.update(tile=np.array(tile), date=np.array(d), flight_id=np.array(r.id))
        grid.save(out_dir / tile / f'{d}.npz')
        row = dict(tile=tile, date=d, t=t, flight_id=r.id, sensor=r.sensor, release=r.release,
                   de=med[0], dn=med[1], iqr_e=iqr[0], iqr_n=iqr[1], n_cells=n,
                   ncc=ncc, n_cand=len(results),
                   other=';'.join(f'{z[1].id}:{z[0]:.3f}' for z in results[1:]),
                   source_file=(cube.attrs.get('tile_files') or [''] * (t + 1))[t],
                   method='cube', edge_de='', edge_dn='')
        pd.DataFrame([row]).to_csv(csv, mode='a', header=not csv.exists(), index=False)
        click.echo(f'{tile} {d} -> {r.id}: ({med[0]:+.3f}, {med[1]:+.3f}) m, '
                   f'IQR ({iqr[0]:.3f}, {iqr[1]:.3f}), {n} cells, NCC {ncc:.2f}'
                   + (f'; other {row["other"]}' if row['other'] else ''))


@cli.command('outline-offsets')
@click.argument('tile')
@click.argument('out_dir', type=click.Path(path_type=Path))
@click.option('--parts', type=click.Path(exists=True, path_type=Path),
              default=VICENTE / 'master_gdf_parts', show_default=True)
@click.option('--manifest', 'manifest_csv', type=click.Path(path_type=Path), default=None)
@click.option('--dates', default=None, help='Only these dates, comma-separated.')
@click.option('--subtile', default=60.0, show_default=True, help='Fit tile size (m).')
@click.option('--res', default=0.05, show_default=True)
@click.option('--max-shift', default=6.0, show_default=True)
def outline_offsets(tile, out_dir, parts, manifest_csv, dates, subtile, res, max_shift):
    """Fallback for a TILE without its cube: the (tile, date) translation
    from fitting Vicente's own polygons to the flight's global mosaic
    (contrast metric, median over subtiles), in cube-offsets' table format
    (method 'outlines'). Less exact than cube-offsets: about 0.05-0.1 m,
    a translation only (the mavic tiles also differ in scale by ~0.3%), and
    it absorbs any offset of the polygons on their own cube. On a day with
    two flights it uses the one that another tile's cube matched, else the
    phantom flight. Resumable."""
    import geopandas as gpd
    import rasterio
    from measure_outline_fit import outline_shifts
    man = sbc.read_manifest(manifest_csv or default_manifest())
    chosen = {}
    for c in out_dir.glob('*.csv'):
        try:
            t = pd.read_csv(c, dtype=str)
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            continue        # another array task is writing it
        if 'method' not in t or (t.method != 'outlines').all():
            chosen.update(dict(zip(t.date, t.flight_id)))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f'{tile}.csv'
    done = set(pd.read_csv(csv, dtype=str).date) if csv.exists() else set()
    want = set(dates.split(',')) if dates else None
    for f in sorted((parts / tile).glob('*.parquet')):
        d = f.name[:10]
        if (want and d not in want) or d in done:
            continue
        cands = man[man.date == d]
        if cands.empty:
            click.echo(f'{tile} {d}: no flight of this date in the manifest, skipped')
            continue
        fid = chosen.get(d) if chosen.get(d) in set(cands.id) else cands.id.iloc[0]
        r = cands.set_index('id').loc[fid]
        g = gpd.read_parquet(f)
        g = g[g.geometry.notna() & ~g.geometry.is_empty & g.is_valid]
        with rasterio.open(r.path) as src:
            s = outline_shifts(src, g.to_crs(src.crs), tile=subtile, res=res, max_shift=max_shift)
        v = s['contrast']
        if not len(v):
            click.echo(f'{tile} {d}: no subtile could be fitted, skipped')
            continue
        med = np.median(v, axis=0)
        iqr = np.subtract(*np.percentile(v, [75, 25], axis=0))
        e = np.median(s['edge'], axis=0)
        row = dict(tile=tile, date=d, t='', flight_id=fid, sensor=r.sensor, release=r.release,
                   de=med[0], dn=med[1], iqr_e=iqr[0], iqr_n=iqr[1], n_cells=len(v), ncc='',
                   n_cand=len(cands), other='', source_file='', method='outlines',
                   edge_de=e[0], edge_dn=e[1])
        pd.DataFrame([row]).to_csv(csv, mode='a', header=not csv.exists(), index=False)
        click.echo(f'{tile} {d} -> {fid}: ({med[0]:+.2f}, {med[1]:+.2f}) m, IQR ({iqr[0]:.2f}, '
                   f'{iqr[1]:.2f}), {len(v)} subtiles; edge metric ({e[0]:+.2f}, {e[1]:+.2f})')


@cli.command('local-grid')
@click.argument('fit_dir', type=click.Path(exists=True, path_type=Path))
@click.argument('out_npz', type=click.Path(path_type=Path))
@click.option('--manifest', 'manifest_csv', type=click.Path(path_type=Path), default=None)
@click.option('--model', default='bs100', show_default=True)
@click.option('--dates', default=None,
              help='Flights to use (default: every C3KW2X flight in the fit with a local mosaic).')
@click.option('--res', default=0.2, show_default=True)
@click.option('--patch-m', default=12.8, show_default=True)
@click.option('--stride-m', default=3.2, show_default=True)
@click.option('--work', type=click.Path(path_type=Path), default=None,
              help='Keep each flight\'s local -> global grid here (resumable). '
                   'Default: OUT_NPZ\'s directory / local_grids.')
def local_grid(fit_dir, out_npz, manifest_csv, model, dates, res, patch_m, stride_m, work):
    """Measure the C3KW2X local frame against the new frame. For each
    C3KW2X flight d with both mosaics: the local -> global(d) patch grid,
    composed with global(d) -> new. Writes the median over flights of
    local -> new as an offset grid on the local frame, with its spread (MAD
    over flights, m) and the number of flights per cell."""
    frame = SmoothFrame(fit_dir, model)
    man = sbc.read_manifest(manifest_csv or default_manifest()).set_index('id')
    if dates:
        ids = dates.split(',')
    else:
        ids = [d for d in frame.ids if d in man.index and man.loc[d, 'release'] == 'C3KW2X'
               and sbc.local_path(man.loc[d, 'date']) is not None
               and 'C3KW2X' in str(sbc.local_path(man.loc[d, 'date']))]
    if not ids:
        raise click.ClickException('no C3KW2X flight with a local mosaic in the fit')
    work = work or out_npz.parent / 'local_grids'
    work.mkdir(parents=True, exist_ok=True)
    bounds = sbc.BOUNDS
    shape = sbc.grid_shape(res)
    patch, stride = int(round(patch_m / res)), int(round(stride_m / res))
    stack, cx, cy = [], None, None
    for d in ids:
        f = work / f'{d}.npz'
        if not f.exists():
            date = man.loc[d, 'date']
            gl, vl = read_gray(sbc.local_path(date), bounds, shape)
            gg, vg = read_gray(man.loc[d, 'path'], bounds, shape, alpha_band(man.loc[d]))
            grid = measure_grid(bandpass(gl, vl, res), vl, bandpass(gg, vg, res), vg,
                                bounds, res, patch, stride)
            grid.extra.update(flight_id=np.array(d))
            grid.save(f)
        grid = OffsetGrid.load(f)
        cx, cy = grid.cx, grid.cy
        X, Y = np.meshgrid(cx, cy)
        ok = np.isfinite(grid.D[..., 0])
        q = np.full(grid.D.shape, np.nan)
        gx = X[ok] + grid.D[ok][:, 0]
        gy = Y[ok] + grid.D[ok][:, 1]
        nx, ny = frame.to_new(d, gx, gy)
        q[ok] = np.column_stack([nx - X[ok], ny - Y[ok]])
        med, iqr, n = robust_shift(grid.D)
        click.echo(f'{d}: local -> global median ({med[0]:+.2f}, {med[1]:+.2f}) m, '
                   f'IQR ({iqr[0]:.2f}, {iqr[1]:.2f}), {n} cells ({ok.mean():.0%})')
        stack.append(q)
    S = np.stack(stack)
    D = np.nanmedian(S, axis=0)
    n = np.isfinite(S[..., 0]).sum(axis=0)
    mad = np.nanmedian(np.hypot(*(S - D[None]).transpose(3, 0, 1, 2)), axis=0)
    D[n < max(3, len(ids) // 4)] = np.nan
    out = OffsetGrid(cx, cy, D, spread=mad, n=n, ids=np.array(ids),
                     frame=np.array(json.dumps(frame.describe())))
    out.save(out_npz)
    ok = np.isfinite(D[..., 0])
    click.echo(f'local -> new: {ok.mean():.0%} of cells from >= {max(3, len(ids) // 4)} flights; '
               f'median ({np.nanmedian(D[..., 0]):+.2f}, {np.nanmedian(D[..., 1]):+.2f}) m; '
               f'spread over flights median {np.nanmedian(mad[ok]):.2f} m, '
               f'p90 {np.nanpercentile(mad[ok], 90):.2f} m')


def frame_fn(frame, src, flight=None, grid=None):
    """Vertex function for one source frame."""
    if src == 'global':
        return lambda x, y: frame.to_new(flight, x, y)
    if src == 'local':
        return lambda x, y: grid.apply(x, y)
    if src == 'cube':
        def f(x, y):
            gx, gy = grid.apply(x, y)
            return frame.to_new(flight, gx, gy)
        return f
    raise ValueError(src)


def read_vector(path):
    import geopandas as gpd
    path = Path(path)
    return gpd.read_parquet(path) if path.suffix == '.parquet' else gpd.read_file(path)


def write_vector(g, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == '.parquet':
        g.to_parquet(path)
    else:
        g.to_file(path)


def frame_tags(frame):
    d = frame.describe()
    return {f'frame_{k}': v for k, v in d.items()}


@cli.command()
@click.argument('src_file', type=click.Path(exists=True, path_type=Path))
@click.argument('out_file', type=click.Path(path_type=Path))
@click.option('--fit', 'fit_dir', type=click.Path(exists=True, path_type=Path), required=True)
@click.option('--model', default='bs100', show_default=True)
@click.option('--from', 'src', type=click.Choice(['global', 'local']), required=True)
@click.option('--flight', default=None,
              help='global: the flight id the outlines were drawn on, for every row.')
@click.option('--flight-col', default=None,
              help='global: a column holding each row\'s flight id, or its date '
                   '(YYYY-MM-DD or YYYY_MM_DD; a date maps to the plain-date id, the phantom '
                   'flight on a day with two).')
@click.option('--local-grid', 'local_npz', type=click.Path(exists=True, path_type=Path), default=None,
              help='local: the local-grid output (default: results/outline_frames/local_to_new.npz).')
def move(src_file, out_file, fit_dir, model, src, flight, flight_col, local_npz):
    """Move SRC_FILE's outlines into the new frame and write OUT_FILE (format
    from its suffix). Adds src_frame, flight_id (global) and the frame's
    fit, model and reference."""
    frame = SmoothFrame(fit_dir, model)
    g = read_vector(src_file)
    if g.crs is not None and g.crs.to_epsg() != 32617:
        g = g.to_crs(epsg=32617)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    if src == 'local':
        npz = local_npz or DATA / 'results/outline_frames/local_to_new.npz'
        grid = OffsetGrid.load(npz)
        check_same_fit(grid, frame)
        grid = grid.filled(median_size=0)
        g['geometry'] = transform_geoms(g.geometry, frame_fn(frame, 'local', grid=grid))
    else:
        if bool(flight) == bool(flight_col):
            raise click.UsageError('--from global needs one of --flight and --flight-col')
        if flight:
            g['flight_id'] = flight
        else:
            v = g[flight_col].astype(str).str.replace('_', '-', n=2)
            g['flight_id'] = [s if s in frame.ids else s[:10] for s in v]
        unknown = sorted(set(g.flight_id) - set(frame.ids))
        if unknown:
            click.echo(f'not in the fit, left out: {", ".join(unknown)}')
            g = g[g.flight_id.isin(frame.ids)].copy()
        for fid, idx in g.groupby('flight_id').groups.items():
            g.loc[idx, 'geometry'] = transform_geoms(g.loc[idx, 'geometry'],
                                                     frame_fn(frame, 'global', flight=fid)).values
    g['src_frame'] = src
    for k, v in frame_tags(frame).items():
        g[k] = v
    write_vector(g, out_file)
    click.echo(f'{len(g)} outlines -> {out_file}')


def check_same_fit(grid, frame):
    if 'frame' not in grid.extra:
        return
    made = json.loads(str(grid.extra['frame']))
    now = frame.describe()
    keys = ('model', 'reference', 'reference_stat')
    if any(made.get(k) != now.get(k) for k in keys) or Path(made['fit_dir']).name != Path(now['fit_dir']).name:
        raise click.ClickException(f'grid was made with fit {made}, not {now}')


def cube_grids(offsets_dir, tile, mode, max_iqr):
    """{date: (flight_id, OffsetGrid, model)} for one tile from cube-offsets.
    mode 'translation' uses the median shift; 'grid' the filled patch grid;
    'auto' the translation unless either IQR exceeds max_iqr."""
    csv = offsets_dir / f'{tile}.csv'
    if not csv.exists():
        return {}
    tab = pd.read_csv(csv, dtype={'date': str, 'flight_id': str})
    out = {}
    for _, r in tab.iterrows():
        if not isinstance(r.flight_id, str) or not r.flight_id:
            continue
        has_grid = r.get('method', 'cube') != 'outlines'
        use_grid = has_grid and (mode == 'grid' or (mode == 'auto' and max(r.iqr_e, r.iqr_n) > max_iqr))
        if use_grid:
            g = OffsetGrid.load(offsets_dir / tile / f'{r.date}.npz').filled(median_size=3)
            out[r.date] = (r.flight_id, g, 'grid')
        else:
            g = OffsetGrid(np.array([0.0, 1.0]), np.array([1.0, 0.0]),
                           np.broadcast_to(np.array([r.de, r.dn]), (2, 2, 2)).copy())
            out[r.date] = (r.flight_id, g, 'translation' if has_grid else 'outlines')
    return out


@cli.command()
@click.argument('out_file', type=click.Path(path_type=Path))
@click.option('--parts', type=click.Path(exists=True, path_type=Path),
              default=VICENTE / 'master_gdf_parts', show_default=True)
@click.option('--offsets', 'offsets_dir', type=click.Path(path_type=Path),
              default=DATA / 'results/outline_frames/cube_offsets', show_default=True,
              help='cube-offsets output: <tile>.csv and <tile>/<date>.npz.')
@click.option('--fit', 'fit_dir', type=click.Path(exists=True, path_type=Path), required=True)
@click.option('--model', default='bs100', show_default=True)
@click.option('--tiles', default=None, help='Only these tiles, comma-separated.')
@click.option('--cube-model', type=click.Choice(['auto', 'translation', 'grid']), default='auto',
              show_default=True)
@click.option('--max-iqr', default=0.05, show_default=True,
              help='auto: use the patch grid when the shift\'s IQR exceeds this (m).')
def vicente(out_file, parts, offsets_dir, fit_dir, model, tiles, cube_model, max_iqr):
    """Move Vicente's per-date polygons (master_gdf_parts/<tile>/<date>.parquet)
    into the new frame: cube -> global mosaic of the flight, by the
    cube-offsets measurement of that (tile, date), then global -> new. Rows of a
    (tile, date) without a measurement are left out and listed. Writes one
    file with every column plus flight_id, cube_de, cube_dn, cube_model and
    the frame."""
    import geopandas as gpd
    frame = SmoothFrame(fit_dir, model)
    tile_dirs = sorted(p for p in parts.iterdir() if p.is_dir())
    if tiles:
        tile_dirs = [p for p in tile_dirs if p.name in tiles.split(',')]
    outs, missing = [], []
    for td in tile_dirs:
        grids = cube_grids(offsets_dir, td.name, cube_model, max_iqr)
        n_tile = 0
        for f in sorted(td.glob('*.parquet')):
            d = f.name[:10]
            if d not in grids:
                missing.append(f'{td.name}/{d}')
                continue
            fid, grid, how = grids[d]
            if fid not in frame.ids:
                missing.append(f'{td.name}/{d} ({fid} not in the fit)')
                continue
            g = gpd.read_parquet(f)
            g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
            g['geometry'] = transform_geoms(g.geometry, frame_fn(frame, 'cube', flight=fid, grid=grid))
            d0 = grid(np.array([grid.cx.mean()]), np.array([grid.cy.mean()]))[0]
            g['flight_id'], g['cube_model'] = fid, how
            g['cube_de'], g['cube_dn'] = round(float(d0[0]), 3), round(float(d0[1]), 3)
            outs.append(g)
            n_tile += len(g)
        click.echo(f'{td.name}: {n_tile} polygons on {len(grids)} measured dates')
    if missing:
        click.echo(f'{len(missing)} (tile, date) without a cube measurement, left out: '
                   + ', '.join(missing[:20]) + (' ...' if len(missing) > 20 else ''))
    if not outs:
        raise click.ClickException('nothing moved')
    g = pd.concat(outs, ignore_index=True)
    g = gpd.GeoDataFrame(g, geometry='geometry', crs=outs[0].crs)
    g['src_frame'] = 'cube'
    for k, v in frame_tags(frame).items():
        g[k] = v
    write_vector(g, out_file)
    click.echo(f'{len(g)} polygons -> {out_file}')


@cli.command()
@click.argument('mosaic', type=click.Path(exists=True))
@click.argument('outlines', type=click.Path(exists=True))
@click.option('--date', default=None, help='Keep rows whose date (column --date-col) is this.')
@click.option('--date-col', default='date', show_default=True)
@click.option('--flight', default=None, help='Keep rows whose flight_id is this.')
@click.option('--bounds', default=None, help='x0,y0,x1,y1: only tiles inside these bounds.')
@click.option('--tile', default=60.0, show_default=True)
@click.option('--max-shift', default=6.0, show_default=True)
def check(mosaic, outlines, date, date_col, flight, bounds, tile, max_shift):
    """How far OUTLINES sit from the crowns in MOSAIC (median and IQR over
    tiles of the contrast and edge shifts; see measure_outline_fit.py). Moved
    outlines fit their flight's warped mosaic when both medians are near 0
    with a small IQR."""
    g = read_vector(outlines)     # before rasterio: importing it first breaks pyogrio's GDAL data
    import rasterio
    from measure_outline_fit import outline_shifts, summarize
    if date:
        key = g[date_col].astype(str).str[:10].str.replace('_', '-')
        g = g[key == date.replace('_', '-')]
    if flight:
        g = g[g.flight_id == flight]
    if g.empty:
        raise click.ClickException('no outlines left after the date/flight filter')
    with rasterio.open(mosaic) as src:
        g = g.to_crs(src.crs)
        g = g[g.geometry.notna() & g.is_valid]
        b = tuple(map(float, bounds.split(','))) if bounds else None
        click.echo(f'{len(g)} outlines')
        click.echo(summarize(outline_shifts(src, g, tile=tile, max_shift=max_shift, bounds=b)))


if __name__ == '__main__':
    cli()
