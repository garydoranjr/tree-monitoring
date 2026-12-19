#!/usr/bin/env python
"""Co-register globally aligned 50 ha drone mosaics jointly ("bundle
adjustment") with a smooth displacement field per flight.

Each flight d gets a field u_d(x) (east, north, in m): ground point g appears
at g + u_d(g) in that flight's global mosaic. Between two flights i and j,
the content at x in i appears at x + u_j(x) - u_i(x) in j, so every patch
offset measured between a pair is one linear equation in the two fields.
The fields are cubic B-splines on a control grid with spacing --spacing (m),
so they cannot bend at scales much finer than that: a crown keeps its shape
and only moves. All pairs are solved together by robust (Huber, IRLS)
least squares with a curvature penalty and a gauge that holds the mean
field over flights at zero. Spacing 0 fits one translation per flight; the
`tiles` model fits one translation per flight per 250 m tile (Vicente's
8-tile layout, but solved jointly).

Subcommands:
  load     read each flight's portal COG as band-passed luminance at --res m
           on a common grid (cache).
  measure  per pair of flights: a rigid offset from the whole plot, then
           patch offsets (cross-correlation of Hann-windowed band-passed
           patches, parabolic sub-pixel peak) on a grid of patches.
  fit      solve the fields for several models; cross-validate by holding
           out whole pairs; write the fields and a summary.
  render   resample crops of flights at native resolution with a fitted field.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import click
import numpy as np
import pandas as pd

COG_DIR = Path('/Volumes/Earth03/flower/portal/cogs')
# Common grid: the phantom 50 ha mosaics' extent.
BOUNDS = (625754.0, 1011724.0, 626809.0, 1012295.0)


def grid_shape(res):
    w = int(round((BOUNDS[2] - BOUNDS[0]) / res))
    h = int(round((BOUNDS[3] - BOUNDS[1]) / res))
    return h, w


def read_gray(path, res):
    """Mean RGB of a mosaic on the common grid at res m, and its valid mask."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    h, w = grid_shape(res)
    with rasterio.open(path) as src:
        win = from_bounds(*BOUNDS, transform=src.transform)
        arr = src.read([1, 2, 3], window=win, out_shape=(3, h, w), boundless=True,
                       fill_value=0, resampling=Resampling.average).astype(np.float32)
    valid = arr.max(axis=0) > 0
    return arr.mean(axis=0), valid


def bandpass(gray, valid, lo, hi):
    """Difference of Gaussians (sigmas lo, hi in px), normalized, with
    invalid pixels set to zero."""
    from scipy.ndimage import gaussian_filter
    g = np.where(valid, gray, gray[valid].mean())
    b = gaussian_filter(g, lo) - gaussian_filter(g, hi)
    b /= b[valid].std()
    b[~valid] = 0
    return b.astype(np.float32)


@click.group()
def cli():
    pass


@cli.command()
@click.argument('out_dir', type=click.Path(path_type=Path))
@click.option('--dates', required=True, help='Comma-separated YYYY-MM-DD.')
@click.option('--res', default=0.2, show_default=True)
def load(out_dir, dates, res):
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = dates.split(',')
    for d in dates:
        out = out_dir / f'{d}.npz'
        if out.exists():
            continue
        gray, valid = read_gray(COG_DIR / f'{d}.tif', res)
        # Band-pass: about 0.2-2 m at 0.2 m, crowns and gaps without lighting.
        bp = bandpass(gray, valid, 1.0, 10.0)
        np.savez_compressed(out, bp=bp, valid=valid)
        print(d, bp.shape, f'{valid.mean():.3f}')
    json.dump({'dates': dates, 'res': res, 'bounds': BOUNDS},
              open(out_dir / 'meta.json', 'w'), indent=1)


XCORR_CHUNK = 128   # patches per FFT batch: ~70 MB at 128 px patches


def xcorr_offsets(A, B):
    """Offsets (dy, dx) in px such that A's content appears at B's p + d, for
    stacks of patches (n, s, s), from the cross-correlation peak, with a
    parabolic sub-pixel fit. Also the peak NCC and the ratio of the peak to
    the second peak (outside 3 px). Works in chunks to bound memory."""
    outs = [_xcorr_chunk(A[k:k + XCORR_CHUNK], B[k:k + XCORR_CHUNK])
            for k in range(0, len(A), XCORR_CHUNK)]
    return tuple(np.concatenate(z) for z in zip(*outs))


def _xcorr_chunk(A, B):
    from scipy import fft
    n, s, _ = A.shape
    win = np.outer(np.hanning(s), np.hanning(s)).astype(np.float32)
    a = ((A - A.mean(axis=(1, 2), keepdims=True)) * win).astype(np.float32)
    b = ((B - B.mean(axis=(1, 2), keepdims=True)) * win).astype(np.float32)
    na = np.sqrt((a ** 2).sum(axis=(1, 2)))
    nb = np.sqrt((b ** 2).sum(axis=(1, 2)))
    Fa = fft.rfft2(a, s=(2 * s, 2 * s), workers=1)
    Fb = fft.rfft2(b, s=(2 * s, 2 * s), workers=1)
    Fb *= np.conj(Fa)
    del Fa
    c = fft.irfft2(Fb, s=(2 * s, 2 * s), workers=1)
    del Fb
    m = s // 2                                # search +- s/2 px
    # Zero lag sits at index 0; gather lags -m..m on both axes.
    idx = np.r_[2 * s - m:2 * s, 0:m + 1]
    sub = c[:, idx][:, :, idx] / ((na * nb)[:, None, None] + 1e-9)
    del c
    flat = sub.reshape(n, -1)
    k = flat.argmax(axis=1)
    iy, ix = np.unravel_index(k, sub.shape[1:])
    peak = flat[np.arange(n), k]
    out = np.full((n, 2), np.nan)
    second = np.zeros(n)
    yy, xx = np.mgrid[0:sub.shape[1], 0:sub.shape[2]]
    for t in range(n):
        y, x = iy[t], ix[t]
        if 0 < y < sub.shape[1] - 1 and 0 < x < sub.shape[2] - 1:
            def para(a0, a1, a2):
                den = a0 - 2 * a1 + a2
                return 0.5 * (a0 - a2) / den if den < 0 else 0.0
            dy = para(sub[t, y - 1, x], sub[t, y, x], sub[t, y + 1, x])
            dx = para(sub[t, y, x - 1], sub[t, y, x], sub[t, y, x + 1])
            out[t] = (y - m + dy, x - m + dx)
        far = (np.abs(yy - y) > 3) | (np.abs(xx - x) > 3)
        second[t] = sub[t][far].max()
    return out, peak, peak / np.maximum(second, 1e-6)


def rigid_offset(a, va, b, vb, res, coarse=4):
    """Whole-plot rigid offset (dy, dx) in px of b relative to a."""
    from skimage.registration import phase_cross_correlation
    from skimage.transform import downscale_local_mean
    A = downscale_local_mean(a, (coarse, coarse))
    B = downscale_local_mean(b, (coarse, coarse))
    MA = downscale_local_mean(va.astype(np.float32), (coarse, coarse)) > 0.99
    MB = downscale_local_mean(vb.astype(np.float32), (coarse, coarse)) > 0.99
    shift = phase_cross_correlation(A, B, reference_mask=MA, moving_mask=MB)
    shift = shift[0] if isinstance(shift, tuple) else shift
    # skimage returns the shift that moves B onto A, i.e. -(offset of A in B).
    return -np.asarray(shift, float) * coarse


def measure_pair(args):
    cache, di, dj, patch, stride = args
    za, zb = np.load(cache / f'{di}.npz'), np.load(cache / f'{dj}.npz')
    a, va, b, vb = za['bp'], za['valid'], zb['bp'], zb['valid']
    res = json.load(open(cache / 'meta.json'))['res']
    r = rigid_offset(a, va, b, vb, res)
    ry, rx = int(round(r[0])), int(round(r[1]))
    h, w = a.shape
    ys = np.arange(0, h - patch, stride)
    xs = np.arange(0, w - patch, stride)
    A, B, cen = [], [], []
    for y in ys:
        for x in xs:
            y2, x2 = y + ry, x + rx
            if not (0 <= y2 < h - patch and 0 <= x2 < w - patch):
                continue
            if va[y:y + patch, x:x + patch].mean() < 0.98 or vb[y2:y2 + patch, x2:x2 + patch].mean() < 0.98:
                continue
            A.append(a[y:y + patch, x:x + patch])
            B.append(b[y2:y2 + patch, x2:x2 + patch])
            cen.append((y + patch / 2, x + patch / 2))
    if not A:
        return None
    off, ncc, ratio = xcorr_offsets(np.stack(A), np.stack(B))
    cen = np.array(cen)
    x0, y1 = BOUNDS[0], BOUNDS[3]
    df = pd.DataFrame({
        'i': di, 'j': dj,
        'x': x0 + cen[:, 1] * res, 'y': y1 - cen[:, 0] * res,
        # offset of i's content in j, in m (east, north)
        'de': (off[:, 1] + rx) * res, 'dn': -(off[:, 0] + ry) * res,
        'ncc': ncc, 'ratio': ratio,
        'rigid_e': rx * res, 'rigid_n': -ry * res,
    })
    return df


@cli.command()
@click.argument('cache', type=click.Path(path_type=Path))
@click.argument('out_csv', type=click.Path(path_type=Path))
@click.option('--max-gap', default=5, show_default=True,
              help='Pair flights at most this many places apart in date order.')
@click.option('--patch-m', default=25.6, show_default=True)
@click.option('--stride-m', default=12.8, show_default=True)
@click.option('--jobs', default=8, show_default=True)
def measure(cache, out_csv, max_gap, patch_m, stride_m, jobs):
    meta = json.load(open(cache / 'meta.json'))
    dates, res = meta['dates'], meta['res']
    patch, stride = int(round(patch_m / res)), int(round(stride_m / res))
    pairs = [(dates[i], dates[j]) for i in range(len(dates))
             for j in range(i + 1, min(len(dates), i + max_gap + 1))]
    # One file per pair, so an interrupted run resumes.
    pair_dir = out_csv.with_suffix('.pairs')
    pair_dir.mkdir(exist_ok=True)
    todo = [(di, dj) for di, dj in pairs if not (pair_dir / f'{di}_{dj}.csv').exists()]
    args = [(cache, di, dj, patch, stride) for di, dj in todo]
    with ProcessPoolExecutor(jobs) as ex:
        for k, df in enumerate(ex.map(measure_pair, args)):
            di, dj = todo[k]
            if df is None:
                df = pd.DataFrame(columns=['i', 'j'])
            df.to_csv(pair_dir / f'{di}_{dj}.csv', index=False)
            if len(df):
                print(f'{k + 1}/{len(todo)} {todo[k]} n={len(df)} '
                      f'ncc={df.ncc.median():.2f} rigid=({df.rigid_e.iloc[0]:+.2f},{df.rigid_n.iloc[0]:+.2f})',
                      flush=True)
    out = [pd.read_csv(pair_dir / f'{di}_{dj}.csv') for di, dj in pairs]
    pd.concat([o for o in out if len(o)]).to_csv(out_csv, index=False)


# --------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------
TILE_X = np.linspace(BOUNDS[0], BOUNDS[2], 5)   # 4 x 2 tiles, about 264 x 286 m
TILE_Y = np.linspace(BOUNDS[1], BOUNDS[3], 3)


def bspline_basis(t):
    """Cubic B-spline weights for fractional positions t in [0, 1): (n, 4)."""
    t = np.asarray(t)
    return np.stack([(1 - t) ** 3 / 6,
                     (3 * t ** 3 - 6 * t ** 2 + 4) / 6,
                     (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6,
                     t ** 3 / 6], axis=1)


class Field:
    """Per-flight displacement model, linear in its coefficients."""

    def __init__(self, model, spacing=None):
        self.model, self.spacing = model, spacing
        if model == 'bspline':
            self.nx = int(np.ceil((BOUNDS[2] - BOUNDS[0]) / spacing)) + 3
            self.ny = int(np.ceil((BOUNDS[3] - BOUNDS[1]) / spacing)) + 3
            self.ncoef = self.nx * self.ny
        elif model == 'rigid':
            self.ncoef = 1
        elif model == 'affine':
            self.ncoef = 3
        elif model == 'tiles':
            self.ncoef = (len(TILE_X) - 1) * (len(TILE_Y) - 1)

    def design(self, x, y):
        """(rows, cols, vals) of the sparse map from coefficients to u(x, y)."""
        n = len(x)
        if self.model == 'rigid':
            return np.arange(n), np.zeros(n, int), np.ones(n)
        if self.model == 'affine':
            cx = (BOUNDS[0] + BOUNDS[2]) / 2
            cy = (BOUNDS[1] + BOUNDS[3]) / 2
            r = np.repeat(np.arange(n), 3)
            c = np.tile(np.arange(3), n)
            v = np.stack([np.ones(n), (x - cx) / 500, (y - cy) / 500], 1).ravel()
            return r, c, v
        if self.model == 'tiles':
            ix = np.clip(np.searchsorted(TILE_X, x) - 1, 0, len(TILE_X) - 2)
            iy = np.clip(np.searchsorted(TILE_Y, y) - 1, 0, len(TILE_Y) - 2)
            return np.arange(n), iy * (len(TILE_X) - 1) + ix, np.ones(n)
        fx = (x - BOUNDS[0]) / self.spacing
        fy = (y - BOUNDS[1]) / self.spacing
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        bx, by = bspline_basis(fx - ix), bspline_basis(fy - iy)
        rows, cols, vals = [], [], []
        for a in range(4):
            for b in range(4):
                rows.append(np.arange(n))
                cols.append((iy + b) * self.nx + (ix + a))
                vals.append(by[:, b] * bx[:, a])
        return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)

    def roughness(self):
        """Second-difference operator on the control grid (bspline only)."""
        import scipy.sparse as sp
        if self.model != 'bspline':
            return sp.csr_matrix((0, self.ncoef))
        def d2(n):
            return sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)],
                            [0, 1, 2], shape=(n - 2, n))
        Ix, Iy = sp.identity(self.nx), sp.identity(self.ny)
        return sp.vstack([sp.kron(Iy, d2(self.nx)), sp.kron(d2(self.ny), Ix)]).tocsr()


def solve(obs, dates, field, lam=1.0, huber=0.3, n_irls=8):
    """Coefficients (n_dates, ncoef, 2) from patch offsets m_ij = u_j - u_i."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    k = {d: n for n, d in enumerate(dates)}
    nd, nc = len(dates), field.ncoef
    r, c, v = field.design(obs.x.values, obs.y.values)
    ii = obs.i.map(k).values[r]
    jj = obs.j.map(k).values[r]
    n = len(obs)
    A = sp.csr_matrix((np.concatenate([v, -v]),
                       (np.concatenate([r, r]), np.concatenate([jj * nc + c, ii * nc + c]))),
                      shape=(n, nd * nc))
    R = field.roughness()
    Rall = sp.block_diag([R] * nd) if R.shape[0] else sp.csr_matrix((0, nd * nc))
    G = sp.hstack([sp.identity(nc)] * nd)      # gauge: sum of fields = 0
    # Normal equations, solved directly; the robust weight uses the length of
    # the (east, north) residual, so both components share one factorization.
    P = (lam * (Rall.T @ Rall) + 100.0 * (G.T @ G)).tocsc()
    Bm = obs[['de', 'dn']].values
    w = obs.weight.values.copy()
    sol = np.zeros((nd * nc, 2))
    for it in range(n_irls):
        AtW = A.T @ sp.diags(w)
        N = (AtW @ A + P + 1e-9 * sp.identity(nd * nc)).tocsc()
        rhs = np.asarray(AtW @ Bm)
        if nd * nc <= 12000:
            sol = splu(N).solve(rhs)
        else:
            # Large models: conjugate gradients (N is symmetric positive
            # definite), warm-started, to keep memory bounded.
            from scipy.sparse.linalg import cg, LinearOperator
            dinv = 1.0 / N.diagonal()
            M = LinearOperator(N.shape, matvec=lambda v: dinv * v)
            sol = np.stack([cg(N, rhs[:, q], x0=sol[:, q], M=M, rtol=1e-8, maxiter=5000)[0]
                            for q in range(2)], 1)
        res = np.hypot(*(A @ sol - Bm).T)
        hub = np.where(res <= huber, 1.0, huber / np.maximum(res, 1e-9))
        w = obs.weight.values * hub
    return sol.reshape(nd, nc, 2)


def predict(obs, dates, field, coef):
    """Predicted (de, dn) of each observation."""
    k = {d: n for n, d in enumerate(dates)}
    r, c, v = field.design(obs.x.values, obs.y.values)
    ii = obs.i.map(k).values[r]
    jj = obs.j.map(k).values[r]
    out = np.zeros((len(obs), 2))
    for comp in range(2):
        contrib = v * (coef[jj, c, comp] - coef[ii, c, comp])
        out[:, comp] = np.bincount(r, contrib, minlength=len(obs))
    return out


def eval_field(dates, field, coef, x, y):
    """u_d at points: (n_dates, n_points, 2)."""
    r, c, v = field.design(x, y)
    out = np.zeros((len(dates), len(x), 2))
    for d in range(len(dates)):
        for comp in range(2):
            out[d, :, comp] = np.bincount(r, v * coef[d, c, comp], minlength=len(x))
    return out


MODELS = {
    'rigid': ('rigid', None), 'affine': ('affine', None), 'tiles': ('tiles', None),
    'bs200': ('bspline', 200.0), 'bs100': ('bspline', 100.0),
    'bs50': ('bspline', 50.0), 'bs25': ('bspline', 25.0),
}


def load_obs(csv, min_ncc, min_ratio):
    obs = pd.read_csv(csv)
    ok = (obs.ncc >= min_ncc) & (obs.ratio >= min_ratio) & obs.de.notna()
    obs = obs[ok].copy()
    obs['weight'] = np.clip(obs.ncc, 0, 1) ** 2
    return obs


@cli.command()
@click.argument('cache', type=click.Path(path_type=Path))
@click.argument('obs_csv', type=click.Path(path_type=Path))
@click.argument('out_dir', type=click.Path(path_type=Path))
@click.option('--models', default='rigid,affine,tiles,bs200,bs100,bs50,bs25', show_default=True)
@click.option('--lam', default=1.0, show_default=True, help='Curvature penalty weight.')
@click.option('--min-ncc', default=0.3, show_default=True)
@click.option('--min-ratio', default=1.15, show_default=True)
@click.option('--folds', default=5, show_default=True, help='Hold out whole pairs.')
def fit(cache, obs_csv, out_dir, models, lam, min_ncc, min_ratio, folds):
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = json.load(open(cache / 'meta.json'))['dates']
    obs = load_obs(obs_csv, min_ncc, min_ratio)
    print(f'{len(obs)} patch offsets on {obs.groupby(["i", "j"]).ngroups} pairs')
    pairs = obs[['i', 'j']].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(0)
    pairs['fold'] = rng.permutation(len(pairs)) % folds
    obs = obs.merge(pairs, on=['i', 'j'])
    rows = []
    for name in models.split(','):
        field = Field(*MODELS[name])
        # Hold out whole pairs: the test is whether the other pairs' fields
        # predict this pair, so a field that just copies one pair's noise fails.
        cv = np.zeros((len(obs), 2))
        for f in range(folds):
            tr = obs.fold != f
            coef = solve(obs[tr], dates, field, lam)
            cv[~tr.values] = predict(obs[~tr], dates, field, coef)
        coef = solve(obs, dates, field, lam)
        fitted = predict(obs, dates, field, coef)
        meas = obs[['de', 'dn']].values
        rcv = np.hypot(*(meas - cv).T)
        rfit = np.hypot(*(meas - fitted).T)
        np.save(out_dir / f'coef_{name}.npy', coef)
        row = dict(model=name, ncoef=field.ncoef,
                   fit_med=np.median(rfit), cv_med=np.median(rcv),
                   cv_p90=np.percentile(rcv, 90),
                   raw_med=np.median(np.hypot(obs.de, obs.dn)))
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        obs[f'cv_{name}'] = rcv
    pd.DataFrame(rows).to_csv(out_dir / 'fit_summary.csv', index=False)
    obs.to_csv(out_dir / 'obs_cv.csv', index=False)
    json.dump({'dates': dates, 'lam': lam, 'min_ncc': min_ncc, 'min_ratio': min_ratio,
               'models': {m: MODELS[m] for m in models.split(',')}},
              open(out_dir / 'fit_meta.json', 'w'), indent=1)


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------
STRI = Path('/Volumes/Earth03/flower/stri')


def local_path(date):
    """STRI's locally aligned mosaic of a phantom flight, or None (mavic)."""
    stem = f'BCI_50ha_{date.replace("-", "_")}_local.tif'
    for rel in ('C3KW2X', '24782016'):
        p = STRI / rel / 'BCI_50ha_timeseries_local_alignment' / stem
        if p.exists():
            return p
    return None


def read_window_rgb(path, bounds, res):
    """RGB uint8 of bounds at res m (bilinear), from any mosaic."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    x0, y0, x1, y1 = bounds
    h, w = int(round((y1 - y0) / res)), int(round((x1 - x0) / res))
    with rasterio.open(path) as src:
        win = from_bounds(*bounds, transform=src.transform)
        arr = src.read([1, 2, 3], window=win, out_shape=(3, h, w), boundless=True,
                       fill_value=0, resampling=Resampling.bilinear)
        if arr.dtype != np.uint8:      # STRI mosaics read directly: stretch
            a = arr.astype(np.float32)
            lo, hi = np.percentile(a[a > 0], [1, 99]) if (a > 0).any() else (0, 1)
            arr = np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    return np.moveaxis(arr, 0, -1)


def render_warped(path, bounds, res, ufun, margin=8.0):
    """Crop of a global mosaic resampled into the common frame: output ground
    point g samples the mosaic at g + u(g)."""
    from scipy.ndimage import map_coordinates
    x0, y0, x1, y1 = bounds
    big = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    src = read_window_rgb(path, big, res)
    h, w = int(round((y1 - y0) / res)), int(round((x1 - x0) / res))
    gy, gx = np.mgrid[0:h, 0:w]
    X = x0 + (gx + 0.5) * res
    Y = y1 - (gy + 0.5) * res
    ue, un = ufun(X.ravel(), Y.ravel())
    sx = (X.ravel() + ue - big[0]) / res - 0.5
    sy = (big[3] - (Y.ravel() + un)) / res - 0.5
    out = np.stack([map_coordinates(src[..., k].astype(np.float32), [sy, sx], order=1)
                    for k in range(3)], -1)
    return np.clip(out, 0, 255).reshape(h, w, 3).astype(np.uint8)


@cli.command()
@click.argument('fit_dir', type=click.Path(path_type=Path))
@click.argument('out_dir', type=click.Path(path_type=Path))
@click.option('--model', default='bs100', show_default=True)
@click.option('--center', required=True, help='Easting,northing of the crop center.')
@click.option('--size', default=40.0, show_default=True, help='Crop side, m.')
@click.option('--dates', required=True)
@click.option('--res', default=0.045, show_default=True)
@click.option('--name', default='crop')
def render(fit_dir, out_dir, model, center, size, dates, res, name):
    from PIL import Image, ImageDraw
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(fit_dir / 'fit_meta.json'))
    all_dates = meta['dates']
    field = Field(*MODELS[model])
    coef = np.load(fit_dir / f'coef_{model}.npy')
    cx, cy = map(float, center.split(','))
    b = (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)
    dates = dates.split(',')
    rows = {'global': [], 'local': [], model: []}
    for d in dates:
        k = all_dates.index(d)

        def ufun(x, y, k=k):
            # The field is smooth at >= 25 m: evaluate it on a coarse grid
            # would do; direct evaluation is cheap enough for one crop.
            u = eval_field([d], field, coef[k:k + 1], x, y)[0]
            return u[:, 0], u[:, 1]
        rows['global'].append(read_window_rgb(COG_DIR / f'{d}.tif', b, res))
        lp = local_path(d)
        rows['local'].append(read_window_rgb(lp, b, res) if lp else None)
        rows[model].append(render_warped(COG_DIR / f'{d}.tif', b, res, ufun))
        print(d, 'local' if lp else 'no local', flush=True)
    # Composite: one row per version, one column per flight, 5 m grid lines
    # fixed on the ground so motion between columns is visible.
    from PIL import ImageFont
    font = ImageFont.load_default(size=36)
    small = ImageFont.load_default(size=28)
    tile = rows['global'][0].shape[0]
    lab = 48
    W, H = len(dates) * (tile + 6), len(rows) * (tile + lab + 6) + lab
    comp = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(comp)
    for c, d in enumerate(dates):
        dr.text((c * (tile + 6) + 8, 6), d, fill='black', font=font)
    for r, (ver, ims) in enumerate(rows.items()):
        y = lab + r * (tile + lab + 6)
        dr.text((8, y + 8), {'global': 'STRI global alignment (as published)',
                             'local': 'STRI local alignment (as published)',
                             model: f'Global mosaics + joint smooth field ({model[2:]} m control spacing)'}[ver],
                fill='black', font=font)
        for c, im in enumerate(ims):
            x = c * (tile + 6)
            if im is None:
                dr.rectangle([x, y + lab, x + tile, y + lab + tile], fill=(220, 220, 220))
                dr.text((x + 20, y + lab + tile // 2), 'no local mosaic (mavic)', fill='black', font=small)
                continue
            pim = Image.fromarray(im)
            g = ImageDraw.Draw(pim)
            step = int(round(5.0 / res))
            for p in range(step, tile, step):
                g.line([(p, 0), (p, tile)], fill=(255, 255, 0), width=1)
                g.line([(0, p), (tile, p)], fill=(255, 255, 0), width=1)
            comp.paste(pim, (x, y + lab))
    comp.save(out_dir / f'{name}_{model}_grid.jpg', quality=90)
    # Flicker GIFs, one per version.
    for ver, ims in rows.items():
        frames = []
        for d, im in zip(dates, ims):
            if im is None:
                continue
            pim = Image.fromarray(im).resize((tile // 2 * 2, tile // 2 * 2))
            ImageDraw.Draw(pim).text((10, 8), d, fill='yellow', font=small)
            frames.append(pim)
        if len(frames) > 1:
            frames[0].save(out_dir / f'{name}_{ver}.gif', save_all=True,
                           append_images=frames[1:], duration=600, loop=0)
    json.dump({'bounds': b, 'model': model, 'dates': dates, 'res': res},
              open(out_dir / f'{name}_meta.json', 'w'), indent=1)


if __name__ == '__main__':
    cli()
