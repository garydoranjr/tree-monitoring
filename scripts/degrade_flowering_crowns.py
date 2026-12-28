#!/usr/bin/env python
"""At what pixel size can a flowering crown still be told from a non-flowering one?

Degrades drone images of hand-labeled crowns to coarser pixels and measures how
well flowering separates from non-flowering crowns of the same species on the
same flight. No drone or Planet classifier is involved, so the result is about
what is physically visible at a resolution, apart from label transfer and model
error.

Degradation. Drone DN are treated as sRGB-encoded and converted to linear light,
blurred with a Gaussian of FWHM = --psf-fwhm pixels, and averaged over square
pixels on a fixed UTM grid (exact area weights). The grid is moved to --phases
sub-pixel positions, since where a crown falls on the grid matters when a crown
is a few pixels wide.

Measure. Each crown-date becomes a few color, texture and crown-versus-surround
features of the pixels at least half inside the outline. Two scores are used:
  model   logistic regression on all features, refitted at each resolution and
          cross-validated by crown (a crown is never in both train and test);
  index   mean magenta excess (R+B-2G)/(R+G+B) of the crown, with nothing fitted.
Both are scored by the within-flight AUROC: the probability that a flowering
crown outranks a non-flowering crown of the same species on the same flight.
Intervals resample whole crowns (the models are not refitted per resample).

Outlines must sit on their crowns. The dated map is in the C3KW2X local frame,
and on 24782016 flights it is off by a shift that differs by flight and drifts
across the plot. The shift is measured in 60 m tiles on every flight
(measure_outline_fit.outline_shifts), and each crown moves by the median of its
nearest nine tiles; crowns where those disagree are skipped.
Use --no-offsets when the outlines are already in the mosaics' frame.

What a degraded drone image is not. It keeps the drone camera's broad RGB bands
(no near infrared, not PlanetScope's band passes), has no atmosphere, haze or
cloud, no satellite view angle, and an assumed Gaussian blur in place of the
measured MTF. The crown, its species and its outline are known, and crowns are
compared within one flight, so there is no change of calibration between dates.
The noise and misreg scenarios add only simple pixel noise and outline error.
The result is therefore an upper bound on what a satellite at that pixel size
could show, not a prediction of PlanetScope skill.

Small set (current labels):

    python scripts/degrade_flowering_crowns.py run --out /Volumes/Earth03/flower/figs/20261228_degrade

Full rerun with new inputs:

    python scripts/degrade_flowering_crowns.py run --labels <labels.csv|gpkg> \\
        --crownmap <outlines> --mosaics '<dir>/*.tif' --species all --no-offsets --out <new dir>

`run` = `extract` (reads mosaics; features.csv) then `evaluate` (tables, figures).
"""
import glob
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')      # flights already run in parallel

import click
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.features import rasterize
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_classifications_to_gt import (
    CROWNMAP_DEFAULT, GT_CSV_DEFAULT, aggregate_gt_labels, load_gt, load_labels_gpkg)
from crown_timelapse_mosaic import get_date
from measure_outline_fit import outline_shifts

warnings.filterwarnings('ignore', message='The least populated class')
warnings.filterwarnings('ignore', message='Mean of empty slice')

STRI = '/Volumes/Earth03/flower/stri'
MOSAICS_DEFAULT = (f'{STRI}/24782016/BCI_50ha_timeseries_local_alignment/*.tif,'
                   f'{STRI}/C3KW2X/BCI_50ha_timeseries_local_alignment/*.tif')
CRS = 'EPSG:32617'
FEATURES = ['r', 'b', 'lum', 'magenta', 'magenta_p90', 'magenta_sd', 'magenta_contrast',
            'lum_contrast']
RING = 8.0          # m around the outline used as the surround
NATIVE = 0.0        # resolution code for undegraded pixels
SCENARIOS = ('base', 'no_psf', 'dn', 'noise', 'misreg')


# ---------------------------------------------------------------- inputs

def load_labels(path):
    """One row per labeled crown-date: key, date, latin, flowering (0/1),
    intensity, segmentation. `key` is the crown-map column to join on."""
    if str(path).endswith('.csv'):
        gt, key = load_gt(path), 'uuid'
    else:
        gt, _, _, counts = load_labels_gpkg(path)
        key = 'tag'
        click.echo(f'labels: {counts}')
    lab, ties = aggregate_gt_labels(gt)
    lab = lab[lab.isFlowering.isin(['yes', 'no'])].copy()
    lab['flowering'] = (lab.isFlowering == 'yes').astype(int)
    lab = lab.rename(columns={'uuid': 'crown', 'floweringIntensity': 'intensity'})
    return lab[['crown', 'date', 'latin', 'flowering', 'intensity', 'leafing', 'segmentation']], key


def load_outlines(paths, key, dates):
    """Crown outlines (crown, date, geometry) on `dates`. A map without a date column has
    one outline per crown, used on every flight."""
    parts = []
    for p in paths.split(','):
        g = gpd.read_parquet(p) if p.endswith('.parquet') else gpd.read_file(p)
        g = g.to_crs(CRS)
        col = 'GlobalID' if key == 'uuid' else 'tag'
        g = g[g[col].notna() & g.geometry.notna()]
        crown = g[col].astype(int).astype(str) if key == 'tag' else g[col].astype(str)
        date = (g['date'].astype(str).str[:10].str.replace('-', '_') if 'date' in g else 'any')
        g = gpd.GeoDataFrame({'crown': crown, 'date': date}, geometry=g.geometry, crs=CRS)
        parts.append(g[g.date.isin([*dates, 'any'])])
    g = pd.concat(parts, ignore_index=True)
    g.geometry = g.geometry.buffer(0)
    dup = g.duplicated(['crown', 'date'], keep=False)
    if key == 'tag' and dup.any():      # a tag shared by two crowns cannot be joined
        click.echo(f'outlines: dropped {dup.sum()} rows whose tag repeats on a date')
        g = g[~dup]
    return g.drop_duplicates(['crown', 'date'])


def find_mosaics(patterns):
    """{date: path}; on a date in several patterns the first pattern wins."""
    out = {}
    for pat in patterns.split(','):
        for f in sorted(glob.glob(pat)):
            out.setdefault(get_date(f), f)
    return out


# ---------------------------------------------------------------- image work

def read_mosaic(path):
    """uint8/uint16 RGB (3, h, w), transform."""
    with rasterio.open(path) as src:
        return src.read([1, 2, 3]), src.transform


def decode(a, full, linear=True):
    """DN to linear light (sRGB decoding), or to DN/full when linear is False."""
    x = a.astype(np.float32) / full
    if not linear:
        return x
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def block_mean(a, k):
    h, w = a.shape[-2] // k * k, a.shape[-1] // k * k
    a = a[..., :h, :w]
    return a.reshape(*a.shape[:-2], h // k, k, w // k, k).mean((-3, -1))


def blur(rgb, valid, tr, res, fwhm):
    """Pre-average to about 8 samples per output pixel, then Gaussian blur of
    FWHM fwhm*res. Returns (image*weight, weight, transform)."""
    k = max(1, int(res / tr.a / 8))
    v = block_mean(valid.astype(np.float32), k)
    im = block_mean(rgb * valid, k)
    t = tr * Affine.scale(k)
    sig = fwhm * res / 2.3548 / t.a
    if sig > 0:
        im = np.stack([gaussian_filter(b, sig, truncate=3) for b in im])
        v = gaussian_filter(v, sig, truncate=3)
    return im, v, t


def to_grid(im, v, t, res, phase):
    """Area-average onto `res` m pixels on a UTM grid offset by phase*res.
    Returns image (nan where under half valid) and its transform."""
    x0, y1 = t.c, t.f
    x1, y0 = x0 + v.shape[1] * t.a, y1 + v.shape[0] * t.e
    gx = (np.floor(x0 / res) + phase[0]) * res
    gy = (np.ceil(y1 / res) + phase[1]) * res
    ct = Affine(res, 0, gx, 0, -res, gy)
    shape = int(np.ceil((gy - y0) / res)) + 1, int(np.ceil((x1 - gx) / res)) + 1
    return area_avg(im, v, t, ct, shape), ct


def degrade(rgb, valid, tr, res, fwhm, phase):
    return to_grid(*blur(rgb, valid, tr, res, fwhm), res, phase)


def overlap(n_in, x_in, d_in, n_out, x_out, d_out):
    """(n_out, n_in) sparse lengths shared by input and output pixels along one axis."""
    a = x_in + d_in * np.arange(n_in + 1)
    b = x_out + d_out * np.arange(n_out + 1)
    w = np.minimum(b[1:, None], a[None, 1:]) - np.maximum(b[:-1, None], a[None, :-1])
    return csr_matrix(np.clip(w, 0, None).astype(np.float32))


def area_avg(im, v, t, ct, shape):
    """Exact area-weighted mean of im (already multiplied by its weight v) on
    the grid ct; nan where valid pixels cover under half of a pixel."""
    wx = overlap(v.shape[1], t.c, t.a, shape[1], ct.c, ct.a)
    wy = overlap(v.shape[0], -t.f, -t.e, shape[0], -ct.f, -ct.e)
    w = (wx @ (wy @ v).T).T
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.stack([(wx @ (wy @ b).T).T for b in im]) / w
    out[:, w < 0.5 * ct.a * -ct.e] = np.nan
    return out


def coverage(geom, shape, tr, sub=None):
    """Fraction of each pixel inside geom, by rasterizing on `sub`-fold finer pixels."""
    sub = sub or max(1, int(np.ceil(tr.a / 0.1)))
    if sub == 1:
        return rasterize([(geom, 1)], out_shape=shape, transform=tr).astype(np.float32)
    f = rasterize([(geom, 1)], out_shape=(shape[0] * sub, shape[1] * sub),
                  transform=tr * Affine.scale(1 / sub))
    return block_mean(f.astype(np.float32), sub)


def features(im, tr, geom, ring):
    """Features of one crown. im is linear RGB over the flight's median RGB."""
    cov = coverage(geom, im.shape[1:], tr)
    ok = np.isfinite(im[0])
    core = cov >= 0.5
    if not core.any():
        core = cov == cov.max()        # crown under a pixel: the pixel it fills most
    # the surround: ring pixels weighted by their share of ring, never dropped
    # for being coarse, so the same crowns are scored at every resolution
    sur = coverage(ring, im.shape[1:], tr) * ~core * ok
    n_out = int(core.sum())
    core &= ok
    if core.sum() < 0.9 * n_out or sur.sum() == 0:
        return None
    sur = sur / sur.sum()
    s = im.sum(0) + 1e-3
    mag = (im[0] + im[2] - 2 * im[1]) / s
    lum = np.log(s)
    m = mag[core]
    return {'r': (im[0] / s)[core].mean(), 'b': (im[2] / s)[core].mean(),
            'lum': lum[core].mean(), 'magenta': m.mean(), 'magenta_p90': np.percentile(m, 90),
            'magenta_sd': m.std(), 'magenta_contrast': m.mean() - np.nansum(mag * sur),
            'lum_contrast': lum[core].mean() - np.nansum(lum * sur), 'n_pix': int(core.sum())}


class MemRaster:
    """The part of a dataset outline_shifts needs, over an array in memory
    (the mosaics are stored in full-width strips, so window reads are slow)."""

    def __init__(self, a, tr):
        self.a, self.transform = a, tr

    def read(self, bands, window, out_shape, **_):
        r, c = int(round(window.row_off)), int(round(window.col_off))
        h, w = int(round(window.height)), int(round(window.width))
        out = np.zeros((len(bands), h, w), np.float32)
        H, W = self.a.shape[1:]
        r0, c0, r1, c1 = max(r, 0), max(c, 0), min(r + h, H), min(c + w, W)
        if r1 > r0 and c1 > c0:
            out[:, r0 - r:r1 - r, c0 - c:c1 - c] = self.a[:, r0:r1, c0:c1]
        ct = Affine.scale(w / out_shape[2], -h / out_shape[1])
        return np.nan_to_num(area_avg(out, np.ones((h, w), np.float32), Affine.scale(1, -1), ct,
                                      out_shape[1:]))


def phase_list(n):
    """n grid positions spread over a pixel (first is the unshifted UTM grid)."""
    return [((i * 0.5) % 1 + 0.25 * (i // 4 % 2), (i // 2 * 0.5) % 1 + 0.25 * (i // 4 % 2))
            for i in range(n)]


def local_shift(tiles, pt, k=9):
    """Outline shift at a crown: median over the k nearest tiles and both
    metrics (dx, dy), and the larger IQR of the two components."""
    near = np.argsort(np.hypot(*(tiles['center'] - [pt.x, pt.y]).T))[:k]
    v = np.concatenate([tiles['contrast'][near], tiles['edge'][near]])
    return (*np.median(v, axis=0), np.subtract(*np.percentile(v, [75, 25], axis=0)).max())


def do_flight(date, path, rows, outlines, cfg):
    """Features (and example chips) of every labeled crown on one flight."""
    a, tr = read_mosaic(path)
    offset = {'date': date, 'mosaic': path}
    tiles = None
    if cfg['offsets']:
        s = outline_shifts(MemRaster(a, tr), outlines, res=0.1)
        for m in ('contrast', 'edge'):
            med = np.median(s[m], axis=0)
            iqr = np.subtract(*np.percentile(s[m], [75, 25], axis=0))
            offset |= {f'{m}_dx': med[0], f'{m}_dy': med[1], f'{m}_iqr_dx': iqr[0],
                       f'{m}_iqr_dy': iqr[1], 'tiles': len(s[m])}
        tiles = s
    sample = a[:, ::20, ::20]
    good = sample.sum(0) > 0
    full = 255.0 if a.dtype == np.uint8 else float(np.percentile(sample[:, good], 99.8))
    ref = {lin: np.median(decode(sample[:, good], full, lin), axis=1)[:, None, None]
           for lin in (True, False)}
    inv = ~tr
    out, skipped = [], 0
    # scenarios that share a degraded image: (linear light, psf) -> scenarios
    variants = {}
    for sc in cfg['scenarios']:
        fwhm = 0 if sc == 'no_psf' else cfg['psf_fwhm']
        variants.setdefault((sc != 'dn', fwhm, sc == 'no_psf'), []).append(sc)
    for row in rows.itertuples():
        dx, dy, spread = local_shift(tiles, row.geometry.centroid) if tiles else (0.0, 0.0, 0.0)
        if spread > cfg['max_iqr']:
            skipped += 1
            continue
        geom = gpd.GeoSeries([row.geometry]).translate(dx, dy).iloc[0]
        rng = np.random.default_rng([int(row.crown_no), int(date.replace('_', ''))])
        moved = gpd.GeoSeries([geom]).translate(*rng.normal(0, cfg['misreg'], 2)).iloc[0]
        shapes = {k: (g, g.buffer(RING).difference(g)) for k, g in (('here', geom), ('moved', moved))}
        base = {'crown': row.crown, 'date': date, 'latin': row.latin, 'flowering': row.flowering,
                'intensity': row.intensity, 'leafing': row.leafing, 'area': geom.area,
                'dx': dx, 'dy': dy}
        x0, y0, x1, y1 = geom.bounds
        for res in cfg['res']:
            m = RING + 3 * cfg['misreg'] + 3 * res + 1
            c0, r0 = inv * (x0 - m, y1 + m)
            c1, r1 = inv * (x1 + m, y0 - m)
            c0, r0 = max(int(c0), 0), max(int(r0), 0)
            c1, r1 = min(int(c1), a.shape[2]), min(int(r1), a.shape[1])
            if c1 - c0 < 20 or r1 - r0 < 20:
                continue
            dn = a[:, r0:r1, c0:c1]
            valid = dn.sum(0) > 0
            wt = tr * Affine.translation(c0, r0)
            for (lin, fwhm, _), scs in variants.items():
                rgb = decode(dn, full, lin) / ref[lin]
                if res == NATIVE:
                    images = [(np.where(valid, rgb, np.nan), wt)]
                    scs = [s for s in scs if s not in ('no_psf', 'noise')]
                else:
                    b = blur(rgb, valid, wt, res, fwhm)
                    images = [to_grid(*b, res, ph) for ph in phase_list(cfg['phases'])]
                for ip, (im, ct) in enumerate(images):
                    for sc in scs:
                        z = im * (1 + rng.normal(0, cfg['noise'], im.shape)) if sc == 'noise' else im
                        f = features(z, ct, *shapes['moved' if sc == 'misreg' else 'here'])
                        if f:
                            out.append(base | {'scenario': sc, 'res': res, 'phase': ip} | f)
    offset |= {'labeled': len(rows), 'skipped_uneven': skipped}
    print(f'{date}: {len(rows)} labeled crowns, {skipped} skipped for uneven outline shifts; median '
          f'shift ({offset.get("contrast_dx", 0):+.1f}, {offset.get("contrast_dy", 0):+.1f}) m', flush=True)
    return pd.DataFrame(out), offset


# ---------------------------------------------------------------- scoring

def cv_scores(d, cols, folds, seed, cv):
    """Out-of-fold log-odds. cv='crown' holds out crowns; 'crown_year' also
    leaves the test flight's year out of training. nan where not possible."""
    y, g = d.flowering.to_numpy(), d.crown.to_numpy()
    yr = d.date.str[:4].to_numpy()
    X = d[cols].to_numpy()
    s = np.full(len(d), np.nan)
    k = min(folds, len(np.unique(g[y == 1])), len(np.unique(g[y == 0])))
    if k < 2:
        return s
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, g):
        for u in (np.unique(yr[te]) if cv == 'crown_year' else [None]):
            a = tr if u is None else tr[yr[tr] != u]
            b = te if u is None else te[yr[te] == u]
            if len(np.unique(y[a])) < 2:
                continue
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(class_weight='balanced', max_iter=2000))
            s[b] = m.fit(X[a], y[a]).decision_function(X[b])
    return s


def concordance(s, pos, neg):
    """P(pos outranks neg) per pair, ties half; nan if a score is missing."""
    d = s[pos][:, None] - s[neg][None]
    return np.where(np.isnan(d), np.nan, (d > 0) + 0.5 * (d == 0))


def boot_weights(crowns, n, seed=0):
    """(n + 1, rows) crown resampling counts; row 0 is the sample itself."""
    u, inv = np.unique(crowns, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), n)
    return np.vstack([np.ones(len(u), int), w])[:, inv]


def auc_draws(C, mask, wp, wn):
    """Weighted mean of pair concordances over mask, for each resample."""
    ok = mask & np.isfinite(C)
    num = np.einsum('bi,bi->b', wp @ np.where(ok, C, 0), wn)
    den = np.einsum('bi,bi->b', wp @ ok.astype(float), wn)
    with np.errstate(divide='ignore', invalid='ignore'):
        return num / den


def evaluate_species(d, res_list, opts, scenario):
    """AUROC table rows for one species and scenario."""
    d = d.sort_values(['date', 'crown'])
    piv = {(r, p): x.set_index(['date', 'crown']) for (r, p), x in d.groupby(['res', 'phase'])}
    # the same crown-dates at every resolution, so differences are paired
    idx = None
    for x in piv.values():
        idx = x.index if idx is None else idx.intersection(x.index)
    idx = idx.sort_values()
    meta = next(iter(piv.values())).loc[idx].reset_index()
    both = meta.groupby('date').flowering.transform('nunique') == 2
    y = meta.flowering.to_numpy()
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero((y == 0))
    if not len(pos) or not both.any():
        return []
    W = boot_weights(meta.crown.to_numpy(), opts['n_boot'])
    wp, wn = W[:, pos].astype(float), W[:, neg].astype(float)
    dates, area = meta.date.to_numpy(), meta.area.to_numpy()
    same = dates[pos][:, None] == dates[neg][None]
    inten = meta.intensity.to_numpy()[pos]
    strata = {('all', 'all'): same}
    e = [0] + opts['size_bins'] + [np.inf]
    for lo, hi in zip(e[:-1], e[1:]):
        m = (area >= lo) & (area < hi)
        strata[('area_m2', f'{lo:g}-{hi:g}')] = same & m[pos][:, None] & m[neg][None]
    for lo, hi in ((0, 25), (25, 75), (75, 101)):
        strata[('intensity_pct', f'{lo}-{min(hi, 100)}')] = same & ((inten >= lo) & (inten < hi))[:, None]
    rows, native = [], {}
    scores = [('model', 'crown'), ('index', '')]
    if scenario == 'base':
        scores += [('model', 'crown_year'), ('shuffled', 'crown')]
    for res in res_list:
        keys = [k for k in piv if k[0] == res]
        if not keys:
            continue
        for kind, cv in scores:
            C = []
            for k in keys:
                x = piv[k].loc[idx].reset_index()
                if kind == 'index':
                    C.append(concordance(x.magenta.to_numpy(), pos, neg))
                    continue
                for seed in range(opts['repeats']):
                    if kind == 'shuffled':      # labels permuted within flight
                        z = x.copy()
                        rng = np.random.default_rng(seed)
                        z['flowering'] = z.groupby('date').flowering.transform(
                            lambda v: rng.permutation(v.to_numpy()))
                        s = cv_scores(z, FEATURES, opts['folds'], seed, cv)
                        zy = z.flowering.to_numpy()
                        p2, n2 = np.flatnonzero(zy == 1), np.flatnonzero(zy == 0)
                        C.append(np.nanmean(concordance(s, p2, n2)[
                            dates[p2][:, None] == dates[n2][None]]))
                    else:
                        C.append(concordance(cv_scores(x, FEATURES, opts['folds'], seed, cv), pos, neg))
            if kind == 'shuffled':
                rows.append({'scenario': scenario, 'score': kind, 'cv': cv, 'res': res,
                             'stratum': 'all', 'level': 'all', 'auroc': np.mean(C),
                             'lo': np.min(C), 'hi': np.max(C)})
                continue
            C = np.mean(C, axis=0)
            for (st, lev), mask in strata.items():
                used = mask & np.isfinite(C)
                pi, ni = used.any(1), used.any(0)
                r = {'scenario': scenario, 'score': kind, 'cv': cv, 'res': res, 'stratum': st,
                     'level': lev, 'n_yes': int(pi.sum()), 'n_no': int(ni.sum()),
                     'crowns_yes': len(set(meta.crown[pos[pi]])),
                     'crowns': len(set(meta.crown[pos[pi]]) | set(meta.crown[neg[ni]])),
                     'flights': len(set(dates[pos[pi]]))}
                if used.any():
                    b = auc_draws(C, mask, wp, wn)
                    r |= {'auroc': b[0], 'lo': np.nanpercentile(b[1:], 2.5),
                          'hi': np.nanpercentile(b[1:], 97.5)}
                    if res == NATIVE:
                        native[(kind, cv, st, lev)] = b
                    n = native.get((kind, cv, st, lev))
                    if n is not None and res != NATIVE:
                        r |= {'d_native': b[0] - n[0], 'd_lo': np.nanpercentile((b - n)[1:], 2.5),
                              'd_hi': np.nanpercentile((b - n)[1:], 97.5)}
                rows.append(r)
    return rows


def contrast_table(d):
    """Size of the signal: mean same-flight yes-no difference in the crown-mean
    magenta excess, against the spread among non-flowering crowns of a flight."""
    out = []
    for (sp, res), x in d[(d.scenario == 'base') & (d.phase == 0)].groupby(['latin', 'res']):
        x = x[x.groupby('date').flowering.transform('nunique') == 2]
        no = x[x.flowering == 0]
        ref = no.groupby('date').magenta.mean()
        yes = x[x.flowering == 1]
        sd = np.sqrt((no.magenta - no.date.map(ref)).pow(2).mean())
        diff = yes.magenta - yes.date.map(ref)
        out.append({'latin': sp, 'res': res, 'diff_mean': diff.mean(), 'no_sd': sd,
                    'd': diff.mean() / sd, 'median_pixels': x.n_pix.median()})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figures

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e1e0d9'
MODEL, INDEX = '#257de0', '#f47230'
RAMP = ['#8fc0f5', '#4f9bea', '#1c5fb0', '#0a2f5e']    # ordered bins, light to dark


def short(latin):
    g, _, e = latin.partition(' ')
    return f'$\\it{{{g}}}$ $\\it{{{e[:4]}.}}$'


def res_label(r):
    return 'native' if r == NATIVE else f'{r:g}'


def plot_auroc(t, res_list, species, out):
    """Rows: species. Columns: all crowns, by crown area, by labeled intensity."""
    fig, ax = plt.subplots(len(species), 3, figsize=(10.5, 3.1 * len(species)), sharey=True,
                           squeeze=False)
    x = np.arange(len(res_list))
    t = t[t.scenario == 'base']
    for i, sp in enumerate(species):
        d = t[t.latin == sp]
        lines = [
            [(d[(d.score == 'model') & (d.cv == 'crown') & (d.stratum == 'all')], 'fitted model', MODEL),
             (d[(d.score == 'index') & (d.stratum == 'all')], 'magenta index', INDEX)],
        ]
        for st, unit in (('area_m2', ' m²'), ('intensity_pct', '% in flower')):
            s = d[(d.score == 'model') & (d.cv == 'crown') & (d.stratum == st)]
            lines.append([(s[s.level == lev], lev.replace('-', '–').replace('–inf', '+') + unit, RAMP[k % 4])
                          for k, lev in enumerate(s.level.unique())])
        for j, group in enumerate(lines):
            a = ax[i, j]
            group = [(g, l, c) for g, l, c in group if len(g) and g.n_yes.max() >= 5]
            for k, (g, lab, c) in enumerate(group):
                g = g.set_index('res').reindex(res_list)
                off = (k - (len(group) - 1) / 2) * 0.13
                n = f' ({int(g.n_yes.max())} yes)'
                a.errorbar(x + off, g.auroc, [g.auroc - g.lo, g.hi - g.auroc], color=c, lw=2,
                           elinewidth=1, marker='o', ms=5, mec='white', mew=0.8, label=lab + n)
            a.axhline(0.5, color=MUTED, lw=0.8, ls=':')
            a.set_xticks(x, [res_label(r) for r in res_list])
            a.grid(axis='y', color=GRID, lw=0.7)
            a.set_axisbelow(True)
            a.spines[['top', 'right']].set_visible(False)
            a.tick_params(colors=MUTED)
            if group:
                a.legend(frameon=False, fontsize=7.5, loc='lower left')
            a.set_ylim(0.3, 1.01)
            if i == len(species) - 1:
                a.set_xlabel('Pixel size (m)')
        ax[i, 0].set_ylabel('Within-flight AUROC')
        ax[i, 0].set_title(f'$\\it{{{sp.replace(" ", chr(92) + " ")}}}$', loc='left', fontsize=10)
        ax[i, 1].set_title('by crown area', loc='left', fontsize=10)
        ax[i, 2].set_title('by share of crown in flower', loc='left', fontsize=10)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'degrade_auroc.{ext}', dpi=200)
    plt.close(fig)


def plot_examples(d, geoms, offsets, res_list, species, out, seed=0):
    """Per species: two flowering and two non-flowering crowns of one flight
    (the one whose rarer label is most common) at every resolution."""
    rng = np.random.default_rng(seed)
    d = d[(d.scenario == 'base') & (d.res == NATIVE)]
    picks = []
    for sp in species:
        x = d[d.latin == sp]
        n = x.groupby('date').flowering.agg(lambda v: min(v.sum(), (1 - v).sum()))
        x = x[x.date == n.idxmax()]
        for fl in (1, 0):
            c = x[x.flowering == fl]
            c = c.iloc[rng.permutation(len(c))]
            if fl:      # one mostly in flower, one less so, where there are both
                c = pd.concat([c[c.intensity >= 50][:1], c[~(c.intensity >= 50)][:1], c]).drop_duplicates()
            picks += list(c[:2].itertuples())
    fig, ax = plt.subplots(len(picks), len(res_list),
                           figsize=(1.6 * len(res_list), 1.68 * len(picks)), squeeze=False)
    cache = {}
    for i, p in enumerate(picks):
        o = offsets.loc[p.date]
        if p.date not in cache:
            cache.clear()
            cache[p.date] = read_mosaic(o.mosaic)
        a, tr = cache[p.date]
        g = gpd.GeoSeries([geoms[(p.crown, p.date)]]).translate(p.dx, p.dy).iloc[0]
        cx, cy = (g.bounds[0] + g.bounds[2]) / 2, (g.bounds[1] + g.bounds[3]) / 2
        half = max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]) / 2 + 5
        big = half + 25
        c0, r0 = (int(v) for v in ~tr * (cx - big, cy + big))
        c1, r1 = (int(v) for v in ~tr * (cx + big, cy - big))
        c0, r0 = max(c0, 0), max(r0, 0)
        dn = a[:, r0:r1, c0:c1]
        full = 255.0 if a.dtype == np.uint8 else float(np.percentile(a[:, ::20, ::20], 99.8))
        rgb, valid = decode(dn, full), dn.sum(0) > 0
        wt = tr * Affine.translation(c0, r0)
        for j, res in enumerate(res_list):
            im, t = (np.where(valid, rgb, np.nan), wt) if res == NATIVE else degrade(rgb, valid, wt, res, 1.0, (0, 0))
            s = np.clip(np.nan_to_num(im), 0, 1).transpose(1, 2, 0)
            s = np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
            b = ax[i, j]
            b.imshow(s, extent=(t.c, t.c + t.a * s.shape[1], t.f + t.e * s.shape[0], t.f),
                     interpolation='nearest')
            for q in getattr(g, 'geoms', [g]):
                b.plot(*q.exterior.xy, color='white', lw=0.9)
            b.set_xlim(cx - half, cx + half)
            b.set_ylim(cy - half, cy + half)
            b.set_xticks([]), b.set_yticks([])
            if i == 0:
                b.set_title('native (4.5 cm)' if res == NATIVE else f'{res:g} m', fontsize=9)
        lab = f'in flower ({p.intensity:.0f}%)' if p.flowering else 'not in flower'
        ax[i, 0].set_ylabel(f'{short(p.latin)}\n{p.date.replace("_", "-")}\n{lab}', fontsize=7)
    fig.tight_layout(pad=0.4)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'degrade_examples.{ext}', dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- commands

def numlist(_, __, v):
    return [float(x) for x in v.split(',')] if v else []


INPUTS = [
    click.option('--labels', default=GT_CSV_DEFAULT, show_default=True,
                 help='Label table: Visualizer csv (joined by crown uuid) or labeling-tool gpkg (by tag).'),
    click.option('--crownmap', default=CROWNMAP_DEFAULT, show_default=True,
                 help='Crown outlines, comma-separated; dated, or one per crown.'),
    click.option('--mosaics', default=MOSAICS_DEFAULT, show_default=True,
                 help='Glob(s) of drone mosaics, comma-separated; first match per date wins.'),
    click.option('--species', default='Dipteryx oleifera,Jacaranda copaia', show_default=True,
                 help="Comma-separated, or 'all': every species with --min-yes-total flowering crown-dates."),
    click.option('--flights', default='auto', show_default=True,
                 help='Comma-separated YYYY_MM_DD, or auto: --min-yes flowering and --min-no other labels of a species.'),
    click.option('--min-yes', default=3, show_default=True),
    click.option('--min-no', default=3, show_default=True),
    click.option('--min-yes-total', default=15, show_default=True),
    click.option('--offsets/--no-offsets', default=True, show_default=True,
                 help='Measure and apply outline shifts (median of the 9 nearest 60 m tiles).'),
    click.option('--max-iqr', default=1.0, show_default=True,
                 help='Skip a crown where the shift varies more than this among nearby tiles (m, IQR).'),
    click.option('--resolutions', default='0,0.5,1,2,3,5,10', show_default=True, callback=numlist,
                 help='Pixel sizes in m; 0 is native.'),
    click.option('--psf-fwhm', default=1.0, show_default=True, help='Blur FWHM in output pixels.'),
    click.option('--phases', default=4, show_default=True, help='Sub-pixel grid positions.'),
    click.option('--scenarios', default=','.join(SCENARIOS), show_default=True,
                 help='base; no_psf (area average only); dn (no sRGB decoding); noise; misreg.'),
    click.option('--noise', default=0.03, show_default=True, help='noise: relative SD per pixel and band.'),
    click.option('--misreg', default=1.0, show_default=True, help='misreg: outline shift SD per axis (m).'),
    click.option('--workers', default=3, show_default=True, help='Flights at once (about 2 GB each).'),
]
SCORING = [
    click.option('--size-bins', default='100,200,400', show_default=True, callback=numlist,
                 help='Crown area edges (m2).'),
    click.option('--folds', default=5, show_default=True),
    click.option('--repeats', default=5, show_default=True, help='Repeats of the cross-validation split.'),
    click.option('--n-boot', default=1000, show_default=True),
]


def add(options):
    def deco(f):
        for o in reversed(options):
            f = o(f)
        return f
    return deco


def do_extract(out, **o):
    out = Path(out)
    if (out / 'features.csv').exists():
        raise click.ClickException(f'{out}/features.csv exists; choose a new --out')
    out.mkdir(parents=True, exist_ok=True)
    lab, key = load_labels(o['labels'])
    lab = lab[lab.segmentation != 'bad']
    if o['species'] == 'all':
        n = lab.groupby('latin').flowering.sum()
        species = list(n[n >= o['min_yes_total']].index)
    else:
        species = [s.strip() for s in o['species'].split(',')]
    lab = lab[lab.latin.isin(species)]
    mosaics = find_mosaics(o['mosaics'])
    if o['flights'] == 'auto':
        n = lab.groupby(['latin', 'date']).flowering.agg(yes='sum', n='size')
        ok = n[(n.yes >= o['min_yes']) & (n.n - n.yes >= o['min_no'])].reset_index()[['latin', 'date']]
        lab = lab.merge(ok, on=['latin', 'date'])
    else:
        lab = lab[lab.date.isin(o['flights'].split(','))]
        lab = lab[lab.groupby(['latin', 'date']).flowering.transform('nunique') == 2]
    missing = sorted(set(lab.date) - set(mosaics))
    if missing:
        click.echo(f'no mosaic for {missing}')
    lab = lab[lab.date.isin(mosaics)].copy()
    lab['crown_no'] = pd.factorize(lab.crown)[0]
    g = load_outlines(o['crownmap'], key, set(lab.date))
    dated = g[g.date != 'any'].set_index(['crown', 'date']).geometry
    fixed = g[g.date == 'any'].set_index('crown').geometry
    lab['geometry'] = [dated.get((c, d), fixed.get(c)) for c, d in zip(lab.crown, lab.date)]
    n = lab.geometry.isna().sum()
    if n:
        click.echo(f'{n} labels without an outline dropped')
    lab = lab[lab.geometry.notna()]
    click.echo(lab.groupby(['latin', 'date']).flowering.agg(yes='sum', n='size').to_string())
    cfg = {k: o[k] for k in ('psf_fwhm', 'phases', 'noise', 'misreg', 'offsets', 'max_iqr')}
    cfg |= {'res': o['resolutions'], 'scenarios': o['scenarios'].split(',')}
    feats, offs = [], []
    with ProcessPoolExecutor(o['workers']) as ex:
        jobs = [ex.submit(do_flight, date, mosaics[date], rows,
                          g[g.date.isin([date, 'any'])], cfg) for date, rows in lab.groupby('date')]
        for j in jobs:
            f, s = j.result()
            feats.append(f), offs.append(s)
    pd.DataFrame(offs).to_csv(out / 'outline_shifts.csv', index=False)
    pd.concat(feats, ignore_index=True).to_csv(out / 'features.csv', index=False)
    gpd.GeoDataFrame(lab[['crown', 'date', 'latin', 'flowering', 'geometry']], crs=CRS).to_file(
        out / 'crowns.gpkg')
    (out / 'config.json').write_text(json.dumps(o, indent=1))


def do_evaluate(out, **o):
    out = Path(out)
    d = pd.read_csv(out / 'features.csv', dtype={'crown': str})
    n = d[d.scenario == 'base'].groupby(['latin', 'res', 'phase']).size().groupby(['latin', 'res']).min()
    click.echo('crown-dates scored by resolution (should not vary):\n' + n.unstack('res').to_string())
    res_list = sorted(d.res.unique())
    species = sorted(d.latin.unique())
    rows = []
    for (sp, sc), x in d.groupby(['latin', 'scenario']):
        for r in evaluate_species(x, res_list, o, sc):
            rows.append({'latin': sp} | r)
        print(f'scored {sp} {sc}', flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / 'auroc.csv', index=False)
    c = contrast_table(d)
    c.to_csv(out / 'contrast.csv', index=False)
    plot_auroc(t, res_list, species, out)
    geoms = gpd.read_file(out / 'crowns.gpkg')
    offs = pd.read_csv(out / 'outline_shifts.csv').set_index('date')
    plot_examples(d, dict(zip(zip(geoms.crown.astype(str), geoms.date), geoms.geometry)), offs,
                  res_list, species, out)
    s = t[(t.stratum == 'all')]
    s = s.assign(v=[f'{a:.2f} [{l:.2f},{h:.2f}]' for a, l, h in zip(s.auroc, s.lo, s.hi)])
    click.echo(s.pivot_table(index=['latin', 'scenario', 'score', 'cv'], columns='res', values='v',
                             aggfunc='first').to_string())
    click.echo(c.round(3).to_string(index=False))


@click.group()
def cli():
    pass


@cli.command()
@click.option('--out', required=True, help='New output directory.')
@add(INPUTS)
def extract(out, **o):
    """Degrade the crowns and write features.csv."""
    do_extract(out, **o)


@cli.command()
@click.option('--out', required=True, help='Directory with features.csv.')
@add(SCORING)
def evaluate(out, **o):
    """Score features.csv: auroc.csv, contrast.csv and figures."""
    do_evaluate(out, **o)


@cli.command()
@click.option('--out', required=True, help='New output directory.')
@add(INPUTS + SCORING)
def run(out, **o):
    """extract, then evaluate."""
    keys = ('size_bins', 'folds', 'repeats', 'n_boot')
    do_extract(out, **{k: v for k, v in o.items() if k not in keys})
    do_evaluate(out, **{k: o[k] for k in keys})


if __name__ == '__main__':
    cli()
