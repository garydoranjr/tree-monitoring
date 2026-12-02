#!/usr/bin/env python
"""The RPC-correction pipeline of island_rpc_ortho.py for any site, from Planet data only.

island_rpc_ortho.py is tied to Barro Colorado Island (its grid, masks and master scene).
This script runs the same correction on a site of config/rpc_sites.yml whose scenes were
downloaded with rpc_site_fetch.py, and adds what a site with large relief needs:

  * the reference height h0 of the elevation term is the site's median terrain height, not
    a fixed value;
  * the DEM is converted from EGM2008 to ellipsoidal heights, which is what an RPC expects;
  * matching is coarse to fine (a 12 m pass predicts the displacement of every 3 m tile), so
    that displacements of tens of meters between valley floor and summit are found;
  * the elevation term left after the metadata tilt is removed is fitted from the imagery
    where the relief allows, and belongs to the consensus like the planar part;
  * the correction is refined in a second pass: the scene is orthorectified again with the
    corrected RPC and the remaining displacement fitted, which removes the error made by
    looking up the DEM at the uncorrected position (displacement x slope x view lean).

A correction is a (2, 4) array: rows (dy, dx) in grid px, columns (1, row - row_c,
col - col_c, h - h0). Content at ground pixel p of the reference appears at p + d in the
uncorrected ortho; corrected_rpc(X, h) = delivered_rpc(X + d(X, h), h), exactly an RPC.

Commands (each takes the site name):

  dem        Copernicus GLO-30 on the site grid, ellipsoidal heights.
  index      scenes.csv: files, metadata, RPC line of sight, tilt; chooses the master.
  selftest   own orthorectification with the delivered RPC against Planet's ortho.
  delivered  Planet's orthos matched to the master's: what is left after a shift, an affine,
             and an affine plus elevation term.
  measure    pass 1: tilt removed from metadata, basic scene orthorectified, matched to the
             provisional reference (the master with its own tilt removed), correction fitted.
  consensus  median of the pass-1 fits (minus the master's own error); writes the final reference.
  refine     pass 2: orthorectified with the pass-1 correction in the consensus frame, matched
             to the final reference, correction updated.
  products   corrected RPC, 4-band ortho and clear mask per scene; residual re-measured.
  summary    tables of all of the above (summary.log, summary.csv).
  video      Planet's ortho as delivered beside the corrected product, scene by scene, around
             each named place of the site.
  overview   the same for the whole site in one frame, reduced, with the named places marked.
"""
import functools
import json
import re
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import click
import numpy as np
import pandas as pd
import rasterio
import yaml
from affine import Affine
from rasterio.windows import Window
from scipy import ndimage

import island_coreg as ic
import island_rpc_ortho as iro
import util

REPO = Path(__file__).resolve().parent.parent
SITES_YML = REPO / 'config' / 'rpc_sites.yml'
ROOT = util.data_root() / 'rpc_sites'
RES = 3.0
PAD = 8
COARSE = 4                 # the coarse matching pass runs on COARSE x COARSE block means (12 m)
COARSE_GLOBAL = 12         # coarse px; +-144 m whole-scene search
COARSE_TILE, COARSE_STRIDE, COARSE_SEARCH = 32, 16, 6   # coarse px: 384 m tiles, +-72 m
TILE, STRIDE, SEARCH = 64, 96, 6                        # fine px: 192 m tiles every 288 m, +-18 m
MIN_TILES = 10             # below: no fit
MIN_AFFINE = 60            # from here: affine instead of shift
MIN_HSD = 50.0             # m; spread (SD) of tile heights from which the elevation term is fitted
DEM_URL = 'https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif'
TERMS = ('c0', 'cr', 'cc', 'ch')
COEF = [(i, j, f'c_{a}_{b}') for i, a in enumerate('yx') for j, b in enumerate(TERMS)]


# --------------------------------------------------------------------------- site

class Site:
    def __init__(self, name):
        from pyproj import Transformer
        cfg = yaml.safe_load(SITES_YML.read_text())[name]
        self.name, self.cfg, self.crs = name, cfg, cfg['crs']
        self.dir = ROOT / name
        self.results = self.dir / 'results'
        self.fwd = Transformer.from_crs('EPSG:4326', self.crs, always_xy=True)
        self.inv = Transformer.from_crs(self.crs, 'EPSG:4326', always_xy=True)
        w, s, e, n = cfg['bounds']
        xs, ys = self.fwd.transform([w, w, e, e], [s, n, s, n])
        self.x0 = np.ceil(max(xs[0], xs[1]) / RES) * RES
        x1 = np.floor(min(xs[2], xs[3]) / RES) * RES
        y0 = np.ceil(max(ys[0], ys[2]) / RES) * RES
        self.y1 = np.floor(min(ys[1], ys[3]) / RES) * RES
        self.shape = (int(round((self.y1 - y0) / RES)), int(round((x1 - self.x0) / RES)))
        self.transform = Affine(RES, 0, self.x0, 0, -RES, self.y1)
        self.rc, self.cc = (self.shape[0] - 1) / 2, (self.shape[1] - 1) / 2
        self.dem_path = self.dir / 'dem' / 'dem_3m_ellipsoid.tif'
        self._elev = None

    def lonlat(self, r0, r1):
        E = self.x0 + (np.arange(self.shape[1]) + 0.5) * RES
        N = self.y1 - (np.arange(r0, r1) + 0.5) * RES
        EE, NN = np.meshgrid(E, N)
        return self.inv.transform(EE, NN)

    def elev(self):
        if self._elev is None:
            with rasterio.open(self.dem_path) as src:
                self._elev = src.read(1)
        return self._elev

    @functools.cached_property
    def h0(self):
        with rasterio.open(self.dem_path) as src:
            return float(src.tags()['H0'])

    @functools.cached_property
    def scenes(self):
        return pd.read_csv(self.results / 'scenes.csv').set_index('scene_id', drop=False)

    @functools.cached_property
    def master(self):
        return (self.results / 'master.txt').read_text().strip()

    def write_tif(self, path, arr, dtype, nodata, **tags):
        arr = np.asarray(arr)
        arr = arr[None] if arr.ndim == 2 else arr
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, 'w', driver='GTiff', height=self.shape[0], width=self.shape[1], count=arr.shape[0],
                           dtype=dtype, crs=self.crs, transform=self.transform, nodata=nodata, compress='deflate',
                           predictor=2 if dtype != 'float32' else 3, tiled=True, bigtiff='if_safer') as dst:
            dst.write(arr.astype(dtype))
            if tags:
                dst.update_tags(**tags)

    def read_on_grid(self, path, bands, resampling='cubic'):
        """Bands of a map-projected raster on the site grid (a window read when the lattices agree)."""
        from rasterio.enums import Resampling
        from rasterio.vrt import WarpedVRT
        with rasterio.open(path) as src:
            t = src.transform
            same = (str(src.crs) == self.crs and abs(t.a - RES) < 1e-9 and abs(t.e + RES) < 1e-9
                    and abs((t.c - self.x0) / RES - round((t.c - self.x0) / RES)) < 1e-6
                    and abs((t.f - self.y1) / RES - round((t.f - self.y1) / RES)) < 1e-6)
            with WarpedVRT(src, crs=self.crs, transform=self.transform, height=self.shape[0], width=self.shape[1],
                           resampling=Resampling.nearest if same else Resampling[resampling]) as vrt:
                return vrt.read(list(bands)), same


@functools.lru_cache(maxsize=None)
def site(name):
    return Site(name)


def ground_affine(st, coef):
    """(3, 4) map Q of (lon, lat, h, 1) that moves a ground point by the displacement `coef`
    gives there. UTM is linearized about the site center (the map is affine, as an RPC needs)."""
    e0, n0 = st.x0 + st.shape[1] * RES / 2, st.y1 - st.shape[0] * RES / 2
    c_ll = np.array(st.inv.transform(e0, n0))
    d = 1000.0
    J = np.array([[(a - b) / (2 * d) for a, b in zip(st.inv.transform(e0 + d, n0), st.inv.transform(e0 - d, n0))],
                  [(a - b) / (2 * d) for a, b in zip(st.inv.transform(e0, n0 + d), st.inv.transform(e0, n0 - d))]]).T
    Jinv = np.linalg.inv(J)

    def moved(lon, lat, h):
        e, n = np.array([e0, n0]) + Jinv @ (np.array([lon, lat]) - c_ll)
        row, col = (st.y1 - n) / RES - 0.5 - st.rc, (e - st.x0) / RES - 0.5 - st.cc
        dy, dx = coef @ np.array([1.0, row, col, h - st.h0])
        ll = np.array([lon, lat]) + J @ np.array([RES * dx, -RES * dy])
        return np.array([ll[0], ll[1], h])

    x0 = np.array([c_ll[0], c_ll[1], st.h0])
    f0 = moved(*x0)
    A = np.stack([(moved(*(x0 + s)) - f0) / s.sum() for s in np.diag([0.05, 0.05, 500.0])], axis=1)
    return np.column_stack([A, f0 - A @ x0])


def corrected_rpc(st, rpc0, coef):
    if not np.any(coef):
        return rpc0, 0.0
    return iro.rpc_reparam(rpc0, ground_affine(st, coef))


def field(st, coef, rows=None, cols=None, h=None):
    """(dy, dx) px of a correction at points, or over the whole grid (float32)."""
    if rows is None:
        rows, cols = np.mgrid[:st.shape[0], :st.shape[1]].astype(np.float32)
        h = st.elev()
    r, c, hh = rows - st.rc, cols - st.cc, h - st.h0
    return tuple((coef[i, 0] + coef[i, 1] * r + coef[i, 2] * c + coef[i, 3] * hh) for i in (0, 1))


def tilt_coef(row):
    return np.array([[0, 0, 0, -row.tilt_north / (RES * 100)], [0, 0, 0, row.tilt_east / (RES * 100)]])


def coef_of(rec, prefix='c'):
    c = np.zeros((2, 4))
    for i, j, name in COEF:
        c[i, j] = rec.get(name.replace('c_', prefix + '_', 1), 0.0)
    return c


def coef_dict(coef, prefix='c'):
    return {name.replace('c_', prefix + '_', 1): float(coef[i, j]) for i, j, name in COEF}


# --------------------------------------------------------------------------- orthorectification

def image_coords(st, rpc, chunk=256):
    line, samp = np.empty(st.shape, np.float32), np.empty(st.shape, np.float32)
    elev = st.elev()
    for r in range(0, st.shape[0], chunk):
        r1 = min(r + chunk, st.shape[0])
        lon, lat = st.lonlat(r, r1)
        line[r:r1], samp[r:r1] = iro.rpc_project(rpc, lon, lat, elev[r:r1].astype(np.float64))
    return line, samp


def ortho(st, scene_id, rpc, bands=(3,), order=3):
    """The basic image on the site grid through `rpc`: float32 (band, y, x), the data mask and
    the udm2 clear mask (all clear where the basic udm2 is missing or has another shape)."""
    row = st.scenes.loc[scene_id]
    line, samp = image_coords(st, rpc)
    with rasterio.open(row.basic_tif) as src:
        H, W = src.height, src.width
        r0, c0 = max(int(np.floor(line.min())) - PAD, 0), max(int(np.floor(samp.min())) - PAD, 0)
        r1, c1 = min(int(np.ceil(line.max())) + PAD, H), min(int(np.ceil(samp.max())) + PAD, W)
        if r1 <= r0 or c1 <= c0:
            z = np.zeros(st.shape, bool)
            return np.zeros((len(bands), *st.shape), np.float32), z, z
        win = Window(c0, r0, c1 - c0, r1 - r0)
        arr = src.read(list(bands), window=win).astype(np.float32)
    coords = np.stack([line - r0, samp - c0])
    del line, samp
    data = ndimage.map_coordinates((arr[0] > 0).astype(np.float32), coords, order=1, cval=0) > 0.99
    out = np.stack([ndimage.map_coordinates(a, coords, order=order, mode='constant', cval=0) for a in arr])
    out[:, ~data] = 0
    clear = data.copy()
    if isinstance(row.basic_udm2, str):
        with rasterio.open(row.basic_udm2) as src:
            if (src.height, src.width) == (H, W):
                u = src.read(1, window=win).astype(np.float32)
                clear &= ndimage.map_coordinates(u, coords, order=1, cval=0) > 0.99
    return out, data, clear


def planet_ortho(st, scene_id, bands=(3,)):
    row = st.scenes.loc[scene_id]
    arr, same = st.read_on_grid(row.ortho_tif, bands)
    arr = arr.astype(np.float32)
    data = arr[0] > 0
    clear = data.copy()
    if isinstance(row.ortho_udm2, str):
        clear &= st.read_on_grid(row.ortho_udm2, [1], 'nearest')[0][0] == 1
    return arr, data, clear, same


# --------------------------------------------------------------------------- matching

def block_mean(a, f=COARSE):
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3), dtype=np.float32)


def robust_fit(st, t, columns):
    X = np.stack([np.ones(len(t)), t.row.values - st.rc, t.col.values - st.cc, t.h.values - st.h0], axis=1)[:, columns]
    c, keep = ic.fit_linear(X, t.dy_px.values, t.dx_px.values)
    coef = np.zeros((2, 4))
    coef[:, columns] = c
    return coef, keep


def measure_pair(st, ref, img, valid):
    """Displacement of `img` relative to the reference (content at reference pixel p appears
    at p + d in img), coarse to fine. Returns a record and the fine tiles (row, col, h, dy_px,
    dx_px, the residual rdy/rdx from the coarse prediction, peak)."""
    elev = st.elev()
    rec = dict(valid_frac=float((valid & ref['valid']).mean()), global_ok=False)
    rz_c = ic.zscore(block_mean(ref['red']), block_mean(ref['valid'].astype(np.float32)) > 0.99)
    rv_c = block_mean(ref['valid'].astype(np.float32)) > 0.99
    sv_c = block_mean(valid.astype(np.float32)) > 0.99
    s_c = block_mean(img)
    if (rv_c & sv_c).sum() < 5000:
        return rec, pd.DataFrame()
    gy, gx, peak, _, on_edge, _ = ic.ncc_search(rz_c, ic.zscore(s_c, sv_c), COARSE_GLOBAL)
    rec.update(global_dy_px=gy * COARSE, global_dx_px=gx * COARSE, global_peak=peak,
               global_ok=bool(peak >= ic.GLOBAL_MIN_PEAK and not on_edge))
    if not rec['global_ok']:
        return rec, pd.DataFrame()
    ct = pd.DataFrame(list(ic.tile_field(rz_c, rv_c, ic.translate(s_c, gy, gx, 0), ic.translate(sv_c, gy, gx, False),
                                         refine='parabolic', search=COARSE_SEARCH, tile=COARSE_TILE,
                                         stride=COARSE_STRIDE)))
    pred = np.zeros((2, 4))
    pred[:, 0] = gy * COARSE, gx * COARSE
    rec['n_coarse'] = len(ct)
    if len(ct) >= 30:
        e_c = block_mean(elev)
        half = COARSE_TILE // 2
        ct['h'] = [e_c[int(r) - half:int(r) + half, int(c) - half:int(c) + half].mean() for r, c in zip(ct.row, ct.col)]
        ct = ct.assign(row=ct.row * COARSE, col=ct.col * COARSE, dy_px=(ct.dy_px + gy) * COARSE,
                       dx_px=(ct.dx_px + gx) * COARSE)
        cols = [0, 1, 2, 3] if ct.h.std() >= MIN_HSD else [0, 1, 2]
        pred, _ = robust_fit(st, ct, cols)
    rec.update(coef_dict(pred, 'p'))
    pdy, pdx = field(st, pred)
    yy, xx = np.mgrid[:st.shape[0], :st.shape[1]].astype(np.float32)
    coords = np.stack([yy + pdy, xx + pdx])
    del yy, xx, pdy, pdx
    img_w = ndimage.map_coordinates(img, coords, order=3, mode='constant', cval=0)
    valid_w = ndimage.map_coordinates(valid.astype(np.float32), coords, order=1, cval=0) > 0.99
    del coords
    rz = ic.zscore(ref['red'], ref['valid'])
    t = pd.DataFrame(list(ic.tile_field(rz, ref['valid'], img_w, valid_w, refine='lk', search=SEARCH, tile=TILE,
                                        stride=STRIDE)))
    if t.empty:
        return rec, t
    ri, ci = ic.lattice_index(t, TILE, STRIDE)
    lat_shape = tuple(len(a) for a in ic.tile_lattice(st.shape, TILE, STRIDE))
    bad = ic.neighbor_outliers(ri, ci, t.dy_px.values, t.dx_px.values, lat_shape)
    t = t[~bad].reset_index(drop=True)
    half = TILE // 2
    t['h'] = [float(elev[int(r) - half:int(r) + half, int(c) - half:int(c) + half].mean()) for r, c in zip(t.row, t.col)]
    py, px = field(st, pred, t.row.values, t.col.values, t.h.values)
    t = t.rename(columns={'dy_px': 'rdy', 'dx_px': 'rdx'})
    t['dy_px'], t['dx_px'] = t.rdy + py, t.rdx + px
    return rec, t[['row', 'col', 'h', 'dy_px', 'dx_px', 'rdy', 'rdx', 'peak']]


def stats(prefix, r):
    return {f'med_{prefix}_m': RES * float(np.median(r)), f'p90_{prefix}_m': RES * float(np.percentile(r, 90)),
            f'rms_{prefix}_m': RES * float(np.sqrt(np.mean(r ** 2)))}


def fits(st, t):
    """Residuals (per tile, m) left by a shift, an affine and an affine plus elevation term,
    and the coefficients of the most complete fit the tiles support (`tier`)."""
    out = dict(n_tiles=len(t), tier='none', h_sd=float(t.h.std()) if len(t) > 1 else 0.0)
    coef = np.zeros((2, 4))
    if len(t) < MIN_TILES:
        return out, coef
    dy, dx = t.dy_px.values, t.dx_px.values
    out.update(stats('raw', np.hypot(dy, dx)))
    coef[:, 0] = np.median(dy), np.median(dx)
    out.update(stats('shift', np.hypot(dy - coef[0, 0], dx - coef[1, 0])), tier='shift')
    for name, cols in (('affine', [0, 1, 2]), ('full', [0, 1, 2, 3])):
        if len(t) < MIN_AFFINE or (name == 'full' and out['h_sd'] < MIN_HSD):
            continue
        c, _ = robust_fit(st, t, cols)
        py, px = field(st, c, t.row.values, t.col.values, t.h.values)
        out.update(stats(name, np.hypot(dy - py, dx - px)), tier=name, **coef_dict(c, name))
        coef = c
    return out, coef


def save_tiles(st, sub, scene_id, t):
    p = st.results / sub / f'{scene_id}.csv'
    p.parent.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(p, index=False)


def load_reference(st, stage):
    d = st.dir / 'reference' / stage
    with rasterio.open(d / 'red.tif') as src:
        red = src.read(1).astype(np.float32)
    with rasterio.open(d / 'valid.tif') as src:
        valid = src.read(1) == 1
    return dict(red=red, valid=valid)


_REF = {}


def reference(name, stage):
    if (name, stage) not in _REF:
        _REF[(name, stage)] = load_reference(site(name), stage)
    return _REF[(name, stage)]


def write_reference(st, stage, red, valid, **tags):
    d = st.dir / 'reference' / stage
    st.write_tif(d / 'red.tif', red, 'float32', None, **tags)
    st.write_tif(d / 'valid.tif', valid.astype(np.uint8), 'uint8', None)


# --------------------------------------------------------------------------- per-scene workers

def guarded(fn):
    @functools.wraps(fn)
    def wrapper(args):
        name, scene_id, sub = args[:3]
        rec_path = site(name).results / sub / f'{scene_id}.json'
        if rec_path.exists():
            return scene_id, 'cached'
        t0 = time.time()
        try:
            rec = fn(*args)
        except Exception as e:  # noqa: BLE001 - record and continue the batch
            return scene_id, f'error: {type(e).__name__}: {e}'
        rec.update(scene_id=scene_id, seconds=time.time() - t0)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(json.dumps(rec))
        return scene_id, rec.pop('_msg', 'done') + f", {rec['seconds']:.0f} s"
    return wrapper


def describe(f):
    return ', '.join(f"{k} {f[f'med_{k}_m']:.2f}" for k in ('raw', 'shift', 'affine', 'full') if f'med_{k}_m' in f) + ' m'


@guarded
def selftest_one(name, scene_id, sub):
    """Own orthorectification with the delivered RPC against Planet's ortho of the same scene."""
    st = site(name)
    rpc0 = ic.load_rpc(st.scenes.loc[scene_id].basic_rpc)
    own, data, clear = ortho(st, scene_id, rpc0)
    pl, pdata, pclear, same = planet_ortho(st, scene_id)
    rec, t = measure_pair(st, dict(red=pl[0], valid=pdata & pclear), own[0], data & clear)
    f, _ = fits(st, t) if len(t) else ({}, None)
    save_tiles(st, sub, scene_id, t)
    return dict(rec, **f, lattice_aligned=bool(same), _msg=describe(f) if f.get('tier', 'none') != 'none' else 'no match')


@guarded
def delivered_one(name, scene_id, sub):
    """Planet's ortho of a scene against Planet's ortho of the master."""
    st = site(name)
    pl, data, clear, _ = planet_ortho(st, scene_id)
    rec, t = measure_pair(st, reference(name, 'delivered'), pl[0], data & clear)
    f, _ = fits(st, t) if len(t) else ({}, None)
    save_tiles(st, sub, scene_id, t)
    return dict(rec, **f, _msg=describe(f) if f.get('tier', 'none') != 'none' else 'no match')


def match_pass(st, scene_id, coef, stage, sub):
    """Orthorectify with correction `coef`, match to the reference of `stage`, fit what is left."""
    rpc, _ = corrected_rpc(st, ic.load_rpc(st.scenes.loc[scene_id].basic_rpc), coef)
    arr, data, clear = ortho(st, scene_id, rpc)
    rec, t = measure_pair(st, reference(st.name, stage), arr[0], data & clear)
    f, c = fits(st, t) if len(t) else (dict(tier='none'), np.zeros((2, 4)))
    save_tiles(st, sub, scene_id, t)
    return rec, f, c


@guarded
def measure_one(name, scene_id, sub):
    st = site(name)
    k = tilt_coef(st.scenes.loc[scene_id])
    rec, f, c = match_pass(st, scene_id, k, 'provisional', sub)
    return dict(rec, **f, **coef_dict(c, 'fit'), **coef_dict(k + c),
                _msg=describe(f) if f['tier'] != 'none' else 'no match')


def consensus_coef(st, scene_id):
    """The pass-1 correction of a scene in the consensus frame."""
    cons = json.loads((st.results / 'consensus.json').read_text())
    med = np.array(cons['median']).reshape(2, 4)
    if scene_id == st.master:
        return tilt_coef(st.scenes.loc[scene_id]) - med, 'master'
    rec = json.loads((st.results / 'measure' / f'{scene_id}.json').read_text())
    coef = coef_of(rec)
    if rec['tier'] != 'none':
        coef = coef - med
    return coef, rec['tier']


@guarded
def refine_one(name, scene_id, sub):
    st = site(name)
    coef, tier = consensus_coef(st, scene_id)
    if tier == 'none':
        return dict(tier='none', **coef_dict(coef), _msg='tilt only')
    rec, f, c = match_pass(st, scene_id, coef, 'final', sub)
    return dict(rec, **f, **coef_dict(c, 'fit'), **coef_dict(coef + c),
                _msg=describe(f) if f['tier'] != 'none' else 'no match')


@guarded
def product_one(name, scene_id, sub):
    st = site(name)
    rec = json.loads((st.results / 'refine' / f'{scene_id}.json').read_text())
    coef = coef_of(rec)
    rpc, misfit = corrected_rpc(st, ic.load_rpc(st.scenes.loc[scene_id].basic_rpc), coef)
    arr, data, clear = ortho(st, scene_id, rpc, bands=(1, 2, 3, 4))
    out = st.dir / 'corrected' / scene_id[:4]
    iro.write_rpc(out / f'{scene_id}_RPC.TXT', rpc)
    st.write_tif(out / f'{scene_id}_4band.tif', np.clip(np.rint(arr), 0, 65535), 'uint16', 0,
                 UNITS='TOA radiance DN of the basic scene', CORRECTION=json.dumps(np.round(coef, 9).tolist()),
                 H0=str(st.h0))
    st.write_tif(out / f'{scene_id}_clear.tif', clear.astype(np.uint8), 'uint8', None)
    res = dict(rpc_misfit=misfit, tier=rec['tier'], **coef_dict(coef))
    m, t = measure_pair(st, reference(name, 'final'), arr[2], data & clear)
    msg = 'written'
    if len(t) >= MIN_TILES:
        f, _ = fits(st, t)
        save_tiles(st, sub, scene_id, t)
        res.update(m, **f)
        msg = describe(f)
    return dict(res, _msg=msg)


def run_pool(fn, args, jobs):
    t0 = time.time()
    with Pool(jobs) as pool:
        for i, (s, msg) in enumerate(pool.imap_unordered(fn, args), 1):
            if msg != 'cached':
                click.echo(f'[{i}/{len(args)} {time.time() - t0:5.0f}s] {s}: {msg}')


def collect(st, sub):
    recs = [json.loads(p.read_text()) for p in sorted((st.results / sub).glob('*.json'))]
    df = pd.DataFrame(recs)
    if len(df):
        df.to_csv(st.results / f'{sub}.csv', index=False)
    return df


def scene_ids(st, scenes, limit, master=False):
    ids = scenes.split(',') if scenes else [s for s in st.scenes.scene_id if master or s != st.master]
    return ids[:limit]


# --------------------------------------------------------------------------- commands

@click.group()
def cli():
    pass


site_arg = click.argument('name')
pool_options = [click.option('--jobs', default=3, show_default=True),
                click.option('--scenes', default=None, help='Comma-separated scene ids.'),
                click.option('--limit', default=None, type=int)]


def with_pool(f):
    for o in reversed(pool_options):
        f = o(f)
    return f


@cli.command()
@site_arg
def dem(name):
    """Copernicus GLO-30 (EGM2008 heights) on the site grid, bilinear, as ellipsoidal heights."""
    import pyproj
    from rasterio.warp import Resampling, reproject
    st = site(name)
    w, s, e, n = st.cfg['bounds']
    srcs = []
    for la in range(int(np.floor(s)), int(np.floor(n)) + 1):
        for lo in range(int(np.floor(w)), int(np.floor(e)) + 1):
            tile = (f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_"
                    f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM")
            p = st.dem_path.parent / f'{tile}.tif'
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(['curl', '-sS', '-f', '-o', str(p), DEM_URL.format(n=tile)], check=True)
            srcs.append(p)
    out = np.full(st.shape, np.nan, np.float32)
    for p in srcs:
        part = np.full(st.shape, np.nan, np.float32)
        with rasterio.open(p) as src:
            reproject(rasterio.band(src, 1), part, dst_transform=st.transform, dst_crs=st.crs, dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
        out = np.where(np.isfinite(part), part, out)
    pyproj.network.set_network_enabled(True)
    lon, lat = st.inv.transform(st.x0 + st.shape[1] * RES / 2, st.y1 - st.shape[0] * RES / 2)
    und = pyproj.Transformer.from_crs('EPSG:9518', 'EPSG:4979', always_xy=True).transform(lon, lat, 0.0)[2]
    if not np.isfinite(und) or not np.isfinite(out).all():
        raise click.ClickException('geoid undulation or DEM coverage missing')
    out += und
    h0 = float(np.round(np.median(out)))
    st.write_tif(st.dem_path, out, 'float32', None, H0=str(h0), GEOID_UNDULATION=str(und),
                 SOURCE='Copernicus GLO-30, bilinear, plus the EGM2008 undulation at the site center')
    click.echo(f'{st.dem_path}: {st.shape[1]} x {st.shape[0]} px, {out.min():.0f} to {out.max():.0f} m above the '
               f'ellipsoid (geoid {und:+.2f} m), h0 = {h0:.0f} m')


def find(st, scene_id, kind, suffixes):
    for suf in suffixes:
        hits = sorted((st.dir / kind).rglob(f'{scene_id}{suf}'))
        if hits:
            return str(hits[0])
    return None


def xml_value(text, tag):
    m = re.search(rf'<{tag}[^>]*>([^<]+)<', text)
    return float(m.group(1)) if m else np.nan


def rpc_los(st, rpc, lon, lat, h_lo, h_hi):
    """(east, north) m by which the ground position of one image pixel moves per 100 m of height."""
    line, samp = iro.rpc_project(rpc, np.array(lon), np.array(lat), np.array(h_lo))
    x = ic.rpc_ground(rpc, float(line), float(samp), h_hi, (lon, lat))
    e0, n0 = st.fwd.transform(lon, lat)
    e1, n1 = st.fwd.transform(x[0], x[1])
    return 100 * (e1 - e0) / (h_hi - h_lo), 100 * (n1 - n0) / (h_hi - h_lo)


@cli.command()
@site_arg
def index(name):
    """scenes.csv (files, metadata, line of sight, tilt) and the choice of the master."""
    from shapely.geometry import box, shape
    st = site(name)
    bbox = box(*st.cfg['bounds'])
    rows = []
    for it in json.loads((st.dir / 'items.json').read_text()):
        s, p = it['id'], it['properties']
        row = dict(scene_id=s, acquired=p['acquired'], instrument=p['instrument'], satellite_id=p['satellite_id'],
                   strip_id=p.get('strip_id'), view_angle=p['view_angle'], satellite_azimuth=p['satellite_azimuth'],
                   sun_elevation=p['sun_elevation'], sun_azimuth=p['sun_azimuth'], cloud_cover=p['cloud_cover'],
                   coverage=shape(it['geometry']).intersection(bbox).area / bbox.area,
                   basic_tif=find(st, s, 'basic', ['_1B_AnalyticMS.tif']),
                   basic_rpc=find(st, s, 'basic', ['_1B_AnalyticMS_RPC.TXT']),
                   basic_xml=find(st, s, 'basic', ['_1B_AnalyticMS_metadata.xml']),
                   basic_udm2=find(st, s, 'basic', ['_1B_udm2.tif', '_1A_udm2.tif']),
                   ortho_tif=find(st, s, 'ortho', ['_3B_AnalyticMS_clip.tif', '_3B_AnalyticMS.tif']),
                   ortho_udm2=find(st, s, 'ortho', ['_3B_udm2_clip.tif', '_3B_udm2.tif']))
        if row['basic_rpc'] and row['basic_xml']:
            rpc = ic.load_rpc(row['basic_rpc'])
            xml = Path(row['basic_xml']).read_text()
            inc = xml_value(xml, 'eop:incidenceAngle')
            row.update(incidence_angle=inc, xml_azimuth=xml_value(xml, 'ps:azimuthAngle'),
                       xml_view_angle=xml_value(xml, 'ps:spaceCraftViewAngle'), height_off=rpc['HEIGHT_OFF'],
                       height_scale=rpc['HEIGHT_SCALE'])
            if not np.isfinite(inc):  # ground incidence from the off-nadir angle at ~475 km
                inc = np.degrees(np.arcsin(np.clip((6371 + 475) / 6371 * np.sin(np.radians(p['view_angle'])), -1, 1)))
            az = np.radians(p['satellite_azimuth'])
            me, mn = 100 * np.tan(np.radians(inc)) * np.sin(az), 100 * np.tan(np.radians(inc)) * np.cos(az)
            lo, hi = rpc['HEIGHT_OFF'] - 250, rpc['HEIGHT_OFF'] + 250
            c = ic.rpc_ground(rpc, rpc['LINE_OFF'], rpc['SAMP_OFF'], lo, (rpc['LONG_OFF'], rpc['LAT_OFF']))
            e, n = rpc_los(st, rpc, c[0], c[1], lo, hi)
            row.update(meta_los_east=me, meta_los_north=mn, rpc_los_east=e, rpc_los_north=n, tilt_east=e - me,
                       tilt_north=n - mn)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values('acquired')
    st.results.mkdir(parents=True, exist_ok=True)
    df.to_csv(st.results / 'scenes.csv', index=False)
    ok = df.dropna(subset=['basic_tif', 'basic_rpc', 'tilt_east', 'ortho_tif'])
    click.echo(f'{len(df)} scenes, {len(ok)} complete (basic image, RPC, XML, Planet ortho)')
    mag = np.hypot(ok.tilt_east, ok.tilt_north)
    click.echo(f'tilt, m per 100 m: median {mag.median():.2f}, p90 {mag.quantile(0.9):.2f}, max {mag.max():.2f}')
    m = st.cfg.get('master')
    if not m:
        c = ok[ok.coverage >= 0.97 * ok.coverage.max()]
        lo, hi = ok.sun_elevation.quantile([1 / 3, 2 / 3])
        mid = c[c.sun_elevation.between(lo, hi)]
        c = mid if len(mid) else c
        m = np.hypot(c.tilt_east, c.tilt_north).idxmin()
        m = c.loc[m, 'scene_id']
    (st.results / 'master.txt').write_text(m + '\n')
    r = df.set_index('scene_id').loc[m]
    click.echo(f'master {m}: coverage {r.coverage:.2f}, sun elevation {r.sun_elevation:.0f} deg, view angle '
               f'{r.view_angle:.1f} deg, tilt {np.hypot(r.tilt_east, r.tilt_north):.2f} m per 100 m')


@cli.command()
@site_arg
@with_pool
def selftest(name, jobs, scenes, limit):
    st = site(name)
    run_pool(selftest_one, [(name, s, 'selftest') for s in scene_ids(st, scenes, limit, master=True)], jobs)
    collect(st, 'selftest')


@cli.command()
@site_arg
@with_pool
def delivered(name, jobs, scenes, limit):
    st = site(name)
    if not (st.dir / 'reference' / 'delivered' / 'red.tif').exists():
        pl, data, clear, _ = planet_ortho(st, st.master)
        write_reference(st, 'delivered', pl[0], data & clear, SOURCE=f"Planet's ortho of {st.master}")
    run_pool(delivered_one, [(name, s, 'delivered') for s in scene_ids(st, scenes, limit)], jobs)
    collect(st, 'delivered')


@cli.command()
@site_arg
@with_pool
def measure(name, jobs, scenes, limit):
    st = site(name)
    if not (st.dir / 'reference' / 'provisional' / 'red.tif').exists():
        k = tilt_coef(st.scenes.loc[st.master])
        rpc, _ = corrected_rpc(st, ic.load_rpc(st.scenes.loc[st.master].basic_rpc), k)
        arr, data, clear = ortho(st, st.master, rpc)
        write_reference(st, 'provisional', arr[0], data & clear, SOURCE=f'{st.master}, own tilt removed')
    run_pool(measure_one, [(name, s, 'measure') for s in scene_ids(st, scenes, limit)], jobs)
    collect(st, 'measure')


@cli.command()
@site_arg
@click.option('--min-tiles', default=300, show_default=True)
def consensus(name, min_tiles):
    """Median pass-1 fit over well-measured scenes = minus the master's own error; writes the
    final reference (the master in the consensus frame)."""
    st = site(name)
    m = collect(st, 'measure')
    m = m[(m.tier == 'full') & (m.n_tiles >= min_tiles)]
    names = [n.replace('c_', 'fit_', 1) for _, _, n in COEF]
    F = m[names].values
    med = np.median(F, axis=0)
    rng = np.random.default_rng(0)
    bs = np.array([np.median(F[rng.integers(0, len(F), len(F))], axis=0) for _ in range(2000)])
    mad = 1.4826 * np.median(np.abs(F - med), axis=0)
    out = dict(n=len(m), names=names, median=med.tolist(), boot_sd=bs.std(axis=0).tolist(), mad=mad.tolist())
    (st.results / 'consensus.json').write_text(json.dumps(out, indent=1))
    click.echo(f'{len(m)} scenes with a full fit and at least {min_tiles} tiles')
    unit = {'c0': (RES, 'm'), 'cr': (RES * 1e4, 'm per 10 km'), 'cc': (RES * 1e4, 'm per 10 km'), 'ch': (RES * 100, 'm per 100 m')}
    for k, n in enumerate(names):
        u, lab = unit[n.split('_')[-1]]
        click.echo(f'  {n:10s} median {u * med[k]:+8.3f}  bootstrap SD {u * bs.std(axis=0)[k]:6.3f}  MAD {u * mad[k]:7.3f}  {lab}')
    coef, _ = consensus_coef(st, st.master)
    rpc, _ = corrected_rpc(st, ic.load_rpc(st.scenes.loc[st.master].basic_rpc), coef)
    arr, data, clear = ortho(st, st.master, rpc)
    write_reference(st, 'final', arr[0], data & clear, SOURCE=f'{st.master}, consensus frame',
                    CORRECTION=json.dumps(np.round(coef, 9).tolist()))
    click.echo('final reference written')


@cli.command()
@site_arg
@with_pool
def refine(name, jobs, scenes, limit):
    st = site(name)
    run_pool(refine_one, [(name, s, 'refine') for s in scene_ids(st, scenes, limit)], jobs)
    collect(st, 'refine')


@cli.command()
@site_arg
@with_pool
def products(name, jobs, scenes, limit):
    st = site(name)
    run_pool(product_one, [(name, s, 'products') for s in scene_ids(st, scenes, limit)], jobs)
    collect(st, 'products')


@cli.command()
@site_arg
@click.option('--suspect', default=3.0, show_default=True,
              help='Metadata tilt (m per 100 m) above which a scene is checked against its image-measured term.')
def summary(name, suspect):
    """Tables of the tilt, the self-test, Planet's orthos and the pipeline passes."""
    st = site(name)
    sc = st.scenes
    tabs = {k: collect(st, k).set_index('scene_id') for k in ('selftest', 'delivered', 'measure', 'refine', 'products')}
    out = []

    def say(msg=''):
        out.append(msg)
        click.echo(msg)

    def med(df, cols):
        return ', '.join(f"{c.split('_')[1]} {df[c].median():.2f}" for c in cols if c in df)

    cols = ['med_raw_m', 'med_shift_m', 'med_affine_m', 'med_full_m']
    elev = st.elev()
    say(f"{st.cfg['name']}: {len(sc)} scenes, master {st.master}, grid {st.shape[1]} x {st.shape[0]} px, terrain "
        f"{elev.min():.0f} to {elev.max():.0f} m (ellipsoid), h0 {st.h0:.0f} m")
    tilt = np.hypot(sc.tilt_east, sc.tilt_north)
    say(f'tilt from metadata, m per 100 m: median {tilt.median():.2f}, p90 {tilt.quantile(0.9):.2f}, max {tilt.max():.2f}; '
        f'{(tilt > suspect).sum()} scenes above {suspect:g}')
    t = tabs['selftest']
    say(f"self-test (own ortho with the delivered RPC against Planet's ortho), {len(t)} scenes: median tile residual "
        f"{med(t, cols)} m; fitted elevation term median {(300 * np.hypot(t.full_x_ch, t.full_y_ch)).median():.3f} m per 100 m")
    d = tabs['delivered'].join(sc[['tilt_east', 'tilt_north', 'sun_elevation', 'sun_azimuth']])
    ke, kn = 300 * d.full_x_ch, -300 * d.full_y_ch
    te, tn = d.tilt_east - sc.loc[st.master, 'tilt_east'], d.tilt_north - sc.loc[st.master, 'tilt_north']
    ok = np.hypot(d.tilt_east, d.tilt_north) <= suspect
    k = np.hypot(ke, kn)
    say(f"Planet's orthos against the master's, {len(d)} scenes: median tile residual {med(d, cols)} m")
    say(f'  shift (median tile vector): median {RES * np.hypot(d.full_y_c0, d.full_x_c0).median():.2f} m, '
        f'p90 {RES * np.hypot(d.full_y_c0, d.full_x_c0).quantile(0.9):.2f} m')
    say(f'  elevation term relative to the master, m per 100 m: median {k.median():.2f}, p90 {k.quantile(0.9):.2f}, max {k.max():.2f}; '
        f'across the {elev.max() - elev.min():.0f} m of relief that is {k.median() * (elev.max() - elev.min()) / 100:.1f} m at the median')
    x, y = np.r_[te[ok], tn[ok]], np.r_[ke[ok], kn[ok]]
    slope = np.polyfit(x, y, 1)[0]
    say(f'  against the metadata tilt difference ({ok.sum()} scenes at or below {suspect:g}): slope {slope:.2f}, correlation east '
        f'{np.corrcoef(te[ok], ke[ok])[0, 1]:.2f}, north {np.corrcoef(tn[ok], kn[ok])[0, 1]:.2f}, variance explained '
        f'{1 - np.sum((y - x) ** 2) / np.sum(y ** 2):.2f}, median difference {np.hypot(ke - te, kn - tn)[ok].median():.2f}')
    for s in d.index[~ok]:
        say(f'  {s}: metadata tilt {np.hypot(d.tilt_east[s], d.tilt_north[s]):.2f}, image-measured term {k[s]:.2f} m per 100 m '
            f'(satellite azimuth {sc.satellite_azimuth[s]:.1f}, scan azimuth {sc.xml_azimuth[s]:.1f})')
    m = tabs['measure']
    say(f'pass 1 (metadata tilt removed, matched to the provisional reference), {len(m)} scenes: median tile residual {med(m, cols)} m')
    say(f'  fitted: shift median {RES * np.hypot(m.fit_y_c0, m.fit_x_c0).median():.2f} m; elevation term left after the '
        f'metadata tilt, median {300 * np.hypot(m.fit_y_ch, m.fit_x_ch).median():.2f}, p90 '
        f'{300 * np.hypot(m.fit_y_ch, m.fit_x_ch).quantile(0.9):.2f} m per 100 m')
    cons = json.loads((st.results / 'consensus.json').read_text())
    cm, cs = np.array(cons['median']).reshape(2, 4), np.array(cons['boot_sd']).reshape(2, 4)
    say(f"consensus ({cons['n']} scenes): the master is {-RES * cm[0, 0]:+.2f} m north (SD {RES * cs[0, 0]:.2f}), "
        f"{RES * cm[1, 0]:+.2f} m east (SD {RES * cs[1, 0]:.2f}) of the archive median at the site center; elevation term "
        f"{-300 * cm[0, 3]:+.2f} north, {300 * cm[1, 3]:+.2f} east m per 100 m (SD {300 * cs[0, 3]:.2f}, {300 * cs[1, 3]:.2f})")
    r = tabs['refine']
    say(f'pass 2 (pass-1 correction in the consensus frame, matched to the final reference), {len(r)} scenes: median tile '
        f'residual before the pass-2 fit {r.med_raw_m.median():.2f} m, after {r.med_full_m.median():.2f} m')
    say(f'  what pass 2 still fitted: shift median {RES * np.hypot(r.fit_y_c0, r.fit_x_c0).median():.3f} m, p90 '
        f'{RES * np.hypot(r.fit_y_c0, r.fit_x_c0).quantile(0.9):.3f} m; elevation term median '
        f'{300 * np.hypot(r.fit_y_ch, r.fit_x_ch).median():.3f} m per 100 m')
    pr = tabs['products'].join(sc[['sun_elevation', 'sun_azimuth']])
    both = pr.join(d[cols], rsuffix='_planet').dropna(subset=['med_raw_m', 'med_shift_m_planet'])
    say(f'products (basic scene through the corrected RPC, one resampling), {len(pr)} scenes: re-measured median tile residual '
        f'{pr.med_raw_m.median():.2f} m (p90 of scenes {pr.med_raw_m.quantile(0.9):.2f}); largest RPC rewrite misfit {pr.rpc_misfit.max():.1e}')
    say(f"  same {len(both)} scenes, Planet's ortho: as delivered {both.med_raw_m_planet.median():.2f}, after a shift "
        f"{both.med_shift_m_planet.median():.2f}, after an affine {both.med_affine_m_planet.median():.2f}, after affine + elevation "
        f"{both.med_full_m_planet.median():.2f} m; corrected product better than Planet's ortho after a shift on "
        f"{(both.med_raw_m < both.med_shift_m_planet).mean():.0%} of scenes (median difference "
        f"{(both.med_raw_m - both.med_shift_m_planet).median():+.2f} m)")
    ms = sc.loc[st.master]
    dsun = np.hypot(pr.sun_elevation - ms.sun_elevation,
                    np.cos(np.radians(ms.sun_elevation)) * ((pr.sun_azimuth - ms.sun_azimuth + 180) % 360 - 180))
    from scipy.stats import spearmanr
    rho = spearmanr(dsun, pr.med_raw_m, nan_policy='omit')
    near = dsun <= dsun.quantile(1 / 3)
    far = dsun >= dsun.quantile(2 / 3)
    say(f'  residual against the angle between the sun direction of the scene and of the master: Spearman rho {rho[0]:+.2f} '
        f'(p = {rho[1]:.1g}); third of scenes with the nearest sun {pr.med_raw_m[near].median():.2f} m, farthest '
        f'{pr.med_raw_m[far].median():.2f} m')
    (st.results / 'summary.log').write_text('\n'.join(out) + '\n')
    allt = sc.join(d[cols].add_suffix('_planet')).join(pr[['med_raw_m', 'rpc_misfit']].rename(columns={'med_raw_m': 'med_final_m'}))
    allt.assign(sun_angle_from_master=dsun).drop(columns=[c for c in allt if c.startswith(('basic_', 'ortho_'))]).to_csv(
        st.results / 'summary.csv', index=False)


def read_window(path, bands, st, r0, c0, size):
    """A size x size window of a raster that shares the site lattice, at site row r0, column c0."""
    with rasterio.open(path) as src:
        t = src.transform
        dc, dr = round((st.x0 - t.c) / RES), round((t.f - st.y1) / RES)
        return src.read(list(bands), window=Window(c0 + dc, r0 + dr, size, size), boundless=True, fill_value=0)


def to_rgb(bgr, valid, gamma=0.8):
    """Blue, green, red DN to an 8-bit RGB image with one 1-99 % stretch over the three bands."""
    a = bgr[::-1].astype(np.float32)
    lo, hi = np.percentile(a[:, valid], [1, 99]) if valid.any() else (0, 1)
    return (255 * np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) ** gamma).astype(np.uint8).transpose(1, 2, 0)


@cli.command()
@site_arg
@click.option('--outdir', type=click.Path(path_type=Path), default=util.data_root() / 'figs' / '20261201_updates',
              show_default=True)
@click.option('--size', default=240, show_default=True, help='Window side, grid px.')
@click.option('--zoom', default=3, show_default=True)
@click.option('--fps', default=3, show_default=True)
def video(name, outdir, size, zoom, fps):
    """One video per named place: Planet's ortho as delivered (left) and the basic scene through
    the corrected RPC (right), true color, one frame per scene in order of acquisition."""
    from PIL import Image, ImageDraw, ImageFont
    st = site(name)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 22)
        small = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 17)
    except OSError:
        font = small = ImageFont.load_default()
    P, gap, top, bottom = size * zoom, 12, 78, 40
    W, H = 2 * P + gap, top + P + bottom
    prod = pd.read_csv(st.results / 'products.csv').set_index('scene_id')
    ids = [s for s in st.scenes.sort_values('acquired').scene_id if s in prod.index]
    for place, (lon, lat) in st.cfg['points'].items():
        e, n = st.fwd.transform(lon, lat)
        r0 = int(np.clip(round((st.y1 - n) / RES - size / 2), 0, st.shape[0] - size))
        c0 = int(np.clip(round((e - st.x0) / RES - size / 2), 0, st.shape[1] - size))
        path = outdir / f'{name}_delivered_vs_corrected_{place}.mp4'
        pipe = ic.ffmpeg_pipe(path, W, H, fps)
        n_frames = 0
        for s in ids:
            row = st.scenes.loc[s]
            a = read_window(row.ortho_tif, (1, 2, 3), st, r0, c0, size)
            b = read_window(st.dir / 'corrected' / s[:4] / f'{s}_4band.tif', (1, 2, 3), st, r0, c0, size)
            va, vb = (a > 0).all(axis=0), (b > 0).all(axis=0)
            if min(va.mean(), vb.mean()) < 0.98:
                continue
            frame = Image.new('RGB', (W, H), (20, 20, 20))
            d = ImageDraw.Draw(frame)
            for k, (img, valid, title) in enumerate(((a, va, "Planet ortho, as delivered"),
                                                     (b, vb, 'Basic scene, corrected RPC'))):
                x = k * (P + gap)
                frame.paste(Image.fromarray(to_rgb(img, valid)).resize((P, P), Image.BICUBIC), (x, top))
                d.text((x + 8, 44), title, fill=(255, 255, 255), font=font)
                cx, cy = x + P // 2, top + P // 2
                for dx, dy in ((1, 0), (0, 1)):  # fixed crosshair: the ground point under it should not move
                    d.line([(cx - 14 * dx, cy - 14 * dy), (cx - 4 * dx, cy - 4 * dy)], fill=(255, 235, 0), width=2)
                    d.line([(cx + 4 * dx, cy + 4 * dy), (cx + 14 * dx, cy + 14 * dy)], fill=(255, 235, 0), width=2)
            p_ = prod.loc[s]
            shift = RES * np.hypot(p_.c_y_c0, p_.c_x_c0)
            d.text((8, 10), f"{st.cfg['name'].split(' (')[0]}: {place.replace('_', ' ')}    {row.acquired[:10]}    {s}",
                   fill=(255, 255, 255), font=font)
            bar = int(round(200 / RES * zoom))
            d.line([(12, H - 14), (12 + bar, H - 14)], fill=(255, 255, 255), width=4)
            d.text((20 + bar, H - 26), f'200 m      correction at the site center: {shift:.1f} m shift, '
                   f'{300 * np.hypot(p_.c_y_ch, p_.c_x_ch):.2f} m per 100 m of height', fill=(255, 255, 255), font=small)
            pipe.stdin.write(np.asarray(frame.convert('RGBA')).tobytes())
            n_frames += 1
        pipe.stdin.close()
        pipe.wait()
        click.echo(f'{path}: {n_frames} frames, window {size * RES:.0f} m, rows {r0}-{r0 + size}, columns {c0}-{c0 + size}')
        cap = (f"PlanetScope scenes over {place.replace('_', ' ').title()} ({st.cfg['name'].split(' (')[0]}) as delivered and "
               f"after the RPC correction, one frame per scene in order of acquisition ({n_frames} scenes, "
               f"{st.scenes.loc[ids[0]].acquired[:10]} to {st.scenes.loc[ids[-1]].acquired[:10]}, {fps} frames per second). Left: "
               f"Planet's orthorectified scene (ortho_analytic_4b). Right: the basic scene of the same acquisition resampled once "
               f"through its corrected RPC (the delivered RPC with the tilt, the planar fit and the consensus frame written into it). "
               f"Both are true color (red, green, blue radiance) on the same {RES:g} m grid, a {size * RES:.0f} m window enlarged "
               f"{zoom} times with bicubic interpolation, each stretched per frame between its 1st and 99th percentiles over the "
               f"three bands with a gamma of 0.8. The yellow crosshair is fixed on the grid: ground under it stays in place when "
               f"scenes are registered to one another. The text below the panels gives the correction applied to that scene at "
               f"the site center (shift in meters and elevation term in meters per 100 m of height).")
        path.with_name(path.stem + '_caption.md').write_text(
            f'# {path.name}\n\n{cap}\n\nMade by `python scripts/rpc_site.py video {name}`.\n')


@cli.command()
@site_arg
@click.option('--outdir', type=click.Path(path_type=Path), default=util.data_root() / 'figs' / '20261201_updates',
              show_default=True)
@click.option('--reduce', default=8, show_default=True, help='Grid px averaged into one video px.')
@click.option('--fps', default=3, show_default=True)
def overview(name, outdir, reduce, fps):
    """Planet's ortho as delivered (left) and the corrected product (right) over the whole site,
    true color, one frame per scene in order of acquisition."""
    from PIL import Image, ImageDraw, ImageFont
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    st = site(name)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 20)
        small = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 15)
    except OSError:
        font = small = ImageFont.load_default()
    ph, pw = st.shape[0] // reduce, st.shape[1] // reduce
    coarse = st.transform * Affine.scale(reduce)

    def read(path):
        with rasterio.open(path) as src, WarpedVRT(src, crs=st.crs, transform=coarse, height=ph, width=pw,
                                                    resampling=Resampling.average, src_nodata=0, nodata=0) as vrt:
            return vrt.read([1, 2, 3])

    gap, top, bottom = 12, 70, 36
    W, H = 2 * pw + gap, top + ph + bottom
    prod = pd.read_csv(st.results / 'products.csv').set_index('scene_id')
    ids = [s for s in st.scenes.sort_values('acquired').scene_id if s in prod.index]
    marks = []
    for place, (lon, lat) in st.cfg['points'].items():
        e, n = st.fwd.transform(lon, lat)
        marks.append((place.replace('_', ' ').title(), (e - st.x0) / RES / reduce, (st.y1 - n) / RES / reduce))
    path = outdir / f'{name}_delivered_vs_corrected_whole_site.mp4'
    pipe = ic.ffmpeg_pipe(path, W, H, fps)
    for s in ids:
        row = st.scenes.loc[s]
        frame = Image.new('RGB', (W, H), (20, 20, 20))
        d = ImageDraw.Draw(frame)
        for k, (p_, title) in enumerate(((row.ortho_tif, 'Planet ortho, as delivered'),
                                         (st.dir / 'corrected' / s[:4] / f'{s}_4band.tif', 'Basic scene, corrected RPC'))):
            a = read(p_)
            valid = (a > 0).all(axis=0)
            rgb = to_rgb(a, valid)
            rgb[~valid] = 45
            x = k * (pw + gap)
            frame.paste(Image.fromarray(rgb), (x, top))
            d.text((x + 6, 40), title, fill=(255, 255, 255), font=font)
            for label, mx, my in marks:
                cx, cy = x + mx, top + my
                d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], outline=(255, 235, 0), width=2)
                tw = d.textlength(label, font=small)
                tx = cx + 11 if cx + 11 + tw < x + pw else cx - 11 - tw
                d.text((tx + 1, cy - 8), label, fill=(0, 0, 0), font=small)
                d.text((tx, cy - 9), label, fill=(255, 235, 0), font=small)
        c = prod.loc[s]
        d.text((6, 8), f"{st.cfg['name'].split(' (')[0]}    {row.acquired[:10]}    {s}", fill=(255, 255, 255), font=font)
        bar = int(round(5000 / RES / reduce))
        d.line([(10, H - 12), (10 + bar, H - 12)], fill=(255, 255, 255), width=4)
        d.text((18 + bar, H - 22), f'5 km      correction: {RES * np.hypot(c.c_y_c0, c.c_x_c0):.1f} m shift, '
               f'{300 * np.hypot(c.c_y_ch, c.c_x_ch):.2f} m per 100 m of height', fill=(255, 255, 255), font=small)
        pipe.stdin.write(np.asarray(frame.convert('RGBA')).tobytes())
    pipe.stdin.close()
    pipe.wait()
    click.echo(f'{path}: {len(ids)} frames, {W} x {H} px, {RES * reduce:g} m per video px')
    cap = (f"PlanetScope scenes over the whole {st.cfg['name'].split(' (')[0]} site as delivered and after the RPC correction, "
           f"one frame per scene in order of acquisition ({len(ids)} scenes, {st.scenes.loc[ids[0]].acquired[:10]} to "
           f"{st.scenes.loc[ids[-1]].acquired[:10]}, {fps} frames per second). Left: Planet's orthorectified scene "
           f"(ortho_analytic_4b). Right: the basic scene of the same acquisition resampled once through its corrected RPC. Both "
           f"are true color (red, green, blue radiance) over the {st.shape[1] * RES / 1000:.1f} by {st.shape[0] * RES / 1000:.1f} km "
           f"site, north up, averaged from the {RES:g} m grid to {RES * reduce:g} m per video pixel and stretched per frame "
           f"between the 1st and 99th percentiles over the three bands with a gamma of 0.8; dark gray is outside the scene. "
           f"Yellow circles mark " + ', '.join(m[0] for m in marks) + ". The text below the panels gives the correction applied "
           f"to that scene at the site center (shift in meters and elevation term in meters per 100 m of height); at this "
           f"reduction the corrections, about 1 m, are far below one video pixel.")
    path.with_name(path.stem + '_caption.md').write_text(
        f'# {path.name}\n\n{cap}\n\nMade by `python scripts/rpc_site.py overview {name}`.\n')


if __name__ == '__main__':
    cli()
