#!/usr/bin/env python
"""Orthorectify PlanetScope basic (level 1B, not orthorectified) scenes over Barro
Colorado Island with a corrected copy of each scene's RPC, in one resampling.

Planet's ortho scenes are the delivered RPC projected onto an elevation model, and the
delivered RPC is wrong in two ways (docs/planet_geolocation_literature.md): its line of
sight is tilted from the true view direction (a displacement proportional to terrain
height, different for every frame), and it is offset and slightly sheared in the plane.
island_coreg.py measures both on Planet's orthos and warps them a second time (model
R). This script puts the same correction into the sensor model instead:

    corrected(lon, lat, h) = delivered(lon + dlon, lat + dlat, h)
    (dE, dN) = planar(E, N) + k * (h - 100 m)

k is the RPC tilt (RPC line of sight minus the reported one, from metadata alone) and
the planar part is a shift or an affine fitted by image matching against a reference.
Because the change of ground coordinates is affine, the corrected model is again an
RPC00B with the same offsets and scales, exactly (a cubic polynomial of an affine
function is a cubic polynomial); it is written as a standard _RPC.TXT that gdalwarp
-rpc, Orfeo or the Ames Stereo Pipeline read, and the ortho is one cubic resampling of
the basic pixels.

Only Planet's own data are used (basic image, RPC, item metadata, a master Planet
scene as the reference) plus a public elevation model. No drone or other outside
imagery enters; the drone-anchored results of island_coreg appear only in `summary`
and `consensus`, as an independent check.

Subcommands (in order):

  selftest   the rewritten RPC against the composed function; this orthorectifier
             against Planet's own ortho of the same scene; gdalwarp with the written
             RPC against this orthorectifier.
  reference  the provisional reference: the master scene from its basic image with
             its own tilt removed.
  measure    per scene: remove the tilt (metadata), orthorectify red and NIR, match
             tiles to the provisional reference, fit the planar part (shift or affine).
  consensus  the master's planar error as minus the median planar fit over scenes;
             writes the final reference (the master moved to the archive median).
  products   per scene: the corrected RPC (tilt + planar fit - consensus), the 4-band
             ortho and the cloud mask, and the residual re-measured against the
             final reference.
  summary    residuals next to those of island_coreg's model R for the same scenes,
             and the height at which the delivered orthos are right (the pivot).
  figures    island_rpc_residuals, with its caption.

Displacement convention as in island_coreg.py: d = (dy, dx) px on the island grid means
the content at ground pixel p appears at p + d in the uncorrected ortho. Coefficients
are (2, 4) arrays, rows (dy, dx), columns (1, row, col, h - 100 m).

Outputs: planet_bci_rpc/<YYYY>/<scene>_{4band,ocm}.tif and <scene>_RPC.TXT,
planet_bci_rpc/reference/{provisional,final}/, results/island_rpc/. The 4-band ortho is the basic scene's
TOA radiance DN (uint16; the TOA reflectance coefficients are in its tags), because
Planet has no surface-reflectance basic product. See docs/planet_basic_scene_pipeline.md.
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import click  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.windows import Window  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import island_coreg as ic  # noqa: E402

OUT = ic.FLOWER / 'planet_bci_rpc'
RESULTS = ic.FLOWER / 'results' / 'island_rpc'
REFERENCE = OUT / 'reference'
RES, HREF = ic.RES, ic.HREF
GROUPS = ic._RPC_GROUPS
PAD = 8  # px read around the island's footprint in the basic image


def basic_tif(scene_id):
    return ic.BASIC / f'PSScene-{scene_id}' / 'assets' / 'basic_analytic_4b' / f'{scene_id}_1B_AnalyticMS.tif'


def basic_xml(scene_id):
    return ic.BASIC / f'PSScene-{scene_id}' / 'assets' / 'basic_analytic_4b_xml' / f'{scene_id}_1B_AnalyticMS_metadata.xml'


def out_paths(scene_id, root=None):
    d = (root or OUT / scene_id[:4])
    return d / f'{scene_id}_4band.tif', d / f'{scene_id}_ocm.tif', d / f'{scene_id}_RPC.TXT'


# --------------------------------------------------------------------------- RPC algebra

def rpc_terms(L, P, H):
    """The 20 RPC00B monomials of normalized longitude, latitude, height; shape (20, ...)."""
    one = np.ones_like(L)
    return np.stack([one, L, P, H, L * P, L * H, P * H, L * L, P * P, H * H, P * L * H, L ** 3, L * P * P,
                     L * H * H, L * L * P, P ** 3, P * H * H, L * L * H, P * P * H, H ** 3])


def rpc_project(rpc, lon, lat, h):
    """Ground to image (line, sample) for arrays; the vector form of island_coreg.rpc_project."""
    t = rpc_terms((lon - rpc['LONG_OFF']) / rpc['LONG_SCALE'], (lat - rpc['LAT_OFF']) / rpc['LAT_SCALE'],
                  (h - rpc['HEIGHT_OFF']) / rpc['HEIGHT_SCALE'])
    num_l, den_l, num_s, den_s = (np.tensordot(rpc[g], t, axes=1) for g in GROUPS)
    return (num_l / den_l * rpc['LINE_SCALE'] + rpc['LINE_OFF'],
            num_s / den_s * rpc['SAMP_SCALE'] + rpc['SAMP_OFF'])


def rpc_reparam(rpc, Q):
    """The RPC of the composed model rpc(Q @ (lon, lat, h, 1)), with Q a (3, 4) affine map
    of ground coordinates. Exact: each numerator and denominator is a cubic polynomial of
    the normalized coordinates and stays one under an affine substitution, so the new
    coefficients are found by solving for them on sample points (residual at rounding
    level, returned as the largest relative misfit)."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.2, 1.2, (3, 400))
    off = np.array([rpc['LONG_OFF'], rpc['LAT_OFF'], rpc['HEIGHT_OFF']])[:, None]
    scale = np.array([rpc['LONG_SCALE'], rpc['LAT_SCALE'], rpc['HEIGHT_SCALE']])[:, None]
    g = x * scale + off
    x2 = (Q[:, :3] @ g + Q[:, 3:] - off) / scale
    T, T2 = rpc_terms(*x).T, rpc_terms(*x2).T
    new = dict(rpc)
    misfit = 0.0
    for grp in GROUPS:
        target = T2 @ rpc[grp]
        c, *_ = np.linalg.lstsq(T, target, rcond=None)
        misfit = max(misfit, float(np.abs(T @ c - target).max() / np.abs(target).max()))
        new[grp] = c
    for num, den in (GROUPS[:2], GROUPS[2:]):  # keep the convention that the denominator starts at 1
        d0 = new[den][0]
        new[num], new[den] = new[num] / d0, new[den] / d0
    return new, misfit


def write_rpc(path, rpc):
    """RPC00B text file in the layout of Planet's _RPC.TXT."""
    keys = ['LINE_OFF', 'SAMP_OFF', 'LAT_OFF', 'LONG_OFF', 'HEIGHT_OFF', 'LINE_SCALE', 'SAMP_SCALE', 'LAT_SCALE',
            'LONG_SCALE', 'HEIGHT_SCALE']
    lines = [f'{k}: {rpc[k]!r}' for k in keys]
    for g in ('LINE_NUM_COEFF', 'LINE_DEN_COEFF', 'SAMP_NUM_COEFF', 'SAMP_DEN_COEFF'):
        lines += [f'{g}_{i + 1}: {float(v)!r}' for i, v in enumerate(rpc[g])]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')


def write_vrt(scene_id, rpc, path):
    """A VRT of the basic image that carries `rpc` in place of the delivered one, for GDAL tools."""
    subprocess.run(['gdal_translate', '-q', '-of', 'VRT', str(basic_tif(scene_id)), str(path)], check=True,
                   capture_output=True)
    md = {k: repr(float(rpc[k])) for k in rpc if not isinstance(rpc[k], np.ndarray)}
    md.update({g: ' '.join(repr(float(v)) for v in rpc[g]) for g in GROUPS})
    block = '  <Metadata domain="RPC">\n' + ''.join(f'    <MDI key="{k}">{v}</MDI>\n' for k, v in md.items()) + '  </Metadata>'
    txt = path.read_text()
    txt, n = re.subn(r'  <Metadata domain="RPC">.*?</Metadata>', block, txt, flags=re.S)
    if not n:
        txt = txt.replace('</VRTDataset>', block + '\n</VRTDataset>')
    path.write_text(txt)


# --------------------------------------------------------------------------- ground geometry

_GEO = {}


def geo():
    """Longitude, latitude (pixel centers) and elevation of the island grid, and the
    linearization of UTM about the island center used to express a map-space affine in
    longitude and latitude (error under 2 cm for a 100 m displacement across the island)."""
    if not _GEO:
        from pyproj import Transformer
        tr = Transformer.from_crs(ic.CRS, 'EPSG:4326', always_xy=True)
        h, w = ic.ISLAND_SHAPE
        E = ic.ISLAND_BOUNDS[0] + (np.arange(w) + 0.5) * RES
        N = ic.ISLAND_BOUNDS[3] - (np.arange(h) + 0.5) * RES
        EE, NN = np.meshgrid(E, N)
        lon, lat = tr.transform(EE, NN)
        e0, n0 = (ic.ISLAND_BOUNDS[0] + ic.ISLAND_BOUNDS[2]) / 2, (ic.ISLAND_BOUNDS[1] + ic.ISLAND_BOUNDS[3]) / 2
        lon0, lat0 = tr.transform(e0, n0)
        d = 1000.0
        J = np.array([[(a - b) / (2 * d) for a, b in zip(tr.transform(e0 + d, n0), tr.transform(e0 - d, n0))],
                      [(a - b) / (2 * d) for a, b in zip(tr.transform(e0, n0 + d), tr.transform(e0, n0 - d))]]).T
        _GEO.update(lon=lon, lat=lat, elev=ic.dem_arrays()[0].astype(np.float64), J=J, c_en=np.array([e0, n0]),
                    c_ll=np.array([lon0, lat0]))
    return _GEO


def ground_affine(coef):
    """(3, 4) map Q of (lon, lat, h, 1) that moves a ground point by the displacement
    `coef` gives at that point: (2, 4), rows (dy, dx) px, columns (1, row, col, h - HREF)."""
    g = geo()
    Jinv = np.linalg.inv(g['J'])

    def moved(lon, lat, h):
        e, n = g['c_en'] + Jinv @ (np.array([lon, lat]) - g['c_ll'])
        row = (ic.ISLAND_BOUNDS[3] - n) / RES - 0.5
        col = (e - ic.ISLAND_BOUNDS[0]) / RES - 0.5
        dy, dx = coef @ np.array([1.0, row, col, h - HREF])
        ll = np.array([lon, lat]) + g['J'] @ np.array([RES * dx, -RES * dy])
        return np.array([ll[0], ll[1], h])

    x0 = np.array([g['c_ll'][0], g['c_ll'][1], HREF])
    steps = np.diag([0.05, 0.05, 500.0])
    f0 = moved(*x0)
    A = np.stack([(moved(*(x0 + s)) - f0) / s.sum() for s in steps], axis=1)
    return np.column_stack([A, f0 - A @ x0])


def displacement(coef):
    """(dy, dx) px over the island grid for a (2, 4) coefficient array."""
    Y, X = np.mgrid[:ic.ISLAND_SHAPE[0], :ic.ISLAND_SHAPE[1]].astype(np.float64)
    hh = geo()['elev'] - HREF
    return (coef[0, 0] + coef[0, 1] * Y + coef[0, 2] * X + coef[0, 3] * hh,
            coef[1, 0] + coef[1, 1] * Y + coef[1, 2] * X + coef[1, 3] * hh)


def tilt_coef(scene_id):
    """The scene's own RPC tilt as elevation coefficients (px per m), not relative to the master."""
    e, n = ic.load_tilts()[scene_id]
    return np.array([[0, 0, 0, -n / (RES * 100)], [0, 0, 0, e / (RES * 100)]])


# --------------------------------------------------------------------------- orthorectification

def image_coords(rpc, chunk=200):
    """(line, sample) in the basic image of every island grid pixel, at the DEM height."""
    g = geo()
    line, samp = np.empty(ic.ISLAND_SHAPE), np.empty(ic.ISLAND_SHAPE)
    for r in range(0, ic.ISLAND_SHAPE[0], chunk):
        s = slice(r, r + chunk)
        line[s], samp[s] = rpc_project(rpc, g['lon'][s], g['lat'][s], g['elev'][s])
    return line, samp


def ortho(scene_id, rpc, bands=(1, 2, 3, 4), order=3):
    """The basic image resampled onto the island grid through `rpc`: float32 (band, y, x)
    and the data mask. RPC (line, sample) are pixel-center indices of the basic image
    (GDAL's convention, which reproduces Planet's ortho)."""
    line, samp = image_coords(rpc)
    with rasterio.open(basic_tif(scene_id)) as src:
        r0, c0 = max(int(np.floor(line.min())) - PAD, 0), max(int(np.floor(samp.min())) - PAD, 0)
        r1, c1 = min(int(np.ceil(line.max())) + PAD, src.height), min(int(np.ceil(samp.max())) + PAD, src.width)
        if r1 <= r0 or c1 <= c0:
            return np.zeros((len(bands), *ic.ISLAND_SHAPE), np.float32), np.zeros(ic.ISLAND_SHAPE, bool)
        arr = src.read(list(bands), window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
    coords = [line - r0, samp - c0]
    data = ndimage.map_coordinates((arr[0] > 0).astype(np.float32), coords, order=1, cval=0) > 0.99
    out = np.stack([ndimage.map_coordinates(a, coords, order=order, mode='constant', cval=0) for a in arr])
    out[:, ~data] = 0
    return out, data


def warped_ocm(scene_id, coef):
    """The scene's OmniCloudMask (made on Planet's ortho, i.e. in the delivered RPC's
    geometry) moved by the correction, nearest neighbor."""
    ocm = ic.read_island(ic.scene_paths(scene_id)[1], [1], fill=ic.OCM_NODATA)[0]
    dy, dx = displacement(coef)
    return ic.warp_arrays([ocm], dy, dx, [0], [ic.OCM_NODATA])[0].astype(np.uint8)


def reflectance_coefficients(scene_id):
    p = basic_xml(scene_id)
    if not p.exists():
        return {}
    v = re.findall(r'<ps:reflectanceCoefficient>([^<]+)<', p.read_text())
    return {f'TOA_REFLECTANCE_COEFF_{i + 1}': x for i, x in enumerate(v)}


def write_products(scene_id, rpc, coef, root=None, vrt=False):
    """Corrected RPC, 4-band ortho and moved cloud mask of one scene. Returns the red
    and NIR bands, the clear mask and the data mask for re-measurement."""
    p4, pocm, prpc = out_paths(scene_id, root)
    write_rpc(prpc, rpc)
    if vrt:
        write_vrt(scene_id, rpc, prpc.with_name(f'{scene_id}_1B_corrected.vrt'))
    arr, data = ortho(scene_id, rpc)
    ocm = warped_ocm(scene_id, coef)
    ocm[~data] = ic.OCM_NODATA
    ic.write_tif(p4, np.clip(np.rint(arr), 0, 65535), 'uint16', 0)
    ic.write_tif(pocm, ocm, 'uint8', ic.OCM_NODATA)
    with rasterio.open(p4, 'r+') as dst:
        dst.update_tags(SOURCE=basic_tif(scene_id).name, UNITS='TOA radiance DN of the basic scene',
                        CORRECTION=json.dumps(np.round(coef, 9).tolist()), **reflectance_coefficients(scene_id))
    return dict(red=arr[2], nir=arr[3]), ocm == ic.OCM_CLEAR, data


# --------------------------------------------------------------------------- matching and the planar fit

_REF = {}


def reference_data(stage='final'):
    """Red, NIR and valid mask of the reference, cached per process: the master from its
    basic scene, with its tilt removed ('provisional') and also moved to the archive
    consensus ('final')."""
    if stage not in _REF:
        p4, pocm, _ = out_paths(ic.MASTER, REFERENCE / stage)
        with rasterio.open(p4) as src:
            a = src.read([3, 4]).astype(np.float32)
        with rasterio.open(pocm) as src:
            o = src.read(1)
        _REF[stage] = dict(bands=dict(red=a[0], nir=a[1]), valid=(o == ic.OCM_CLEAR) & (a[0] > 0) & ic.land_mask())
    return _REF[stage]


def pooled_tiles(tiles):
    """Red tiles and NIR tiles referred to the red band's median vector, outliers removed."""
    t = pd.DataFrame(tiles)
    if t.empty:
        return t
    red, nir = t[t.band == 'red'], t[t.band == 'nir'].copy()
    if len(nir) and len(red):
        nir['dy_px'] -= nir.dy_px.median() - red.dy_px.median()
        nir['dx_px'] -= nir.dx_px.median() - red.dx_px.median()
    t = pd.concat([red, nir], ignore_index=True)
    ri, ci = ic.lattice_index(t)
    bad = ic.neighbor_outliers(ri, ci, t.dy_px.values, t.dx_px.values, ic.grid_shape())
    return t[~bad].assign(ri=ri[~bad], ci=ci[~bad])


def fit_planar(t):
    """Shift or affine left after the tilt is removed. Tiers as in island_coreg's model R:
    an affine from R_MIN_AFFINE distinct tiles, a shift (median) from R_MIN_TILES, nothing
    below. Returns the (2, 3) coefficients, the tier and the residuals of a shift and of
    the chosen fit (px, per tile)."""
    n = len(set(zip(t.ri.tolist(), t.ci.tolist()))) if len(t) else 0
    if n < ic.R_MIN_TILES:
        return np.zeros((2, 3)), 'none', n, None, None
    dy, dx = t.dy_px.values, t.dx_px.values
    shift = np.array([[np.median(dy), 0, 0], [np.median(dx), 0, 0]])
    r_shift = np.hypot(dy - shift[0, 0], dx - shift[1, 0])
    if n < ic.R_MIN_AFFINE:
        return shift, 'shift', n, r_shift, r_shift
    X = np.stack([np.ones(len(t)), t.row.values, t.col.values], axis=1)
    c, _ = ic.fit_linear(X, dy, dx)
    return c, 'affine', n, r_shift, np.hypot(dy - X @ c[0], dx - X @ c[1])


def stats(prefix, r):
    if r is None or not len(r):
        return {}
    return {f'med_{prefix}_px': float(np.median(r)), f'p90_{prefix}_px': float(np.percentile(r, 90)),
            f'rms_{prefix}_px': float(np.sqrt(np.mean(r ** 2)))}


def sharpness(img, valid):
    """Mean gradient magnitude over the standard deviation, on pixels whose 3x3
    neighborhood is valid: unchanged by a gain or an offset, lower for a smoother image."""
    v = ndimage.binary_erosion(valid, iterations=2)
    if v.sum() < 1000:
        return np.nan
    gy, gx = np.gradient(img)
    return float(np.hypot(gy, gx)[v].mean() / img[v].std())


PLANAR = [f'c_{a}_{b}' for a in 'yx' for b in ('c0', 'cr', 'cc')]
COEF = [(i, j, f'c_{a}_{b}') for i, a in enumerate('yx') for j, b in enumerate(('c0', 'cr', 'cc', 'ch'))]


def measure_one(scene_id):
    """Steps A and B for one scene: remove the tilt (metadata), orthorectify red and NIR,
    match tiles to the provisional reference and fit the planar part relative to it."""
    rec_path = RESULTS / 'measure' / f'{scene_id}.json'
    if rec_path.exists():
        return scene_id, 'cached'
    t0 = time.time()
    try:
        rpc0 = ic.load_rpc(ic.rpc_txt_path(scene_id))
        k = tilt_coef(scene_id)
        rpc_a, _ = rpc_reparam(rpc0, ground_affine(k))
        arr, data = ortho(scene_id, rpc_a, bands=(3, 4))
        clear = warped_ocm(scene_id, k) == ic.OCM_CLEAR
        g, tiles = ic.measure_arrays(dict(red=arr[0], nir=arr[1]), clear, data, md=reference_data('provisional'))
        t = pooled_tiles(tiles) if g['global_ok'] else pd.DataFrame()
        c3, tier, n, r_shift, r_fit = fit_planar(t)
        coef = k.copy()
        coef[:, :3] = c3
        rec = dict(scene_id=scene_id, tier=tier, n_distinct=n, global_peak=g['global_peak'],
                   global_ok=g['global_ok'], global_dy_px=g['global_dy_px'], global_dx_px=g['global_dx_px'],
                   valid_frac=g['valid_frac'], **stats('shift', r_shift), **stats('fit', r_fit),
                   **(stats('raw', np.hypot(t.dy_px, t.dx_px).values) if tier != 'none' else {}),
                   **{name: float(coef[i, j]) for i, j, name in COEF}, seconds=time.time() - t0)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(json.dumps(rec))
    except Exception as e:  # noqa: BLE001 - record and continue the batch
        return scene_id, f'error: {type(e).__name__}: {e}'
    return scene_id, (f"{tier}, {n} tiles, shift {RES * rec.get('med_shift_px', np.nan):.2f} m, fit "
                      f"{RES * rec.get('med_fit_px', np.nan):.2f} m, {rec['seconds']:.0f} s")


def load_consensus():
    return json.loads((RESULTS / 'consensus.json').read_text())


def final_coef(rec, cons):
    """A scene's correction in the consensus frame: its fit against the provisional
    reference minus the archive median of those fits (which is minus the master's own
    planar error). A scene without a fit keeps only its tilt."""
    coef = np.zeros((2, 4))
    for i, j, name in COEF:
        coef[i, j] = rec[name]
    if rec['tier'] != 'none':
        coef[:, :3] -= np.array(cons['median']).reshape(2, 3)
    return coef


def product_one(args):
    """Step C for one scene: the corrected RPC, the 4-band ortho and cloud mask from the
    basic pixels in one resampling, and the residual re-measured against the reference."""
    scene_id, vrt = args
    rec_path = RESULTS / 'scenes' / f'{scene_id}.json'
    p4, pocm, prpc = out_paths(scene_id)
    if rec_path.exists() and p4.exists() and pocm.exists() and prpc.exists():
        return scene_id, 'cached'
    t0 = time.time()
    try:
        rec = json.loads((RESULTS / 'measure' / f'{scene_id}.json').read_text())
        coef = final_coef(rec, load_consensus())
        rpc, misfit = rpc_reparam(ic.load_rpc(ic.rpc_txt_path(scene_id)), ground_affine(coef))
        bands, clear, data = write_products(scene_id, rpc, coef, vrt=vrt)
        rec.update(rpc_misfit=misfit, **{name: float(coef[i, j]) for i, j, name in COEF})
        if rec['tier'] != 'none':
            _, rt = ic.measure_arrays(dict(red=bands['red']), clear, data, md=reference_data('final'), skip_global=True)
            if rt:
                d = pd.DataFrame(rt)
                ri, ci = ic.lattice_index(d)
                mag = np.hypot(d.dy_px, d.dx_px).values
                high = ic.tile_elevation()[ri, ci] >= 120
                rec.update(n_remeasured=len(d), **stats('final', mag), final_dy_px=float(d.dy_px.median()),
                           final_dx_px=float(d.dx_px.median()),
                           med_final_high_px=float(np.median(mag[high])) if high.sum() >= 10 else np.nan)
        # evaluation only: sharpness against the twice-resampled product of island_coreg (model Ra)
        valid = clear & data & ic.land_mask()
        ra = ic.ALIGNED / 'Ra' / scene_id[:4] / f'{scene_id}_4band.tif'
        if ra.exists():
            with rasterio.open(ra) as src:
                red_ra = src.read(3).astype(np.float32)
            v = valid & (red_ra > 0)
            rec.update(sharp_rpc=sharpness(bands['red'], v), sharp_ra=sharpness(red_ra, v))
        sr = ic.read_island(ic.scene_paths(scene_id)[0], [3]).astype(np.float32)[0]
        ocm0 = ic.read_island(ic.scene_paths(scene_id)[1], [1], fill=ic.OCM_NODATA)[0]
        rec['sharp_planet'] = sharpness(sr, (ocm0 == ic.OCM_CLEAR) & (sr > 0) & ic.land_mask())
        rec['sharp_rpc_own'] = sharpness(bands['red'], valid)
        rec['seconds_product'] = time.time() - t0
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_path.write_text(json.dumps(rec))
    except Exception as e:  # noqa: BLE001 - record and continue the batch
        return scene_id, f'error: {type(e).__name__}: {e}'
    return scene_id, f"{rec['tier']}, re-measured {RES * rec.get('med_final_px', np.nan):.2f} m, {rec['seconds_product']:.0f} s"


def select_ids(scenes, min_clear, limit):
    df = ic.load_scenes(ic.RESULTS)
    if scenes:
        ids = scenes.split(',')
    else:
        ids = df[df.use_video if min_clear is None else (df.fraction_clear >= min_clear) & df.has_sr].scene_id.tolist()
    tl = ic.load_tilts()
    have = [s for s in ids if s != ic.MASTER and s in tl and basic_tif(s).exists() and ic.scene_paths(s)[1].exists()]
    click.echo(f'{len(have)} of {len(ids)} scenes have a basic image, an RPC and a cloud mask')
    return have[:limit], df


def run_pool(fn, args, jobs):
    t0 = time.time()
    with Pool(jobs) as pool:
        for i, (s, msg) in enumerate(pool.imap_unordered(fn, args), 1):
            if msg != 'cached':
                click.echo(f'[{i}/{len(args)} {time.time() - t0:5.0f}s] {s}: {msg}')


scene_options = [click.option('--jobs', default=5, show_default=True),
                 click.option('--scenes', default=None, help='Comma-separated scene ids.'),
                 click.option('--min-clear', default=None, type=float,
                              help='Every scene at least this island-clear (default: the image-sequence scenes of island_coreg).'),
                 click.option('--limit', default=None, type=int)]


def with_scene_options(f):
    for o in reversed(scene_options):
        f = o(f)
    return f


# --------------------------------------------------------------------------- CLI

@click.group()
def cli():
    """Corrected-RPC orthorectification of PlanetScope basic scenes over the island."""


@cli.command()
def reference():
    """The provisional reference: the master from its basic scene with its own RPC tilt
    removed (metadata only) and no planar correction."""
    k = tilt_coef(ic.MASTER)
    rpc, misfit = rpc_reparam(ic.load_rpc(ic.rpc_txt_path(ic.MASTER)), ground_affine(k))
    bands, clear, data = write_products(ic.MASTER, rpc, k, root=REFERENCE / 'provisional')
    dy, dx = displacement(k)
    land = ic.land_mask()
    click.echo(f'{REFERENCE / "provisional"}: tilt correction of the master {RES * np.median(np.hypot(dy, dx)[land]):.2f} m '
               f'at the median over land, RPC rewrite misfit {misfit:.1e}, '
               f'{np.mean(clear & data & land) / land.mean():.1%} of land clear')


@cli.command()
@with_scene_options
def measure(jobs, scenes, min_clear, limit):
    """Steps A and B: tilt removed, tiles matched to the provisional reference, planar fit."""
    if not out_paths(ic.MASTER, REFERENCE / 'provisional')[0].exists():
        raise click.ClickException('run `reference` first')
    have, _ = select_ids(scenes, min_clear, limit)
    run_pool(measure_one, have, jobs)
    recs = pd.DataFrame([json.loads(p.read_text()) for p in sorted((RESULTS / 'measure').glob('*.json'))])
    recs.to_csv(RESULTS / 'measure.csv', index=False)
    click.echo(f'{len(recs)} scenes in {RESULTS / "measure.csv"}; tiers {recs.tier.value_counts().to_dict()}')


@cli.command()
@click.option('--min-tiles', default=300, show_default=True, help='Distinct tiles a scene needs to vote.')
def consensus(min_tiles):
    """The master's planar error from Planet scenes alone: the median, over scenes with an
    affine fit, of each planar coefficient against the provisional reference. Each frame's
    tie-down error is independent, so the median frame is a better estimate of the ground
    than any one frame; what all frames share (the offset of Planet's reference imagery)
    stays. Writes consensus.json and the final reference (the master moved to the median)."""
    m = pd.read_csv(RESULTS / 'measure.csv')
    v = m[(m.tier == 'affine') & (m.n_distinct >= min_tiles)]
    med = v[PLANAR].median()
    rng = np.random.default_rng(0)
    boot = np.array([v[PLANAR].sample(len(v), replace=True, random_state=rng).median().values for _ in range(500)])
    h, w = ic.ISLAND_SHAPE
    center = np.array([1.0, h / 2, w / 2])

    def at_center(c):
        return RES * (np.asarray(c).reshape(-1, 2, 3) @ center)
    cen, cb, each = at_center(med.values)[0], at_center(boot), at_center(v[PLANAR].values)
    out = dict(n=len(v), min_tiles=min_tiles, median=med.tolist(), names=PLANAR,
               master_offset_center_m=dict(dy=float(-cen[0]), dx=float(-cen[1])),
               boot_sd_center_m=dict(dy=float(cb[:, 0].std()), dx=float(cb[:, 1].std())),
               scene_sd_center_m=dict(dy=float(1.4826 * np.median(np.abs(each[:, 0] - cen[0]))),
                                      dx=float(1.4826 * np.median(np.abs(each[:, 1] - cen[1])))))
    click.echo(f'{len(v)} scenes vote. The master sits {-cen[0]:+.2f} m (dy, south positive), {-cen[1]:+.2f} m (dx) from the '
               f'archive median at the island center; bootstrap SD {cb[:, 0].std():.2f}, {cb[:, 1].std():.2f} m; '
               f'scene-to-scene spread (MAD) {out["scene_sd_center_m"]["dy"]:.2f}, {out["scene_sd_center_m"]["dx"]:.2f} m')
    coef = tilt_coef(ic.MASTER)
    coef[:, :3] = -med.values.reshape(2, 3)
    rpc, _ = rpc_reparam(ic.load_rpc(ic.rpc_txt_path(ic.MASTER)), ground_affine(coef))
    write_products(ic.MASTER, rpc, coef, root=REFERENCE / 'final', vrt=True)
    # evaluation only, not used by the pipeline: the drone-derived anchor of island_coreg (master_abs.json, block R)
    if (ic.RESULTS / 'master_abs.json').exists():
        anchor = ic.master_anchor(kind='R')
        land = ic.land_mask()
        dy, dx = displacement(coef - anchor)
        ay, ax = displacement(np.column_stack([anchor[:, :3], np.zeros(2)]))
        out['drone_check_m'] = dict(dy=float(RES * np.median(dy[land])), dx=float(RES * np.median(dx[land])),
                                    length=float(RES * np.median(np.hypot(dy, dx)[land])),
                                    master_uncorrected=float(RES * np.median(np.hypot(ay, ax)[land])))
        click.echo(f'check against the drone mosaic (not used): the consensus anchor differs from the drone anchor by '
                   f'{out["drone_check_m"]["dy"]:+.2f}, {out["drone_check_m"]["dx"]:+.2f} m (dy, dx; median over land), '
                   f'length {out["drone_check_m"]["length"]:.2f} m; the planar offset of the master from the drone frame is '
                   f'{out["drone_check_m"]["master_uncorrected"]:.2f} m')
    (RESULTS / 'consensus.json').write_text(json.dumps(out, indent=1))


@cli.command()
@with_scene_options
@click.option('--vrt', is_flag=True, help='Also write a VRT of the basic image with the corrected RPC.')
def products(jobs, scenes, min_clear, limit, vrt):
    """Step C for every measured scene: corrected RPC, ortho, cloud mask, re-measurement."""
    have, df = select_ids(scenes, min_clear, limit)
    have = [s for s in have if (RESULTS / 'measure' / f'{s}.json').exists()]
    run_pool(product_one, [(s, vrt) for s in have], jobs)
    recs = [json.loads(p.read_text()) for p in sorted((RESULTS / 'scenes').glob('*.json'))]
    out = pd.DataFrame(recs).merge(df[['scene_id', 'acquired', 'instrument', 'fraction_clear', 'view_angle']],
                                   on='scene_id', how='left')
    out['path'] = out.scene_id.map(lambda s: str(out_paths(s)[0]))
    out.to_csv(RESULTS / 'scenes.csv', index=False)
    out.to_csv(OUT / 'index.csv', index=False)
    click.echo(f'{len(out)} scenes in {RESULTS / "scenes.csv"}; tiers {out.tier.value_counts().to_dict()}')


@cli.command()
@click.option('--scene', default=ic.MASTER, show_default=True)
def selftest(scene):
    """Three checks on one scene. (1) The rewritten RPC equals the composed function.
    (2) This orthorectifier with the delivered RPC reproduces Planet's ortho. (3) gdalwarp
    -rpc with the rewritten RPC reproduces this orthorectifier."""
    rpc0 = ic.load_rpc(ic.rpc_txt_path(scene))
    g = geo()
    coef = np.array([[4.0, 1e-3, -2e-3, -0.02], [-7.0, 5e-4, 1.5e-3, 0.03]])
    rpc1, misfit = rpc_reparam(rpc0, ground_affine(coef))
    # (1) exact composition: move every grid point by the displacement in UTM, then project with the delivered RPC
    from pyproj import Transformer
    tr = Transformer.from_crs(ic.CRS, 'EPSG:4326', always_xy=True)
    dy, dx = displacement(coef)
    h, w = ic.ISLAND_SHAPE
    EE, NN = np.meshgrid(ic.ISLAND_BOUNDS[0] + (np.arange(w) + 0.5) * RES, ic.ISLAND_BOUNDS[3] - (np.arange(h) + 0.5) * RES)
    lon, lat = tr.transform(EE + RES * dx, NN - RES * dy)
    l_ref, s_ref = rpc_project(rpc0, lon, lat, g['elev'])
    l_new, s_new = image_coords(rpc1)
    err = np.hypot(l_new - l_ref, s_new - s_ref)
    click.echo(f'(1) rewritten RPC against the composed function, a {RES * np.hypot(dy, dx).max():.0f} m test correction: '
               f'coefficient misfit {misfit:.1e}; image position differs by at most {err.max():.2e} px '
               f'(the linearization of UTM about the island center)')
    # (2) delivered RPC against Planet's ortho of the same scene
    arr, data = ortho(scene, rpc0, bands=(3, 4))
    bands, clear, sdata = ic.read_scene(scene)
    md = dict(bands=bands, valid=clear & sdata & ic.land_mask())
    _, tiles = ic.measure_arrays(dict(red=arr[0], nir=arr[1]), clear, data, md=md)
    t = pd.DataFrame(tiles)
    click.echo(f'(2) this orthorectifier with the delivered RPC against Planet\'s ortho, {len(t)} tiles: median vector '
               f'{RES * t.dy_px.median():+.3f}, {RES * t.dx_px.median():+.3f} m (dy, dx), median length '
               f'{RES * np.hypot(t.dy_px, t.dx_px).median():.3f} m, after removing the median '
               f'{RES * np.hypot(t.dy_px - t.dy_px.median(), t.dx_px - t.dx_px.median()).median():.3f} m')
    # (3) gdalwarp with the rewritten RPC
    tmp = RESULTS / 'selftest'
    tmp.mkdir(parents=True, exist_ok=True)
    vrt, out = tmp / f'{scene}.vrt', tmp / f'{scene}_gdal.tif'
    write_vrt(scene, rpc1, vrt)
    l, b, r, tp = ic.ISLAND_BOUNDS
    subprocess.run(['gdalwarp', '-q', '-overwrite', '-rpc', '-to', f'RPC_DEM={ic.DEM_3M}', '-to', 'RPC_DEMINTERPOLATION=bilinear',
                    '-t_srs', ic.CRS, '-te', str(l), str(b), str(r), str(tp), '-tr', str(RES), str(RES), '-r', 'cubic',
                    '-et', '0', '-b', '3', '-srcnodata', '0', '-dstnodata', '0', str(vrt), str(out)], check=True)
    with rasterio.open(out) as src:
        gd = src.read(1).astype(np.float32)
    mine, mdata = ortho(scene, rpc1, bands=(3,))
    ok = mdata & (gd > 0) & ic.land_mask()
    _, tiles = ic.measure_arrays(dict(red=gd), ok, ok, md=dict(bands=dict(red=mine[0]), valid=ok), skip_global=True)
    t = pd.DataFrame(tiles)
    click.echo(f'(3) gdalwarp -rpc with the rewritten RPC against this orthorectifier, {len(t)} tiles: median vector '
               f'{RES * t.dy_px.median():+.3f}, {RES * t.dx_px.median():+.3f} m, median length '
               f'{RES * np.hypot(t.dy_px, t.dx_px).median():.3f} m; '
               f'pixel values correlate at {np.corrcoef(gd[ok], mine[0][ok])[0, 1]:.4f}')


@cli.command()
def summary():
    """Residuals of this pipeline next to island_coreg's (fit on Planet's orthos, second
    warp) for the same scenes, and how far apart the two corrections are."""
    r = pd.read_csv(RESULTS / 'scenes.csv').set_index('scene_id')
    sm = pd.read_csv(ic.RESULTS / 'scene_models.csv')
    sm = sm[sm.band == 'both'].set_index('scene_id')
    rm = pd.read_csv(ic.RESULTS / 'remeasure.csv').pivot(index='scene_id', columns='model', values='med_px')
    j = r.join(sm[['med_T', 'med_A', 'med_H', 'med_R', 'elev_source']], how='left').join(rm.add_prefix('re_'), how='left')
    ok = j[j.tier != 'none']
    click.echo(f'{len(j)} scenes processed, tiers {j.tier.value_counts().to_dict()}; '
               f'{int(j.re_R.notna().sum())} were also re-measured under island_coreg')

    def line(name, s):
        s = RES * s.dropna()
        return f'  {name:<58s} {s.median():5.2f}  {s.quantile(0.9):5.2f}  (n = {len(s)})'
    click.echo('median tile residual per scene (m): median and 90th percentile over scenes')
    click.echo(line('Planet ortho, shift (fit)', ok.med_T))
    click.echo(line('Planet ortho, affine (fit)', ok.med_A))
    click.echo(line('Planet ortho, affine + RPC tilt = model R (fit)', ok.med_R))
    click.echo(line('tilt removed in the RPC, shift (fit)', ok.med_shift_px))
    click.echo(line('tilt removed in the RPC, shift or affine (fit)', ok.med_fit_px))
    both = ok[ok.re_R.notna() & ok.med_final_px.notna()]
    click.echo(line('re-measured: Planet ortho warped with a shift', both.re_T))
    click.echo(line('re-measured: Planet ortho warped with model R', both.re_R))
    click.echo(line('re-measured: basic scene through the corrected RPC', both.med_final_px))
    d = RES * (both.med_final_px - both.re_R)
    click.echo(f'  corrected RPC minus model R, re-measured, per scene: median {d.median():+.3f} m, '
               f'10th-90th percentile {d.quantile(0.1):+.3f} to {d.quantile(0.9):+.3f} m; '
               f'better on {np.mean(d < 0):.0%} of {len(d)} scenes')
    click.echo(line('re-measured, plateau tiles (>= 120 m)', ok.med_final_high_px))
    click.echo(f'  median vector left after the correction: {RES * ok.final_dy_px.abs().median():.3f}, '
               f'{RES * ok.final_dx_px.abs().median():.3f} m (|dy|, |dx|)')
    # the pivot: Planet's ortho is displaced by planar + tilt * (h - h_tie), so the shift left at the 100 m
    # reference height after the tilt is removed is planar + tilt * (100 - h_tie) / 100 (tilt per 100 m)
    m = pd.read_csv(RESULTS / 'measure.csv').set_index('scene_id')
    m = m[m.tier == 'affine'].join(pd.read_csv(ic.RESULTS / 'tilts.csv').set_index('scene_id')[['tilt_east', 'tilt_north']])
    h, w = ic.ISLAND_SHAPE
    east = RES * (m.c_x_c0 + m.c_x_cr * h / 2 + m.c_x_cc * w / 2)
    north = -RES * (m.c_y_c0 + m.c_y_cr * h / 2 + m.c_y_cc * w / 2)
    y = np.concatenate([east - east.median(), north - north.median()])
    x = np.concatenate([m.tilt_east - m.tilt_east.median(), m.tilt_north - m.tilt_north.median()])
    keep = np.abs(y) < 60
    slope = float(x[keep] @ y[keep] / (x[keep] @ x[keep]))
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(keep)
    bs = [float(x[i] @ y[i] / (x[i] @ x[i])) for i in (rng.choice(idx, len(idx)) for _ in range(500))]
    sd0, sd1 = np.sqrt(np.mean(y[keep] ** 2)), np.sqrt(np.mean((y[keep] - slope * x[keep]) ** 2))
    click.echo(f'pivot, {len(m)} scenes: shift at 100 m = {slope:+.3f} (bootstrap SD {np.std(bs):.3f}) x tilt per 100 m, so the '
               f'delivered orthos are right at {100 * (1 - slope):.0f} m (+-{100 * np.std(bs):.0f}) above the DEM datum; '
               f'r = {np.corrcoef(x[keep], y[keep])[0, 1]:.2f}; RMS shift per axis {sd0:.2f} m, {sd1:.2f} m after removing it')
    for name, a, b in (('east', east, m.tilt_east), ('north', north, m.tilt_north)):
        ok1 = (a - a.median()).abs() < 60
        click.echo(f'  {name}: slope {np.polyfit(b[ok1], a[ok1], 1)[0]:+.3f}, r = {np.corrcoef(b[ok1], a[ok1])[0, 1]:.2f}')
    # the two corrections as displacement fields over the tile lattice
    anchor = ic.master_anchor(kind='R')
    rows, cols = ic.tile_lattice()
    Y, X = np.meshgrid(rows + ic.TILE / 2, cols + ic.TILE / 2, indexing='ij')
    hh = ic.tile_elevation() - HREF
    rp = ['r_c0_y', 'r_cr_y', 'r_cc_y', 'r_ch_y', 'r_c0_x', 'r_cr_x', 'r_cc_x', 'r_ch_x']
    diffs = []
    for s, q in ok.iterrows():
        if s not in sm.index or not np.isfinite(sm.loc[s, 'r_c0_y']):
            continue
        old = sm.loc[s, rp].values.astype(float).reshape(2, 4) + anchor
        new = np.array([[q[f'c_{a}_{b}'] for b in ('c0', 'cr', 'cc', 'ch')] for a in 'yx'])
        dc = new - old
        dd = np.hypot(*(dc[i, 0] + dc[i, 1] * Y + dc[i, 2] * X + dc[i, 3] * hh for i in range(2)))
        diffs.append(dict(scene_id=s, med_diff_m=RES * np.median(dd), max_diff_m=RES * dd.max()))
    dd = pd.DataFrame(diffs)
    click.echo(f'check against the drone-anchored model Ra (not used): displacement of this correction minus Ra over the island, {len(dd)} scenes: median over scenes of the '
               f'median {dd.med_diff_m.median():.2f} m, of the largest {dd.max_diff_m.median():.2f} m')
    sh = j.dropna(subset=['sharp_rpc', 'sharp_ra'])
    click.echo(f'sharpness (mean gradient / SD of the red band, same pixels), {len(sh)} scenes: corrected-RPC ortho '
               f'{sh.sharp_rpc.median():.4f}, model Ra product {sh.sharp_ra.median():.4f}, ratio '
               f'{(sh.sharp_rpc / sh.sharp_ra).median():.3f}; Planet ortho on its own pixels {j.sharp_planet.median():.4f} '
               f'against {j.sharp_rpc_own.median():.4f}')
    click.echo(j.groupby('instrument')[['med_fit_px', 'med_final_px']].median().mul(RES).round(2).to_string())
    j.join(dd.set_index('scene_id')).to_csv(RESULTS / 'summary.csv')


@cli.command()
@click.option('--outdir', type=click.Path(path_type=Path), default=ic.FLOWER / 'figs' / '20261201_updates', show_default=True)
def figures(outdir):
    """island_rpc_residuals: misalignment left after a shift or an affine per scene, with
    the delivered RPC and with the tilt removed from metadata."""
    import matplotlib.pyplot as plt
    m = pd.read_csv(RESULTS / 'measure.csv').set_index('scene_id')
    sm = pd.read_csv(ic.RESULTS / 'scene_models.csv')
    sm = sm[sm.band == 'both'].set_index('scene_id')
    j = m[m.tier == 'affine'].join(sm[['med_T', 'med_A']], how='inner')
    blue, orange, ink, grid = '#0072B2', '#D55E00', '#222222', '#dddddd'
    series = [('med_T', orange, '-', 'Delivered RPC, shift'), ('med_A', orange, '--', 'Delivered RPC, affine'),
              ('med_shift_px', blue, '-', 'Tilt removed, shift'), ('med_fit_px', blue, '--', 'Tilt removed, affine')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for col, c, ls, lab in series:
        v = np.sort(RES * j[col].values)
        a.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls, lw=2, label=f'{lab} (median {np.median(v):.2f} m)')
    a.axvline(1.1, color=ink, lw=0.8, ls=':')
    a.text(1.04, 0.97, 'matching noise\nfloor, 1.1 m', fontsize=8, color=ink, va='top', ha='right')
    a.set(xlim=(0, 6), ylim=(0, 1), xlabel='Per-scene median tile residual (m)', ylabel='Cumulative share of scenes')
    a.legend(frameon=False, fontsize=8, loc='lower right')
    x, y = RES * j.med_T.values, RES * j.med_shift_px.values
    b.plot([0, 8], [0, 8], color=ink, lw=0.8)
    b.scatter(x, y, s=14, color=blue, alpha=0.55, edgecolor='white', linewidth=0.4)
    b.set(xlim=(0, 8), ylim=(0, 8), aspect='equal', xlabel='Delivered RPC, after one shift (m)',
          ylabel='Tilt removed from metadata, after one shift (m)')
    b.text(5.2, 5.6, 'no change', fontsize=8, color=ink, rotation=45, ha='center', va='bottom')
    for ax, t in ((a, 'a'), (b, 'b')):
        ax.grid(color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(f'({t})', loc='left', fontsize=10)
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    ic.save_fig(fig, outdir, 'island_rpc_residuals', 200)
    n_out = int(((x > 8) | (y > 8)).sum())
    caption = (f'Scene-to-scene misalignment of PlanetScope scenes over Barro Colorado Island with the delivered rational '
               f'polynomial coefficients (RPC) and with the tilt of the RPC removed from metadata alone, for {len(j)} scenes '
               f'at least 50 % clear over the island acquired from 2020 to 2026. The plotted quantity is the per-scene median '
               f'length of the displacement vectors of 192 m image tiles (red and near-infrared bands) relative to one master '
               f'scene, after subtracting the stated per-scene fit. (a) Cumulative distribution over scenes for the delivered '
               f'RPC, measured on the orthorectified product (orange), and for the RPC whose line of sight was replaced by the '
               f'reported one before orthorectifying the basic scene (blue), after one shift per scene (solid) and after an '
               f'affine function of map position per scene (dashed); the dotted line is the matching noise floor estimated '
               f'from the disagreement of the two bands. (b) Each scene after one shift, delivered RPC against tilt removed '
               f'(points; black line, equality; scenes outside the axes: {n_out}).')
    ic.write_caption(outdir, 'island_rpc_residuals', caption, made_by='figures` of `scripts/island_rpc_ortho.py', notes=
                     ['Delivered-RPC residuals: med_T, med_A of results/island_coreg/scene_models.csv (band both).',
                      'Tilt-removed residuals: med_shift_px, med_fit_px of results/island_rpc/measure.csv.',
                      f'{(y < x).mean():.0%} of scenes lie below the line.'])
    click.echo(caption)


if __name__ == '__main__':
    cli()
