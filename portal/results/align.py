"""Register a Planet scene to the drone mosaic the viewer shows under it.

The apply run's coregistration (scene_summary.csv) leaves about a third of
the scenes in raw Planet geometry, tens of meters off, and is a few meters
off on some partly cloudy scenes it did accept. The viewer's image layers
are therefore registered here, on the viewer grid: the offset is the peak
of the masked normalized cross-correlation (Padfield 2012) between the
band-passed Planet brightness and the band-passed drone brightness, over
clear pixels only.
"""
from functools import lru_cache

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import binary_erosion, gaussian_filter, shift as nd_shift
from skimage.registration import phase_cross_correlation

MIN_NCC = 0.25         # correlation after the shift below which it is not trusted
MAX_OFFSET_M = 100.0   # the coregistration log's largest shift is 70 m; a larger
SURE_NCC = 0.5         # offset is believed only with a correlation this high
MIN_USABLE = 0.05      # fraction of the grid that must be clear


@lru_cache(maxsize=4)
def drone_gray(path, bounds, width, height):
    """Mean of the RGB bands of a drone COG, block-averaged onto the grid."""
    with rasterio.open(path) as src:
        win = from_bounds(*bounds, transform=src.transform)
        arr = src.read([1, 2, 3], window=win, out_shape=(3, height, width),
                       boundless=True, resampling=Resampling.average)
    return arr.astype(np.float32).mean(axis=0)


def _bandpass(gray, mask):
    """Detail between about 3 and 20 pixels: crowns and gaps, without the
    illumination gradient. Masked pixels take the mean so they add no edges."""
    g = np.where(mask, gray, gray[mask].mean())
    return gaussian_filter(g, 3) - gaussian_filter(g, 20)


def _ncc(a, b, mask):
    a, b = a[mask], b[mask]
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def estimate_offset(planet_rgba, clear, drone, res):
    """The (east, north) meters by which the Planet image must move to lie on
    the drone image, with the evidence for it.

    planet_rgba: (H, W, 4) uint8 render; clear: (H, W) bool; drone: (H, W)."""
    gray = planet_rgba[..., :3].astype(np.float32).mean(axis=-1)
    mask = clear & (planet_rgba[..., 3] > 0) & (drone > 0)
    inner = binary_erosion(mask, iterations=6)
    out = {'dx': 0.0, 'dy': 0.0, 'ncc0': 0.0, 'ncc': 0.0,
           'usable': float(inner.mean()), 'ok': False}
    if out['usable'] < MIN_USABLE:
        return out
    ref, mov = _bandpass(drone, mask), _bandpass(gray, mask)
    sh = phase_cross_correlation(ref, mov, reference_mask=inner,
                                 moving_mask=inner, overlap_ratio=0.3)
    sh = np.asarray(sh[0] if isinstance(sh, tuple) else sh, dtype=float)
    moved = nd_shift(mov, sh, order=0, cval=0.0)
    both = inner & (nd_shift(inner.astype(np.uint8), sh, order=0) > 0)
    out.update(dx=float(sh[1] * res), dy=float(-sh[0] * res),
               ncc0=_ncc(ref, mov, inner),
               ncc=_ncc(ref, moved, both) if both.any() else 0.0)
    near = np.hypot(out['dx'], out['dy']) <= MAX_OFFSET_M
    out['ok'] = bool(out['ncc'] >= (MIN_NCC if near else SURE_NCC)
                     and out['ncc'] >= out['ncc0'])
    return out
