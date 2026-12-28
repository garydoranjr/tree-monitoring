#!/usr/bin/env python
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must precede torch import
import glob
import json
import random
import warnings
import wandb
import click
import rasterio
from tqdm import tqdm
from PIL import Image
import numpy as np
from scipy import ndimage
import albumentations as A
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision.ops import masks_to_boxes
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn_v2,
    MaskRCNN_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNN, MaskRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator, RegionProposalNetwork
from torchvision.models.detection.roi_heads import RoIHeads
import torchmetrics
from torchmetrics.detection import MeanAveragePrecision

from util import load_config, offset_sd, select_device


def _split_window(h, w, split, size):
    if h < size:
        raise ValueError(f"Height must be at least {size}, got {h}")
    if w < 2 * size:
        raise ValueError(f"Width must be at least {2*size}, got {w}")
    if split not in ("left", "right"):
        raise ValueError('split must be either "left" or "right"')

    center_row = h // 2
    row_start = center_row - size // 2
    row_end = row_start + size
    if row_start < 0:
        row_start = 0
        row_end = size
    if row_end > h:
        row_end = h
        row_start = h - size

    center_col = w // 2
    if split == "left":
        col_end = center_col
        col_start = col_end - size
    else:
        col_start = center_col
        col_end = col_start + size

    if col_start < 0 or col_end > w:
        raise ValueError("Computed window exceeds image bounds")

    return row_start, row_end, col_start, col_end


def get_split(img, mask, split, size, *extra):
    img = np.asarray(img)
    mask = np.asarray(mask)

    if img.ndim < 2 or mask.ndim < 2:
        raise ValueError("img and mask must have at least 2 dimensions")
    if img.shape[:2] != mask.shape[:2]:
        raise ValueError("img and mask must match in their first two dimensions")
    extra = [np.asarray(a) for a in extra]
    for a in extra:
        if a.shape[:2] != img.shape[:2]:
            raise ValueError("extra arrays must match img in first two dims")

    # 'whole' consumes the tile as-is (used for already-tile-sized chips such
    # as the AVA plot, which have no valid left/right validation region).
    if split == 'whole':
        if not extra:
            return img, mask
        return (img, mask, *extra)

    h, w = img.shape[:2]
    row_start, row_end, col_start, col_end = _split_window(h, w, split, size)

    img_crop = img[row_start:row_end, col_start:col_end, ...]
    mask_crop = mask[row_start:row_end, col_start:col_end, ...]
    if not extra:
        return img_crop, mask_crop
    extra_crops = [a[row_start:row_end, col_start:col_end, ...] for a in extra]
    return (img_crop, mask_crop, *extra_crops)


def as_splits(split):
    """Normalize a split spec to a tuple of window names: 'left' -> ('left',),
    ('left', 'right') -> ('left', 'right')."""
    return (split,) if isinstance(split, str) else tuple(split)


def read_fold_chips(folds_csv, fold):
    """Train/test chip basenames for one fold of a make_temporal_folds.py
    CSV. fold='all' trains on every chip and returns an empty test list."""
    import pandas as pd
    df = pd.read_csv(folds_csv)
    if fold == 'all':
        return sorted(df['chip']), []
    k = int(fold)
    if k not in set(df['fold']):
        raise ValueError(
            f"fold {k} not in {folds_csv} (folds: {sorted(set(df['fold']))})"
        )
    return (sorted(df.loc[df['fold'] != k, 'chip']),
            sorted(df.loc[df['fold'] == k, 'chip']))


def list_chips(img_dir, chip_names=None):
    """Sorted (mask_file, img_file) pairs in img_dir, optionally restricted
    to the chips whose .tif basename is in `chip_names`."""
    mask_files = sorted(glob.glob(os.path.join(img_dir, "*.mask.png")))
    img_files = [mf.replace('.mask.png', '.tif') for mf in mask_files]
    pairs = list(zip(mask_files, img_files))
    if chip_names is None:
        return pairs
    wanted = set(chip_names)
    pairs = [(m, i) for m, i in pairs if os.path.basename(i) in wanted]
    missing = wanted - {os.path.basename(i) for _, i in pairs}
    if missing:
        raise ValueError(
            f"{len(missing)} chip(s) not found in {img_dir}, "
            f"e.g. {sorted(missing)[:3]}"
        )
    return pairs


# Channel "kind" -> source band index in a 4-band tif read as (H, W, 4),
# whose band order is (Blue, Green, Red, NIR) per apply_drone_labels_coreg.py.
_KIND_SOURCE_IDX = {'blue': 0, 'green': 1, 'red': 2, 'ir': 3}

# Per-kind ImageNet-style normalization (mean, std). The color kinds use the
# standard torchvision stats; 'ir' reuses the red-channel stats. 'ndvi' is
# normalized with dataset-derived stats computed at training time, so it is
# absent here.
_KIND_NORM = {
    'red': (0.485, 0.229),
    'green': (0.456, 0.224),
    'blue': (0.406, 0.225),
    'ir': (0.485, 0.229),
}


def resolve_channels(fourth_band, replace):
    """Resolve the (--fourth-band, --replace) flags into an ordered list of
    per-channel "kinds" describing the model input, built from the 4-band tif.

    The three color positions are in true RGB order so the input aligns with
    the pretrained conv1. With ``replace == 'none'`` the fourth band (NIR or
    NDVI) is appended as a real 4th channel; otherwise it substitutes the
    named color channel and the input stays 3-channel.
    """
    if fourth_band == 'none':
        if replace != 'none':
            raise ValueError(
                "--replace requires --fourth-band to be 'ir' or 'ndvi'; there "
                "is nothing to substitute when --fourth-band is 'none'."
            )
        return ['red', 'green', 'blue']
    fourth_kind = 'ir' if fourth_band == 'ir' else 'ndvi'
    kinds = ['red', 'green', 'blue']
    if replace == 'none':
        kinds.append(fourth_kind)
    else:
        kinds[{'r': 0, 'g': 1, 'b': 2}[replace]] = fourth_kind
    return kinds


def _compute_ndvi(arr):
    """NDVI = (NIR - Red) / (NIR + Red) from a (H, W, 4) (B, G, R, NIR) array,
    with a zero-denominator guard. Returns raw values in [-1, 1]."""
    red = arr[..., _KIND_SOURCE_IDX['red']]
    nir = arr[..., _KIND_SOURCE_IDX['ir']]
    denom = nir + red
    denom = np.where(denom == 0, 1e-9, denom)
    return (nir - red) / denom


def load_stretch(path):
    """The fixed input stretch written by derive_planet_fixed_stretch.py, as a
    plain dict {'scale', 'lo', 'hi'} (lo/hi per Blue, Green, Red, NIR band)
    suitable for a checkpoint's params; None when `path` is None."""
    if path is None:
        return None
    cfg = load_config(path)
    return {'scale': float(cfg['scale']), 'lo': [float(v) for v in cfg['lo']],
            'hi': [float(v) for v in cfg['hi']], 'source': str(path)}


def build_input_channels(arr, channel_kinds, stretch=None):
    """Assemble the (H, W, C) model-input array from a (H, W, 4) (Blue, Green,
    Red, NIR) float array per `channel_kinds`. The NDVI channel is left raw in
    [-1, 1] (it is normalized downstream with dataset stats). Color/IR
    channels are stretched to [0, 1]:

    - `stretch=None` (default): per image and band, from the 0th to the 99.9th
      percentile. Chips contain nodata (0) pixels, so in practice each band is
      divided by its own 99.9th percentile.
    - `stretch` a dict from `load_stretch`: one fixed stretch for every image,
      (value * scale - lo) / (hi - lo) per band, for calibrated reflectance
      chips (uint16 reflectance x 10^4). Nodata pixels stay 0.

    Shared by the training dataset and the deploy scripts so the input recipe
    stays in sync."""
    ndvi = _compute_ndvi(arr) if 'ndvi' in channel_kinds else None
    nodata = (arr == 0).all(axis=-1) if stretch is not None else None
    channels = []
    for kind in channel_kinds:
        if kind == 'ndvi':
            channels.append(ndvi)
            continue
        i = _KIND_SOURCE_IDX[kind]
        band = arr[..., i]
        if stretch is None:
            p_low, p_high = np.percentile(band, (0, 99.9))
            band = np.clip((band - p_low) / (p_high - p_low + 1e-8), 0, 1)
        else:
            lo, hi = stretch['lo'][i], stretch['hi'][i]
            band = np.clip((band * stretch['scale'] - lo) / (hi - lo), 0, 1)
            band[nodata] = 0
        channels.append(band)
    return np.stack(channels, axis=-1).astype(np.float32)


def compute_ndvi_stats(img_files, split, size):
    """Mean/std of raw NDVI over the train-split crop(s) of every chip, used
    to normalize the NDVI channel. `split` is one window name or a tuple of
    them. Single pass; returns (mean, std)."""
    total = 0.0
    total_sq = 0.0
    count = 0
    for path in img_files:
        with rasterio.open(path) as src:
            data = src.read()
        arr = data.transpose(1, 2, 0).astype(np.float32)
        ndvi = _compute_ndvi(arr)
        h, w = ndvi.shape[:2]
        for sp in as_splits(split):
            r0, r1, c0, c1 = _split_window(h, w, sp, size)
            crop = ndvi[r0:r1, c0:c1]
            total += float(crop.sum())
            total_sq += float(np.square(crop).sum())
            count += crop.size
    if count == 0:
        raise ValueError("No chips found to compute NDVI statistics")
    mean = total / count
    var = max(total_sq / count - mean * mean, 1e-12)
    return mean, float(np.sqrt(var))


def binary_mask_to_instances(bin_mask, min_instance_size=4):
    """Convert a 2D binary mask to a (N, H, W) uint8 stack of per-instance
    masks. Drops instances smaller than min_instance_size pixels and any
    instance that touches the crop border."""
    h, w = bin_mask.shape
    labeled, n = ndimage.label(bin_mask, structure=np.ones((3, 3), dtype=np.uint8))
    instances = []
    for i in range(1, n + 1):
        inst = labeled == i
        if inst.sum() <= min_instance_size:
            continue
        rows = np.any(inst, axis=1)
        cols = np.any(inst, axis=0)
        if rows[0] or rows[-1] or cols[0] or cols[-1]:
            continue
        instances.append(inst.astype(np.uint8))
    if not instances:
        return np.zeros((0, h, w), dtype=np.uint8)
    return np.stack(instances, axis=0)


_BG_RING = 4  # pixels of surround used to measure a crown's local background


def _local_background(img, crown_mask, box, exclude=None):
    """Per-channel median of the ring of pixels just outside a crown's
    bounding box, i.e. the local background level the crown sits against.
    `exclude` optionally masks out further pixels (other crowns at the paste
    site). Returns None when the ring is empty, e.g. for a crown flush against
    the chip edge."""
    r0, r1, c0, c1 = box
    h, w = crown_mask.shape[:2]
    rr0, rr1 = max(r0 - _BG_RING, 0), min(r1 + _BG_RING + 1, h)
    cc0, cc1 = max(c0 - _BG_RING, 0), min(c1 + _BG_RING + 1, w)
    ring = np.ones((rr1 - rr0, cc1 - cc0), dtype=bool)
    ring[r0 - rr0:r1 + 1 - rr0, c0 - cc0:c1 + 1 - cc0] = False
    ring &= crown_mask[rr0:rr1, cc0:cc1] == 0
    if exclude is not None:
        ring &= exclude[rr0:rr1, cc0:cc1] == 0
    if not ring.any():
        return None
    return np.median(img[rr0:rr1, cc0:cc1][ring], axis=0).astype(np.float32)


def build_instance_bank(dir_splits, size, channel_kinds, min_instance_size,
                        use_ocm_masks=False, stretch=None):
    """Extract every ground-truth crown into a tight-cropped donor patch for
    copy-paste augmentation. `dir_splits` is a sequence of (img_dir, split)
    or (img_dir, split, chip_names) tuples, where split may be a tuple of
    windows and chip_names restricts the chips used; each is read with the
    same recipe the training dataset uses, so the donor pixels match the
    model input exactly.

    Only ever pass the *training* split ('left', or 'whole' for whole-image
    chip dirs): donors taken from the 'right' crop would leak validation
    pixels into training. Returns a list of
    {'image': (h, w, C) float32, 'mask': (h, w) uint8, 'bg': (C,) float32}
    dicts, where 'bg' is the local background level just outside the crown --
    see `_paste_instances` for why it is needed."""
    bank = []
    for img_dir, split, *rest in dir_splits:
        chip_names = rest[0] if rest else None
        crops = [
            (mask_file, img_file, sp)
            for mask_file, img_file in list_chips(img_dir, chip_names)
            for sp in as_splits(split)
        ]
        for mask_file, img_file, split in crops:
            with rasterio.open(img_file) as src:
                data = src.read()
            arr = data.transpose(1, 2, 0).astype(np.float32)
            img = build_input_channels(arr, channel_kinds, stretch)
            mask = (np.array(Image.open(mask_file)) == 255).astype(np.uint8)
            if use_ocm_masks:
                clear = _load_clear_mask(img_file, mask.shape)
                img_crop, mask_crop, clear_crop = get_split(
                    img, mask, split, size, clear,
                )
            else:
                img_crop, mask_crop = get_split(img, mask, split, size)
                clear_crop = None
            inst_masks = binary_mask_to_instances(
                mask_crop, min_instance_size=min_instance_size,
            )
            # All crowns are kept out of the background ring, so a neighbor
            # cannot inflate a donor's measured background level.
            union = inst_masks.sum(axis=0) if inst_masks.shape[0] else None
            for inst in inst_masks:
                rows = np.any(inst, axis=1)
                cols = np.any(inst, axis=0)
                r0, r1 = np.where(rows)[0][[0, -1]]
                c0, c1 = np.where(cols)[0][[0, -1]]
                # A 1-px-wide donor yields a degenerate box that gets dropped
                # downstream, so it would only ever corrupt the host image.
                if r1 - r0 < 1 or c1 - c0 < 1:
                    continue
                inst_patch = inst[r0:r1 + 1, c0:c1 + 1]
                # Cloud texture must never enter the bank as a crown.
                if clear_crop is not None:
                    if not clear_crop[r0:r1 + 1, c0:c1 + 1][inst_patch > 0].all():
                        continue
                bg = _local_background(img_crop, union, (r0, r1, c0, c1))
                if bg is None:
                    continue
                bank.append({
                    'image': img_crop[r0:r1 + 1, c0:c1 + 1].copy(),
                    'mask': inst_patch.copy(),
                    'bg': bg,
                })
    n_bytes = sum(d['image'].nbytes + d['mask'].nbytes for d in bank)
    print(
        f"Built copy-paste instance bank: {len(bank)} crowns from "
        f"{len(dir_splits)} dir(s), {n_bytes / 1e6:.1f} MB"
    )
    return bank


def _paste_instances(overlay, img, inst_masks, bank, n_paste, rng,
                     clear_crop=None, attempts=20):
    """Paste `n_paste` donor crowns from `bank` at random locations in `img`,
    returning the composited image and the updated (N, H, W) instance masks.

    Placement is delegated to albumentations' OverlayElements, which stamps
    each donor at a uniformly random offset and labels the footprint with the
    given `mask_id`. Instances are tracked as an id map rather than a binary
    mask so a paste landing against an existing crown stays a separate
    instance instead of merging with it under connected components.

    A placement is rejected (and retried) when it would occlude any existing
    crown, when the pasted crown would touch the crop border -- the border
    invariant `binary_mask_to_instances` enforces -- or when it would land on
    cloudy pixels.

    Pasted pixels are then shifted so the donor's own local background level
    matches the host's at the paste site. This is essential, not cosmetic: the
    percentile stretch in `build_input_channels` is per-image, so chip mean
    brightness ranges ~0.34-0.93 across the dataset while a crown is only
    ~0.01-0.07 brighter than its own surroundings. Pasting raw values would
    drop crowns up to 0.56 below their new surroundings, inverting the very
    local contrast that identifies a crown and teaching the model that a crown
    is a dark blob. Matching backgrounds preserves that contrast instead.
    """
    h, w = img.shape[:2]
    ids = np.zeros((h, w), dtype=np.int32)
    for i, inst in enumerate(inst_masks):
        ids[inst > 0] = i + 1
    counts = {i + 1: int((ids == i + 1).sum()) for i in range(len(inst_masks))}
    next_id = len(inst_masks) + 1
    # Keep adjusted pixels inside the range the model already sees for this
    # chip, without needing to know which channel is NDVI and which is color.
    ch_lo = img.reshape(-1, img.shape[2]).min(axis=0)
    ch_hi = img.reshape(-1, img.shape[2]).max(axis=0)

    for _ in range(n_paste):
        donor = bank[rng.integers(len(bank))]
        patch = donor['image']
        patch_mask = donor['mask']
        # Nadir imagery has no canonical orientation, and OverlayElements
        # leaves per-donor content augmentation to the caller.
        k = int(rng.integers(4))
        patch = np.rot90(patch, k)
        patch_mask = np.rot90(patch_mask, k)
        if rng.random() < 0.5:
            patch = np.fliplr(patch)
            patch_mask = np.fliplr(patch_mask)
        patch = np.ascontiguousarray(patch)
        patch_mask = np.ascontiguousarray(patch_mask)
        if patch.shape[0] > h or patch.shape[1] > w:
            continue

        for _ in range(attempts):
            # OverlayElements writes the mask_id through a view of the mask it
            # is handed, so it must get a copy: otherwise a *rejected* attempt
            # would still have overwritten the id map in place.
            out = overlay(
                image=img, mask=ids.copy(),
                overlay_metadata=[{
                    'image': patch, 'mask': patch_mask, 'mask_id': next_id,
                }],
            )
            cand_img, cand_ids = out['image'], out['mask']
            foot = (cand_ids == next_id)
            if any(int((cand_ids == i).sum()) != c for i, c in counts.items()):
                continue
            if foot[0].any() or foot[-1].any() or foot[:, 0].any() \
                    or foot[:, -1].any():
                continue
            if clear_crop is not None and not clear_crop[foot].all():
                continue
            fr = np.where(foot.any(axis=1))[0]
            fc = np.where(foot.any(axis=0))[0]
            host_bg = _local_background(
                img, foot, (fr[0], fr[-1], fc[0], fc[-1]), exclude=ids,
            )
            if host_bg is None:
                continue
            cand_img[foot] = np.clip(
                cand_img[foot] + (host_bg - donor['bg']), ch_lo, ch_hi,
            )
            img, ids = cand_img, cand_ids
            counts[next_id] = int(foot.sum())
            next_id += 1
            break

    if not counts:
        return img, np.zeros((0, h, w), dtype=np.uint8)
    out_masks = np.stack(
        [(ids == i).astype(np.uint8) for i in sorted(counts)], axis=0,
    )
    return img, out_masks


def _greedy_match(iou, pred_scores, iou_thresh=0.5):
    """Greedy TP/FP/FN labeling given a (P, G) IoU matrix and predicted
    confidence scores. Inputs are NumPy; the loop is small (P*G entries)
    so CPU is fine even when the IoU itself was built on GPU."""
    P, G = iou.shape
    pred_labels = ['FP'] * P
    gt_labels = ['FN'] * G
    pred_to_gt = [-1] * P
    if P and G:
        order = np.argsort(-pred_scores)
        gt_used = np.zeros(G, dtype=bool)
        for pi in order:
            if gt_used.all():
                break
            avail = np.where(~gt_used)[0]
            best_local = int(np.argmax(iou[pi, avail]))
            gi = int(avail[best_local])
            if iou[pi, gi] >= iou_thresh:
                gt_used[gi] = True
                pred_labels[pi] = 'TP'
                gt_labels[gi] = 'TP'
                pred_to_gt[pi] = gi
    return {
        'pred_labels': pred_labels,
        'gt_labels': gt_labels,
        'pred_to_gt': pred_to_gt,
        'iou': iou,
    }


def iou_matrix_torch(pred_masks, gt_masks):
    """Compute the (P, G) instance-mask IoU matrix on whatever device the
    inputs live on. Inputs are (P, H, W) and (G, H, W) tensors (bool or
    numeric). Returns a (P, G) float32 tensor on the same device.

    Casting to float32 lets the matmul go through BLAS/cuBLAS; integer
    matmul has no fast path in either NumPy or torch."""
    P = pred_masks.shape[0]
    G = gt_masks.shape[0]
    device = pred_masks.device
    if P == 0 or G == 0:
        return torch.zeros((P, G), dtype=torch.float32, device=device)
    p_flat = pred_masks.reshape(P, -1).to(torch.float32)
    g_flat = gt_masks.reshape(G, -1).to(torch.float32)
    inter = p_flat @ g_flat.t()
    p_area = p_flat.sum(dim=1, keepdim=True)
    g_area = g_flat.sum(dim=1, keepdim=True).t()
    union = p_area + g_area - inter
    iou = torch.where(union > 0, inter / union.clamp(min=1.0),
                      torch.zeros_like(inter))
    return iou


def classify_instances_torch(gt_masks, pred_masks, pred_scores,
                             iou_thresh=0.5):
    """Torch-tensor entry point used by the training-loop evaluator.

    `gt_masks` and `pred_masks` are (G, H, W) and (P, H, W) tensors on
    the model's device; `pred_scores` is a (P,) tensor. Only the small
    (P, G) IoU matrix and (P,) scores cross the GPU->CPU boundary."""
    iou_t = iou_matrix_torch(pred_masks, gt_masks)
    iou = iou_t.detach().cpu().numpy().astype(np.float32)
    scores = pred_scores.detach().cpu().numpy()
    return _greedy_match(iou, scores, iou_thresh=iou_thresh)


def classify_instances(gt_masks, pred_masks, pred_scores, iou_thresh=0.5):
    """Greedy IoU matching between predicted and GT instance masks.

    NumPy entry point used by the interactive viewer. Returns per-instance
    TP/FP/FN labels plus the raw IoU matrix. The UI filter hook for
    TP/FP/FN lives off of this dict."""
    P = pred_masks.shape[0]
    G = gt_masks.shape[0]
    iou = np.zeros((P, G), dtype=np.float32)
    if P and G:
        p_flat = pred_masks.reshape(P, -1).astype(np.float32)
        g_flat = gt_masks.reshape(G, -1).astype(np.float32)
        inter = p_flat @ g_flat.T
        p_area = p_flat.sum(axis=1)[:, None]
        g_area = g_flat.sum(axis=1)[None, :]
        union = p_area + g_area - inter
        with np.errstate(divide='ignore', invalid='ignore'):
            iou = np.where(union > 0, inter / union, 0.0).astype(np.float32)
    return _greedy_match(iou, pred_scores, iou_thresh=iou_thresh)


_warned_missing_ocm = False


def _load_clear_mask(img_path, expected_shape):
    """Load the OCM sidecar `{stem}.ocm.png` and return a bool clear-mask of
    `expected_shape` (H, W). The sidecar is RGBA with alpha=150 over cloudy
    pixels and alpha=0 elsewhere, so `clear = (alpha == 0)`. Missing files
    fall back to all-clear with a one-shot warning."""
    global _warned_missing_ocm
    ocm_path = os.path.splitext(img_path)[0] + '.ocm.png'
    if not os.path.exists(ocm_path):
        if not _warned_missing_ocm:
            warnings.warn(
                f"OCM sidecar not found (e.g. {ocm_path}); treating affected "
                "samples as fully clear. This warning is shown once.",
                stacklevel=2,
            )
            _warned_missing_ocm = True
        return np.ones(expected_shape, dtype=bool)
    arr = np.array(Image.open(ocm_path).convert('RGBA'))
    alpha = arr[..., 3]
    if alpha.shape != expected_shape:
        raise ValueError(
            f"OCM sidecar {ocm_path} shape {alpha.shape} does not match "
            f"image shape {expected_shape}"
        )
    return (alpha == 0)


class OffsetJitter:
    """raw_transform for training on calibrated chips: add k * sd to every
    band, with one k ~ N(0, scale) per sample shared by the bands (haze-like,
    as in radiometric_sensitivity.py). `sd` is the across-scene SD of the
    fitted Planet-MODIS offsets in reflectance and `unit` the chip value of
    reflectance 1 (10^4). Valid pixels stay at least 1 so they never turn
    into nodata."""

    def __init__(self, sd, scale, unit):
        self.offset = np.asarray(sd) * unit
        self.scale = scale
        # Drawn from NumPy's global state so that --seed also fixes it.
        self.rng = np.random.default_rng(np.random.randint(2**31))

    def __call__(self, arr, path):
        valid = (arr > 0).all(axis=-1)
        out = arr.copy()
        k = self.rng.normal(0.0, self.scale)
        out[valid] = np.maximum(out[valid] + k * self.offset, 1)
        return out


class PlanetMaskRCNNDataset(Dataset):

    def __init__(self, img_dir, split, size=512, color_jitter=False,
                 min_instance_size=4, use_ocm_masks=False,
                 channel_kinds=('red', 'green', 'blue'), instance_bank=None,
                 copy_paste_count=0, copy_paste_prob=0.0, chip_names=None,
                 stretch=None, raw_transform=None):
        self.channel_kinds = list(channel_kinds)
        self.stretch = stretch
        # Optional f(arr, img_path) -> arr on the raw (H, W, 4) float chip
        # before the stretch, e.g. radiometric perturbations at test time.
        self.raw_transform = raw_transform
        # All chips are uint16 GeoTIFFs with band order (Blue, Green, Red, NIR)
        # produced by apply_drone_labels_coreg.py; the model input channels are
        # assembled from them per `channel_kinds`. `chip_names` (tif
        # basenames) restricts the chips, e.g. to one temporal fold.
        pairs = list_chips(img_dir, chip_names)
        self.mask_files = [m for m, _ in pairs]
        self.img_files = [i for _, i in pairs]
        self.split = split
        # One sample per (chip, window). With a single window, sample i is
        # chip i, which compare_maskrcnn_runs.py relies on for its Subset.
        self.items = [
            (i, sp) for i in range(len(self.img_files))
            for sp in as_splits(split)
        ]
        self.size = size
        self.min_instance_size = min_instance_size
        self.use_ocm_masks = use_ocm_masks
        self.jitter = (
            T.ColorJitter(brightness=0.2, contrast=0.2) if color_jitter else None
        )
        self.instance_bank = instance_bank
        self.copy_paste_count = copy_paste_count
        self.copy_paste_prob = copy_paste_prob
        self.copy_paste = bool(instance_bank) and copy_paste_count > 0
        self.overlay = A.OverlayElements(p=1.0) if self.copy_paste else None
        # Drawn from NumPy's global state so that --seed also fixes it.
        self.rng = np.random.default_rng(np.random.randint(2**31))

    def __len__(self):
        return len(self.items)

    def _empty_target(self, idx, clear_crop):
        target = {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": torch.zeros((0, self.size, self.size), dtype=torch.uint8),
            "image_id": torch.tensor([idx]),
            "area": torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.zeros((0,), dtype=torch.int64),
        }
        if self.use_ocm_masks:
            target["clear_mask"] = torch.from_numpy(
                clear_crop.astype(np.uint8)
            )
        return target

    def _jitter_one(self, ch):
        """Jitter a single [0,1] channel by replicating it to 3 channels,
        applying ColorJitter, and taking the first channel back (ColorJitter
        only accepts 3-channel images)."""
        g = (ch * 255).astype(np.uint8)
        g3 = np.stack([g, g, g], axis=-1)
        out = np.array(self.jitter(Image.fromarray(g3)))[..., 0]
        return out.astype(np.float32) / 255.0

    def _apply_jitter(self, img_crop):
        """ColorJitter the stretched ([0,1]) channels. The three color/IR
        channels are jittered jointly as an RGB image when none of the first
        three is NDVI; otherwise each stretched channel is jittered on its
        own. An appended IR channel (position 3) is jittered as a single
        channel. The raw NDVI channel is left untouched (it is outside the
        uint8 ColorJitter domain)."""
        img_crop = img_crop.copy()
        kinds = self.channel_kinds
        if 'ndvi' not in kinds[:3]:
            rgb = (img_crop[..., :3] * 255).astype(np.uint8)
            img_crop[..., :3] = (
                np.array(self.jitter(Image.fromarray(rgb))).astype(np.float32)
                / 255.0
            )
        else:
            for i in range(3):
                if kinds[i] != 'ndvi':
                    img_crop[..., i] = self._jitter_one(img_crop[..., i])
        if len(kinds) == 4 and kinds[3] != 'ndvi':
            img_crop[..., 3] = self._jitter_one(img_crop[..., 3])
        return img_crop

    def __getitem__(self, idx):
        # Read the 4-band tif (Blue, Green, Red, NIR) and assemble the model
        # input channels per self.channel_kinds. Color/IR channels are
        # stretched to [0, 1] (per image, or with self.stretch's fixed lo/hi);
        # the NDVI channel is left raw in [-1, 1] (normalized later with
        # dataset stats).
        file_idx, split = self.items[idx]
        with rasterio.open(self.img_files[file_idx]) as src:
            data = src.read()  # (4, H, W) uint16
        arr = data.transpose(1, 2, 0).astype(np.float32)
        if self.raw_transform is not None:
            arr = self.raw_transform(arr, self.img_files[file_idx])
        img = build_input_channels(arr, self.channel_kinds, self.stretch)  # (H, W, C)
        mask = np.array(Image.open(self.mask_files[file_idx]))
        mask = (mask == 255).astype(np.uint8)

        if self.use_ocm_masks:
            clear = _load_clear_mask(self.img_files[file_idx], mask.shape)
            img_crop, mask_crop, clear_crop = get_split(
                img, mask, split, self.size, clear,
            )
        else:
            img_crop, mask_crop = get_split(img, mask, split, self.size)
            clear_crop = None

        inst_masks = binary_mask_to_instances(
            mask_crop, min_instance_size=self.min_instance_size,
        )

        # Paste before jittering so host and pasted pixels are jittered
        # together, rather than leaving the seams independently identifiable.
        if self.copy_paste and self.rng.random() < self.copy_paste_prob:
            img_crop, inst_masks = _paste_instances(
                self.overlay, img_crop, inst_masks, self.instance_bank,
                int(self.rng.integers(1, self.copy_paste_count + 1)),
                self.rng, clear_crop=clear_crop,
            )

        if self.jitter is not None:
            img_crop = self._apply_jitter(img_crop)
        img_tensor = torch.from_numpy(
            img_crop.transpose(2, 0, 1).copy()
        ).float()  # (C, H, W) float32

        if inst_masks.shape[0] == 0:
            return img_tensor, self._empty_target(idx, clear_crop)

        masks_t = torch.from_numpy(inst_masks)  # (N, H, W) uint8
        boxes = masks_to_boxes(masks_t)         # (N, 4) float, inclusive xmax/ymax
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        masks_t = masks_t[keep]
        boxes = boxes[keep]
        if masks_t.shape[0] == 0:
            return img_tensor, self._empty_target(idx, clear_crop)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        labels = torch.ones((masks_t.shape[0],), dtype=torch.int64)
        target = {
            "boxes": boxes.to(torch.float32),
            "labels": labels,
            "masks": masks_t,
            "image_id": torch.tensor([idx]),
            "area": areas.to(torch.float32),
            "iscrowd": torch.zeros((masks_t.shape[0],), dtype=torch.int64),
        }
        if self.use_ocm_masks:
            target["clear_mask"] = torch.from_numpy(
                clear_crop.astype(np.uint8)
            )
        return img_tensor, target


def collate_fn(batch):
    imgs, targets = zip(*batch)
    return list(imgs), list(targets)


def _lookup_clear_at_centers(clear_masks_per_image, boxes_per_image,
                             image_index):
    """Sample the clear-mask at each box's center pixel. `clear_masks_per_image`
    is a list of (H, W) bool tensors aligned with the post-transform image
    coordinates; `boxes_per_image` is an (N, 4) tensor of [x1, y1, x2, y2].
    Out-of-bounds centers (in padding regions) are treated as cloudy
    (returned False) so the corresponding anchors/proposals are ignored."""
    cm = clear_masks_per_image[image_index]
    H, W = cm.shape
    if boxes_per_image.numel() == 0:
        return torch.ones((0,), dtype=torch.bool, device=cm.device)
    cx = ((boxes_per_image[:, 0] + boxes_per_image[:, 2]) * 0.5).long()
    cy = ((boxes_per_image[:, 1] + boxes_per_image[:, 3]) * 0.5).long()
    in_bounds = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    cx = cx.clamp(0, W - 1)
    cy = cy.clamp(0, H - 1)
    sampled = cm[cy, cx]
    return sampled & in_bounds


class OCMRPN(RegionProposalNetwork):
    """RPN that marks anchors centered on cloudy pixels as ignore (label=-1)
    so they're skipped by `BalancedPositiveNegativeSampler` and contribute
    to neither `loss_objectness` nor `loss_rpn_box_reg`. The cloudy mask is
    read from `self._clear_masks`, populated by `OCMMaskRCNN.forward`."""

    def assign_targets_to_anchors(self, anchors, targets):
        labels, matched_gt_boxes = super().assign_targets_to_anchors(
            anchors, targets,
        )
        clear_masks = getattr(self, '_clear_masks', None)
        if clear_masks is None:
            return labels, matched_gt_boxes
        for i, anchors_i in enumerate(anchors):
            keep_clear = _lookup_clear_at_centers(clear_masks, anchors_i, i)
            labels[i] = torch.where(
                keep_clear, labels[i], torch.full_like(labels[i], -1.0),
            )
        return labels, matched_gt_boxes


class OCMRoIHeads(RoIHeads):
    """RoI heads that mark proposals centered on cloudy pixels as ignore
    (label=-1) before subsampling, so they contribute to none of
    `loss_classifier`, `loss_box_reg`, or `loss_mask`."""

    def assign_targets_to_proposals(self, proposals, gt_boxes, gt_labels):
        matched_idxs, labels = super().assign_targets_to_proposals(
            proposals, gt_boxes, gt_labels,
        )
        clear_masks = getattr(self, '_clear_masks', None)
        if clear_masks is None:
            return matched_idxs, labels
        for i, proposals_i in enumerate(proposals):
            keep_clear = _lookup_clear_at_centers(clear_masks, proposals_i, i)
            labels[i] = torch.where(
                keep_clear, labels[i], torch.full_like(labels[i], -1),
            )
        return matched_idxs, labels


class OCMMaskRCNN(MaskRCNN):
    """Mask R-CNN wrapper that pulls per-image `clear_mask` tensors out of
    the targets, resizes them to match the post-transform image size, and
    stashes them on the RPN and RoI heads so anchors/proposals over cloudy
    pixels are ignored in every loss term."""

    def forward(self, images, targets=None):
        clear_masks = None
        if self.training and targets is not None:
            popped = []
            any_present = False
            for t in targets:
                cm = t.pop('clear_mask', None)
                popped.append(cm)
                if cm is not None:
                    any_present = True
            if any_present:
                clear_masks = popped

        if clear_masks is None or not self.training:
            return super().forward(images, targets)

        original_image_sizes = [tuple(img.shape[-2:]) for img in images]
        images_t, targets_t = self.transform(images, targets)

        post_h, post_w = images_t.tensors.shape[-2:]
        cm_resized = []
        for cm, orig_hw, post_hw in zip(
            clear_masks, original_image_sizes, images_t.image_sizes,
        ):
            if cm is None:
                cm_t = torch.ones(
                    orig_hw, dtype=torch.bool, device=images_t.tensors.device,
                )
            else:
                cm_t = cm.to(
                    device=images_t.tensors.device, dtype=torch.bool,
                )
                if cm_t.shape != orig_hw:
                    raise ValueError(
                        f"clear_mask shape {tuple(cm_t.shape)} does not match "
                        f"image shape {orig_hw}"
                    )
            cm_resized_unpadded = F.interpolate(
                cm_t[None, None].float(), size=post_hw, mode='nearest',
            )[0, 0].bool()
            padded = torch.zeros(
                (post_h, post_w), dtype=torch.bool,
                device=images_t.tensors.device,
            )
            ph, pw = post_hw
            padded[:ph, :pw] = cm_resized_unpadded
            cm_resized.append(padded)

        if targets_t is not None:
            for target_idx, target in enumerate(targets_t):
                boxes = target["boxes"]
                degenerate_boxes = boxes[:, 2:] <= boxes[:, :2]
                if degenerate_boxes.any():
                    bb_idx = torch.where(degenerate_boxes.any(dim=1))[0][0]
                    degen_bb = boxes[bb_idx].tolist()
                    raise ValueError(
                        "All bounding boxes should have positive height and "
                        f"width. Found invalid box {degen_bb} for target at "
                        f"index {target_idx}."
                    )

        from collections import OrderedDict
        features = self.backbone(images_t.tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([('0', features)])

        self.rpn._clear_masks = cm_resized
        self.roi_heads._clear_masks = cm_resized
        try:
            proposals, proposal_losses = self.rpn(images_t, features, targets_t)
            detections, detector_losses = self.roi_heads(
                features, proposals, images_t.image_sizes, targets_t,
            )
        finally:
            self.rpn._clear_masks = None
            self.roi_heads._clear_masks = None

        detections = self.transform.postprocess(
            detections, images_t.image_sizes, original_image_sizes,
        )
        losses = {}
        losses.update(detector_losses)
        losses.update(proposal_losses)
        return self.eager_outputs(losses, detections)


def build_model(num_classes=2, nms_thresh=0.3, score_thresh=0.05,
                detections_per_img=300, use_ocm_masks=False,
                image_mean=None, image_std=None, nir_init='zero'):
    if image_mean is None or image_std is None:
        image_mean = [0.485, 0.456, 0.406]
        image_std = [0.229, 0.224, 0.225]
    n_input_channels = len(image_mean)
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = maskrcnn_resnet50_fpn_v2(weights=weights)

    if n_input_channels == 4:
        # Replace the backbone's first conv from 3->4 input channels. Copy the
        # pretrained COCO weights into the RGB channels (the input is in true
        # RGB order, matching the pretrained conv1). The appended 4th channel
        # (NIR or NDVI) is initialized per `nir_init`: 'zero' zero-inits it
        # (the model starts equivalent to the pretrained 3-band model and
        # learns the 4th-band contribution from scratch), while
        # 'red'/'green'/'blue' duplicate that pretrained channel's filter into
        # the new channel to give it a sensible non-zero starting response.
        old_conv = model.backbone.body.conv1
        new_conv = torch.nn.Conv2d(
            4, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        _RGB_IDX = {'red': 0, 'green': 1, 'blue': 2}
        with torch.no_grad():
            new_conv.weight[:, :3, :, :] = old_conv.weight
            if nir_init == 'zero':
                new_conv.weight[:, 3:4, :, :] = 0.0
            else:
                src = _RGB_IDX[nir_init]
                new_conv.weight[:, 3:4, :, :] = old_conv.weight[:, src:src + 1, :, :]
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        model.backbone.body.conv1 = new_conv

    # The detection transform normalizes per channel and needs one value per
    # input band; set both 3- and 4-channel cases from the resolved stats.
    model.transform.image_mean = list(image_mean)
    model.transform.image_std = list(image_std)

    anchor_sizes = ((8,), (16,), (32,), (64,), (128,))
    aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
    anchor_generator = AnchorGenerator(
        sizes=anchor_sizes, aspect_ratios=aspect_ratios,
    )
    model.rpn.anchor_generator = anchor_generator
    num_anchors = anchor_generator.num_anchors_per_location()[0]
    in_channels = model.rpn.head.conv[0][0].in_channels
    from torchvision.models.detection.rpn import RPNHead
    model.rpn.head = RPNHead(in_channels, num_anchors)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, num_classes,
    )

    model.roi_heads.nms_thresh = nms_thresh
    model.roi_heads.score_thresh = score_thresh
    model.roi_heads.detections_per_img = detections_per_img

    if use_ocm_masks:
        model.__class__ = OCMMaskRCNN
        model.rpn.__class__ = OCMRPN
        model.roi_heads.__class__ = OCMRoIHeads
        model.rpn._clear_masks = None
        model.roi_heads._clear_masks = None
    return model


@torch.no_grad()
def filtered_predictions(model, imgs, targets, device, score_thresh=0.5,
                         use_ocm_masks=False):
    """Run the model on a batch and return one dict per image of binarized
    masks (at `score_thresh`), scores, labels and boxes. When
    `use_ocm_masks` is True, predictions whose box centers fall in cloudy
    pixels (per each target's 'clear_mask') are dropped."""
    outputs = model(imgs)

    clear_masks = None
    if use_ocm_masks:
        clear_masks = [
            tgt['clear_mask'].to(device).bool() for tgt in targets
        ]

    preds = []
    for i, out in enumerate(outputs):
        masks = out["masks"]  # (N, 1, H, W) float
        scores = out["scores"]
        labels = out["labels"]
        boxes = out["boxes"]
        if masks.numel() == 0:
            bin_masks = torch.zeros(
                (0, imgs[0].shape[-2], imgs[0].shape[-1]),
                dtype=torch.bool, device=device,
            )
        else:
            bin_masks = (masks[:, 0] >= score_thresh)

        if clear_masks is not None and boxes.shape[0] > 0:
            keep = _lookup_clear_at_centers(clear_masks, boxes, i)
            bin_masks = bin_masks[keep]
            scores = scores[keep]
            labels = labels[keep]
            boxes = boxes[keep]

        preds.append({
            "masks": bin_masks,
            "scores": scores,
            "labels": labels,
            "boxes": boxes,
        })
    return preds


@torch.no_grad()
def evaluate(model, dataloader, device, iou_metric, map_metric,
             score_thresh=0.5, iou_thresh=0.5, use_ocm_masks=False):
    """Compute binary-IoU (union of masks), mask mAP, and event-level
    precision/recall/accuracy on the dataloader. When `use_ocm_masks` is
    True, predictions whose box centers fall in cloudy pixels are dropped
    before metrics are accumulated, and the binary-IoU metric is restricted
    to clear pixels."""
    model.eval()
    iou_metric.reset()
    map_metric.reset()

    tp = 0
    fp = 0
    fn = 0

    for imgs, targets in dataloader:
        imgs = [img.to(device) for img in imgs]
        preds_for_map = filtered_predictions(
            model, imgs, targets, device, score_thresh=score_thresh,
            use_ocm_masks=use_ocm_masks,
        )
        clear_masks = None
        if use_ocm_masks:
            clear_masks = [
                tgt['clear_mask'].to(device).bool() for tgt in targets
            ]

        gts_for_map = []
        for tgt in targets:
            gts_for_map.append({
                "masks": tgt["masks"].to(device).bool(),
                "labels": tgt["labels"].to(device),
                "boxes": tgt["boxes"].to(device),
            })

        for i, (pred, tgt) in enumerate(zip(preds_for_map, gts_for_map)):
            h, w = imgs[0].shape[-2:]
            pred_union = (
                pred["masks"].any(dim=0)
                if pred["masks"].shape[0] > 0
                else torch.zeros((h, w), dtype=torch.bool, device=device)
            )
            gt_union = (
                tgt["masks"].any(dim=0)
                if tgt["masks"].shape[0] > 0
                else torch.zeros((h, w), dtype=torch.bool, device=device)
            )
            if clear_masks is not None:
                cm = clear_masks[i]
                pred_union = pred_union & cm
                gt_union = gt_union & cm
            iou_metric.update(pred_union.int(), gt_union.int())

            cls = classify_instances_torch(
                tgt["masks"], pred["masks"], pred["scores"],
                iou_thresh=iou_thresh,
            )
            tp += cls['pred_labels'].count('TP')
            fp += cls['pred_labels'].count('FP')
            fn += cls['gt_labels'].count('FN')

        map_metric.update(preds_for_map, gts_for_map)

    iou = iou_metric.compute().item()
    map_results = map_metric.compute()

    precision = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    recall = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    accuracy = (
        tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float('nan')
    )
    event_metrics = {
        'precision': precision,
        'recall': recall,
        'accuracy': accuracy,
        'tp': tp,
        'fp': fp,
        'fn': fn,
    }
    return iou, map_results, event_metrics


@click.command()
@click.argument('imagedir')
@click.argument('outputdir')
@click.option('--num-epochs', default=200, type=int)
@click.option('--batch-size', default=4, type=int)
@click.option('--lr', default=1e-4, type=float)
@click.option('--size', default=512, type=int)
@click.option('--min-instance-size', default=4, type=int)
@click.option('--nms-thresh', default=0.3, type=float)
@click.option('--score-thresh', default=0.05, type=float)
@click.option('--detections-per-img', default=300, type=int)
@click.option('--ocm-masks/--no-ocm-masks', 'use_ocm_masks', default=False,
              help='Use OCM cloud-mask sidecars (.ocm.png) to ignore '
                   'anchors/proposals/predictions over cloudy pixels in '
                   'every loss term and in crown-level TP/FP/FN.')
@click.option('--fourth-band', default='none',
              type=click.Choice(['none', 'ir', 'ndvi']),
              help='Extra channel derived from the 4-band GeoTIFF chips: '
                   "'none' = RGB only (default), 'ir' = raw NIR, "
                   "'ndvi' = NDVI computed from Red and NIR.")
@click.option('--replace', default='none',
              type=click.Choice(['none', 'r', 'g', 'b']),
              help="What to do with the --fourth-band channel: 'none' "
                   '(default) appends it as a real 4th channel (4-channel '
                   "model); 'r'/'g'/'b' substitutes it in place of that color "
                   'channel (stays a 3-channel model).')
@click.option('--nir-init', default='zero',
              type=click.Choice(['zero', 'red', 'green', 'blue']),
              help='Appended-4th-channel only: how to initialize the new input '
                   "channel (NIR or NDVI) of the first conv. 'zero' (default) "
                   "zero-inits it; 'red'/'green'/'blue' duplicate that "
                   "pretrained channel's weights into the new filter.")
@click.option('--extra-train-dir', 'extra_train_dirs', multiple=True,
              type=click.Path(exists=True, file_okay=False),
              help='Additional directory of whole-image (size x size) training '
                   'chips to append to the training set only (e.g. the AVA '
                   'plot). May be given multiple times. Loaded whole (no '
                   'left/right split) so validation stays on imagedir.')
@click.option('--copy-paste/--no-copy-paste', 'use_copy_paste', default=False,
              help='Copy-paste augmentation (arXiv:2012.07177): extract every '
                   'ground-truth crown from the training chips into a bank, '
                   'then paste random crowns from it at random locations in '
                   'each training chip, flipped/rotated, with the instance '
                   'masks updated to match. Placements that would occlude an '
                   'existing crown, touch the chip border, or land on cloudy '
                   'pixels are rejected. Donors come from the training crop '
                   'only, and are brightness-shifted so their local contrast '
                   'against the new surroundings matches what they had in '
                   'their source chip.')
@click.option('--copy-paste-count', default=40, type=int,
              help='Max crowns pasted into a chip when --copy-paste is on; '
                   'the per-chip count is drawn uniformly from 1..N, so the '
                   'mean added is about N/2 (halved again by '
                   '--copy-paste-prob). The default is deliberately large: '
                   'chips already carry tens of labeled crowns (35/chip in '
                   'the 20260330 flower set, 64/chip in the 20260706 curated '
                   'set), so a single-digit N moves crown density by only a '
                   'few percent. At N=40 with the default probability, '
                   'density rises ~30% and ~17% on those two sets '
                   'respectively.')
@click.option('--copy-paste-prob', default=0.5, type=float,
              help='Probability that a given training chip gets pasted crowns '
                   'when --copy-paste is on; chips are re-randomized every '
                   'epoch, so the un-augmented chip is still seen.')
@click.option('--lr-schedule', default='none',
              type=click.Choice(['none', 'cosine']),
              help="Learning-rate schedule. 'none' (default) holds --lr flat "
                   "for the whole run, reproducing earlier runs. 'cosine' "
                   'decays --lr to zero over --num-epochs with a linear '
                   'warmup over --warmup-epochs.')
@click.option('--warmup-epochs', default=0, type=int,
              help='Linear warmup from lr/100 to --lr over this many epochs '
                   'before the cosine decay starts. Only used with '
                   '--lr-schedule cosine.')
@click.option('--select-metric', default='test_map/map_50',
              help='Metric used to pick best_model.pth. Maximized; must be '
                   'one of the logged test metric keys (e.g. test_iou, '
                   'test_map/map, test_map/map_50).')
@click.option('--save-every-epoch/--no-save-every-epoch', default=True,
              help='Write epoch_NNN.pth every epoch (default, ~170 MB each: '
                   '200 epochs is ~34 GB). --no-save-every-epoch keeps only '
                   'best_model.pth and last_model.pth.')
@click.option('--save-epochs', default=None,
              help='Comma-separated epochs (1-based) to write epoch_NNN.pth '
                   'for, e.g. 1,2,3,5,8,12,17,25,40. Overrides '
                   '--save-every-epoch; last_model.pth is always written.')
@click.option('--folds', 'folds_csv', default=None,
              type=click.Path(exists=True, dir_okay=False),
              help='Temporal fold CSV from make_temporal_folds.py. With '
                   '--fold, replaces the left/right split: both windows of '
                   'every chip are used, chips are split by fold.')
@click.option('--fold', default=None,
              help="With --folds: an integer K trains on the chips of every "
                   "other fold and tests on fold K; 'all' trains on every "
                   'chip with no test set (the final full-record model).')
@click.option('--train-window', default='both', show_default=True,
              type=click.Choice(['both', 'left', 'right']),
              help='With --folds: the window (half of the plot) of the training '
                   'chips to train on. The test set keeps both. Used by '
                   'crown_date_holdout.py to hold out crowns as well as dates.')
@click.option('--chips', 'chip_list', default=None,
              type=click.Path(exists=True, dir_okay=False),
              help='Train and test on both windows of only the chips listed in '
                   'this file, one per line, without --folds; for overfitting '
                   'checks.')
@click.option('--fixed-stretch', type=click.Path(exists=True, dir_okay=False),
              default=None,
              help='YAML from derive_planet_fixed_stretch.py: stretch every '
                   'color/IR channel with one fixed per-band lo/hi instead of '
                   'the per-image percentile stretch. For calibrated '
                   'reflectance chips (build_calibrated_chips.py).')
@click.option('--color-jitter/--no-color-jitter', 'color_jitter', default=True,
              help='ColorJitter(brightness=0.2, contrast=0.2) on the stretched '
                   'color/IR channels of training chips (default on, as in '
                   'every run before this flag existed).')
@click.option('--offset-jitter', default=0.0, show_default=True, type=float,
              help='With --fixed-stretch: add k times the across-scene SD of '
                   'the fitted Planet-MODIS offsets to every band of each '
                   'training sample, before the stretch, with k ~ N(0, this) '
                   'drawn per sample. Teaches the model offset errors of the '
                   'size calibration leaves (e.g. borrowed offsets). 0 is off.')
@click.option('--seed', default=None, type=int,
              help='Seed Python, NumPy and torch (initialization, shuffling, '
                   'jitter, copy-paste). Unset by default, as in earlier runs. '
                   'cuDNN kernels stay non-deterministic, so seeded runs are '
                   'repeatable only approximately.')
@click.option('--wandb/--no-wandb', 'use_wandb', default=True)
def main(imagedir, outputdir, num_epochs, batch_size, lr, size,
         min_instance_size, nms_thresh, score_thresh, detections_per_img,
         use_ocm_masks, fourth_band, replace, nir_init, extra_train_dirs,
         use_copy_paste, copy_paste_count, copy_paste_prob,
         lr_schedule, warmup_epochs, select_metric, save_every_epoch,
         save_epochs, folds_csv, fold, train_window, chip_list, fixed_stretch, color_jitter,
         offset_jitter, seed, use_wandb):

    if (folds_csv is None) != (fold is None):
        raise click.UsageError('--folds and --fold must be given together')
    if chip_list is not None and folds_csv is not None:
        raise click.UsageError('--chips and --folds are exclusive')
    if train_window != 'both' and folds_csv is None:
        raise click.UsageError('--train-window needs --folds')
    if offset_jitter and fixed_stretch is None:
        raise click.UsageError('--offset-jitter needs --fixed-stretch (calibrated chips)')
    os.makedirs(outputdir, exist_ok=True)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    # One JSON line of logged metrics per epoch, appended as training runs.
    open(os.path.join(outputdir, 'metrics.jsonl'), 'w').close()

    # The default east/west split trains on the left window of every chip
    # and tests on the right. A temporal fold instead splits chips by date
    # and uses both windows of each, so held-out chips are new dates over
    # the same ground.
    if chip_list is not None:
        with open(chip_list) as fh:
            train_chips = test_chips = [l.strip() for l in fh if l.strip()]
        train_split = test_split = ('left', 'right')
    elif folds_csv is None:
        train_split, test_split = 'left', 'right'
        train_chips, test_chips = None, None
    else:
        test_split = ('left', 'right')
        train_split = test_split if train_window == 'both' else train_window
        train_chips, test_chips = read_fold_chips(folds_csv, fold)
        print(f"Fold {fold} of {folds_csv}: {len(train_chips)} train chips, "
              f"{len(test_chips)} test chips, training on "
              f"{'/'.join(as_splits(train_split))} windows")
    has_test = test_chips is None or len(test_chips) > 0

    if save_epochs is not None:
        save_epochs = {int(e) for e in save_epochs.split(',') if e.strip()}

    channel_kinds = resolve_channels(fourth_band, replace)
    n_channels = len(channel_kinds)
    stretch = load_stretch(fixed_stretch)
    sd = offset_sd() if offset_jitter else None
    raw_transform = (OffsetJitter(sd, offset_jitter, 1 / stretch['scale'])
                     if offset_jitter else None)

    # Per-channel normalization. NDVI is fed raw and normalized with stats
    # derived from the training split; the other kinds use fixed stats.
    ndvi_mean = ndvi_std = None
    if 'ndvi' in channel_kinds:
        train_img_files = [
            img_file for _, img_file in list_chips(imagedir, train_chips)
        ]
        ndvi_mean, ndvi_std = compute_ndvi_stats(
            train_img_files, train_split, size,
        )
        print(
            f"Derived NDVI normalization from training split: "
            f"mean={ndvi_mean:.4f} std={ndvi_std:.4f}"
        )
    image_mean = []
    image_std = []
    for kind in channel_kinds:
        if kind == 'ndvi':
            image_mean.append(ndvi_mean)
            image_std.append(ndvi_std)
        else:
            m, s = _KIND_NORM[kind]
            image_mean.append(m)
            image_std.append(s)

    # Donors are taken from the training crop of every training dir ('left'
    # or the training-fold chips for imagedir, 'whole' for the extra chip
    # dirs) so no validation-crop pixel can reach the training set.
    instance_bank = None
    if use_copy_paste:
        instance_bank = build_instance_bank(
            [(imagedir, train_split, train_chips)]
            + [(d, 'whole') for d in extra_train_dirs],
            size, channel_kinds, min_instance_size,
            use_ocm_masks=use_ocm_masks, stretch=stretch,
        )
        if not instance_bank:
            raise ValueError(
                "--copy-paste was given but no ground-truth crowns could be "
                "extracted from the training chips"
            )

    params = {
        'num_epochs': num_epochs,
        'batch_size': batch_size,
        'lr': lr,
        'lr_schedule': lr_schedule,
        'warmup_epochs': warmup_epochs,
        'select_metric': select_metric,
        'size': size,
        'min_instance_size': min_instance_size,
        'nms_thresh': nms_thresh,
        'score_thresh': score_thresh,
        'detections_per_img': detections_per_img,
        'use_ocm_masks': use_ocm_masks,
        'fourth_band': fourth_band,
        'replace': replace,
        'channel_kinds': channel_kinds,
        'n_channels': n_channels,
        'stretch': stretch,
        'image_mean': image_mean,
        'image_std': image_std,
        'ndvi_mean': ndvi_mean,
        'ndvi_std': ndvi_std,
        'nir_init': nir_init,
        'extra_train_dirs': list(extra_train_dirs),
        'use_copy_paste': use_copy_paste,
        'copy_paste_count': copy_paste_count,
        'copy_paste_prob': copy_paste_prob,
        'copy_paste_bank_size': len(instance_bank) if instance_bank else 0,
        'folds': folds_csv,
        'fold': fold,
        'train_split': list(as_splits(train_split)),
        'test_split': list(as_splits(test_split)),
        'train_chips': train_chips,
        'test_chips': test_chips,
        'color_jitter': color_jitter,
        'offset_jitter': offset_jitter,
        'offset_sd': None if sd is None else [float(v) for v in sd],
        'seed': seed,
    }

    run = None
    if use_wandb:
        run = wandb.init(
            entity='tree-flower', project='planet-maskrcnn',
            config={
                'imagedir': imagedir,
                'outputdir': outputdir,
                **params,
            },
        )

    device = select_device()

    train_dataset = PlanetMaskRCNNDataset(
        imagedir, split=train_split, size=size, color_jitter=color_jitter,
        min_instance_size=min_instance_size,
        use_ocm_masks=use_ocm_masks, channel_kinds=channel_kinds,
        instance_bank=instance_bank, copy_paste_count=copy_paste_count,
        copy_paste_prob=copy_paste_prob, chip_names=train_chips,
        stretch=stretch, raw_transform=raw_transform,
    )
    # Append any extra whole-image chip dirs to the *training* set only,
    # leaving the left/right validation split on imagedir untouched.
    if extra_train_dirs:
        datasets = [train_dataset]
        for extra_dir in extra_train_dirs:
            extra_ds = PlanetMaskRCNNDataset(
                extra_dir, split='whole', size=size, color_jitter=color_jitter,
                min_instance_size=min_instance_size,
                use_ocm_masks=use_ocm_masks, channel_kinds=channel_kinds,
                instance_bank=instance_bank,
                copy_paste_count=copy_paste_count,
                copy_paste_prob=copy_paste_prob, stretch=stretch,
                raw_transform=raw_transform,
            )
            print(f"Adding {len(extra_ds)} whole-image train chips from {extra_dir}")
            datasets.append(extra_ds)
        train_dataset = torch.utils.data.ConcatDataset(datasets)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn,
    )
    test_loader = None
    if has_test:
        test_dataset = PlanetMaskRCNNDataset(
            imagedir, split=test_split, size=size, color_jitter=False,
            min_instance_size=min_instance_size,
            use_ocm_masks=use_ocm_masks, channel_kinds=channel_kinds,
            chip_names=test_chips, stretch=stretch,
        )
        test_loader = DataLoader(
            test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn,
        )

    model = build_model(
        num_classes=2, nms_thresh=nms_thresh, score_thresh=score_thresh,
        detections_per_img=detections_per_img,
        use_ocm_masks=use_ocm_masks, image_mean=image_mean,
        image_std=image_std, nir_init=nir_init,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    # Flat LR is the historical behavior; cosine decay (with optional warmup)
    # exists because test metrics on this task peak within the first ~10-25
    # epochs and then degrade for the rest of a 200-epoch run.
    if lr_schedule == 'cosine':
        if warmup_epochs > 0:
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[
                    optim.lr_scheduler.LinearLR(
                        optimizer, start_factor=0.01, total_iters=warmup_epochs,
                    ),
                    optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(num_epochs - warmup_epochs, 1),
                    ),
                ],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(num_epochs, 1),
            )
    else:
        scheduler = None

    iou_metric = torchmetrics.JaccardIndex(task="binary").to(device)
    best_score = -float('inf')
    best_epoch = None
    map_metric = MeanAveragePrecision(iou_type="segm").to(device)

    for epoch in tqdm(range(num_epochs)):
        model.train()
        loss_totals = {}
        n_batches = 0
        for imgs, targets in tqdm(train_loader, leave=False):
            imgs = [img.to(device) for img in imgs]
            targets = [
                {k: v.to(device) for k, v in t.items()} for t in targets
            ]

            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())

            if not torch.isfinite(loss):
                # OCM filtering can leave a fully-cloudy sample with no
                # surviving anchors/proposals, giving NaN losses; drop the
                # batch rather than corrupt the optimizer state.
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            for k, v in loss_dict.items():
                loss_totals[k] = loss_totals.get(k, 0.0) + v.item()
            loss_totals['loss_total'] = (
                loss_totals.get('loss_total', 0.0) + loss.item()
            )
            n_batches += 1

        avg_losses = {k: v / max(n_batches, 1) for k, v in loss_totals.items()}

        log = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr']}
        log.update({f'train/{k}': v for k, v in avg_losses.items()})

        if scheduler is not None:
            scheduler.step()

        score = None
        is_best = False
        if test_loader is not None:
            test_iou, test_map, test_event = evaluate(
                model, test_loader, device, iou_metric, map_metric,
                use_ocm_masks=use_ocm_masks,
            )
            log['test_iou'] = test_iou
            for k, v in test_map.items():
                if isinstance(v, torch.Tensor) and v.numel() == 1:
                    log[f'test_map/{k}'] = v.item()
            log.update({f'test_event/{k}': v for k, v in test_event.items()})

            # Track the best epoch by --select-metric. The final epoch of a
            # long run is heavily overfit (recall collapses while precision
            # climbs), so the last checkpoint is a poor choice for downstream
            # inference.
            if select_metric not in log:
                raise KeyError(
                    f"--select-metric {select_metric!r} is not a logged metric; "
                    f"available: {sorted(k for k in log if k.startswith('test'))}"
                )
            score = log[select_metric]
            is_best = score > best_score
            if is_best:
                best_score, best_epoch = score, epoch + 1

            print(
                f"Epoch {epoch+1}/{num_epochs} - loss: {avg_losses['loss_total']:.4f}"
                f" - test_iou: {test_iou:.4f}"
                f" - test_map50: {log.get('test_map/map_50', float('nan')):.4f}"
                f" - P/R/A: {test_event['precision']:.3f}"
                f"/{test_event['recall']:.3f}/{test_event['accuracy']:.3f}"
                f"{' *best*' if is_best else ''}"
            )
            log['best/score'] = best_score
            log['best/epoch'] = best_epoch
        else:
            print(
                f"Epoch {epoch+1}/{num_epochs} - loss: "
                f"{avg_losses.get('loss_total', float('nan')):.4f} (no test set)"
            )
        if run is not None:
            run.log(log)
        with open(os.path.join(outputdir, 'metrics.jsonl'), 'a') as fh:
            fh.write(json.dumps(log) + '\n')

        ckpt = {'model': model, 'params': params,
                'epoch': epoch + 1, select_metric: score}
        if (epoch + 1 in save_epochs if save_epochs is not None
                else save_every_epoch):
            torch.save(
                ckpt, os.path.join(outputdir, f'epoch_{epoch+1:03d}.pth')
            )
        torch.save(ckpt, os.path.join(outputdir, 'last_model.pth'))
        if is_best:
            torch.save(ckpt, os.path.join(outputdir, 'best_model.pth'))

    if best_epoch is not None:
        print(
            f"Best {select_metric}: {best_score:.4f} at epoch {best_epoch} "
            f"-> {os.path.join(outputdir, 'best_model.pth')}"
        )
        if run is not None:
            run.summary['best/score'] = best_score
            run.summary['best/epoch'] = best_epoch
            run.summary['best/metric'] = select_metric

    if run is not None:
        run.finish()


if __name__ == '__main__':
    main()
