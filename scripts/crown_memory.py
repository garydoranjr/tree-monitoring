"""Crown histories, persistence baselines and intervals for tests of crown memory.

Shared by crown_date_holdout.py (crowns and dates held out together) and
crown_memory_evidence.py (what saved runs already show). A crown-date is one row
of plot_spatial_eval.crown_table: a crown in one 512 x 512 window of one chip, an
event when at least half of it is in the label mask, detected when predicted masks
cover at least half of it.
"""
import functools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_spatial_eval as pse  # noqa: E402

HALVES = ('left', 'right')  # west, east
OTHER = {'left': 'right', 'right': 'left'}
TILE_M = 96  # spatial tiles of the bootstrap: 4 x 4 in each half


# ---- scoring ----------------------------------------------------------------

def score_windows(checkpoint, chip_dir, chips, device_name, out, windows=HALVES):
    """Score `windows` of `chips` with one checkpoint and save, per window, the best
    detection score per pixel, the label and clear masks, and the detections. Same
    settings as plot_temporal_eval.run_inference. Returns the checkpoint's parameters."""
    import numpy as np
    import torch
    import eval_temporal_cv as etc
    import train_planet_image_maskrcnn as tp
    # checkpoints saved by the trainer run as a script pickle their classes as __main__
    for name in ('OCMMaskRCNN', 'OCMRPN', 'OCMRoIHeads'):
        setattr(sys.modules['__main__'], name, getattr(tp, name))
    device = torch.device(device_name)
    torch.manual_seed(0)
    model, params, predict = etc.load_fold_model(checkpoint, device)
    ds = tp.PlanetMaskRCNNDataset(
        str(chip_dir), split=windows, size=params['size'],
        min_instance_size=params['min_instance_size'],
        use_ocm_masks=params['use_ocm_masks'],
        channel_kinds=params.get('channel_kinds', ('red', 'green', 'blue')),
        chip_names=sorted(chips), stretch=params.get('stretch'))
    keep = {k: [] for k in ('chips', 'windows', 'score', 'gt', 'clear', 'n_gt',
                            'det_scores', 'det_tp', 'det_window')}
    with torch.no_grad():
        for i in range(len(ds)):
            img, tgt = ds[i]
            file_idx, window = ds.items[i]
            pred = predict(model, [img.to(device)], [tgt], device, score_thresh=0.5,
                           use_ocm_masks=True)[0]
            gt = tgt['masks'].to(device).bool()
            cls = tp.classify_instances_torch(gt, pred['masks'], pred['scores'],
                                              iou_thresh=0.5)
            h, w = img.shape[-2:]
            score = torch.zeros((h, w), device=device)
            for m, s in zip(pred['masks'], pred['scores']):
                score = torch.where(m & (s > score), s, score)
            keep['chips'].append(os.path.basename(ds.img_files[file_idx]))
            keep['windows'].append(window)
            keep['score'].append(score.cpu().numpy().astype(np.float16))
            keep['gt'].append(gt.any(dim=0).cpu().numpy() if gt.shape[0]
                              else np.zeros((h, w), bool))
            keep['clear'].append(tgt['clear_mask'].numpy().astype(bool))
            keep['n_gt'].append(int(gt.shape[0]))
            keep['det_scores'] += pred['scores'].cpu().tolist()
            keep['det_tp'] += [lab == 'TP' for lab in cls['pred_labels']]
            keep['det_window'] += [i] * len(cls['pred_labels'])
    tmp = Path(str(out) + '.tmp.npz')
    np.savez_compressed(tmp, checkpoint=str(checkpoint), **{
        k: np.array(v, bool) if k == 'det_tp' else np.array(v) for k, v in keep.items()})
    tmp.replace(out)
    return params


# ---- crown-dates ------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def outline_index(path):
    """Flight date of every outline in a file, by feature id."""
    import pyogrio
    return pyogrio.read_dataframe(path, columns=['date'], read_geometry=False,
                                  fid_as_index=True).date


@functools.lru_cache(maxsize=1)
def dated_crowns(paths, days):
    """plot_spatial_eval.load_dated_crowns for some flights only: all flights take
    several GB of memory."""
    import pyogrio
    parts = []
    for path in paths:
        index = outline_index(path)
        fids = index.index[index.isin(days)].tolist()
        if fids:
            parts.append(pyogrio.read_dataframe(path, columns=['tag', 'date', 'area', 'latin'],
                                                fids=fids))
    crowns = pd.concat(parts, ignore_index=True)
    crowns['tag'] = pd.to_numeric(crowns.tag, errors='coerce')
    return crowns.drop_duplicates(['tag', 'date', 'area'])


def flight_days(chips, chip_names):
    """{chip: drone flight its labels came from}, and the scene shifts, from the
    coregistration log, as in plot_spatial_eval.crown_table."""
    import json
    log = pd.DataFrame(json.loads((Path(chips) / 'coreg_log.json').read_text()))
    log = log[log.coreg_ok].drop_duplicates('scene').set_index('scene')
    log = log.loc[[c.replace('.tif', '') for c in chip_names]]
    log['day'] = log.label.str.extract(r'(\d{4}_\d{2}_\d{2})')[0]
    log.index = list(chip_names)
    return log


def by_flights(chips, chip_names, n=8):
    """(coregistration log, outlines) for the chips of n flights at a time, which
    keeps the outlines in memory small."""
    log = flight_days(chips, sorted(chip_names))
    days = sorted(set(log.day))
    for i in range(0, len(days), n):
        part = tuple(days[i:i + n])
        yield log[log.day.isin(part)], dated_crowns(tuple(pse.DATED_CROWNS), part)


def crown_dates(z, chips, folds, classifications):
    """Every crown-date in the windows of a score cache `z` (each window at most
    once), clear or not, with species, event type, position, fold, date block and
    Planet date."""
    import xarray as xr
    from plot_planet_event_observability import SYNONYMS
    rows, attrs = [], []
    z = {k: z[k] for k in ('chips', 'windows', 'score', 'gt', 'clear')}
    load_all = pse.load_dated_crowns
    for log, dated in by_flights(chips, set(z['chips'])):
        sel = np.isin(z['chips'], log.index)
        pse.load_dated_crowns = lambda: dated  # crown_table would load every flight
        try:
            rows.append(pse.crown_table(*(z[k][sel] for k in ('chips', 'windows', 'score', 'gt',
                                                              'clear')),
                                        chip_dir=chips, min_clear=0.0))
        finally:
            pse.load_dated_crowns = load_all
        c = dated.geometry.centroid
        attrs.append(pd.DataFrame({'tag': dated.tag, 'latin': dated.latin, 'x': c.x, 'y': c.y}))
    cr, attrs = pd.concat(rows, ignore_index=True), pd.concat(attrs)
    probs, species = [], []
    for f in classifications:
        ds = xr.open_dataset(f)
        if 'species' in ds:
            species.append(ds.species.to_series())
        p = ds[['flowering_probability', 'deciduous_probability']].to_dataframe().reset_index()
        p['date'] = pd.to_datetime(p.date).dt.strftime('%Y_%m_%d')
        probs.append(p[['tag', 'date', 'flowering_probability', 'deciduous_probability']])
    probs = pd.concat(probs).drop_duplicates(['tag', 'date']).set_index(['tag', 'date'])
    cr = cr.join(probs, on=['tag', 'date'])
    cr['kind'] = np.where(~cr.event, 'none',
                          np.where(cr.flowering_probability >= cr.deciduous_probability,
                                   'flowering', 'leafless'))
    latin = attrs.dropna(subset=['latin']).drop_duplicates('tag').set_index('tag').latin
    cr['latin'] = cr.tag.map(latin)
    if species:
        s = pd.concat(species)
        cr['latin'] = cr.latin.fillna(cr.tag.map(s[~s.index.duplicated()]))
    cr['latin'] = cr.latin.replace(SYNONYMS).fillna('unknown')
    xy = attrs.groupby('tag')[['x', 'y']].median()
    cr['x'], cr['y'] = cr.tag.map(xy.x), cr.tag.map(xy.y)
    cr['tile'] = ((cr.x // TILE_M).astype(int).astype(str) + '_'
                  + (cr.y // TILE_M).astype(int).astype(str))
    f = folds.set_index('chip')
    cr['fold'] = cr.chip.map(f.fold)
    cr['block'] = cr.chip.map(f.block)
    cr['planet_date'] = pd.to_datetime(cr.chip.map(f.planet_date))
    cr['days_to_nearest_train'] = cr.chip.map(f.days_to_nearest_train)
    cr['det'] = cr.pred_frac >= 0.5
    return cr.drop_duplicates(['chip', 'window', 'tag']).reset_index(drop=True)


def halves_touched(chips, chip_names):
    """{'left': tags, 'right': tags}: crowns with any part inside that window on any
    chip, after the scene shift that the labels got."""
    import rasterio
    import train_planet_image_maskrcnn as tp
    from rasterio.windows import Window, bounds
    from shapely.geometry import box
    out = {h: set() for h in HALVES}
    for log, dated in by_flights(chips, chip_names):
        by_day = {d: (g.tag.values, g.geometry) for d, g in dated.groupby('date')}
        for chip, rec in log.iterrows():
            tags, geoms = by_day[rec.day]
            geoms = geoms.translate(rec.x_shift_m, rec.y_shift_m)
            with rasterio.open(Path(chips) / chip) as src:
                for h in HALVES:
                    r0, r1, c0, c1 = tp._split_window(src.height, src.width, h, pse.WINDOW)
                    b = box(*bounds(Window(c0, r0, c1 - c0, r1 - r0), src.transform))
                    out[h] |= set(tags[(geoms.intersection(b).area > 0).values])
    return out


# ---- what the training labels say about a crown-date ------------------------

def crown_history(cr, labels):
    """For every crown-date, the same crown's labels on the clear dates of the other
    folds: number of dates and of event dates, the state on the nearest one and
    the days to it."""
    out = []
    for chip, g in cr.groupby('chip', sort=False):
        k, day = g.fold.iloc[0], g.planet_date.iloc[0]
        tr = labels[(labels.fold != k) & labels.tag.isin(g.tag)]
        tr = tr.assign(gap=(tr.planet_date - day).abs().dt.days)
        tot = tr.groupby('tag').event.agg(['size', 'sum'])
        near = tr.sort_values('gap', kind='stable').drop_duplicates('tag').set_index('tag')
        out.append(pd.DataFrame({
            'n_train': g.tag.map(tot['size']).fillna(0).astype(int),
            'n_train_event': g.tag.map(tot['sum']).fillna(0).astype(int),
            'own_event': g.tag.map(near.event).astype('boolean'),
            'own_gap': g.tag.map(near.gap)}, index=g.index))
    return pd.concat(out).loc[cr.index]


def species_state(cr, labels, half, new_dates):
    """Share of the other crowns of the same species in the training half that are
    events on the nearest training date (new_dates) or on the same date. `half` is
    the training half per row, a function of the row's window. NaN when there is none."""
    t = labels.groupby(['window', 'chip', 'latin']).event.agg(['sum', 'size']).reset_index()
    info = labels.drop_duplicates('chip').set_index('chip')
    t['fold'], t['planet_date'] = t.chip.map(info.fold), t.chip.map(info.planet_date)
    t = t[t.latin != 'unknown']
    own = labels.set_index(['chip', 'window', 'tag']).event
    out = pd.Series(np.nan, index=cr.index)
    for (chip, h), g in cr.groupby(['chip', half.rename('half')], sort=False):
        s = t[t.window == h]
        if new_dates:
            s = s[s.fold != g.fold.iloc[0]]
            s = s.assign(gap=(s.planet_date - g.planet_date.iloc[0]).abs().dt.days)
            # a species whose only crown there is this one says nothing: need two
            if g.window.iloc[0] == h:
                s = s[s['size'] >= 2]
            s = s.sort_values('gap', kind='stable').drop_duplicates('latin')
        else:
            s = s[s.chip == chip]
        s = s.set_index('latin')
        src = g.latin.map(s.chip)
        me = own.reindex(pd.MultiIndex.from_arrays([src, [h] * len(g), g.tag]))
        me = pd.Series(me.values, index=g.index)
        me = me.where(g.window == h)
        n = g.latin.map(s['size']) - me.notna()
        ev = g.latin.map(s['sum']) - me.fillna(False).astype(bool).astype(int)
        out.loc[g.index] = (ev / n.where(n > 0)).values
    return out


# ---- metrics ----------------------------------------------------------------

class Metrics:
    """Weighted crown-level metrics of one predictor on a set of crown-dates."""

    def __init__(self, event, kind, det, score, px, prior=None):
        event, det = np.asarray(event, bool), np.asarray(det, bool)
        kind, px = np.asarray(kind), np.asarray(px, float)
        self.rates = {'leafless_recall': (det, kind == 'leafless'),
                      'flowering_recall': (det, kind == 'flowering'),
                      'event_recall': (det, event),
                      'false_alarm_rate': (det, ~event),
                      'precision': (event, det)}
        if prior is not None:  # by the crown's own state on the nearest training date
            known = np.asarray(prior.notna())
            prior = np.asarray(prior.fillna(False), bool)
            self.rates.update({
                'recall_was_event': (det, event & known & prior),
                'recall_was_not': (det, event & known & ~prior),
                'false_alarm_was_event': (det, ~event & known & prior),
                'false_alarm_was_not': (det, ~event & known & ~prior)})
        self.inter, self.union = px * (event & det), px * (event | det)
        s = np.asarray(score, float)
        self.order = np.argsort(-s, kind='stable')
        s = s[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
        self.y = event[self.order]

    def __call__(self, w):
        out = {}
        for name, (hit, base) in self.rates.items():
            d = w[base].sum()
            out[name] = w[base & hit].sum() / d if d else np.nan
        u = (w * self.union).sum()
        out['area_jaccard'] = (w * self.inter).sum() / u if u else np.nan
        ws = w[self.order]
        tp = np.add.reduceat(ws * self.y, self.starts).cumsum()
        fp = np.add.reduceat(ws * ~self.y, self.starts).cumsum()
        if tp[-1] and fp[-1]:
            tpr, fpr = np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]]
            out['auroc'] = np.trapezoid(tpr, fpr)
            out['ap'] = (np.diff(tpr) * tp / np.maximum(tp + fp, 1e-12)).sum()
        else:
            out['auroc'] = out['ap'] = np.nan
        return out


def draws(cr, n, seed=0):
    """Bootstrap weights: date blocks and spatial tiles are resampled independently
    and their counts multiplied, so crown-dates that share either move together.
    Yields the unweighted case first."""
    yield np.ones(len(cr))
    rng = np.random.default_rng(seed)
    b, nb = pd.factorize(cr.block)
    t, nt = pd.factorize(cr.tile)
    for _ in range(n):
        wb = np.bincount(rng.integers(len(nb), size=len(nb)), minlength=len(nb))
        wt = np.bincount(rng.integers(len(nt), size=len(nt)), minlength=len(nt))
        yield (wb[b] * wt[t]).astype(float)


def interval(v):
    """Estimate (first value) and 95% percentile interval (the rest)."""
    v = np.asarray(v, float)
    if len(v) < 2 or np.isnan(v[1:]).all():
        return v[0], np.nan, np.nan
    return (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))
