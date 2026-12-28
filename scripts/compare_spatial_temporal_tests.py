#!/usr/bin/env python
"""How much of the gap between the 56-chip west/east test and the 142-chip temporal
cross-validation of the Planet Mask R-CNN comes from their test sets? No training.

The west/east model (trained on the west windows of the 56 phantom chips of
2020-2023) was tested on the east windows of the same chips. The temporal fold
models were tested on both windows of all 142 chips, which include those east
windows with the same labels. So the temporal models can be scored on exactly the
west/east test set, and the gap splits into two parts:

    test set    temporal models: all 284 windows, then only the 56 east windows
    the rest    the same 56 windows: temporal models, then the west/east model.
                This is new ground against new dates AND 56 training windows of
                three years against about 236 of six; the two cannot be separated

    score      the west/east checkpoint on the 56 east windows, keeping where each
               detection is. The temporal scores are the saved ones of the paper
               (temporal_eval_cache.npz), which do not say where a detection is, so
               detection intervals come from blocks of dates only
    compare    the tables

Typical usage:
    O=/Volumes/Earth03/flower/figs/20261228_spatial_halves
    python scripts/compare_spatial_temporal_tests.py score $O/spatial56_e012.npz
    python scripts/compare_spatial_temporal_tests.py compare --out $O
"""
import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spatial_halves as sh  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = sh.tr.FLOWER / 'figs/20261228_spatial_halves'
CHIP_LIST = REPO / 'config/spatial_test_chips_56.txt'
SWEEP = sh.tr.FLOWER / 'figs/20261020_updates/headtohead_sweep_202610_mkl.json'


@click.group()
def cli():
    pass


@cli.command()
@click.argument('out', type=click.Path(dir_okay=False, path_type=Path))
@click.option('--checkpoint', type=click.Path(exists=True, path_type=Path), default=None,
              help='Default: that of plot_spatial_eval.py.')
@click.option('--device', default='cpu', show_default=True)
def score(out, checkpoint, device):
    """Score the west/east checkpoint on the east windows of the 56 chips."""
    import plot_spatial_eval as pse
    import plot_temporal_eval as pte
    cache, m = sh.score_windows(checkpoint or pse.CHECKPOINT, pte.CHIPS,
                                CHIP_LIST.read_text().split(), ('right',), device)
    click.echo(sh.summary_line(m))
    out.parent.mkdir(parents=True, exist_ok=True)
    sh.save_cache(out, [cache])


def saved_temporal(path, windows_csv):
    """The paper's temporal cache with the window of every detection and label.

    Detections are saved window by window in falling score order, so a window starts
    where the score rises, or where it equals the next window's highest score."""
    import numpy as np
    import pandas as pd
    z = np.load(path, allow_pickle=False)
    z = {k: z[k] for k in ('chips', 'windows', 'score', 'gt', 'clear', 'det_scores', 'det_tp')}
    s, top = z['det_scores'], z['score'].reshape(len(z['chips']), -1).max(1).astype(float)
    starts, at = np.zeros(len(top) + 1, int), 0
    starts[-1] = len(s)
    for i, hi in enumerate(top):
        starts[i] = at
        if hi == 0:
            continue
        assert abs(s[at] - hi) < 1e-3, f'window {i}: detections do not line up'
        rise = np.flatnonzero(np.diff(s[at:]) > 0)
        end = at + rise[0] + 1 if len(rise) else len(s)
        nxt = next((t for t in top[i + 1:] if t > 0), None)
        if nxt is not None and (end == len(s) or abs(s[end] - nxt) >= 1e-3):
            end = at + 1 + int(np.argmin(np.abs(s[at + 1:end] - nxt)))
        at = end
    assert at == len(s)
    z['det_window'] = np.repeat(np.arange(len(top)), np.diff(starts))
    w = pd.read_csv(windows_csv)
    w = w[w.epoch == 12].set_index(['chip', 'window'])
    w = w.loc[list(zip(z['chips'], z['windows']))]
    tp = np.bincount(z['det_window'], z['det_tp'], len(top))
    off = np.abs(tp - w.tp.values)
    click.echo(f'temporal detections placed in windows; matches per window differ from the '
               f'cluster scoring by {off.sum():.0f} in all, at most {off.max():.0f}')
    z['lab_window'] = np.repeat(np.arange(len(top)), w.n_gt.values)
    return z


def subset(parts, chips=None, window=None):
    out = []
    for t in parts:
        m = t.chip.isin(chips) if chips is not None else t.chip.notna()
        out.append(t[m & (t.window == window)] if window else t[m])
    return tuple(out)


@cli.command()
@click.option('--out', type=click.Path(file_okay=False, path_type=Path), default=OUT,
              show_default=True)
@click.option('--bootstrap', default=500, show_default=True)
@sh.outlines_option
@sh.class_option
def compare(out, bootstrap, outlines, classifications):
    """Tabulate both runs on nested test sets, and the make-up of each."""
    import numpy as np
    import pandas as pd
    import plot_temporal_eval as pte
    base = CHIP_LIST.read_text().split()
    folds = pd.read_csv(pte.FOLDS)
    sh.use_outlines(outlines, pte.CHIPS, list(folds.chip))
    ext = sh.crown_extents(pte.CHIPS, list(folds.chip))
    parts = {}
    saved = pte.DEFAULT_OUT / 'materials/temporal_eval_cache.npz'
    caches = {'temporal': (saved, saved_temporal(saved, pte.RUNS / 'temporal_cv_windows.csv')),
              'spatial56': (out / 'spatial56_e012.npz',
                            sh.load_cache(out / 'spatial56_e012.npz'))}
    for name, (f, z) in caches.items():
        cr = sh.crown_dates(f, pte.CHIPS, ext, 1.0, classifications)
        parts[name] = sh.tables(z, cr, 128, pte.FOLDS)
    tests = {
        'temporal: 142 chips, both halves': subset(parts['temporal']),
        'temporal: 142 chips, east': subset(parts['temporal'], None, 'right'),
        'temporal: 56 chips, both halves': subset(parts['temporal'], base),
        'temporal: 56 chips, east': subset(parts['temporal'], base, 'right'),
        'temporal: other 86 chips, east': subset(
            parts['temporal'], set(folds.chip) - set(base), 'right'),
        'west/east: 56 chips, east': parts['spatial56']}
    a, b = tests['temporal: 56 chips, east'], tests['west/east: 56 chips, east']
    key = ['chip', 'tag', 'px', 'kind', 'gt_frac']
    assert (a[0].sort_values(key)[key].astype(str).values
            == b[0].sort_values(key)[key].astype(str).values).all(), 'crown-dates differ'
    assert len(a[2]) == len(b[2]), 'labels differ'
    rows, mix = {}, {}
    for name, p in tests.items():
        cr, _, lab = p
        ev = cr[cr.event]
        rows[name] = dict(sh.Metrics(*p, 'date_block')(), labels=len(lab), crown_dates=len(cr),
                          leafless=int((cr.kind == 'leafless').sum()),
                          flowering=int((cr.kind == 'flowering').sum()))
        # shares of event crown-dates
        share = {f'species: {k}': v for k, v in ev.latin.value_counts(normalize=True).items()}
        share.update({f'area m2: {k}': v for k, v in
                      sh.area_bin(ev).value_counts(normalize=True).items()})
        share['median area of event crowns, m2'] = ev.area_m2.median()
        share['event share of crown-dates'] = cr.event.mean()
        share['flowering share of events'] = (ev.kind == 'flowering').mean()
        d = ev.chip.map(folds.set_index('chip').days_to_nearest_train)
        share['median days to training date (temporal)'] = d.median()
        month = pd.to_datetime(ev.chip.map(folds.set_index('chip').planet_date)).dt.month
        share['wet-season share of events'] = month.between(5, 11).mean()
        mix[name] = share
    t = pd.DataFrame(rows).T.rename_axis('test')
    t.to_csv(out / 'footing_metrics.csv')
    m = pd.DataFrame(mix).fillna(0)
    m.to_csv(out / 'footing_mix.csv')
    fmt = '{:.3f}'.format
    click.echo(t.T.to_string(float_format=fmt))
    sp = m[m.index.str.startswith('species')]
    big = sp.max(axis=1).sort_values(ascending=False).index[:14]
    click.echo('\nMake-up of the event crown-dates\n'
               + pd.concat([m.loc[big], m.drop(sp.index)]).to_string(float_format=fmt))
    gap = sh.intervals({'west/east': b, 'temporal': a}, bootstrap)
    gap.to_csv(out / 'footing_paired.csv', index=False)
    for unit, g in gap.groupby('resampled'):
        click.echo(f'\nSame 56 east windows, 95% intervals over {g.units.iloc[0]} {unit}s\n'
                   + sh.show(g))
    cr = pd.concat([sh.breakdown(q[0].assign(area=sh.area_bin(q[0])), 'area').assign(run=k)
                    for k, q in (('temporal', a), ('west/east', b))])
    click.echo('\nSame windows, by crown area (m2)\n' + cr.to_string(float_format=fmt))
    sp = pd.concat([sh.breakdown(q[0], 'latin').assign(run=k)
                    for k, q in (('temporal', a), ('west/east', b))])
    sp.to_csv(out / 'footing_species.csv')
    for k, q in (('temporal', a), ('west/east', b)):
        z = np.where(ext.left.iloc[0] + q[0].col * ext.res.iloc[0] >= sh.DRONE_HOLDOUT_X,
                     'drone model not trained there', 'trained there')
        click.echo(f'\n{k}, by ground of the drone classifier\n'
                   + sh.breakdown(q[0].assign(z=z), 'z').to_string(float_format=fmt))
    if SWEEP.exists():
        r = json.loads(SWEEP.read_text())['results']
        cols = ['test_map/map_50', 'test_iou', 'precision', 'recall']
        got = {k: {c: next((v for n, v in r[k].items() if n.split('/')[-1] == c.split('/')[-1]),
                           None) for c in cols}
               for k in r if k.split('_e')[-1] in ('005', '008', '012', '017', '025')
               and k.startswith(('base', 'full_mkl'))}
        click.echo('\nSaved west-trained runs on the same 56 east windows, score >= 0.05 '
                   '(base: 56 training chips, full_mkl: 142)\n'
                   + pd.DataFrame(got).T.to_string(float_format=fmt))


if __name__ == '__main__':
    cli()
