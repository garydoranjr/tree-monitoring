#!/usr/bin/env python
"""What saved runs show about memory of individual crowns, without training.

A model that has seen a crown on other dates may recall its usual or recent state
instead of reading it from the image. Three looks at that, on held-out crown-dates
that are fully clear:

1. history   In the six-fold temporal cross-validation (new dates, crowns seen in
             training), does detection depend on the crown's own labels on the
             training dates, among crowns of one species, season and similar size?
2. control   The same regression for a model that never saw the crown: the
             checkpoint trained on the west windows of 56 chips, on the east
             windows. A crown's history also says how it really looks (partly bare,
             often bare, badly labeled), so a history effect of this model cannot
             be memory. Only an excess in the six-fold model can be.
3. cells     The west-trained checkpoint on the dates it never saw: crowns it
             trained on (west) against new crowns (east), minus the same
             difference for the six-fold model, which trained on both halves.

and the persistence baseline (each crown's label on its nearest training date), on
the same crown-dates as the detector and with the same metrics.

    python scripts/crown_memory_evidence.py score     # west checkpoint, ~40 min on CPU
    python scripts/crown_memory_evidence.py report
"""
import json
from pathlib import Path

import click
import numpy as np
import pandas as pd

import crown_memory as cm
import plot_temporal_eval as pte

FLOWER = cm.pse.FLOWER
OUT = FLOWER / 'figs/20261228_crown_memory'
PAPER = FLOWER / 'figs/20261228_paper_clear100/materials'
HISTORY = ['own_event', 'ever_event', 'log_px']


@click.group()
@click.option('--chips', default=str(pte.CHIPS), show_default=True)
@click.option('--folds', default=str(pte.FOLDS), show_default=True)
@click.option('--out', type=click.Path(path_type=Path), default=OUT, show_default=True)
@click.pass_context
def cli(ctx, chips, folds, out):
    out.mkdir(parents=True, exist_ok=True)
    ctx.obj = dict(chips=chips, folds=pd.read_csv(folds), out=out)


@cli.command()
@click.option('--checkpoint', type=click.Path(exists=True, path_type=Path),
              default=cm.pse.CHECKPOINT, show_default=True,
              help='A model trained on the west (left) windows only.')
@click.option('--device', default='cpu', show_default=True)
@click.pass_obj
def score(o, checkpoint, device):
    """Score the west-trained checkpoint on both windows of every chip."""
    cm.score_windows(checkpoint, o['chips'], o['folds'].chip, device, o['out'] / 'west_scores.npz')


def within(d, y, cols, groups, w):
    """Weighted least squares of y on cols with one intercept per group."""
    n = np.bincount(groups, weights=w)
    ok = n[groups] > 0

    def center(v):
        m = np.bincount(groups, weights=w * v) / np.where(n > 0, n, 1)
        return v - m[groups]
    X = np.column_stack([center(d[c].to_numpy(float)) for c in cols])[ok]
    Y = center(d[y].to_numpy(float))[ok]
    return np.linalg.lstsq(X.T @ (X * w[ok, None]), X.T @ (Y * w[ok]), rcond=None)[0]


def history_effect(d, dets, n_boot, cols=HISTORY):
    """Change in the chance of detection with the crown's history, per model in
    `dets`, at equal species, event type and season (group intercepts) and crown
    size. With two models, also their difference."""
    groups = pd.factorize(d.latin + d.kind + d.wet.astype(str))[0]
    runs = [np.array([within(d, m, cols, groups, w) for m in dets])
            for w in cm.draws(d, n_boot)]
    runs = np.array(runs)  # draws x models x cols
    rows = []
    for j, c in enumerate(cols):
        for i, m in enumerate(dets):
            rows.append((m, c, *cm.interval(runs[:, i, j])))
        if len(dets) == 2:
            rows.append((f'{dets[0]} - {dets[1]}', c, *cm.interval(runs[:, 0, j] - runs[:, 1, j])))
    return pd.DataFrame(rows, columns=['model', 'term', 'effect', 'lo', 'hi'])


def raw_table(d, det):
    """Share detected by exposure of the crown in training, without adjustment."""
    group = np.select([d.n_train == 0, d.n_train_event == 0, d.own_event.fillna(False)],
                      ['no clear training date', 'never an event in training',
                       'event on the nearest training date'],
                      'event in training, not on the nearest date')
    g = d.assign(group=group).groupby(['kind', 'group'])
    return g.agg(crown_dates=(det, 'size'), crowns=('tag', 'nunique'), species=('latin', 'nunique'),
                 detected=(det, 'mean'), median_px=('px', 'median')).reset_index()


@cli.command()
@click.option('--six-fold-cache', type=click.Path(exists=True, path_type=Path),
              default=PAPER / 'temporal_eval_cache.npz', show_default=True)
@click.option('--west-chips', type=click.Path(exists=True), show_default=True,
              default=str(pte.REPO / 'config/spatial_test_chips_56.txt'),
              help='Chips whose west windows trained the west checkpoint.')
@click.option('--classifications', multiple=True, type=click.Path(exists=True, path_type=Path),
              default=[FLOWER / 'results/crown_classifications.nc4',
                       FLOWER / 'results/crown_classifications_mavic.nc4'], show_default=True)
@click.option('--min-clear', default=1.0, show_default=True)
@click.option('--bootstrap', default=500, show_default=True)
@click.pass_obj
def report(o, six_fold_cache, west_chips, classifications, min_clear, bootstrap):
    """Tables of the three looks and the persistence baseline."""
    folds, out = o['folds'], o['out']
    names = ('chips', 'windows', 'score', 'gt', 'clear')
    z = np.load(six_fold_cache, allow_pickle=False)
    d = cm.crown_dates({k: z[k] for k in names}, o['chips'], folds, classifications)
    d = d[d.clear_frac >= min_clear].reset_index(drop=True)
    d = d.join(cm.crown_history(d, d))
    d['ever_event'] = d.n_train_event > 0
    d['log_px'] = np.log(d.px)
    d['wet'] = d.planet_date.dt.month.between(5, 11)
    d['days'] = d.days_to_nearest_train
    d['six_fold'], d['six_score'] = d.det, d.score_mean
    raw = raw_table(d, 'six_fold')
    raw.to_csv(out / 'raw_by_exposure.csv', index=False)
    click.echo(f'{len(d)} clear held-out crown-dates of {d.tag.nunique()} crowns\n\n'
               'Share detected by the crown\'s labels on training dates (six-fold run)\n'
               + raw.to_string(index=False, float_format='{:.3f}'.format))

    known = d[d.n_train > 0].reset_index(drop=True)
    effects = []

    def effect(name, sub, dets):
        sub = sub.reset_index(drop=True)
        e = history_effect(sub, dets, bootstrap)
        e.insert(0, 'sample', name)
        e.insert(1, 'crown_dates', len(sub))
        e.insert(2, 'crowns', sub.tag.nunique())
        effects.append(e)
    for kind in ('leafless', 'flowering', 'none'):
        effect(f'six-fold, {kind}', known[known.kind == kind], ['six_fold'])

    # persistence and the detector on the same crown-dates, by days to training
    own = known.own_event.astype(bool)
    rows = []
    bins = pd.cut(known.days, [-1, 7, 14, 30, 10**6], labels=['0-7', '8-14', '15-30', '>30'])
    for b in ['all', *bins.cat.categories]:
        s = (bins == b) | (b == 'all')
        k = known[s].reset_index(drop=True)
        o_ = own[s].reset_index(drop=True)
        ms = {'detector': cm.Metrics(k.event, k.kind, k.six_fold, k.six_score, k.px),
              'persistence': cm.Metrics(k.event, k.kind, o_, o_.astype(float), k.px)}
        vals = {p: [] for p in ms}
        for w in cm.draws(k, bootstrap):
            for p, m in ms.items():
                vals[p].append(m(w))
        for p, v in vals.items():
            v = pd.DataFrame(v)
            for m in v:
                rows.append((b, len(k), p, m, *cm.interval(v[m])))
    pers = pd.DataFrame(rows, columns=['days', 'crown_dates', 'predictor', 'metric', 'value',
                                       'lo', 'hi'])
    pers.to_csv(out / 'persistence_same_crown_dates.csv', index=False)
    click.echo('\nDetector and persistence on the same crown-dates\n' + pers.assign(
        v=[f'{a:.3f} ({b:.3f}, {c:.3f})' for a, b, c in zip(pers.value, pers.lo, pers.hi)]).pivot(
        index=['days', 'crown_dates', 'predictor'], columns='metric', values='v').to_string())

    west = out / 'west_scores.npz'
    if west.exists():
        zw = np.load(west, allow_pickle=False)
        w = cm.crown_dates({k: zw[k] for k in names}, o['chips'], folds, classifications)
        key = ['chip', 'window', 'tag']
        m = known.merge(w[key + ['det', 'score_mean', 'event']], on=key, validate='one_to_one',
                        suffixes=('', '_w'))
        assert len(m) == len(known) and (m.event == m.event_w).all()
        m['west'], m['west_score'] = m.det_w.astype(bool), m.score_mean_w
        seen = m.chip.isin(Path(west_chips).read_text().split())
        touched = cm.halves_touched(o['chips'], folds.chip)
        m = m[~m.tag.isin(touched['left'] & touched['right'])]
        seen = seen[m.index]
        new = m[~seen]
        for kind in ('leafless', 'flowering', 'none'):
            for h, side in (('right', 'new to the west model'), ('left', 'seen by both models')):
                effect(f'new dates, {side}, {kind}', new[(new.window == h) & (new.kind == kind)],
                       ['six_fold', 'west'])
        cells = west_cells(m, seen, bootstrap)
        cells.to_csv(out / 'west_model_cells.csv', index=False)
        click.echo('\nWest-trained checkpoint and six-fold run\n' + cells.assign(
            v=[f'{a:.3f} ({b:.3f}, {c:.3f})' for a, b, c in zip(cells.value, cells.lo, cells.hi)]
        ).pivot(index=['sample', 'crown_dates', 'model'], columns='metric', values='v').to_string())
    else:
        click.echo(f'\n{west} is missing: run `score` for the control and the cells')
    effects = pd.concat(effects)
    effects.to_csv(out / 'history_effects.csv', index=False)
    click.echo('\nChange in the chance of detection with the crown\'s history, at equal species, '
               'season and size\n' + effects.to_string(index=False, float_format='{:.3f}'.format))
    (out / 'report.json').write_text(json.dumps(dict(
        six_fold_cache=str(six_fold_cache), chips=str(o['chips']), min_clear=min_clear,
        bootstrap=bootstrap, crown_dates=len(d))))


def west_cells(m, seen, n_boot):
    """Metrics of both models per half on the dates the west model never saw, their
    west - east differences, and the difference between models of that."""
    masks = {'new dates, west': ~seen & (m.window == 'left'),
             'new dates, east': ~seen & (m.window == 'right'),
             'seen dates, east': seen & (m.window == 'right')}
    prior = m.own_event
    models = {'west': (m.west, m.west_score), 'six_fold': (m.six_fold, m.six_score)}
    ms = {(s, k): cm.Metrics(m.event[q], m.kind[q], det[q], sc[q], m.px[q], prior[q])
          for s, q in masks.items() for k, (det, sc) in models.items()}
    vals = {}
    for w in cm.draws(m, n_boot):
        v = {k: pd.Series(f(w[masks[k[0]].to_numpy()])) for k, f in ms.items()}
        for k in models:
            v[('west - east, new dates', k)] = (v[('new dates, west', k)]
                                                - v[('new dates, east', k)])
        v[('west - east, new dates', 'west - six_fold')] = (
            v[('west - east, new dates', 'west')] - v[('west - east, new dates', 'six_fold')])
        for k, s in v.items():
            vals.setdefault(k, []).append(s)
    rows = []
    for (s, k), ss in vals.items():
        t = pd.DataFrame(ss)
        n = int(masks[s].sum()) if s in masks else int((~seen).sum())
        for c in t:
            rows.append((s, n, k, c, *cm.interval(t[c])))
    return pd.DataFrame(rows, columns=['sample', 'crown_dates', 'model', 'metric', 'value',
                                       'lo', 'hi'])


if __name__ == '__main__':
    cli()
