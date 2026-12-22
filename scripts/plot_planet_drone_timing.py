#!/usr/bin/env python
"""Does Planet recover the timing of events, even where it misses single ones?

Held-out part: the share of crowns the Planet Mask R-CNN flags on each date
against the share the drone labels as in an event, for the whole plot and per
species, from the temporal cross-validation (every date is scored by a model
whose training chips exclude that date). It is compared with two baselines
that use no image of the date itself: the drone share on the nearest date
outside the fold (persistence) and the drone share at the same season in
other years (climatology).

Full-record part (not held out): peak dates and their year-to-year shifts,
from the curve fits of `drone_planet_phenology.py fit`.

Writes planet_drone_timing.{pdf,png}, its caption, and tables to OUTDIR.
"""
import json
from pathlib import Path

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import drone_planet_phenology as dp  # noqa: E402

FITS = dp.DEFAULT_OUT / 'materials'
FOLDS = Path(__file__).resolve().parents[1] / 'config' / 'temporal_folds_20261012.csv'
CLIM_SD = 15        # days, Gaussian weight of the climatology baseline
MIN_CROWNS, MIN_DATES, MIN_EVENTS = 5, 20, 20
SCRIPT = 'scripts/plot_planet_drone_timing.py'


def load_cv():
    """Held-out crown-dates with drone event type, Planet call and fold."""
    a = pd.read_pickle(dp.PRES / 'temporal_eval_crowns_species.pkl')
    days = pd.read_csv(dp.PRES / 'temporal_eval_crowns.csv',
                       usecols=['chip', 'window', 'tag', 'days'])
    a = a.merge(days.drop_duplicates(['chip', 'window', 'tag']),
                on=['chip', 'window', 'tag'], how='left')
    a['date'] = pd.to_datetime(a['date'].astype(str).str.replace('_', '-'))
    f = pd.read_csv(FOLDS)
    f['date'] = pd.to_datetime(f['drone_dates'].str.split('[;,| ]').str[0])
    assert f.groupby('date')['fold'].nunique().max() == 1
    a['fold'] = a['date'].map(f.groupby('date')['fold'].first())
    assert a['fold'].notna().all()
    a['event'] = a['kind'] != 'none'
    a['decid'] = a['kind'] == 'deciduous'
    a['flower'] = a['kind'] == 'flowering'
    a['planet'] = a['det'].astype(float)
    return a


def dated_shares(x, min_n=5):
    """Drone and Planet shares per date, with the two baselines."""
    s = x.groupby('date').agg(
        n=('event', 'size'), event=('event', 'mean'), decid=('decid', 'mean'),
        flower=('flower', 'mean'), planet=('planet', 'mean'),
        fold=('fold', 'first'), days=('days', 'median'))
    s = s[s['n'] >= min_n]
    pers, clim = [], []
    for d, r in s.iterrows():
        o = s[s['fold'] != r['fold']]
        gap = np.abs((o.index - d).days.values)
        pers.append(o['event'].iloc[gap.argmin()] if len(o) else np.nan)
        oy = o[o.index.year != d.year]
        k = np.abs((oy.index.dayofyear.values - d.dayofyear + 182) % 365 - 182)
        w = np.exp(-0.5 * (k / CLIM_SD) ** 2)
        clim.append(np.sum(w * oy['event'].values) / w.sum()
                    if w.sum() > 1e-3 else np.nan)
    return s.assign(persistence=pers, climatology=clim)


def month_removed(s, a='event', b='planet'):
    m = s.index.month
    return (s[a] - s.groupby(m)[a].transform('mean')).corr(
        s[b] - s.groupby(m)[b].transform('mean'))


def partial(s):
    """Correlation of the shares after regressing out both baselines."""
    q = s.dropna(subset=['persistence', 'climatology'])
    X = np.c_[np.ones(len(q)), q['persistence'], q['climatology']]
    r = [q[c] - X @ np.linalg.lstsq(X, q[c], rcond=None)[0]
         for c in ('event', 'planet')]
    return np.corrcoef(*r)[0, 1]


def boot(s, fn, n, rng):
    """95% interval, resampling year-months of dates."""
    b = s.index.to_period('M').astype(str)
    g = {k: s[b == k] for k in np.unique(b)}
    keys = list(g)
    v = [fn(pd.concat([g[k] for k in rng.choice(keys, len(keys))]))
         for _ in range(n)]
    return [round(float(q), 3) for q in np.nanpercentile(v, [2.5, 97.5])]


def summarize(s, n_boot, rng):
    r = {c: float(s['event'].corr(s[c]))
         for c in ('planet', 'persistence', 'climatology')}
    return {'n_dates': len(s), **{f'r_{k}': round(v, 3) for k, v in r.items()},
            'r_planet_ci': boot(s, lambda z: z['event'].corr(z['planet']), n_boot, rng),
            'r_planet_month_removed': round(float(month_removed(s)), 3),
            'r_decid': round(float(s['decid'].corr(s['planet'])), 3),
            'r_decid_ci': boot(s, lambda z: z['decid'].corr(z['planet']), n_boot, rng),
            'r_flower': round(float(s['flower'].corr(s['planet'])), 3),
            'r_flower_ci': boot(s, lambda z: z['flower'].corr(z['planet']), n_boot, rng),
            'partial': round(float(partial(s)), 3),
            'partial_ci': boot(s, partial, n_boot, rng)}


def species_table(a):
    rows = []
    for sp, x in a[a['latin'].notna()].groupby('latin'):
        if not str(sp).strip() or x['tag'].nunique() < MIN_CROWNS:
            continue
        s = dated_shares(x, min_n=MIN_CROWNS)
        if len(s) < MIN_DATES or x['event'].sum() < MIN_EVENTS:
            continue
        rows.append({
            'species': sp, 'n_dates': len(s), 'n_crowns': x['tag'].nunique(),
            'n_events': int(x['event'].sum()), 'n_flower': int(x['flower'].sum()),
            'n_decid': int(x['decid'].sum()),
            'r_event': s['event'].corr(s['planet']),
            'r_decid': s['decid'].corr(s['planet']) if x['decid'].sum() >= MIN_EVENTS else np.nan,
            'r_flower': s['flower'].corr(s['planet']) if x['flower'].sum() >= MIN_EVENTS else np.nan,
            'r_event_month_removed': month_removed(s),
            'r_persistence': s['event'].corr(s['persistence']),
            'r_climatology': s['event'].corr(s['climatology'])})
    return pd.DataFrame(rows).sort_values('r_event', ascending=False)


@click.command()
@click.option('--outdir', type=click.Path(path_type=Path),
              default=dp.FLOWER / 'figs' / '20261222_paper', show_default=True)
@click.option('--n-boot', default=1000, show_default=True)
def main(outdir, n_boot):
    mat = outdir / 'materials'
    mat.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    a = load_cv()
    s = dated_shares(a)
    out = {'held_out_all': summarize(s, n_boot, rng),
           'held_out_ge15d': summarize(s[s['days'] >= 15], n_boot, rng),
           'date_range': [str(s.index.min().date()), str(s.index.max().date())],
           'median_crowns_per_date': float(a.groupby('date')['tag'].nunique().median())}
    sp = species_table(a)
    out['species'] = {'n': len(sp), **{
        c: {'n': int(sp[c].notna().sum()), 'median': round(float(sp[c].median()), 3),
            'n_ge_0.5': int((sp[c] >= 0.5).sum())}
        for c in sp.columns if c.startswith('r_')}}

    cmp = pd.read_csv(FITS / 'phenology_fit_compare.csv')
    cmp = cmp[(cmp['source'] == 'mrcnn') & cmp['both_resolved']]
    ys = pd.read_csv(FITS / 'phenology_fit_year_shifts.csv')
    err, ref = (ys['shift_planet'] - ys['shift_drone']).abs(), ys['shift_drone'].abs()
    out['peaks'] = {t: {'n': len(g), 'median_abs_days': round(float(g['dpeak'].abs().median()), 1),
                        'within_21d': int((g['dpeak'].abs() <= 21).sum())}
                    for t, g in cmp.groupby('type')}
    out['year_shifts'] = {
        'n': len(ys), 'n_species': int(ys['species'].nunique()),
        'r': round(float(ys['shift_drone'].corr(ys['shift_planet'])), 3),
        'median_abs_error': round(float(err.median()), 1),
        'median_abs_error_usual_date': round(float(ref.median()), 1),
        'rmse': round(float((err ** 2).mean() ** .5), 1),
        'rmse_usual_date': round(float((ref ** 2).mean() ** .5), 1)}
    s.to_csv(mat / 'timing_held_out_plot.csv')
    sp.to_csv(mat / 'timing_held_out_species.csv', index=False)
    (mat / 'timing_summary.json').write_text(json.dumps(out, indent=1))
    click.echo(json.dumps(out, indent=1))

    fig, ax = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True,
                           gridspec_kw={'width_ratios': [1.5, 1]})
    A, B, C, D = ax.ravel()
    A.plot(s.index, 100 * s['event'], 'o-', color=dp.INK, ms=4, lw=0.9, label='Drone labels')
    A.plot(s.index, 100 * s['planet'], 's-', color=dp.C_PLANET, ms=4, lw=0.9,
           label='PlanetScope, held-out dates')
    A.set_ylabel('Crowns in an event (%)')
    A.set_ylim(0)
    A.legend(frameon=False, fontsize=9)
    cols = [('r_event', 'Either\nevent', dp.INK), ('r_decid', 'Leafless', dp.C_DECID),
            ('r_flower', 'Flowering', dp.C_FLOWER),
            ('r_persistence', 'Nearest\ndate', '#8a8a8a'),
            ('r_climatology', 'Usual\nseason', '#8a8a8a')]
    for i, (c, _, col) in enumerate(cols):
        v = sp[c].dropna()
        B.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=16, color=col, alpha=0.6, lw=0)
        B.plot([i - 0.3, i + 0.3], [v.median()] * 2, color=dp.INK, lw=2)
    B.axvline(2.5, color='#8a8a8a', lw=0.8, ls=':')
    B.axhline(0, color='#8a8a8a', lw=0.8)
    B.set_xticks(range(len(cols)), [c[1] for c in cols], fontsize=8.5)
    B.set_ylabel('Correlation with drone series (r)')
    for t, col, mk, lab in (('decid', dp.C_DECID, 'o', 'Leafless'),
                            ('flower', dp.C_FLOWER, '^', 'Flowering')):
        g = cmp[cmp['type'] == t]
        C.scatter(g['drone_peak'], g['dpeak'], s=30, color=col, marker=mk, alpha=0.8, lw=0, label=lab)
    C.axhspan(-21, 21, color='#eeeeee', zorder=0)
    C.axhline(0, color='#8a8a8a', lw=0.8)
    C.set_xticks([1, 60, 121, 182, 244, 305], ['Jan', 'Mar', 'May', 'Jul', 'Sep', 'Nov'])
    C.set_xlabel('Peak date from drone')
    C.set_ylabel('PlanetScope minus drone (days)')
    C.legend(frameon=False, fontsize=9)
    lim = 1.05 * ys[['shift_drone', 'shift_planet']].abs().max().max()
    D.plot([-lim, lim], [-lim, lim], color='#8a8a8a', lw=0.8)
    D.scatter(ys['shift_drone'], ys['shift_planet'], s=16, color=dp.C_PLANET, alpha=0.6, lw=0)
    D.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel='Drone: shift from usual peak (days)',
          ylabel='PlanetScope: shift (days)')
    for x, l in zip(ax.ravel(), 'abcd'):
        dp.style(x)
        x.set_title(l, loc='left', fontweight='bold', fontsize=11)
    dp.save(fig, outdir, 'planet_drone_timing')


if __name__ == '__main__':
    main()
