#!/usr/bin/env python
"""Test the estimated chance of a clear Planet view on a year it has not seen.

"Observed" half of "Test observability and detection on a held-out year" in
docs/paper_upcoming_work.md. The chance that a crown has at least one fully
clear view, by start date and duration of an event, is estimated from the years
before --year only. It is then compared with the drone episodes of --year
(drone_event_durations.find_episodes): which of them had a clear view?

Two estimates:
  crowns  share of crown-years with a clear view in the window, over the
          species' own crowns and the full years --calib-start to --year - 1.
          The method behind Fig. 4 (plot_ocm_observability.py), but windows are
          placed by start date, and windows cut off by the end of the
          calibration years are left out instead of being shortened.
  nsrdb   the NSRDB observability model fitted to BCI crowns, with the weather,
          the Planet catalog (pass rates and pass times) and the scenes it is
          fitted to all cut at --year. The 22-site fit is not offered: its cloud
          masks start in October 2023 and most are from 2025 and 2026. The form
          of the model was chosen with later data; see the docs.

An episode has two windows, both reported:
  positive  first to last positive flight, both days included (shortest)
  flanking  the days between the negative flights on either side (longest)

Crowns share clouds, so intervals resample blocks of days (--block), with all
crowns of a day kept together, never single events:
  expected range  the held-out episodes placed on calendars put together from
                  blocks of the calibration years at the same time of year: what
                  the observed share would be in a year like those
  observed range  blocks of the held-out year itself, each taken from within
                  --shift days of its place
For nsrdb the expected range draws one independent sky a day for all crowns.

`Detected` (a square in the figure) needs --detections, a CSV with columns tag,
date (of the Planet scene) and detected (0/1), from a detector trained WITHOUT
the held-out year. Without it nothing about detection is drawn or reported.

The crown outlines enter through --crown-series, the output of
build_crown_pixel_series.py for one outline set.

    python scripts/held_out_year_observability.py --outdir DIR
"""
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drone_event_durations as de  # noqa: E402
import drone_planet_phenology as dp  # noqa: E402
import observability_model as om  # noqa: E402
import site_observability as so  # noqa: E402

DEFAULT_OUT = de.FLOWER / 'figs' / '20261228_held_out_observability'
WINDOWS = {'positive': 'first to last positive flight',
           'flanking': 'between the flanking negative flights'}
SOURCE = {'crowns': 'crown views', 'nsrdb': 'NSRDB model'}
COLOR = {'flower': '#d6604d', 'decid': '#8c510a'}
MARKER = {'flower': 'o', 'decid': 'D'}


# ------------------------------------------------------------ clear views

def load_views(path, tags, start, end, min_clear):
    """(tags found, bool crowns x days, days): a fully clear view that day."""
    z = np.load(path, allow_pickle=True)
    crowns = pd.DataFrame(json.loads(str(z['crowns'])))
    date = pd.to_datetime(pd.DataFrame(json.loads(str(z['scenes']))).date)
    days = pd.date_range(start, min(pd.Timestamp(end), date.max()))
    ok = (z['obs_n_px'] > 0) & (z['obs_n_clear'] >= min_clear * z['obs_n_px'])
    day = (date - days[0]).dt.days.values[z['obs_scene'][ok]]
    crown = z['obs_crown'][ok]
    keep = (day >= 0) & (day < len(days))
    v = np.zeros((len(crowns), len(days)), bool)
    v[crown[keep], day[keep]] = True
    rows = crowns.reset_index().drop_duplicates('tag', keep=False).set_index('tag')['index']
    found = [t for t in tags if t in rows.index]
    return found, v[rows[found].values], days


def cumulative(v):
    return np.concatenate([np.zeros((len(v), 1), int), np.cumsum(v, 1)], 1)


def crown_background(v, days, years, wmax):
    """P[w - 1, s]: share of crown-years with a view in the w days from day of
    year s (0-364), over windows that end within `days`."""
    c = cumulative(v)
    P = np.full((wmax, om.DAYS), np.nan)
    starts = np.array([days.get_loc(pd.Timestamp(f'{y}-01-01')) for y in years])
    for s in range(om.DAYS):
        for w in range(1, wmax + 1):
            a = starts + s
            a = a[a + w <= v.shape[1]]
            P[w - 1, s] = ((c[:, a + w] - c[:, a]) > 0).mean()
    return P


@contextmanager
def before(cutoff, series):
    """site_observability with weather, catalog and crown series cut at cutoff."""
    keep = so.catalog, so.weather, so.CROWN_SERIES
    cat, wea = so.catalog, so.weather
    so.catalog = lambda site: (lambda c: c[c.time < cutoff].reset_index(drop=True))(cat(site))
    so.weather = lambda site, source: (lambda w: w[w.index < cutoff])(wea(site, source))
    so.CROWN_SERIES = series
    try:
        yield
    finally:
        so.catalog, so.weather, so.CROWN_SERIES = keep


def nsrdb_daily(cutoff, series):
    """P(j clear views) by day of year, from data before cutoff only."""
    with before(cutoff, series):
        scenes = so.bci_scenes()
        w = so.weather('bci', 'nsrdb')
        x = so.scene_weather('bci', scenes, w, 'nsrdb')
        ok = x.notna().all(axis=1).values
        coef = so.fit(so.design(x[ok]), scenes.seen.values[ok])
        passes = so.pass_chance('bci', end=cutoff)
        clear = so.clear_chance('bci', 'nsrdb', coef)
        info = dict(coef=dict(zip(('intercept', *so.PREDICTORS), coef.round(3).tolist())),
                    scenes=int(ok.sum()), scenes_to=str(scenes.time[ok].max()),
                    weather=[str(w.index.min()), str(w.index.max())],
                    passes=[so.COMPLETE_FROM, str(so.catalog('bci').time.max())],
                    max_chance_of_two_passes=float(passes[:, 2:].sum(1).max()))
    return om.daily_views(passes, clear, so.RHO), info


def nsrdb_background(daily, wmax):
    """The model's P[w - 1, s] with windows placed by start date."""
    P = np.zeros((wmax, om.DAYS))
    for w in range(1, wmax + 1):  # at_least() is by center: start = center - w // 2
        P[w - 1] = np.roll(om.at_least(daily, w, 1), -(w // 2))
    return P


# --------------------------------------------------------------- episodes

def held_out_episodes(d, kind, year, threshold, bridge, max_gap):
    """Episodes that start in the year, with both windows (start, days)."""
    ep = de.find_episodes(d, kind, threshold, bridge, max_gap)
    ep = ep[ep['first'].dt.year == year].copy()
    ep['positive_start'] = ep['first']
    ep['positive_days'] = ep['lo'] + 1
    ep['flanking_start'] = ep['before'] + pd.Timedelta(days=1)
    ep['flanking_days'] = ep['hi'] - 1
    return ep.sort_values(['first', 'tag']).reset_index(drop=True)


def add_labels(ep, kind):
    """Hand labels (training ones included) between first and last positive flight."""
    lab = de.load_labels()
    yes = (lab['fl'] == 2) if kind == 'flower' else (lab['leaf'] < 50)
    lab = lab.assign(yes=yes)
    n, k = [], []
    for r in ep.itertuples():
        g = lab[(lab.tag == r.tag) & (lab.date >= r.first) & (lab.date <= r.last)]
        n.append(len(g))
        k.append(int(g.yes.sum()))
    return ep.assign(labels_inside=n, labels_yes=k)


def windows_on(ep, window, row_of, origin):
    """Row in the view matrix, first day index and length of each episode."""
    start = (ep[f'{window}_start'] - origin).dt.days.values
    return ep['tag'].map(row_of).values, start, ep[f'{window}_days'].astype(int).values


def any_view(c, row, start, n):
    return (c[row, start + n] - c[row, start]) > 0


# -------------------------------------------------------------- intervals

def resampled(v, row, start, n, block, draws, rng, pick):
    """Which episodes are seen on `draws` calendars made of blocks of days.

    pick(target day indices, rng) gives the days a block is taken from. All
    crowns of a day stay together."""
    lo, hi = start.min(), (start + n).max()
    out = np.zeros((draws, len(row)), bool)
    for i in range(draws):
        src = np.empty(hi - lo, int)
        a = -int(rng.integers(block))  # random place of the block edges
        while a < hi - lo:
            t = np.arange(max(a, 0), min(a + block, hi - lo))
            src[t] = pick(lo + t, rng)
            a += block
        out[i] = any_view(cumulative(v[:, src]), row, start - lo, n)
    return out


def from_years(days, years, last):
    """Blocks from the same dates of a random calibration year."""
    def pick(t, rng):
        while True:
            back = pd.DateOffset(years=int(days[t[0]].year - rng.choice(years)))
            s = days.get_loc(days[t[0]] - back) + np.arange(len(t))
            if s[0] >= 0 and s[-1] <= last:
                return s
    return pick


def from_nearby(shift, lo, hi):
    """Blocks from within `shift` days of their place, inside [lo, hi]."""
    def pick(t, rng):
        a, b = max(-shift, lo - t[0]), min(shift, hi - t[-1])
        return t + (int(rng.integers(a, b + 1)) if b >= a else 0)
    return pick


def one_sky(daily, days, row, start, n, draws, rng):
    """Episodes seen when all crowns share one independent sky per day."""
    q = 1 - daily[so.doy_index(days), 0]
    c = np.concatenate([np.zeros((draws, 1), int),
                        np.cumsum(rng.random((draws, len(q))) < q, 1)], 1)
    return (c[:, start + n] - c[:, start]) > 0


def interval(x):
    return np.nanpercentile(x, [2.5, 97.5])


# ---------------------------------------------------------------- figures

def draw_map(ax, P, ep, window, wmax, detected):
    im = ax.imshow(P, origin='lower', aspect='auto', cmap='Greys_r', vmin=0, vmax=1,
                   extent=[0, om.DAYS, 0.5 / 7, (len(P) + 0.5) / 7])
    for kind, e in ep.groupby('kind'):
        e = e.assign(x=e[f'{window}_start'].dt.dayofyear - 1, y=e[f'{window}_days'] / 7)
        g = e.groupby(['x', 'y', f'seen_{window}']).size().reset_index(name='n')
        both = g.duplicated(['x', 'y'], keep=False)
        # observed and unobserved events with one window: side by side
        g['x'] += np.where(both, np.where(g[f'seen_{window}'], 3, -3), 0)
        size = 26 * g.n
        ax.scatter(g.x, g.y, s=size, marker=MARKER[kind], color=COLOR[kind],
                   edgecolor='white', lw=0.7, zorder=4)
        s = g[f'seen_{window}'].values.astype(bool)
        ring = (np.sqrt(size[s]) + 7) ** 2
        ax.scatter(g.x[s], g.y[s], s=ring, facecolor='none', edgecolor='white', lw=3.2, zorder=2)
        ax.scatter(g.x[s], g.y[s], s=ring, facecolor='none', edgecolor='#2166ac', lw=1.5, zorder=3)
        if detected:
            f = e[e[f'detected_{window}']].groupby(['x', 'y']).size()
            for (x, y), k in f.items():
                ax.scatter(x, y, s=(np.sqrt(26 * k) + 13) ** 2, marker='s', facecolor='none',
                           edgecolor='#1b7837', lw=1.5, zorder=3)
    first = [pd.Timestamp(f'2021-{m:02d}-01') for m in range(1, 13)]
    ax.set_xticks([t.dayofyear - 1 for t in first], [t.strftime('%b') for t in first])
    ax.set_xlim(0, om.DAYS)
    ax.set_yticks(np.arange(0, wmax / 7, 2))
    ax.set_ylim(-0.5, wmax / 7)  # room for symbols of one-day windows
    return im


def figure(outdir, name, P, res, ep, year, wmax, detected, title, source):
    kinds = [k for k in ('flower', 'decid') if (ep.kind == k).any()]
    fig = plt.figure(figsize=(12.5, 8.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.018, 0.34], wspace=0.09, hspace=0.24,
                          left=0.065, right=0.985, top=0.9, bottom=0.12)
    for i, (window, text) in enumerate(WINDOWS.items()):
        ax = fig.add_subplot(gs[i, 0])
        im = draw_map(ax, P, ep, window, wmax, detected)
        ax.set_title(f'({"ab"[i]}) {text[0].upper() + text[1:]}', loc='left', fontsize=10.5)
        ax.set_ylabel('event duration (weeks)', fontsize=10)
        if i:
            ax.set_xlabel(f'start of the event ({year})', fontsize=10)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[i, 1]))
        cb.ax.tick_params(labelsize=8)
        cb.set_label('estimated chance of a clear view', fontsize=8.5, labelpad=5)
        if not i:
            handles = [ax.scatter([], [], s=40, marker=MARKER[k], color=COLOR[k], edgecolor='white',
                                  label=f'{de.NAME[k]} ({(ep.kind == k).sum()} drone episodes)')
                       for k in kinds]
            handles.append(ax.scatter([], [], s=95, facecolor='none', edgecolor='#2166ac', lw=1.5,
                                      label='had a clear view (observed)'))
            if detected:
                handles.append(ax.scatter([], [], s=110, marker='s', facecolor='none',
                                          edgecolor='#1b7837', lw=1.5, label='also detected'))
            ax.legend(handles=handles, loc='upper right', fontsize=8.5, framealpha=0.9)
        bx = fig.add_subplot(gs[i, 2])
        pos = bx.get_position()
        bx.set_position([pos.x0 + 0.07, pos.y0, pos.width - 0.07, pos.height])
        r = res[(res.window == window) & (res.source == source) & (res.min_flights == 1)]
        for j, k in enumerate(kinds):
            q = r[r.kind == k].iloc[0]
            for off, m, lo, hi, c, fill in (
                    (-0.13, q.predicted, q.expected_lo, q.expected_hi, '0.45', 'white'),
                    (0.13, q.observed, q.observed_lo, q.observed_hi, COLOR[k], COLOR[k])):
                bx.plot([j + off] * 2, [lo, hi], color=c, lw=2)
                bx.plot(j + off, m, 'o', color=c, mfc=fill, ms=7, mew=1.8)
                bx.text(j + off + (0.07 if off > 0 else -0.07), m, f'{m:.2f}', fontsize=8.5,
                        va='center', ha='left' if off > 0 else 'right', color=c)
        bx.set_xticks(range(len(kinds)), [de.NAME[k] for k in kinds], fontsize=9.5)
        bx.set_xlim(-0.6, len(kinds) - 0.4)
        bx.set_ylim(0, 1.03)
        bx.set_ylabel('share of events with a clear view', fontsize=9.5)
        dp.style(bx)
        if not i:
            bx.plot([], [], 'o-', color='0.45', mfc='white', lw=2, label='estimated')
            bx.plot([], [], 'o-', color='0.1', lw=2, label=f'observed, {year}')
            bx.legend(loc='lower left', fontsize=8.5, frameon=False)
    fig.text(0.065, 0.95, title, fontsize=12)
    dp.save(fig, outdir, name)


def calibration(v, days, year, backgrounds, durations, block, shift, draws, rng):
    """All windows of the held-out year, not only the episodes: estimated chance
    against the share of crowns with a view, in bins of the estimated chance."""
    o = days.get_loc(pd.Timestamp(f'{year}-01-01'))
    end = min(o + 365, v.shape[1])
    s = np.concatenate([np.arange(0, end - o - w + 1) for w in durations])
    n = np.concatenate([np.full(max(end - o - w + 1, 0), w) for w in durations])

    def share(m):
        c = cumulative(m)
        return ((c[:, s + n] - c[:, s]) > 0).mean(0)
    pick = from_nearby(shift, o, end - 1)
    real, boot = share(v[:, o:end]), []
    for _ in range(draws):
        src, a = np.empty(end - o, int), -int(rng.integers(block))
        while a < end - o:
            t = np.arange(max(a, 0), min(a + block, end - o))
            src[t] = pick(o + t, rng)
            a += block
        boot.append(share(v[:, src]))
    boot, rows = np.array(boot), []
    for source, P in backgrounds.items():
        p = P[n - 1, s]
        b = np.minimum((p * 10).astype(int), 9)
        for k in np.unique(b):
            m = b == k
            lo, hi = interval(boot[:, m].mean(1))
            rows.append(dict(source=source, bin=k / 10, windows=int(m.sum()),
                             estimated=p[m].mean(), observed=real[m].mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def figure_calibration(outdir, name, cal, ep, title):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7), sharey=True)
    for ax, (source, g) in zip(axes, cal.groupby('source', sort=False)):
        ax.plot([0, 1], [0, 1], color='0.6', lw=1)
        ax.errorbar(g.estimated, g.observed, [np.maximum(g.observed - g.lo, 0),
                                             np.maximum(g.hi - g.observed, 0)],
                    fmt='o', color='#2a78d6', ms=5, lw=1.4, label='all windows of the year')
        for kind, e in ep.groupby('kind'):
            for window, fill in (('positive', COLOR[kind]), ('flanking', 'white')):
                ax.plot(e[f'p_{source}_{window}'].mean(), e[f'seen_{window}'].mean(),
                        MARKER[kind], color=COLOR[kind], mfc=fill, ms=8, mew=1.6,
                        label=f'{de.NAME[kind]} episodes, {window} flights')
        ax.set_title(SOURCE[source], loc='left', fontsize=10.5)
        ax.set_xlabel('estimated chance of a clear view', fontsize=9.5)
        ax.set_xlim(0, 1.03)
        ax.set_ylim(0, 1.03)
        dp.style(ax)
    axes[0].set_ylabel('share with a clear view in the held-out year', fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, ncol=3,
               loc='upper center', bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, x=0.07, ha='left', fontsize=11)
    dp.save(fig, outdir, name)


# -------------------------------------------------------------------- run

@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_OUT,
              show_default=True)
@click.option('--nc4', 'nc4s', multiple=True, default=dp.NC4S, show_default=True,
              type=click.Path(exists=True, dir_okay=False),
              help='Drone classification tables (crown_classifications*.nc4).')
@click.option('--crown-series', default=de.CROWN_SERIES, show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help='Planet pixels of the crowns, built from one outline set.')
@click.option('--species', multiple=True, default=('Dipteryx oleifera',), show_default=True)
@click.option('--kind', 'kinds', multiple=True, type=click.Choice(['flower', 'decid']),
              default=('flower', 'decid'), show_default=True)
@click.option('--year', default=2025, show_default=True, help='Held-out year.')
@click.option('--calib-start', default=2020, show_default=True, help='First year of the estimate.')
@click.option('--threshold', default=0.5, show_default=True)
@click.option('--bridge', default=0, show_default=True)
@click.option('--max-gap', default=14, show_default=True)
@click.option('--min-clear', default=1.0, show_default=True)
@click.option('--detections', type=click.Path(exists=True, dir_okay=False), default=None,
              help='CSV of tag, date, detected from a detector trained without the held-out year.')
@click.option('--labels/--no-labels', default=True, show_default=True,
              help='Count hand labels inside each episode.')
@click.option('--block', default=14, show_default=True, help='Days per resampled block.')
@click.option('--shift', default=21, show_default=True)
@click.option('--draws', default=2000, show_default=True)
@click.option('--seed', default=0, show_default=True)
def main(outdir, nc4s, crown_series, species, kinds, year, calib_start, threshold, bridge, max_gap,
         min_clear, detections, labels, block, shift, draws, seed):
    outdir.mkdir(parents=True, exist_ok=True)
    years = np.arange(calib_start, year)
    if len(years) < 2:
        raise click.ClickException('the estimate needs at least two years before --year')
    d = dp.load_drone_crowns(nc4s)
    d = d[d['date'] >= de.WEEKLY_START]
    det = None
    if detections:
        det = pd.read_csv(detections, parse_dates=['date'])
        det = det[det['detected'].astype(bool)][['tag', 'date']]
    daily, info = nsrdb_daily(f'{year}-01-01', crown_series)
    click.echo(f'NSRDB model, data before {year} only: {info}')
    results, by_year, params = [], [], {k: str(v) for k, v in click.get_current_context().params.items()}
    (outdir / 'params.json').write_text(json.dumps(params | {'nsrdb': info}, indent=1))

    for sp in species:
        rng = np.random.default_rng(seed)
        g = d[d.species == sp]
        tags = np.sort(g.tag.unique())
        found, v, days = load_views(crown_series, tags, f'{calib_start}-01-01',
                                    f'{year + 1}-12-31', min_clear)
        row_of = {t: i for i, t in enumerate(found)}
        last = days.get_loc(pd.Timestamp(f'{year}-01-01')) - 1  # last calibration day
        eps = []
        for kind in kinds:
            e = held_out_episodes(g, kind, year, threshold, bridge, max_gap)
            n_all, n_open, n_off = len(e), int(e.open.sum()), int((~e.tag.isin(found)).sum())
            e = e[~e.open & e.tag.isin(found)].reset_index(drop=True)
            click.echo(f'\n{sp}, {de.NAME[kind]}: {n_all} episodes start in {year}; {n_open} open '
                       f'and {n_off} on crowns without Planet pixels left out; {len(e)} used on '
                       f'{e.tag.nunique()} of {len(tags)} crowns; {(e.span_flights == 1).sum()} '
                       f'on a single flight')
            if e['flanking_start'].dt.year.lt(year).any():
                click.echo(f'  warning: a flanking window starts before {year}, inside the estimate')
            if len(e):
                eps.append(add_labels(e, kind) if labels else e)
        if not eps:
            click.echo(f'{sp}: nothing to test')
            continue
        ep = pd.concat(eps, ignore_index=True)
        wmax = int(max(ep.flanking_days.max(), 70)) + 7
        back = {'crowns': crown_background(v[:, :last + 1], days[:last + 1], years, wmax),
                'nsrdb': nsrdb_background(daily, wmax)}
        c = cumulative(v)
        for window in WINDOWS:
            row, start, n = windows_on(ep, window, row_of, days[0])
            ep[f'seen_{window}'] = any_view(c, row, start, n)
            ep[f'views_{window}'] = c[row, start + n] - c[row, start]
            i = so.doy_index(ep[f'{window}_start'])
            for source, P in back.items():
                ep[f'p_{source}_{window}'] = P[n - 1, i]
            if det is not None:
                hit = []
                for r, a, k in zip(row, start, n):
                    t = det.date[det.tag == found[r]]
                    j = (t - days[0]).dt.days.values
                    j = j[(j >= a) & (j < a + k)]
                    hit.append(bool(v[r, j].any()))  # only detections in a fully clear view
                ep[f'detected_{window}'] = hit

        for kind in ep.kind.unique():
            for window in WINDOWS:
                for min_flights in (1, 2):
                    e = ep[(ep.kind == kind) & (ep.span_flights >= min_flights)]
                    if not len(e):
                        continue
                    row, start, n = windows_on(e, window, row_of, days[0])
                    seen = e[f'seen_{window}'].values
                    past = resampled(v, row, start, n, block, draws, rng,
                                     from_years(days, years, last)).mean(1)
                    now = resampled(v, row, start, n, block, draws, rng,
                                    from_nearby(shift, last + 1, len(days) - 1)).mean(1)
                    sky = one_sky(daily, days, row, start, n, draws, rng).mean(1)
                    for source, exp in (('crowns', past), ('nsrdb', sky)):
                        lo, hi = interval(exp)
                        olo, ohi = interval(now)
                        below = [(1 + s.sum()) / (draws + 1) for s in
                                 (exp <= seen.mean() + 1e-9, exp >= seen.mean() - 1e-9)]
                        r = dict(species=sp, kind=kind, window=window, source=source,
                                 min_flights=min_flights, events=len(e), crowns=e.tag.nunique(),
                                 observed_n=int(seen.sum()), observed=seen.mean(),
                                 observed_lo=olo, observed_hi=ohi,
                                 predicted=e[f'p_{source}_{window}'].mean(),
                                 expected_lo=lo, expected_hi=hi, expected_mean=exp.mean(),
                                 p_two_sided=min(1, 2 * min(below)))
                        if det is not None:
                            r['detected_n'] = int(e[f'detected_{window}'].sum())
                        results.append(r)
                    if min_flights == 1:
                        for y in years:  # the same episodes on the dates of an earlier year
                            s = np.array([days.get_loc(t - pd.DateOffset(years=int(year - y)))
                                          for t in e[f'{window}_start']])
                            ok = s + n <= last + 1
                            by_year.append(dict(species=sp, kind=kind, window=window, year=int(y),
                                                events=int(ok.sum()), share=any_view(
                                                    c, row[ok], s[ok], n[ok]).mean()))
        slug = sp.lower().replace(' ', '_')
        ep.to_csv(outdir / f'episodes_{slug}_{year}.csv', index=False)
        np.savez_compressed(outdir / f'background_{slug}_before_{year}.npz', **back)
        res = pd.DataFrame(results)
        cal = calibration(v, days, year, back, [w for w in (7, 14, 28, 42) if w <= wmax], block,
                          shift, min(draws, 500), rng)
        cal.to_csv(outdir / f'calibration_{slug}_{year}.csv', index=False)
        for source, P in back.items():
            figure(outdir, f'held_out_{year}_{slug}_{source}', P, res[res.species == sp], ep, year,
                   wmax, det is not None,
                   f'{de.italic(sp)} ({len(found)} crowns), chance of a clear view estimated from '
                   f'{"crown views" if source == "crowns" else "the NSRDB model"}, data before {year}',
                   source)
        figure_calibration(outdir, f'held_out_{year}_{slug}_calibration', cal, ep,
                           f'{de.italic(sp)}, {year}')
        if labels:
            for kind, e in ep.groupby('kind'):
                x = e[e.labels_inside > 0]
                click.echo(f'{de.NAME[kind]}: {len(x)} of {len(e)} episodes have a hand label inside; '
                           f'{(x.labels_yes > 0).sum()} have one that confirms them')
        click.echo('\ncalibration over all windows of the year\n' + cal.round(2).to_string(index=False))

    res = pd.DataFrame(results)
    res.to_csv(outdir / 'summary.csv', index=False)
    pd.DataFrame(by_year).to_csv(outdir / 'same_episodes_in_earlier_years.csv', index=False)
    click.echo('\n' + res.round(2).to_string(index=False))
    if by_year:
        click.echo('\nThe same episodes on the dates of earlier years\n' + pd.DataFrame(by_year).pivot(
            index=['species', 'kind', 'window'], columns='year', values='share').round(2).to_string())
    if det is None:
        click.echo('\nNo --detections given: the detected half was not run.')


if __name__ == '__main__':
    main()
