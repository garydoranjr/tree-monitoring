#!/usr/bin/env python
"""Timing and duration of flowering and leafless events of single crowns,
from the drone classifications of the weekly flights.

Exploration for "Flowering event durations from drone classifications" in
docs/paper_upcoming_work.md: can the per-crown drone calls replace the
litter-trap durations as the likely event durations?

An episode is a run of consecutive flights on which the classifier calls the
crown flowering (or leafless), P > --threshold. With --bridge N, up to N
flights below the threshold inside a run are filled in. Only the weekly
record is used (2023-01-30 on). For each episode:

  lo       last positive flight - first positive flight: the shortest the
           display can have been
  hi       first negative flight after - last negative flight before: the
           longest it can have been
  mid      (lo + hi) / 2
  trap     7 days x number of positive flights, the way the trap events are
           measured (7 days x number of censuses with flowers)
  open     the run touches the start or end of the record, or the negative
           flight before or after it is more than --max-gap days away, so
           its length is not bounded; left out of the summaries

Subcommands:

  episodes   write the episode tables and per-species summaries
  check      score the calls and the episode lengths against manual labels
  trap-compare  trap censuses and drone flights with flowers on one time axis
  trap-kernel   fit how the trap curve lags the crown curve, undo it in another year
  compare    drone durations against trap durations (flowering) and against
             the 2014-2015 leaf-cover series (leafless)
  planet     share of drone episodes with at least one clear Planet view of
             the crown
  figures    raster of calls by crown, and duration distributions

Outputs go to --outdir (default FLOWER/figs/20261227_drone_durations).
"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore')
import drone_planet_phenology as dp  # noqa: E402

FLOWER = dp.FLOWER
DEFAULT_OUT = FLOWER / 'figs' / '20261227_drone_durations'
WEEKLY_START = pd.Timestamp('2023-01-30')
MATERIALS = FLOWER / 'figs' / '20261223_paper' / 'materials'
TRAP_EVENTS = MATERIALS / 'sp_flower_counts_annual_stats.csv'
LEAF_EVENTS = MATERIALS / 'decid_summary.csv'
CROWN_SERIES = FLOWER / 'crown_series_20261029' / 'crown_pixel_series.npz'
TAXA = FLOWER / 'data' / 'Condit_ValidBCITaxa.tab'
SYNONYMS = {'Quararibea stenophylla': 'Quararibea asterolepis',
            'Platymiscium dimorphandrum': 'Platymiscium pinnatum'}
PCOL = {'flower': 'p_flower', 'decid': 'p_decid'}
NAME = {'flower': 'flowering', 'decid': 'leafless'}
COLOR = {'flower': dp.C_FLOWER if hasattr(dp, 'C_FLOWER') else '#c0392b',
         'decid': dp.C_DECID if hasattr(dp, 'C_DECID') else '#8a6d3b'}


def load_weekly():
    d = dp.load_drone_crowns()
    d = d[d['date'] >= WEEKLY_START]
    return d


def find_episodes(d, kind, threshold=0.5, bridge=0, max_gap=14):
    """One row per episode of `kind` ('flower' or 'decid')."""
    prob = d.pivot(index='tag', columns='date', values=PCOL[kind])
    species = d.drop_duplicates('tag').set_index('tag')['species']
    dates = pd.DatetimeIndex(prob.columns)
    day = (dates - dates[0]).days.values
    rows = []
    for tag, p in zip(prob.index, prob.values):
        ok = np.isfinite(p)
        idx = np.nonzero(ok)[0]
        pos = p[idx] > threshold
        if not pos.any():
            continue
        if bridge:
            # fill runs of up to `bridge` negatives that lie between positives
            j = np.nonzero(pos)[0]
            for a, b in zip(j[:-1], j[1:]):
                if 1 < b - a <= bridge + 1:
                    pos[a:b] = True
        edges = np.diff(np.concatenate([[0], pos.astype(int), [0]]))
        for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
            first, last = idx[a], idx[b - 1]
            before = idx[a - 1] if a > 0 else None
            after = idx[b] if b < len(idx) else None
            # a long gap inside a run does not matter: the crown was in the
            # same state on both sides of it
            is_open = (before is None or after is None
                       or day[first] - day[before] > max_gap
                       or day[after] - day[last] > max_gap)
            lo = day[last] - day[first]
            hi = (day[after] - day[before]) if not (before is None or after is None) else np.nan
            vals = p[idx[a:b]]
            rows.append(dict(
                tag=tag, species=species[tag], kind=kind,
                first=dates[first], last=dates[last],
                before=dates[before] if before is not None else pd.NaT,
                after=dates[after] if after is not None else pd.NaT,
                flights=int((vals > threshold).sum()), span_flights=b - a,
                lo=lo, hi=hi, mid=(lo + hi) / 2, trap=7 * (b - a),
                max_p=vals.max(), mean_p=vals.mean(), open=bool(is_open)))
    ep = pd.DataFrame(rows)
    ep['mid_date'] = ep['first'] + (ep['last'] - ep['first']) / 2
    ep['doy'] = ep['mid_date'].dt.dayofyear
    return ep


def circ_mean_doy(doy):
    a = np.asarray(doy) * 2 * np.pi / 365.25
    m = np.arctan2(np.sin(a).mean(), np.cos(a).mean()) % (2 * np.pi)
    r = np.hypot(np.sin(a).mean(), np.cos(a).mean())
    return m * 365.25 / (2 * np.pi), r


def season_year(dates, kind):
    """Season label: calendar year for flowering; for leaf loss the year in
    which the dry season ends (July to June)."""
    dates = pd.DatetimeIndex(dates)
    return dates.year + ((dates.month >= 7) if kind == 'decid' else 0)


def crown_seasons(ep, kind):
    """Per crown and season: number of episodes, total positive flights and
    the span from the first to the last positive flight of the season."""
    e = ep.copy()
    e['season'] = season_year(e['mid_date'], kind)
    g = e.groupby(['species', 'tag', 'season'])
    return g.agg(episodes=('lo', 'size'), flights=('flights', 'sum'),
                 first=('first', 'min'), last=('last', 'max'),
                 any_open=('open', 'any'), longest=('mid', 'max')).reset_index().assign(
        span=lambda t: (t['last'] - t['first']).dt.days,
        trap=lambda t: 7 * t['flights'])


def summarize(ep, min_crowns=3, min_episodes=5):
    e = ep[~ep['open']]
    rows = []
    for sp, g in e.groupby('species'):
        if g['tag'].nunique() < min_crowns or len(g) < min_episodes:
            continue
        doy, r = circ_mean_doy(g['doy'])
        rows.append(dict(
            species=sp, crowns=g['tag'].nunique(), episodes=len(g),
            one_flight=(g['span_flights'] == 1).mean(),
            mid_median=g['mid'].median(), mid_q25=g['mid'].quantile(.25),
            mid_q75=g['mid'].quantile(.75), lo_median=g['lo'].median(),
            hi_median=g['hi'].median(), trap_median=g['trap'].median(),
            mean_doy=round(doy), concentration=r))
    return pd.DataFrame(rows).sort_values('episodes', ascending=False)


def trap_latin():
    tx = pd.read_csv(TAXA, sep='\t')
    out = {}
    for r in tx.itertuples():
        for c in (r.past_code, r.Mnemonic):
            if isinstance(c, str):
                for cc in c.replace(';', ',').split(','):
                    out.setdefault(cc.strip().upper(), r.Latin)
    return out


out_option = click.option('--outdir', type=click.Path(path_type=Path),
                          default=DEFAULT_OUT, show_default=True)
ep_options = [
    click.option('--threshold', default=0.5, show_default=True),
    click.option('--bridge', default=0, show_default=True,
                 help='Fill up to this many flights below threshold inside a run.'),
    click.option('--max-gap', default=14, show_default=True,
                 help='Days between flights above which a run is left open.')]


def with_ep_options(f):
    for o in reversed(ep_options):
        f = o(f)
    return f


@click.group()
def cli():
    pass


@cli.command()
@out_option
@with_ep_options
def episodes(outdir, threshold, bridge, max_gap):
    """Episode tables and per-species summaries."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = load_weekly()
    dates = np.sort(d['date'].unique())
    print(f'{len(dates)} flights, {pd.Timestamp(dates[0]).date()} to '
          f'{pd.Timestamp(dates[-1]).date()}; {d.tag.nunique()} crowns')
    suffix = f'_t{int(threshold * 100)}_b{bridge}'
    for kind in ('flower', 'decid'):
        ep = find_episodes(d, kind, threshold, bridge, max_gap)
        ep.to_csv(outdir / f'episodes_{kind}{suffix}.csv', index=False)
        s = summarize(ep)
        s.to_csv(outdir / f'species_{kind}{suffix}.csv', index=False)
        cs = crown_seasons(ep, kind)
        cs.to_csv(outdir / f'crown_seasons_{kind}{suffix}.csv', index=False)
        print(f'\n== {NAME[kind]}: {len(ep)} episodes, {ep.open.sum()} open, '
              f'{ep.tag.nunique()} crowns; closed episodes on one flight: '
              f'{(ep[~ep.open].span_flights == 1).mean():.2f}')
        print(s.head(25).round(2).to_string(index=False))

def load_labels():
    """Manual crown-date labels on weekly flights: tag, date, fl (0 no, 1
    maybe, 2 yes), leaf (% of crown in leaf), train."""
    import make_crown_timeseries_html as m
    lab = m.load_manual_labels()
    lab['date'] = pd.to_datetime(lab['date'])
    return lab[lab['date'] >= WEEKLY_START]


def _prf(call, truth):
    tp = (call & truth).sum()
    return dict(n=len(call), truth=int(truth.sum()), called=int(call.sum()),
                precision=tp / call.sum() if call.sum() else np.nan,
                recall=tp / truth.sum() if truth.sum() else np.nan)


@cli.command()
@out_option
@with_ep_options
@click.option('--leafless-below', default=50.0, show_default=True,
              help='A label counts as leafless when its leaf cover is below this.')
def check(outdir, threshold, bridge, max_gap, leafless_below):
    """Score calls and episodes against the manual labels."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = load_weekly()
    lab = load_labels()
    m = d.merge(lab, on=['tag', 'date'])
    m = m[m['train'] == 0]
    print(f'{len(m)} labeled crown-flights not used for training, '
          f'{m.date.min().date()} to {m.date.max().date()}')
    truth = {'flower': m['fl'] == 2, 'decid': m['leaf'] < leafless_below}
    for kind in ('flower', 'decid'):
        call = m[PCOL[kind]] > threshold
        loose = (m['fl'] >= 1) if kind == 'flower' else (m['leaf'] < 75)
        rows = [dict(species='ALL', **_prf(call, truth[kind]),
                     precision_loose=_prf(call, loose)['precision'])]
        for sp, g in m.groupby('species'):
            r = _prf(call[g.index], truth[kind][g.index])
            r['precision_loose'] = _prf(call[g.index], loose[g.index])['precision']
            if r['truth'] >= 5 or r['called'] >= 5:
                rows.append(dict(species=sp, **r))
        t = pd.DataFrame(rows).sort_values('truth', ascending=False)
        t.to_csv(outdir / f'label_check_{kind}.csv', index=False)
        print(f'\n== {NAME[kind]} calls against labels')
        print(t.head(22).round(2).to_string(index=False))

        # episodes: are those with a label inside them confirmed?
        ep = find_episodes(d, kind, threshold, bridge, max_gap)
        tr = pd.Series(truth[kind].values,
                       index=pd.MultiIndex.from_frame(m[['tag', 'date']]))
        by_tag = {t_: g for t_, g in tr.groupby(level=0)}
        conf, nlab = [], []
        for r in ep.itertuples():
            g = by_tag.get(r.tag)
            if g is None:
                conf.append(np.nan); nlab.append(0); continue
            dts = g.index.get_level_values(1)
            inside = g[(dts >= r.first) & (dts <= r.last)]
            nlab.append(len(inside))
            conf.append(float(inside.any()) if len(inside) else np.nan)
        ep['labels_inside'], ep['confirmed'] = nlab, conf
        e = ep[ep['labels_inside'] > 0].copy()
        e['length'] = np.where(e['span_flights'] == 1, '1 flight',
                               np.where(e['span_flights'] <= 3, '2-3 flights', '4+ flights'))
        print(f'\n{NAME[kind]} episodes with a label inside: {len(e)} of {len(ep)}; '
              f'confirmed by a label: {e.confirmed.mean():.2f}')
        print(e.groupby('length').confirmed.agg(['size', 'mean']).round(2).to_string())
        top = e.groupby('species').confirmed.agg(['size', 'mean'])
        print(top[top['size'] >= 8].sort_values('size', ascending=False).round(2).to_string())
        ep.to_csv(outdir / f'episodes_{kind}_checked.csv', index=False)

        # label-defined episodes: runs of labeled-positive flights of a crown,
        # kept only where the flights on both sides are labeled negative
        lp = m.assign(t=truth[kind]).pivot(index='tag', columns='date', values='t')
        flights = np.sort(d['date'].unique())
        lp = lp.reindex(columns=flights)
        day = (pd.DatetimeIndex(flights) - pd.Timestamp(flights[0])).days.values
        pc = d.pivot(index='tag', columns='date', values=PCOL[kind]).reindex(columns=flights)
        rows = []
        for tag, v in zip(lp.index, lp.values):
            pos = np.array([x is True or x == 1 for x in v])
            known = np.array([x is not None and x == x for x in v])
            edges = np.diff(np.concatenate([[0], pos.astype(int), [0]]))
            for a, b in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
                if a == 0 or b == len(v) or not known[a - 1] or not known[b]:
                    continue
                if day[a] - day[a - 1] > max_gap or day[b] - day[b - 1] > max_gap:
                    continue
                calls = pc.loc[tag].values[a:b] > threshold
                rows.append(dict(tag=tag, first=flights[a], label_flights=b - a,
                                 called_flights=int(calls.sum()),
                                 label_mid=(day[b - 1] - day[a] + day[b] - day[a - 1]) / 2))
        le = pd.DataFrame(rows)
        if len(le):
            sp = d.drop_duplicates('tag').set_index('tag')['species']
            le['species'] = le['tag'].map(sp)
            le.to_csv(outdir / f'label_episodes_{kind}.csv', index=False)
            print(f'\n{len(le)} label-defined {NAME[kind]} episodes bounded by negative labels; '
                  f'median {le.label_flights.median():.0f} flights; classifier called '
                  f'{le.called_flights.sum() / le.label_flights.sum():.2f} of their flights, '
                  f'and none of the flights in {(le.called_flights == 0).mean():.2f} of them')
            g = le.groupby('species').agg(n=('tag', 'size'), crowns=('tag', 'nunique'),
                                          label_flights=('label_flights', 'median'),
                                          called_flights=('called_flights', 'median'),
                                          label_mid_days=('label_mid', 'median'))
            print(g[g.n >= 4].sort_values('n', ascending=False).round(1).to_string())


@cli.command()
@out_option
@with_ep_options
def compare(outdir, threshold, bridge, max_gap):
    """Drone durations against trap (flowering) and leaf-cover (leafless)."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = load_weekly()
    # flowering: trap events are per species, trap and year, 7 d x censuses
    tr = pd.read_csv(TRAP_EVENTS)
    tr['species'] = tr['species'].map(trap_latin())
    tr = tr.dropna(subset=['species'])
    ep = find_episodes(d, 'flower', threshold, bridge, max_gap)
    ep['species'] = ep['species'].replace(SYNONYMS)
    cs = crown_seasons(ep, 'flower')
    cs = cs[~cs['any_open']]
    closed = ep[~ep['open']]
    rows = []
    for sp in sorted(set(cs.species) & set(tr.species)):
        t, c, e = tr[tr.species == sp], cs[cs.species == sp], closed[closed.species == sp]
        if len(c) < 5 or c.tag.nunique() < 3 or len(t) < 5:
            continue
        rows.append(dict(
            species=sp, trap_events=len(t), trap_median=t.event_length.median(),
            trap_q25=t.event_length.quantile(.25), trap_q75=t.event_length.quantile(.75),
            trap_one_week=(t.event_length == 7).mean(),
            crown_seasons=len(c), crowns=c.tag.nunique(),
            drone_season_median=c.trap.median(), drone_season_q25=c.trap.quantile(.25),
            drone_season_q75=c.trap.quantile(.75), drone_one_flight=(c.flights == 1).mean(),
            drone_span_median=c.span.median(), episodes_per_season=c.episodes.mean(),
            drone_episode_mid_median=e.mid.median()))
    t = pd.DataFrame(rows).sort_values('crown_seasons', ascending=False)
    t.to_csv(outdir / 'compare_flower_trap.csv', index=False)
    print('== flowering: traps (7 d x censuses with flowers, per species, trap and year, '
          '2020-09 to 2024-09) against drone (7 d x flights called flowering, per crown and year)')
    print(t.round(2).to_string(index=False))

    # leafless: leaf-cover series of 2014-2015, per crown
    lf = pd.read_csv(LEAF_EVENTS)
    lf['species'] = lf['species'].map(trap_latin())
    ep = find_episodes(d, 'decid', threshold, bridge, max_gap)
    ep['species'] = ep['species'].replace(SYNONYMS)
    cs = crown_seasons(ep, 'decid')
    cs = cs[~cs['any_open']]
    rows = []
    for sp in sorted(set(cs.species) & set(lf.species.dropna())):
        l, c = lf[lf.species == sp], cs[cs.species == sp]
        if len(c) < 4 or len(l) < 3:
            continue
        both = set(l.tag) & set(c.tag)
        rows.append(dict(
            species=sp, leafcover_crowns=len(l), leafcover_median=l.event_length.median(),
            leafcover_q25=l.event_length.quantile(.25), leafcover_q75=l.event_length.quantile(.75),
            crown_seasons=len(c), crowns=c.tag.nunique(),
            drone_season_median=c.trap.median(), drone_season_q25=c.trap.quantile(.25),
            drone_season_q75=c.trap.quantile(.75), drone_span_median=c.span.median(),
            episodes_per_season=c.episodes.mean(), shared_crowns=len(both)))
    t = pd.DataFrame(rows).sort_values('crown_seasons', ascending=False)
    t.to_csv(outdir / 'compare_decid_leafcover.csv', index=False)
    print('\n== leafless: 2014-2015 leaf-cover series (days with > 40% branch exposed, per crown) '
          'against drone (7 d x flights called leafless, per crown and dry season)')
    print(t.round(2).to_string(index=False))
    # same crowns in both
    m = cs.groupby('tag').trap.median().rename('drone').to_frame().join(
        lf.set_index('tag').event_length.rename('leafcover'), how='inner')
    if len(m) > 5:
        from scipy import stats
        print(f'\n{len(m)} crowns in both: Spearman r = '
              f'{stats.spearmanr(m.drone, m.leafcover)[0]:.2f}; median drone {m.drone.median():.0f} d, '
              f'leaf cover {m.leafcover.median():.0f} d')
        m.to_csv(outdir / 'compare_decid_same_crowns.csv')


@cli.command()
@out_option
@with_ep_options
@click.option('--min-clear', default=1.0, show_default=True)
def planet(outdir, threshold, bridge, max_gap, min_clear):
    """Share of drone episodes with a clear Planet view of the crown."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = load_weekly()
    z = np.load(CROWN_SERIES, allow_pickle=True)
    sc = pd.DataFrame(json.loads(str(z['scenes'])))
    cr = pd.DataFrame(json.loads(str(z['crowns'])))
    sdate = pd.to_datetime(sc['date']).values
    ok = (z['obs_n_clear'] >= min_clear * z['obs_n_px']) & (z['obs_n_px'] >= 8)
    obs = pd.DataFrame({'tag': cr['tag'].values[z['obs_crown'][ok]],
                        'date': sdate[z['obs_scene'][ok]]}).drop_duplicates()
    seen = {t: np.sort(g.values) for t, g in obs.groupby('tag')['date']}
    print(f'Planet scenes to {pd.Timestamp(sdate.max()).date()}; '
          f'{len(seen)} crowns with clear views')
    for kind in ('flower', 'decid'):
        ep = find_episodes(d, kind, threshold, bridge, max_gap)
        ep = ep[~ep['open'] & ep['tag'].isin(seen)]
        sure, poss = [], []
        for r in ep.itertuples():
            s = seen[r.tag]
            sure.append(int(((s >= r.first.to_datetime64()) & (s <= r.last.to_datetime64())).sum()))
            poss.append(int(((s > r.before.to_datetime64()) & (s < r.after.to_datetime64())).sum()))
        ep['views_inside'], ep['views_possible'] = sure, poss
        ep.to_csv(outdir / f'episodes_{kind}_planet.csv', index=False)
        ep['length'] = np.where(ep['span_flights'] == 1, '1 flight',
                                np.where(ep['span_flights'] <= 3, '2-3 flights', '4+ flights'))
        print(f'\n== {NAME[kind]}: {len(ep)} closed episodes; clear view between first and last '
              f'positive flight: {(ep.views_inside > 0).mean():.2f}; between the flanking '
              f'negative flights: {(ep.views_possible > 0).mean():.2f}')
        print(ep.groupby('length').agg(n=('tag', 'size'),
                                       inside=('views_inside', lambda v: (v > 0).mean()),
                                       possible=('views_possible', lambda v: (v > 0).mean())
                                       ).round(2).to_string())
        g = ep.groupby('species').agg(n=('tag', 'size'), mid=('mid', 'median'),
                                      inside=('views_inside', lambda v: (v > 0).mean()),
                                      possible=('views_possible', lambda v: (v > 0).mean()))
        print(g[g.n >= 15].sort_values('n', ascending=False).round(2).to_string())

def italic(sp):
    return ' '.join(f'$\\it{{{w}}}$' for w in sp.split())


def box(ax, y, v, color, h=0.16):
    """Median dot and interquartile bar."""
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    ax.plot([q1, q3], [y, y], color=color, lw=5, solid_capstyle='butt', alpha=0.45)
    ax.plot(q2, y, 'o', color=color, ms=6)


@cli.command()
@out_option
@with_ep_options
@click.option('--raster-species', multiple=True,
              default=('Dipteryx oleifera', 'Jacaranda copaia', 'Hura crepitans'),
              show_default=True)
def figures(outdir, threshold, bridge, max_gap, raster_species):
    """Raster of calls per crown, and duration distributions."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = load_weekly()
    flights = pd.DatetimeIndex(np.sort(d['date'].unique()))

    # ---- raster: one row per crown, one mark per flight with a call
    n = [d[d.species == sp].tag.nunique() for sp in raster_species]
    shown = [min(k, 60) for k in n]
    fig, axes = plt.subplots(len(raster_species), 1, figsize=(11, 1.2 + 0.085 * sum(shown) + 1.0),
                             sharex=True, gridspec_kw=dict(height_ratios=shown, hspace=0.12))
    for ax, sp, k in zip(np.atleast_1d(axes), raster_species, shown):
        g = d[d.species == sp]
        calls = g.groupby('tag')[['flower', 'decid']].sum().sum(axis=1)
        tags = calls[calls > 0].sort_values(ascending=False).index[:k]
        # order crowns by the mean day of year of their flowering calls
        fl = g[g.flower & g.tag.isin(tags)]
        order = fl.groupby('tag').date.apply(
            lambda s: circ_mean_doy(s.dt.dayofyear)[0]).reindex(tags).fillna(999).sort_values().index
        row = {t: i for i, t in enumerate(order)}
        for kind, off in (('flower', 0.0), ('decid', 0.45)):
            gg = g[g[kind] & g.tag.isin(tags)]
            ax.barh([row[t] + off for t in gg.tag], 7, left=gg.date - pd.Timedelta(days=3.5),
                    height=0.45, align='edge', color=COLOR[kind], lw=0)
        ax.set_ylim(len(order), 0)
        ax.set_yticks([])
        ax.set_ylabel(f'{len(order)} crowns' + ('' if len(order) == g.tag.nunique()
                                                  else f'\nof {g.tag.nunique()}'), fontsize=8)
        ax.set_title(italic(sp), loc='left', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        for y in range(2023, 2027):
            ax.axvline(pd.Timestamp(f'{y}-01-01'), color=dp.GRID, lw=0.8, zorder=0)
        gaps = np.nonzero(np.diff(flights).astype('timedelta64[D]').astype(int) > max_gap)[0]
        for i in gaps:
            ax.axvspan(flights[i], flights[i + 1], color='0.93', lw=0, zorder=0)
    ax.set_xlim(flights[0] - pd.Timedelta(days=7), flights[-1] + pd.Timedelta(days=7))
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[k]) for k in ('flower', 'decid')]
    np.atleast_1d(axes)[0].legend(handles, ['called flowering', 'called leafless'], ncol=2,
                                  loc='lower right', bbox_to_anchor=(1, 1.0), frameon=False,
                                  fontsize=8.5)
    dp.save(fig, outdir, 'drone_event_raster')

    # ---- durations: drone per crown and season against the earlier sources
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw=dict(wspace=0.75))
    tr = pd.read_csv(TRAP_EVENTS)
    tr['species'] = tr['species'].map(trap_latin())
    lf = pd.read_csv(LEAF_EVENTS)
    lf['species'] = lf['species'].map(trap_latin())
    spec = [('flower', tr, 'litter traps: 7 d x censuses with flowers,\nper trap and year (2020-2024)',
             '(a) Flowering', 8, 8),
            ('decid', lf, 'leaf-cover series: days with > 40% of\nbranches exposed, per crown (2014-2015)',
             '(b) Leafless', 12, 8)]
    for ax, (kind, other, other_name, title, n_species, min_seasons) in zip(axes, spec):
        ep = find_episodes(d, kind, threshold, bridge, max_gap)
        ep['species'] = ep['species'].replace(SYNONYMS)
        cs = crown_seasons(ep, kind)
        cs = cs[~cs['any_open']]
        counts = cs.groupby('species').size()
        keep = [sp for sp in counts.sort_values(ascending=False).index
                if counts[sp] >= min_seasons and (other.species == sp).sum() >= 5][:n_species]
        keep = sorted(keep, key=lambda sp: cs[cs.species == sp].trap.median())
        for i, sp in enumerate(keep):
            c = cs[cs.species == sp]
            box(ax, i + 0.17, c.trap.values, COLOR[kind])
            box(ax, i - 0.17, other[other.species == sp].event_length.values, '0.35')
            ax.text(1.01, i, f'{len(c)} / {(other.species == sp).sum()}', va='center',
                    fontsize=7.5, color='0.35', transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(keep)), [italic(sp) for sp in keep], fontsize=9)
        ax.set_xlabel('duration (days)', fontsize=9)
        ax.set_xlim(0, None)
        ax.set_title(title, loc='left', fontsize=10.5)
        dp.style(ax)
        ax.plot([], [], 'o-', color=COLOR[kind], lw=4,
                label='drone: 7 d x flights called\n' + NAME[kind] + ', per crown and season')
        ax.plot([], [], 'o-', color='0.35', lw=4, label=other_name)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False,
                  fontsize=7.5)
    dp.save(fig, outdir, 'drone_event_durations')

    # ---- onset and end by crown for Dipteryx: timing spread
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, kind in zip(axes, ('flower', 'decid')):
        ep = find_episodes(d, kind, threshold, bridge, max_gap)
        e = ep[(ep.species == raster_species[0]) & ~ep.open & (ep.span_flights >= 2)]
        e = e.assign(season=season_year(e.mid_date, kind))
        for j, (se, g) in enumerate(e.groupby('season')):
            g = g.sort_values('first')
            ref = pd.Timestamp(f'{se - (kind == "decid")}-{"07" if kind == "decid" else "01"}-01')
            for i, r in enumerate(g.itertuples()):
                ax.plot([(r.first - ref).days, (r.last - ref).days], [j + (i + 0.5) / (len(g) + 1)] * 2,
                        color=COLOR[kind], lw=1.6, solid_capstyle='butt')
        ax.set_yticks(np.arange(e.season.nunique()) + 0.5, sorted(e.season.unique()))
        ticks = pd.date_range('2001-01-01' if kind == 'flower' else '2000-07-01', periods=13, freq='MS')
        ax.set_xticks([(t - ticks[0]).days for t in ticks], [t.strftime('%b') for t in ticks], fontsize=8)
        ax.set_title(f'{italic(raster_species[0])}, {NAME[kind]}', loc='left', fontsize=10)
        dp.style(ax)
    dp.save(fig, outdir, 'drone_event_timing_dipteryx')

TRAP_RAW = FLOWER / 'data' / 'BCI_TRAP200_20241002_spcorrected.txt'
TRAP_FLOWER_PARTS = (6, 9)


def load_trap_flowers(code, start, end):
    """Censuses in the window, and the (trap, date) pairs with flowers of one species."""
    t = pd.read_csv(TRAP_RAW, sep='\t', parse_dates=['fecha'])
    t = t[(t.fecha >= start) & (t.fecha <= end)]
    # a census takes more than one day; date it by the day most traps were emptied
    day = t.groupby('census').fecha.agg(lambda s: s.mode().iloc[0])
    f = t[(t.sp == code) & t.part.isin(TRAP_FLOWER_PARTS)]
    f = f.assign(date=f.census.map(day))[['trap', 'date']].drop_duplicates()
    return pd.DatetimeIndex(np.sort(day.unique())), f


@cli.command('trap-compare')
@out_option
@click.option('--threshold', default=0.5, show_default=True)
@click.option('--species', multiple=True, show_default=True,
              default=('Dipteryx oleifera=DIPP', 'Jacaranda copaia=JACC'),
              help='Latin name = trap code.')
def trap_compare(outdir, threshold, species):
    """Trap censuses and drone flights with flowers, side by side on one time axis."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = load_weekly()
    d = d.assign(on=d[PCOL['flower']] > threshold)
    flights = pd.DatetimeIndex(np.sort(d['date'].unique()))
    start = flights[0]
    end = pd.read_csv(TRAP_RAW, sep='\t', usecols=['fecha'], parse_dates=['fecha']).fecha.max()
    years = [y for y in range(start.year, end.year + 1)]
    for item in species:
        sp, code = [v.strip() for v in item.split('=')]
        censuses, tf = load_trap_flowers(code, start, end)
        g = d[(d.species == sp) & (d.date <= end)]
        df = g[g.on][['tag', 'date']].rename(columns={'tag': 'unit'})
        tf = tf.rename(columns={'trap': 'unit'})
        n_crowns, n_fl = g.tag.nunique(), (flights <= end).sum()
        src = [('litter traps', tf, censuses, '0.3', 'trap', 'census'),
               ('drone', df, flights[flights <= end], COLOR['flower'], 'crown', 'flight')]
        rows = [max(tf.unit.nunique(), 4), max(df.unit.nunique(), 4)]
        fig = plt.figure(figsize=(12, 2.6 + 0.075 * sum(rows) + 2.0))
        gs = fig.add_gridspec(3, 2, width_ratios=[3.3, 1], wspace=0.16, hspace=0.16,
                              height_ratios=rows + [0.3 * sum(rows) + 14])
        ax_r = [fig.add_subplot(gs[0, 0])]
        ax_r.append(fig.add_subplot(gs[1, 0], sharex=ax_r[0]))
        ax_s = fig.add_subplot(gs[2, 0], sharex=ax_r[0])
        ax_h = fig.add_subplot(gs[:, 1])
        dur = {}
        for ax, (name, f, visits, color, unit, visit) in zip(ax_r, src):
            # order units by the mean date of their first season with flowers
            order = f.groupby('unit').date.min().sort_values().index
            row = {u: i for i, u in enumerate(order)}
            ax.barh([row[u] for u in f.unit], 7, left=f.date - pd.Timedelta(days=3.5),
                    height=0.8, color=color, lw=0)
            ax.set_ylim(max(len(order), 4) - 0.4, -0.6)
            ax.set_yticks([])
            total = 200 if unit == 'trap' else n_crowns
            ax.set_ylabel(f'{len(order)} of {total}\n{unit}s', fontsize=8.5)
            ax.set_title(f'{name}: {visit}es with flowers' if unit == 'trap' else
                         f'{name}: flights on which the crown is called flowering',
                         loc='left', fontsize=9.5)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            plt.setp(ax.get_xticklabels(), visible=False)
            share = f.groupby('date').unit.nunique().reindex(visits, fill_value=0) / len(order)
            ax_s.plot(visits, 100 * share, color=color, lw=2, marker='o', ms=2.5, label=name)
            f = f.assign(year=f.date.dt.year)
            dur[name] = (7 * f.groupby(['unit', 'year']).size(), color, unit)
            for y in years[1:]:
                ax.axvline(pd.Timestamp(f'{y}-01-01'), color=dp.GRID, lw=0.8, zorder=0)
        ax_s.set_ylabel('% of the traps or crowns\nshown above', fontsize=8.5)
        ax_s.set_ylim(0, None)
        ax_s.set_xlim(start - pd.Timedelta(days=7), end + pd.Timedelta(days=7))
        ax_s.legend(frameon=False, fontsize=8.5, loc='upper right')
        ax_s.set_title('share with flowers on each visit', loc='left', fontsize=9.5)
        dp.style(ax_s)
        # durations per trap or crown and year, in weeks
        top = max(v.max() for v, _, _ in dur.values()) // 7
        wk = np.arange(1, top + 1)
        for k, (name, (v, color, unit)) in enumerate(dur.items()):
            h = (v // 7).value_counts().reindex(wk, fill_value=0) / len(v)
            ax_h.barh(wk + (k - 0.5) * 0.4, 100 * h, height=0.36, color=color, lw=0,
                      label=f'{name}: {len(v)} {unit}-years,\nmedian {v.median():.0f} d')
        ax_h.set_yticks(wk[::2] if top > 12 else wk, (7 * wk)[::2] if top > 12 else 7 * wk)
        ax_h.set_ylabel('days with flowers in a year (7 d x visits)', fontsize=8.5)
        ax_h.set_xlabel(f'% of trap-years or crown-years', fontsize=8.5)
        ax_h.yaxis.tick_right()
        ax_h.yaxis.set_label_position('right')
        ax_h.legend(frameon=False, fontsize=8, loc='upper right')
        ax_h.set_title('duration', loc='left', fontsize=9.5)
        ax_h.spines[['top', 'left']].set_visible(False)
        fig.suptitle(f'{italic(sp)}, flowering, {start:%Y-%m-%d} to {end:%Y-%m-%d}',
                     x=0.125, ha='left', fontsize=11, y=0.925)
        dp.save(fig, outdir, 'trap_vs_drone_' + sp.lower().replace(' ', '_'))
        for name, (v, _, unit) in dur.items():
            print(f'{sp} {name}: {v.index.get_level_values(0).nunique()} {unit}s, {len(v)} '
                  f'{unit}-years, median {v.median():.0f} d, IQR {v.quantile(.25):.0f}-'
                  f'{v.quantile(.75):.0f}, one visit {(v == 7).mean():.2f}')
        print(f'  visits: {len(censuses)} censuses, {n_fl} flights')

def weekly_shares(sp, code, threshold, start, end):
    """Share of traps and of crowns with flowers, on one weekly grid."""
    d = load_weekly()
    d = d[(d.species == sp) & (d.date <= end)]
    flights = pd.DatetimeIndex(np.sort(load_weekly().date.unique()))
    flights = flights[flights <= end]
    on = d[d[PCOL['flower']] > threshold]
    censuses, tf = load_trap_flowers(code, start, end)
    grid = pd.date_range(start, end, freq='7D')
    out = {}
    for name, f, unit, visits in (('trap', tf, 'trap', censuses), ('drone', on, 'tag', flights)):
        share = f.groupby('date')[unit].nunique().reindex(visits, fill_value=0) / f[unit].nunique()
        out[name] = np.interp(grid.as_unit('ns').asi8, visits.as_unit('ns').asi8, share.values)
    return grid, out['trap'], out['drone']


def smear(c, r, shift):
    """Crown curve -> trap curve: geometric lag (ratio r per week), moved by shift weeks."""
    t = np.zeros_like(c)
    for i in range(len(c)):
        t[i] = (1 - r) * c[i] + (r * t[i - 1] if i else 0)
    return move(t, shift)


def move(v, shift):
    """Move a series by shift weeks (positive = later), filling with zeros."""
    out = np.zeros_like(v)
    if shift > 0:
        out[shift:] = v[:-shift]
    elif shift < 0:
        out[:shift] = v[-shift:]
    else:
        out[:] = v
    return out


def unsmear(t, r, shift, a):
    """Exact inverse of smear, clipped at zero."""
    t = move(t, -shift)
    prev = np.concatenate([[0], t[:-1]])
    return np.clip(t - r * prev, 0, None) / (a * (1 - r))


def fit_kernel(t, c, shifts=range(-6, 4)):
    best = None
    for shift in shifts:
        for r in np.arange(0, 0.96, 0.01):
            m = smear(c, r, shift)
            a = (m @ t) / (m @ m)
            sse = ((t - a * m) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, r, shift, a)
    return best[1:]


def edges(grid, v, q=0.05):
    """Weeks by which a share q and 1 - q of the area under the curve has passed."""
    f = np.cumsum(v) / v.sum()
    return grid[np.searchsorted(f, q)], grid[np.searchsorted(f, 1 - q)]


@cli.command('trap-kernel')
@out_option
@click.option('--threshold', default=0.5, show_default=True)
@click.option('--species', multiple=True, show_default=True,
              default=('Dipteryx oleifera=DIPP', 'Jacaranda copaia=JACC'))
def trap_kernel(outdir, threshold, species):
    """Fit how the trap curve lags the crown curve in one year, undo it in the other."""
    outdir.mkdir(parents=True, exist_ok=True)
    start = WEEKLY_START
    end = pd.read_csv(TRAP_RAW, sep='\t', usecols=['fecha'], parse_dates=['fecha']).fecha.max()
    rows = []
    fig, axes = plt.subplots(len(species), 2, figsize=(11, 3.1 * len(species)), squeeze=False)
    for axrow, item in zip(axes, species):
        sp, code = [v.strip() for v in item.split('=')]
        grid, t, c = weekly_shares(sp, code, threshold, start, end)
        years = sorted(set(grid.year))
        for ax, test in zip(axrow, years):
            train = [y for y in years if y != test][0]
            m, k = grid.year == train, grid.year == test
            r, shift, a = fit_kernel(t[m], c[m])
            est = unsmear(t[k], r, shift, a)
            g = grid[k]
            for name, v in (('drone', c[k]), ('trap', t[k]), ('trap corrected', est)):
                lo, hi = edges(g, v)
                rows.append(dict(species=sp, fit_on=train, test=test, lag_ratio=r,
                                 mean_lag_weeks=r / (1 - r), shift_weeks=shift, scale=a,
                                 curve=name, start=lo.date(), end=hi.date(),
                                 width_days=(hi - lo).days + 7,
                                 peak=g[np.argmax(v)].date()))
            ax.plot(g, 100 * c[k], color=COLOR['flower'], lw=2, label='drone: crowns called flowering')
            ax.plot(g, 100 * t[k], color='0.3', lw=2, label='traps with flowers')
            ax.plot(g, 100 * est, color='0.3', lw=2, ls=(0, (2, 1.5)),
                    label='traps, lag removed')
            ax.set_title(f'{italic(sp)} {test}, lag fitted on {train}: mean {7 * r / (1 - r):.0f} d, '
                         f'shift {7 * shift:+d} d', loc='left', fontsize=9)
            ax.set_ylabel('% of traps or crowns', fontsize=8.5)
            ax.set_ylim(0, None)
            ax.tick_params(labelsize=8)
            ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%b'))
            dp.style(ax)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc='upper right')
    fig.tight_layout()
    dp.save(fig, outdir, 'trap_lag_kernel')
    out = pd.DataFrame(rows)
    out.to_csv(outdir / 'trap_lag_kernel.csv', index=False)
    print(out.round(2).to_string(index=False))


if __name__ == '__main__':
    cli()
