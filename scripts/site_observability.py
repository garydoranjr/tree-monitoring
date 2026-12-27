#!/usr/bin/env python
"""Observability of canopy events by Planet at any site, from geostationary cloud data.

Joins the three parts of the observability model (docs/observability_model.md):

  clear views   A logistic model gives the chance p that a place is clear in a Planet pass from the
                weather over the site's 9 km box. Its two predictors come from NSRDB sunlight
                (fetch_nsrdb.py) on one 4 km grid: the clearness index, sunlight at the ground over
                sunlight at the top of the atmosphere, and how much that index varies within a
                cell while Planet is likely to pass over, which is high under small scattered
                clouds. `ablate` also tests the share of cloudy pixels, and CERES (fetch_ceres.py).
                Applied to every morning on record and averaged by day of year over all years
                (15-day running mean), it needs no Planet image of the site. `fit` fits it to the
                masks of all sites, `calibrate` to BCI crowns alone, for comparison.
  passes        How many usable Planet passes a day has, from the full catalog
                (planet_catalog.py) since July 2023, when cloudy scenes stopped being left out.
  views         observability_model.py turns both into P(at least n clear views of an event).
                Only the historical averages by day of year go in, so the estimate holds for
                future years; days are independent. The weather years need not be those of the
                Planet passes. `validate` also reports what real day-to-day weather sequences
                would give, only to show what assuming independent days costs.

Subcommands: calibrate (fit at BCI, tested on years left out), fit (the model in use, fitted at all
sites), validate (against the crown views
at BCI), sites (against Planet cloud masks at every site),
cross-validate (fit on all sites but one), ablate (leave out a weather term),
reliability (are things given a chance of 30% seen 30% of the time?), frozen (against predictions saved in advance), plot, plot-fits, predict (one event), and curves (every site, every day of year).

    python scripts/site_observability.py calibrate
    python scripts/site_observability.py fit
    python scripts/site_observability.py predict ducke --center 2025-08-15 --days 14 --n 3
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import click
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

import observability_model as om
from fetch_nsrdb import cell_4km

REPO = Path(__file__).resolve().parent.parent
SITES_YML = REPO / 'config/observability_sites.yml'
ROOT = Path('/Volumes/Earth03/flower/observability_model')
CROWN_SERIES = Path('/Volumes/Earth03/flower/crown_series_20261029/crown_pixel_series.npz')
FROZEN = [REPO / f'config/observability_site_orders/predictions_2026-12-24{x}.csv'
          for x in ('', '_six_more')]  # the first was saved when the model still had a cloud term
COMPLETE_FROM = '2023-07-01'  # the catalog keeps cloudy scenes from about here
TEST_START, TEST_END = '2023-10-01', '2026-10-01'  # Planet test scenes: water years 2024-2026
TEST_YEARS = (2024, 2025, 2026)
FIRST = ('ducke', 'vera_cruz', 'dja', 'lope', 'danum')  # sites tested before more were added
SOURCES = ('nsrdb',)
PREDICTORS = ('kt', 'var')    # clearness index; its variance within 4 km cells, in hundredths
MIN_CLEAR = 1.0               # share of crown pixels clear for a crown to count as seen
MIN_GAP = pd.Timedelta(hours=1)
RHO = 0.36                    # likeness of two passes on one day, from 40 dates at BCI
KMAX = 3
SMOOTH = 15                   # days
CLOUD_BINS = [-.01, .02, .1, .25, .5, .75, .9, .98, 1.01]


def config():
    return yaml.safe_load(SITES_YML.read_text())


def toa(time, lon, lat):
    """Sunlight at the top of the atmosphere (W/m2, horizontal) at UTC times (Spencer 1971)."""
    t = pd.DatetimeIndex(time)
    hour = np.asarray(t.hour + t.minute / 60 + t.second / 3600)
    g = 2 * np.pi / 365 * (np.asarray(t.dayofyear) - 1 + (hour - 12) / 24)
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dist = (1.00011 + 0.034221 * np.cos(g) + 0.00128 * np.sin(g) + 0.000719 * np.cos(2 * g)
            + 0.000077 * np.sin(2 * g))
    ha = np.radians((hour * 60 + eot + 4 * lon) / 4 - 180)
    mu = (np.sin(np.radians(lat)) * np.sin(dec)
          + np.cos(np.radians(lat)) * np.cos(dec) * np.cos(ha))
    return 1361 * dist * np.clip(mu, 0, None)


def weather(site, source):
    """Weather for every time step on record: DataFrame (UTC index) of `kt` and `cloud`.

    NSRDB also has the clearness index of each 4 km cell (`cell0`, ...), for add_variance().
    """
    lon, lat = config()['sites'][site]['center']
    if source == 'nsrdb':
        z = np.load(ROOT / f'nsrdb_4km/{site}.npz')
        time, ct = pd.DatetimeIndex(z['time']), z['cloud_type'].astype(float)
        ct[(ct < 0) | (ct > 12)] = np.nan
        ghi = z['ghi'].astype(float)
        ghi[ghi < 0] = np.nan
        with np.errstate(invalid='ignore'):
            cloud = np.where(np.isnan(ct), np.nan, ct > 1)
        ok = np.isfinite(cloud).mean(1) >= 0.5
        with np.errstate(invalid='ignore', divide='ignore'):
            kt = ghi / toa(time, lon, lat)[:, None]
        kt[~ok] = np.nan
        col, row = cell_4km(z['lon'], z['lat'])[:2]
        cell = pd.factorize(pd.MultiIndex.from_arrays([col, row]))[0]
        # a cell needs all of its pixels
        d = pd.DataFrame({f'cell{j}': kt[:, cell == j].mean(1) for j in range(cell.max() + 1)},
                         index=time)
        d['kt'] = d.mean(axis=1)
        d.loc[ok, 'cloud'] = np.nanmean(cloud[ok], 1)
    else:
        c = pd.read_csv(ROOT / f'ceres/{site}.csv', index_col='time', parse_dates=True)
        mid = c.index + pd.Timedelta(minutes=30)  # hourly means
        d = pd.DataFrame({'cloud': c.cloud_amount / 100, 'kt': c.sw / toa(mid, lon, lat)})
    return d.dropna(subset=['kt', 'cloud'])


def add_variance(w, day):
    """Add `var`: how much the clearness index varied in each 4 km cell over the steps of one day.

    `w` must hold only the site's usual pass times. The variance over time is taken cell by cell, then
    averaged over cells. Days with fewer than three steps get the mean of all days. In hundredths,
    only to keep the coefficient near the size of the others.
    """
    g = w.filter(like='cell').groupby(np.asarray(day))
    v = 100 * g.var().where(g.count() >= 3).mean(axis=1)
    return w.assign(var=v.fillna(v.mean()).reindex(day).values)


def design(w, predictors=PREDICTORS):
    return np.column_stack([np.ones(len(w)), *(w[k] for k in predictors)])


def load_coef(source, sites='bci'):
    """Coefficients fitted at BCI (`calibrate`) or at all sites (`fit`, the model in use)."""
    c = json.loads((ROOT / 'calibration.json').read_text())[source]
    c = c['coef'] if sites == 'bci' else c['all_sites']['coef']
    return np.array([c[k] for k in ('intercept', *PREDICTORS)])


def logistic(x):
    return 1 / (1 + np.exp(-x))


def fit(x, y, ridge=1e-3):
    """Logistic regression for outcomes between 0 and 1."""
    def loss(b):
        e = x @ b
        return ((np.logaddexp(0, e) - y * e).sum() + ridge * (b[1:] ** 2).sum(),
                x.T @ (logistic(e) - y) + np.r_[0, 2 * ridge * b[1:]])
    return minimize(loss, np.zeros(x.shape[1]), jac=True, method='BFGS').x


def catalog(site):
    """Catalog scenes over the box center, with local time."""
    d = pd.read_csv(ROOT / f'catalog/{site}.csv')
    d = d[d.covers_center].copy()
    d['time'] = pd.to_datetime(d.acquired, format='ISO8601', utc=True).dt.tz_localize(None)
    d['local'] = d.time + pd.Timedelta(hours=config()['sites'][site]['utc_offset'])
    return d.sort_values('time').reset_index(drop=True)


def bci_scenes():
    """BCI scenes with the share of crowns seen clear.

    Scenes missing from our archive are mostly cloudy, so leaving them out would bias the fit.
    They get the mean share of archive scenes with a similar cloud cover by Planet's estimate.
    """
    z = np.load(CROWN_SERIES, allow_pickle=True)
    s = pd.DataFrame(json.loads(str(z['scenes'])))
    px, valid, clear, i = (z[f'obs_{k}'] for k in ('n_px', 'n_valid', 'n_clear', 'scene'))
    n = len(s)
    inside = (px > 0) & (valid >= MIN_CLEAR * px)
    s['seen'] = (np.bincount(i, inside & (clear >= MIN_CLEAR * px), n)
                 / np.maximum(np.bincount(i, inside, n), 1))
    s = s[np.bincount(i, valid, n) >= 0.9 * np.bincount(i, px, n)]
    s['scene'] = s.scene.str.replace('_4band', '')
    d = catalog('bci').merge(s[['scene', 'seen']], on='scene', how='left')
    d = d[(d.time >= '2020') & (d.time < '2026')].copy()
    d['held'] = d.seen.notna()
    b = pd.cut(d.cloud_cover, CLOUD_BINS)
    like = b.map(d[d.held].groupby(b, observed=False).seen.mean()).astype(float)
    d['seen'] = d.seen.fillna(like)
    return d.dropna(subset=['seen'])


def match(times, w, source):
    """Weather in the time step that holds each time."""
    step = '60min' if source == 'ceres' else None
    if step is None:
        step = f'{int(pd.Series(w.index).diff().dt.total_seconds().median() // 60)}min'
    return w.reindex(pd.DatetimeIndex(times).floor(step))


def scene_weather(site, d, w, source):
    """Weather for each scene: the clearness index of the moment, the variance of its day."""
    off = pd.Timedelta(hours=config()['sites'][site]['utc_offset'])
    local = w.index + off
    ok = usual_steps(site, source, local)
    day = local[ok].normalize()
    var = add_variance(w[ok], day)['var'].groupby(day).first()
    x = match(d.time, w, source)[['kt', 'cloud']]
    return x.assign(var=var.reindex(d.local.dt.normalize()).values)


def scores(d, p):
    g = pd.DataFrame({'m': d.local.dt.month.values, 'y': d.seen.values, 'p': p})
    m = g.groupby('m').mean()
    late = (d.time >= COMPLETE_FROM).values
    ml = g[late].groupby('m').mean()
    rms = lambda a: float(np.sqrt((a ** 2).mean()))  # noqa: E731
    return {'n': len(d), 'scene_r': float(np.corrcoef(g.y, g.p)[0, 1]), 'bias': float((g.p - g.y).mean()),
            'month_r': float(m.y.corr(m.p)), 'month_rmse': rms(m.y - m.p),
            'late_bias': float((g.p - g.y)[late].mean()), 'late_month_rmse': rms(ml.y - ml.p)}


@click.group()
def cli():
    pass


@cli.command()
def calibrate():
    """Fit P(crown clear | weather) at BCI; test on each year left out."""
    out = {}
    scenes = bci_scenes()
    for source in SOURCES:
        x = scene_weather('bci', scenes, weather('bci', source), source)
        ok = x.notna().all(axis=1).values
        d, x = scenes[ok], design(x[ok])
        p, year = np.zeros(len(d)), d.local.dt.year.values
        for y in np.unique(year):
            t = year == y
            p[t] = logistic(x[t] @ fit(x[~t], d.seen.values[~t]))
        b = fit(x, d.seen.values)
        out[source] = {'coef': dict(zip(('intercept', *PREDICTORS), b.tolist())),
                       'held_out': scores(d, p)}
        click.echo(f'{source}: {np.round(b, 2)} ' + ', '.join(
            f'{k} {v:.3g}' for k, v in out[source]['held_out'].items()))
    (ROOT / 'calibration.json').write_text(json.dumps(out, indent=1))
    click.echo('Now run `fit`: the fit at all sites was removed with the old calibration.')


def doy_index(days):
    return np.minimum(np.asarray(pd.DatetimeIndex(days).dayofyear) - 1, om.DAYS - 1)


def running_mean(x, n=SMOOTH):
    return np.convolve(np.r_[x[-(n // 2):], x, x[:n // 2]], np.ones(n) / n, 'valid')


def by_doy(values, days):
    """Mean by day of year (0-364, Dec 31 of leap years joined to day 364), over years."""
    i = doy_index(days)
    return pd.Series(np.asarray(values)).groupby(i).mean().reindex(range(om.DAYS)).values


def water_year(local):
    """Year in which each local time's October-September year ends."""
    t = pd.DatetimeIndex(local)
    return np.asarray(t.year + (t.month >= 10))


def usual_steps(site, source, local, year=None):
    """Which time steps (local time) are at the site's usual pass times, the middle 90%.

    Passes get later from year to year, so tests use the pass times of one water year (`year`).
    Without it, all passes since COMPLETE_FROM count.
    """
    c = catalog(site)
    c = pd.DatetimeIndex(c[c.time >= COMPLETE_FROM].local)
    if year is not None:
        c = c[water_year(c) == year]
    lo, hi = np.quantile(c.hour + c.minute / 60, [0.05, 0.95])
    h = np.asarray(local.hour + local.minute / 60)
    step = 1 if source == 'ceres' else 0.25  # hours a step covers, at most
    if h.min() > lo or h.max() < hi - step:
        raise ValueError(f'{site} {source}: weather from {h.min():.2f} to {h.max():.2f} h misses '
                         f'passes, which come from {lo:.2f} to {hi:.2f} h')
    return (h > lo - (source == 'ceres')) & (h <= hi)


def clear_by_date(site, source, coef=None):
    """P(crown clear in a pass) on every date on record, at the site's usual pass times."""
    if coef is None:
        coef = load_coef(source, 'all')
    off = pd.Timedelta(hours=config()['sites'][site]['utc_offset'])
    w = weather(site, source)
    local = w.index + off
    ok = usual_steps(site, source, local)
    date = local[ok].normalize()
    p = logistic(design(add_variance(w[ok], date)) @ np.asarray(coef))
    day = pd.Series(p).groupby(date).mean()
    day = day.reindex(pd.date_range(day.index.min(), day.index.max()))
    usual = by_doy(day.values, day.index)
    return day.fillna(pd.Series(usual[doy_index(day.index)], index=day.index))


def clear_chance(site, source, coef=None):
    """The same averaged by day of year over years, smoothed."""
    day = clear_by_date(site, source, coef)
    return running_mean(by_doy(day.values, day.index))


def passes_per_day(times):
    """Passes at least an hour apart on each day that has any."""
    out = {}
    for day, g in times.groupby(times.dt.normalize()):
        k, last = 0, None
        for t in g:
            if last is None or t - last >= MIN_GAP:
                k, last = k + 1, t
        out[day] = min(k, KMAX)
    return pd.Series(out, dtype=int)


def pass_chance(site, start=COMPLETE_FROM, end='2026-12-01', c=None):
    """P(K = 0..KMAX passes) for each day of year, with a yearly and half-yearly cycle."""
    c = catalog(site) if c is None else c
    days = pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
    k = passes_per_day(c.local).reindex(days, fill_value=0)
    x = lambda d: np.column_stack([np.ones(len(d))] + [  # noqa: E731
        f(j * 2 * np.pi * (d + 0.5) / om.DAYS) for j in (1, 2) for f in (np.cos, np.sin)])
    b = fit(x(np.minimum(days.dayofyear.values - 1, om.DAYS - 1)), (k > 0).values.astype(float))
    some = logistic(x(np.arange(om.DAYS)) @ b)
    share = np.array([(k == i).sum() for i in range(1, KMAX + 1)]) / (k > 0).sum()
    return np.column_stack([1 - some, some[:, None] * share])


def daily(site, source, coef=None):
    """P(j clear views) for each day of an average year."""
    return om.daily_views(pass_chance(site), clear_chance(site, source, coef), RHO)


def at_least_in_sequence(site, source, duration, nmax, coef=None):
    """P(N >= nmax) by day of year using the real weather of every past year. A check only.

    Each event is placed on its actual dates in each year on record, which keeps cloudy spells of
    several days, then averaged over years. Predictions do not use this.
    """
    day = clear_by_date(site, source, coef)
    q = om.daily_views(pass_chance(site)[doy_index(day.index)], day.values, RHO)
    c = np.arange(duration // 2, len(day) - (duration - duration // 2) + 1)
    pmf = np.zeros((len(c), nmax))
    pmf[:, 0] = 1
    for offset in range(duration):
        z, new = q[c + offset - duration // 2], np.zeros_like(pmf)
        for j in range(min(z.shape[1], nmax)):
            new[:, j:] += pmf[:, :nmax - j] * z[:, [j]]
        pmf = new
    return running_mean(by_doy(1 - pmf.sum(1), day.index[c]))


def crown_views():
    """Clear views at least an hour apart, per BCI crown and day, 2020-2025."""
    z = np.load(CROWN_SERIES, allow_pickle=True)
    s = pd.DataFrame(json.loads(str(z['scenes'])))
    t = pd.to_datetime(s.scene.str[:15], format='%Y%m%d_%H%M%S') - pd.Timedelta(hours=5)
    days = pd.date_range('2020-01-01', '2025-12-31')
    n = len(json.loads(str(z['crowns'])))
    seen = np.zeros((n, len(s)), bool)
    ok = (z['obs_n_px'] > 0) & (z['obs_n_clear'] >= MIN_CLEAR * z['obs_n_px'])
    seen[z['obs_crown'][ok], z['obs_scene'][ok]] = True
    out, last = np.zeros((n, len(days)), np.int16), np.full(n, -np.inf)
    minute = (t - days[0]).dt.total_seconds().values / 60
    for i in np.argsort(minute, kind='stable'):
        d = int(minute[i] // 1440)
        if 0 <= d < len(days):
            new = seen[:, i] & (minute[i] - last >= MIN_GAP.total_seconds() / 60)
            out[new, d] += 1
            last[new] = minute[i]
    return out, days


@cli.command()
def validate():
    """Compare model and actual crown views at BCI since the catalog became complete.

    `all`: fitted at all sites, BCI included, as `predict` uses it. `bci`: fitted on BCI crowns.
    """
    v, days = crown_views()
    cum = np.concatenate([np.zeros((len(v), 1), int), np.cumsum(v, 1)], 1)
    first = days.get_loc(pd.Timestamp(COMPLETE_FROM))
    coef = {s: load_coef('nsrdb', s) for s in ('all', 'bci')}
    model = {s: daily('bci', 'nsrdb', b) for s, b in coef.items()}
    rows = []
    for w in (3, 7, 14, 28, 56):
        c = np.arange(first + w // 2, len(days) - (w - w // 2) + 1)
        got = cum[:, c + w - w // 2] - cum[:, c - w // 2]
        for n in (1, 2, 3, 5):
            y = by_doy((got >= n).mean(0), days[c])
            r = {'days': w, 'n': n, 'actual': np.nanmean(y)}
            for s, d in model.items():
                p = om.at_least(d, w, n)
                r |= {s: p.mean(), f'{s}_sequence': at_least_in_sequence(
                    'bci', 'nsrdb', w, n, coef[s]).mean(),
                      f'{s}_r': np.corrcoef(running_mean(y), p)[0, 1] if p.std() > 1e-6 else np.nan,
                      f'{s}_mae': np.abs(running_mean(y) - p).mean()}
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / 'bci_validation.csv', index=False)
    click.echo(d.round(2).to_string(index=False))


def grid_views(d, days):
    """Clear views at least an hour apart, per grid block and day, from clear_fraction.csv rows."""
    unpack = lambda x: np.unpackbits(np.frombuffer(bytes.fromhex(x), np.uint8))  # noqa: E731
    seen = np.array([unpack(x) for x in d.grid_seen], bool)
    minute = (d.local - days[0]).dt.total_seconds().values / 60
    out, last = np.zeros((seen.shape[1], len(days)), np.int16), np.full(seen.shape[1], -np.inf)
    for i in np.argsort(minute, kind='stable'):
        k = int(minute[i] // 1440)
        if 0 <= k < len(days):
            new = seen[i] & (minute[i] - last >= MIN_GAP.total_seconds() / 60)
            out[new, k] += 1
            last[new] = minute[i]
    return out


@cli.command()
def sites():
    """Compare the model with Planet cloud masks at every site, BCI included.

    Uses site_clear_fraction.py's table for every site whose scenes are all masked and measured.
    The model is as fitted on BCI crowns, so only the other sites test it. Tables: scene (weather of the same moment against the clear share
    of each scene), season (historical average against the clear share by month) and events (chance
    of n views, with the passes of the scenes that were ordered).
    """
    sel = pd.read_csv(ROOT / 'validation/selection.csv')
    got = pd.read_csv(ROOT / 'validation/clear_fraction.csv')
    days = pd.date_range(TEST_START, TEST_END, inclusive='left')
    month = days.month.values
    rows = {'scene': [], 'season': [], 'events': [], 'months': []}
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    for site in sel.site.unique():
        d = got[got.site == site].merge(catalog(site)[['scene', 'time', 'local', 'cloud_cover']])
        if len(d) < (sel.site == site).sum():
            click.echo(f'{site}: {len(d)} of {(sel.site == site).sum()} scenes measured, left out')
            continue
        m = d.local.dt.month
        seen = d.block.groupby(m)
        # sampling error of a monthly mean; scenes of one week share their weather, so by week
        week = d.groupby([m.rename('m'), d.local.dt.strftime('%G%V').rename('w')]).block.agg(
            ['mean', 'size'])
        se = week.groupby('m').apply(
            lambda g: np.sqrt((g['size'] ** 2 * (g['mean'] - np.average(
                g['mean'], weights=g['size'])) ** 2).sum()) / g['size'].sum())
        views = grid_views(d, days)
        cum = np.concatenate([np.zeros((len(views), 1), int), np.cumsum(views, 1)], 1)
        chance = pass_chance(site, TEST_START, TEST_END, d.sort_values('time'))
        for source in SOURCES:
            b = load_coef(source)
            w = weather(site, source)
            x = scene_weather(site, d, w, source)
            ok = x.notna().all(axis=1).values
            if ok.mean() > 0.5:
                p = logistic(design(x[ok]) @ b)
                y = d.block[ok].values
                g = pd.DataFrame({'y': y, 'p': p}).groupby(m[ok].values).mean()
                rows['scene'].append({
                    'site': site, 'source': source, 'n': int(ok.sum()), 'actual': y.mean(),
                    'model': p.mean(), 'scene_r': np.corrcoef(y, p)[0, 1],
                    'month_r': g.y.corr(g.p), 'month_rmse': rms(g.y - g.p)})
            clear = TestClimate(site, source)(b)
            p = pd.Series(clear[test_index(d.local)])
            mean, y, p = p.mean(), seen.mean(), p.groupby(m.values).mean()
            r = {'site': site, 'source': source, 'actual': d.block.mean(),
                 'model': mean, 'month_r': y.corr(p),
                 'month_rmse': rms(y - p), 'sampling_error': rms(se),
                 'flat_rmse': rms(y - d.block.mean())}
            rows['season'].append(r)
            rows['months'].append(pd.DataFrame({
                'site': site, 'source': source, 'month': y.index, 'n': seen.size().values,
                'actual': y.values, 'se': se.values, 'model': p.values}))
            for width in (7, 14, 28):
                c = np.arange(width // 2, len(days) - (width - width // 2) + 1)
                v = cum[:, c + width - width // 2] - cum[:, c - width // 2]
                for n in (1, 3):
                    a, e = (v >= n).mean(0), test_events(chance, clear, width, n, days[c])
                    a, e = (pd.Series(z).groupby(month[c]).mean() for z in (a, e))
                    rows['events'].append({'site': site, 'source': source, 'days': width, 'n': n,
                                           'actual': a.mean(), 'model': e.mean(),
                                           'month_rmse': rms(a - e)})
    if not rows['season']:
        return
    for k, t in rows.items():
        t = pd.concat(t) if k == 'months' else pd.DataFrame(t)
        t.to_csv(ROOT / f'validation/test_{k}.csv', index=False)
        if k != 'months':
            click.echo(f'\n{k}\n' + t.round(3).to_string(index=False))


class Climate:
    """clear_chance for one site and source as a fast function of the coefficients."""

    def __init__(self, site, source, predictors=PREDICTORS, year=None, w=None):
        off = pd.Timedelta(hours=config()['sites'][site]['utc_offset'])
        w = weather(site, source) if w is None else w
        local = w.index + off
        ok = usual_steps(site, source, local, year)
        w, day = w[ok], local[ok].normalize()
        self.x = design(add_variance(w, day) if 'var' in predictors else w, predictors)
        self.i, days = pd.factorize(day)
        self.n = np.bincount(self.i)
        all_days = pd.date_range(day.min(), day.max())
        self.doy, self.have = doy_index(days), np.bincount(doy_index(days), minlength=om.DAYS)
        self.total = np.bincount(doy_index(all_days), minlength=om.DAYS)
        if (self.have == 0).any():
            raise ValueError(f'{site} {source}: a day of year has no weather')

    def __call__(self, b):
        # a missing day takes the mean of its day of year, which leaves that mean unchanged
        return self.average(logistic(self.x @ b))

    def average(self, p):
        """Mean by day of year, smoothed, of a value for every time step."""
        day = np.bincount(self.i, p) / self.n
        return running_mean(np.bincount(self.doy, day, om.DAYS) / self.have)

    def with_gradient(self, b):
        p = logistic(self.x @ b)
        slope = p * (1 - p)
        return self.average(p), np.stack([self.average(slope * x) for x in self.x.T])


class TestClimate:
    """Climate at the pass times of each test year, one year's 365 values after another.

    Every year uses the same long-term average weather, not its own; only the time of day differs.
    """

    def __init__(self, site, source, predictors=PREDICTORS):
        w = weather(site, source)
        self.years = [Climate(site, source, predictors, y, w) for y in TEST_YEARS]

    def __call__(self, b):
        return np.concatenate([c(b) for c in self.years])

    def with_gradient(self, b):
        p, dp = zip(*(c.with_gradient(b) for c in self.years))
        return np.concatenate(p), np.concatenate(dp, axis=1)


def test_index(local):
    """Position of each local time in the values of a TestClimate."""
    return (water_year(local) - TEST_YEARS[0]) * om.DAYS + doy_index(local)


def test_events(chance, clear, duration, n, days):
    """P(at least n views) for events centered on each of `days`, from a TestClimate's values."""
    e = [om.at_least(om.daily_views(chance, p, RHO), duration, n)
         for p in clear.reshape(len(TEST_YEARS), om.DAYS)]
    return np.concatenate(e)[test_index(days)]


def fit_sites(data, start, free):
    """Coefficients that best predict clear shares from historical averages, sites weighted equally.

    data: list of (TestClimate, test_index of each scene, clear share of each scene). `free` says
    which coefficients may move from `start`.
    """
    free = np.array(free)

    def loss(z):
        b = start.copy()
        b[free] = z
        out, grad = 1e-5 * ((b - start) ** 2).sum(), 2e-5 * (b - start)
        for climate, i, y in data:
            p, dp = climate.with_gradient(b)
            p = np.clip(p[i], 1e-6, 1 - 1e-6)
            out -= np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            grad -= (dp[:, i] * (y / p - (1 - y) / (1 - p))).mean(1)
        return out, grad[free]
    r = minimize(loss, start[free], jac=True, method='BFGS', options={'gtol': 1e-5})
    if not r.success and np.abs(r.jac).max() > 1e-3:
        raise RuntimeError(r.message)
    b = start.copy()
    b[free] = r.x
    return b


def measured_sites(sel, got):
    """Sites whose scenes are all masked and measured."""
    n = got.groupby('site').size()
    return [s for s, k in sel.groupby('site', sort=False).size().items() if n.get(s, 0) >= k]


def site_data():
    """What fit_sites needs, for every site that is all masked and measured, and the scenes."""
    got = pd.read_csv(ROOT / 'validation/clear_fraction.csv')
    data, scenes = {}, {}
    for site in measured_sites(pd.read_csv(ROOT / 'validation/selection.csv'), got):
        d = got[got.site == site].merge(catalog(site)[['scene', 'time', 'local']])
        data[site], scenes[site] = (TestClimate(site, 'nsrdb'), test_index(d.local), d.block.values), d
    return data, scenes


@cli.command('fit')
def fit_all():
    """Fit the model in use: historical averages at all measured sites, weighted equally."""
    data, _ = site_data()
    out = json.loads((ROOT / 'calibration.json').read_text())
    b = fit_sites(list(data.values()), load_coef('nsrdb'), [True] * (1 + len(PREDICTORS)))
    out['nsrdb']['all_sites'] = {'coef': dict(zip(('intercept', *PREDICTORS), b.tolist())),
                                 'sites': list(data)}
    (ROOT / 'calibration.json').write_text(json.dumps(out, indent=1))
    click.echo(f'{len(data)} sites: ' + ', '.join(
        f'{k} {v:.2f}' for k, v in out['nsrdb']['all_sites']['coef'].items()))


def leave_one_out(job):
    """Rows of the `cross-validate` table for one weather source and held-out site."""
    source, target = job
    start = load_coef(source)
    got = pd.read_csv(ROOT / 'validation/clear_fraction.csv')
    sel = pd.read_csv(ROOT / 'validation/selection.csv')
    data, month, scenes = {}, {}, {}
    for site in measured_sites(sel, got):
        d = got[got.site == site].merge(catalog(site)[['scene', 'time', 'local']])
        data[site] = TestClimate(site, source), test_index(d.local), d.block.values
        month[site], scenes[site] = d.local.dt.month.values, d
    days = pd.date_range(TEST_START, TEST_END, inclusive='left')
    rows = []
    for site, (climate, i, y) in [(target, data[target])]:
        others = [v for k, v in data.items() if k != site]
        fits = {'BCI only': start if site != 'bci' else None,
                'BCI + shift': fit_sites(others, start, [True] + [False] * len(PREDICTORS))
                if site != 'bci' else None,
                'all other sites': fit_sites(others, start, [True] * len(start))}
        level = np.mean([v[2].mean() for v in others])
        g = pd.Series(y).groupby(month[site]).mean()
        for name, b in {**fits, 'constant': level}.items():
            if b is None:
                continue
            clear = np.full(len(TEST_YEARS) * om.DAYS, b) if name == 'constant' else climate(b)
            p = pd.Series(clear[i]).groupby(month[site]).mean()
            r = {'source': source, 'site': site, 'model': name, 'actual': y.mean(),
                 'predicted': clear[i].mean(), 'bias': clear[i].mean() - y.mean(),
                 'month_rmse': np.sqrt(((p - g) ** 2).mean()),
                 'month_r': np.nan if name == 'constant' else p.corr(g)}
            v = grid_views(scenes[site], days)
            cum = np.concatenate([np.zeros((len(v), 1), int), np.cumsum(v, 1)], 1)
            c = np.arange(7, len(days) - 6)
            chance = pass_chance(site, TEST_START, TEST_END, scenes[site].sort_values('time'))
            r['seen_14d'] = (cum[:, c + 7] - cum[:, c - 7] >= 1).mean()
            r['predicted_14d'] = test_events(chance, clear, 14, 1, days[c]).mean()
            if name != 'constant':
                r |= dict(zip(('intercept', *PREDICTORS), b))
            rows.append(r)
    return pd.DataFrame(rows)


@cli.command('cross-validate')
def cross_validate():
    """Does fitting on several sites help? Predict each site from a model that has not seen it.

    `BCI only` is fitted on BCI crowns, so it is not tested at BCI. `BCI + shift` keeps its response to
    weather and fits the intercept on the other sites. `all other sites` fits everything on them, as
    `fit` does for the model in use. `constant` is their mean
    clear share, with no weather at all. Fits use historical averages, as predictions do, because
    NSRDB ends before the test images at three sites.
    """
    ready = measured_sites(pd.read_csv(ROOT / 'validation/selection.csv'),
                           pd.read_csv(ROOT / 'validation/clear_fraction.csv'))
    click.echo(f'{len(ready)} sites: ' + ', '.join(ready))
    jobs = [(source, site) for source in SOURCES for site in ready]
    with ProcessPoolExecutor(5) as pool:
        d = pd.concat(pool.map(leave_one_out, jobs))
    d.to_csv(ROOT / 'validation/cross_validation.csv', index=False)
    click.echo(d.round(3).to_string(index=False))
    away = d[d.site != 'bci']
    t = away.assign(abs_bias=away.bias.abs(), error_14d=(away.predicted_14d - away.seen_14d).abs())
    for name, u in (('all sites other than BCI', t), ('the first five', t[t.site.isin(FIRST)])):
        click.echo(f'\nmean over {name} ({u.site.nunique()})\n' + u.groupby(
            ['source', 'model'], sort=False)[
                ['bias', 'abs_bias', 'month_rmse', 'month_r', 'error_14d']].mean().round(3).to_string())


EVENTS = {'clear in one pass': None, '1+ views in 14 days': 1, '3+ views in 14 days': 3}


def held_out_predictions(job):
    """Predicted chance and measured clear share for one site, from a fit to the others.

    One row per scene (`clear in one pass`) and per center date of a 14-day event. `actual` is the
    share of the box's blocks that were clear, or that had the views.
    """
    site, data, scenes = job
    climate, i, y = data[site]
    clear = climate(fit_sites([v for k, v in data.items() if k != site], load_coef('nsrdb'),
                              [True] * (1 + len(PREDICTORS))))
    rows = [pd.DataFrame({'what': 'clear in one pass', 'date': scenes.local.dt.normalize().values,
                          'predicted': clear[i], 'actual': y})]
    days = pd.date_range(TEST_START, TEST_END, inclusive='left')
    views = grid_views(scenes, days)
    cum = np.concatenate([np.zeros((len(views), 1), int), np.cumsum(views, 1)], 1)
    c = np.arange(7, len(days) - 6)
    chance = pass_chance(site, TEST_START, TEST_END, scenes.sort_values('time'))
    for what, n in EVENTS.items():
        if n:
            rows.append(pd.DataFrame({
                'what': what, 'date': days[c], 'predicted': test_events(chance, clear, 14, n, days[c]),
                'actual': (cum[:, c + 7] - cum[:, c - 7] >= n).mean(0)}))
    return pd.concat(rows).assign(site=site)


def slope(p, y, w):
    """Intercept and slope of the outcome's log odds on the predicted log odds (ideal 0 and 1)."""
    p = np.clip(p, 1e-3, 1 - 1e-3)
    x = np.column_stack([np.ones(len(p)), np.log(p / (1 - p))])
    return minimize(lambda b: ((w * (np.logaddexp(0, x @ b) - y * (x @ b))).sum(),
                               x.T @ (w * (logistic(x @ b) - y))), [0., 1.], jac=True,
                    method='BFGS').x


@cli.command()
@click.option('--site', 'only', help='Show one site, still fitted on all the others. Default: pool all.')
@click.option('--draws', default=1000, show_default=True)
def reliability(only, draws):
    """Of everything given a chance of about 30%, was 30% clear? Every site left out of its fit.

    Outcomes are clear shares of the box, not yes or no. Their mean is still the chance that a random
    place in the box is clear, so it should equal the prediction. Places in a scene share clouds and
    scenes share weather, so error bars resample whole months of each site, not scenes or blocks.
    Writes validation/reliability[_SITE].png and .csv.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data, scenes = site_data()
    with ProcessPoolExecutor(5) as pool:
        t = pd.concat(pool.map(held_out_predictions, [(s, data, scenes[s]) for s in data
                                                       if only in (None, s)]))
    out = ROOT / f'validation/reliability{f"_{only}" if only else ""}.png'
    if not only:
        t.to_csv(ROOT / 'validation/reliability_points.csv', index=False)
    t['bin'] = np.minimum((t.predicted * 10).astype(int), 9)
    rng, sites, tables = np.random.default_rng(0), list(t.site.unique()), []
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4), sharex=True, sharey=True, layout='constrained')
    for ax, what in zip(axes, EVENTS):
        d = t[t.what == what]
        month = d.date.dt.strftime('%Y%m')
        # sums per site, month and bin, so that a resample is only a weighting of rows
        g = d.groupby(['site', month.rename('month'), 'bin']).agg(
            n=('actual', 'size'), p=('predicted', 'sum'), y=('actual', 'sum')).reset_index()
        unit, units = pd.factorize(g.site + g.month)
        home = pd.Series(units).str[:-6].values
        boot, slopes = np.full((draws, 10), np.nan), []
        for k in range(draws):
            w = np.zeros(len(units))
            for s in sites:
                j = np.flatnonzero(home == s)
                w[j] = np.bincount(rng.integers(0, len(j), len(j)), minlength=len(j))
            w = w[unit]
            n = np.bincount(g.bin, w * g.n, 10)
            with np.errstate(invalid='ignore', divide='ignore'):
                boot[k] = (np.bincount(g.bin, w * g.y, 10) - np.bincount(g.bin, w * g.p, 10)) / n
            pick = np.bincount(rng.integers(0, len(sites), len(sites)), minlength=len(sites))
            v = (w if only else pick[pd.Categorical(g.site, sites).codes]) * g.n.values
            slopes.append(slope((g.p / g.n).values, (g.y / g.n).values, v)[1])
        b = d.groupby('bin').agg(n=('actual', 'size'), sites=('site', 'nunique'),
                                 predicted=('predicted', 'mean'), actual=('actual', 'mean'),
                                 mostly_clear=('actual', lambda v: (v > 0.9).mean()),
                                 mostly_not=('actual', lambda v: (v < 0.1).mean()))
        gap = b.actual - b.predicted
        lo, hi = np.nanquantile(boot[:, b.index], [0.025, 0.975], axis=0)
        b['low'], b['high'] = b.predicted + lo, b.predicted + hi
        b.insert(0, 'what', what)
        tables.append(b)
        a = slope((g.p / g.n).values, (g.y / g.n).values, g.n.values)[1]
        click.echo(f'\n{what}: mean gap {(b.n * gap.abs()).sum() / b.n.sum():.3f}, predicted '
                   f'{d.predicted.mean():.3f}, actual {d.actual.mean():.3f}, slope {a:.2f} '
                   f'({np.quantile(slopes, 0.025):.2f}-{np.quantile(slopes, 0.975):.2f}, {"months" if only else "sites"} resampled)')
        click.echo(b.drop(columns='what').round(3).to_string())
        e = d.groupby(['site', 'bin']).agg(p=('predicted', 'mean'), y=('actual', 'mean'),
                                           n=('actual', 'size'))
        e = e[e.n >= 20]
        ax.plot([0, 1], [0, 1], color='#8a8984', lw=1)
        if not only:
            ax.plot(e.p, e.y, 'o', ms=4, color='#b9b8b1', mew=0, label='One site')
        ax.errorbar(b.predicted, b.actual, [np.maximum(b.actual - b.low, 0), np.maximum(b.high - b.actual, 0)],
                    fmt='o', ms=8, lw=1.5, color='#257de0', mec='white', label=config()['sites'][only]['name'].split(',')[0] if only else 'All sites')
        ax.set_title(what[0].upper() + what[1:], fontsize=10, loc='left')
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal', xlabel='Predicted chance')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(color='#e1e0d9', lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Measured share')
    axes[0].legend(frameon=False, fontsize=9, loc='upper left')
    pd.concat(tables).to_csv(out.with_suffix('.csv'))
    fig.savefig(out, dpi=200)
    click.echo(out)


START = {'kt': 15., 'var': 0., 'cloud': 0.}
TERMS = {'clearness + variance': ('kt', 'var'), 'clearness only': ('kt',),
         'variance only': ('var',), 'cloud only': ('cloud',), 'clearness + cloud': ('kt', 'cloud'),
         'all three': ('kt', 'var', 'cloud')}
ABLATIONS = [(s, t) for s in ('nsrdb', 'ceres') for t in TERMS
             if s == 'nsrdb' or 'var' not in TERMS[t]]  # CERES is hourly: no variance in a window


def ablate_job(job):
    """Error at one held-out site for one weather source and choice of terms."""
    source, name, target = job
    terms = TERMS[name]
    got = pd.read_csv(ROOT / 'validation/clear_fraction.csv')
    data, months = {}, {}
    for site in measured_sites(pd.read_csv(ROOT / 'validation/selection.csv'), got):
        d = got[got.site == site].merge(catalog(site)[['scene', 'local']])
        data[site] = TestClimate(site, source, terms), test_index(d.local), d.block.values
        months[site] = d.local.dt.month.values
    rows = []
    for t in target:
        climate, i, y = data[t]
        start = np.array([0., *(START[k] for k in terms)])
        b = fit_sites([v for k, v in data.items() if k != t], start, [True] * len(start))
        g = pd.DataFrame({'p': climate(b)[i], 'y': y}).groupby(months[t]).mean()
        rows.append({'source': source, 'site': t, 'terms': name, 'intercept': b[0],
                     **dict(zip(terms, b[1:])), 'abs_bias': abs(climate(b)[i].mean() - y.mean()),
                     'month_rmse': np.sqrt(((g.p - g.y) ** 2).mean()), 'month_r': g.p.corr(g.y)})
    return rows


@cli.command()
def ablate():
    """Does the model need both weather terms? Try each choice of terms on held-out data.

    Two tests: sites left out of a fit to the others' historical averages, and years left out of the
    scene-by-scene fit at BCI.
    """
    ready = measured_sites(pd.read_csv(ROOT / 'validation/selection.csv'),
                           pd.read_csv(ROOT / 'validation/clear_fraction.csv'))
    jobs = [(source, name, half) for source, name in ABLATIONS for half in (ready[::2], ready[1::2])]
    with ProcessPoolExecutor(5) as pool:
        d = pd.DataFrame([r for rows in pool.map(ablate_job, jobs) for r in rows])
    d.to_csv(ROOT / 'validation/ablation.csv', index=False)
    click.echo(f'{len(ready)} sites, each left out in turn; means over those other than BCI')
    click.echo(d[d.site != 'bci'].groupby(['source', 'terms'], sort=False)[
        ['abs_bias', 'month_rmse', 'month_r', 'kt', 'var', 'cloud']].mean().round(3).to_string())
    click.echo('\nmonthly error by site\n' + d.pivot(
        index='site', columns=['source', 'terms'], values='month_rmse').round(3).to_string())
    scenes, rows = bci_scenes(), []
    for source, name in ABLATIONS:
        w, terms = weather('bci', source), TERMS[name]
        x = scene_weather('bci', scenes, w, source) if source == 'nsrdb' else match(
            scenes.time, w, source)
        ok = x.notna().all(axis=1).values
        d, z = scenes[ok], design(x[ok], terms)
        year, y, p = d.local.dt.year.values, d.seen.values, np.zeros(ok.sum())
        for t in np.unique(year):
            p[year == t] = logistic(z[year == t] @ fit(z[year != t], y[year != t]))
        q = np.clip(p, 1e-6, 1 - 1e-6)
        rows.append({'source': source, 'terms': name,
                     'log_loss': -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)),
                     **{k: v for k, v in scores(d, p).items() if k in ('scene_r', 'month_rmse')}})
    click.echo('\nBCI scenes, each year left out\n' + pd.DataFrame(rows).round(3).to_string(index=False))


@cli.command()
def frozen():
    """Compare new sites with the predictions saved before their images arrived."""
    pred = pd.concat(pd.read_csv(f).assign(saved=i) for i, f in enumerate(FROZEN, 1))
    pred = pred[pred.source.isin(SOURCES)]
    got = pd.read_csv(ROOT / 'validation/clear_fraction.csv')
    rows = []
    for site in measured_sites(pd.read_csv(ROOT / 'validation/selection.csv'), got):
        d = got[got.site == site].merge(catalog(site)[['scene', 'local']])
        m = d.local.dt.month.values
        y = d.block.groupby(m).mean()
        for (saved, model), g in pred[pred.site == site].groupby(['saved', 'model'], sort=False):
            p = g.sort_values('doy').clear.values[doy_index(d.local)]
            pm = pd.Series(p).groupby(m).mean()
            rows.append({'site': site, 'n': len(d), 'saved': saved, 'model': model,
                         'actual': d.block.mean(), 'predicted': p.mean(),
                         'bias': p.mean() - d.block.mean(),
                         'month_rmse': np.sqrt(((pm - y) ** 2).mean()), 'month_r': pm.corr(y)})
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / 'validation/frozen_test.csv', index=False)
    click.echo(t.round(3).to_string(index=False))
    t['abs_bias'] = t.bias.abs()
    click.echo('\nmean over new sites, by set of saved predictions\n' + t.groupby(['saved', 'model'], sort=False)
               .agg(sites=('site', 'nunique'), bias=('bias', 'mean'), abs_bias=('abs_bias', 'mean'),
                    month_rmse=('month_rmse', 'mean'), month_r=('month_r', 'mean')).round(3).to_string())


@cli.command()
@click.option('--out', type=click.Path(path_type=Path), default=ROOT / 'validation/test_season.png',
              show_default=True)
def plot(out):
    """Clear share by month, measured and predicted, at every site tested by `sites`."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = pd.read_csv(ROOT / 'validation/test_months.csv')
    held = pd.read_csv(ROOT / 'validation/cross_validation.csv')
    held = held[held.model == 'all other sites'].set_index('site')
    names = {k: v.get('name', k) for k, v in config()['sites'].items()}
    ids = list(t.site.unique())
    ncol = min(3 if len(ids) < 10 else 4, len(ids))
    nrow = -(-len(ids) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.6 * nrow + 0.6), sharex=True,
                             sharey=True, squeeze=False, layout='constrained')
    mid = [pd.Timestamp(2023, m, 15).dayofyear for m in range(1, 13)]
    for ax, site in zip(axes.flat, ids):
        climate, doy = TestClimate(site, 'nsrdb'), np.arange(1, om.DAYS + 1)
        for b, color, lw, label in (
                (load_coef('nsrdb'), '#8fbdf0', 1.5, 'Predicted, fitted at BCI'),
                (held.loc[site, ['intercept', *PREDICTORS]].values.astype(float), '#257de0', 2,
                 'Predicted, fitted at all other sites')):
            ax.plot(doy, climate(b).reshape(-1, om.DAYS).mean(0), color=color, lw=lw, label=label)
        m = t[(t.site == site) & (t.source == 'nsrdb')]
        ax.errorbar([mid[i - 1] for i in m.month], m.actual, m.se, fmt='o', color='#0b0b0b', ms=5,
                    lw=1, label='Planet cloud masks, Oct 2023 - Sep 2026')
        ax.set_title(f'{names[site]} (n = {m.n.sum()})', fontsize=10, loc='left')
        ax.grid(axis='y', color='#e1e0d9', lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set(ylim=(0, 1), xlim=(1, 365), xticks=mid[::2],
               xticklabels=['Jan', 'Mar', 'May', 'Jul', 'Sep', 'Nov'])
        ax.tick_params(labelbottom=True, labelsize=8)
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('Chance a pass is clear')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncols=2,
               frameon=False, fontsize=9)
    fig.savefig(out, dpi=200)
    click.echo(out)


@cli.command('plot-fits')
@click.option('--out', type=click.Path(path_type=Path), default=ROOT / 'validation/compare_fits.png',
              show_default=True)
def plot_fits(out):
    """The fit to BCI crowns against the fit to all sites: at BCI by season, and at the other sites.

    Run `fit` and `cross-validate` first. Elsewhere each site is left out of both fits.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    looks = {'all': ('#257de0', 'Fitted to all sites'), 'bci': ('#eb6834', 'Fitted to BCI only')}
    views, days = crown_views()
    cum = np.concatenate([np.zeros((len(views), 1), int), np.cumsum(views, 1)], 1)
    c = np.arange(days.get_loc(pd.Timestamp(COMPLETE_FROM)) + 7, len(days) - 6)
    got = cum[:, c + 7] - cum[:, c - 7]
    scenes = bci_scenes()
    scenes = scenes[scenes.time >= COMPLETE_FROM]
    actual = [scenes.seen.groupby(scenes.local.dt.month).mean()] + [
        pd.Series((got >= n).mean(0)).groupby(days[c].month).mean() for n in (1, 3)]
    fig = plt.figure(figsize=(10.5, 8.2), layout='constrained')
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    axes = top.subplots(1, 3, sharey=True)
    mid, doy = [pd.Timestamp(2023, m, 15).dayofyear for m in range(1, 13)], np.arange(1, om.DAYS + 1)
    for name, (color, label) in looks.items():
        coef = load_coef('nsrdb', name)
        clear, d = clear_chance('bci', 'nsrdb', coef), daily('bci', 'nsrdb', coef)
        for ax, y in zip(axes, (clear, om.at_least(d, 14, 1), om.at_least(d, 14, 3))):
            ax.plot(doy, y, color=color, lw=2, label=label)
    for ax, y, title in zip(axes, actual, ('Clear in one pass', '1+ views in 14 days',
                                           '3+ views in 14 days')):
        ax.plot([mid[m - 1] for m in y.index], y, 'o', color='#0b0b0b', ms=6, clip_on=False, zorder=5,
                label='Measured in Planet images')
        ax.set_title(title, fontsize=10, loc='left')
        ax.set(ylim=(0, 1), xlim=(1, om.DAYS), xticks=mid[::2],
               xticklabels=['Jan', 'Mar', 'May', 'Jul', 'Sep', 'Nov'])
        ax.grid(axis='y', color='#e1e0d9', lw=0.6)
    axes[0].set_ylabel('Chance')
    top.suptitle('At BCI', x=0.01, ha='left', fontsize=12, weight='bold')
    top.legend(*axes[0].get_legend_handles_labels(), loc='outside upper right', ncols=3,
               frameon=False, fontsize=9)
    t = pd.read_csv(ROOT / 'validation/cross_validation.csv')
    t['bias_14d'] = t.predicted_14d - t.seen_14d
    t = t[t.site != 'bci'].set_index('site')
    a, b = t[t.model == 'all other sites'], t[t.model == 'BCI only']
    order = b.bias.sort_values().index
    names = {k: v['name'].split(',')[0] for k, v in config()['sites'].items()}
    lower = bottom.subplots(1, 2, sharey=True)
    for ax, k, title in zip(lower, ('bias', 'bias_14d'), ('Clear in one pass', '1+ views in 14 days')):
        y = np.arange(len(order))
        ax.hlines(y, a[k][order], b[k][order], color='#c9c8c2', lw=2, zorder=1)
        for v, (color, _) in ((b, looks['bci']), (a, looks['all'])):
            ax.scatter(v[k][order], y, s=48, color=color, ec='white', lw=1, zorder=2)
        ax.axvline(0, color='#8a8984', lw=1, zorder=0)
        ax.set_title(f'{title}\nMean error: all sites {a[k].abs().mean():.3f}, '
                     f'BCI only {b[k].abs().mean():.3f}', fontsize=10, loc='left')
        ax.set(yticks=y, yticklabels=[names[s] for s in order], ylim=(-0.7, len(order) - 0.3),
               xlabel='Predicted minus measured chance')
        ax.grid(axis='x', color='#e1e0d9', lw=0.6)
        ax.tick_params(axis='y', length=0, labelsize=9)
    bottom.suptitle('At the 21 other sites, each left out of both fits', x=0.01, ha='left', fontsize=12,
                    weight='bold')
    for ax in (*axes, *lower):
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out, dpi=200)
    pd.DataFrame({k: v for k, v in zip(('one pass', '1+ in 14 d', '3+ in 14 d'), actual)}).round(2).pipe(
        lambda d: click.echo(d.to_string()))
    click.echo(out)


@cli.command()
@click.argument('site')
@click.option('--center', type=click.DateTime(['%Y-%m-%d']), required=True,
              help='Center of the event; the year is ignored.')
@click.option('--days', 'duration', type=click.IntRange(1, om.DAYS), required=True)
@click.option('--n', default=1, show_default=True, help='Clear views wanted.')
@click.option('--source', type=click.Choice(SOURCES), default='nsrdb', show_default=True)
@click.option('--fit', 'sites', type=click.Choice(['all', 'bci']), default='all', show_default=True,
              help='Fitted at all sites, or on BCI crowns alone (closer to the crown views at BCI).')
def predict(site, center, duration, n, source, sites):
    """Chance of at least N clear views of one event in an average year."""
    s = min(center.timetuple().tm_yday - 1, om.DAYS - 1)
    pmf = om.views_pmf(daily(site, source, load_coef(source, sites)), s, duration, max(n, 10))
    click.echo(f'P(at least {n} clear views) = {pmf[n:].sum():.3f}')
    click.echo('views  chance')
    for j, q in enumerate(pmf):
        click.echo(f'{j:>4}{"+" if j == len(pmf) - 1 else " "}  {q:.3f}')


@cli.command()
def curves():
    """Per site and source: chance of clear sky, passes, and P(at least 1) by day of year."""
    rows = []
    for site in config()['sites']:
        k = pass_chance(site)
        for source in SOURCES:
            p = clear_chance(site, source)
            d = om.daily_views(k, p, RHO)
            r = {'site': site, 'source': source, 'doy': np.arange(1, om.DAYS + 1), 'clear': p,
                 'any_pass': 1 - k[:, 0]}
            r |= {f'p1_{w}d': om.at_least(d, w, 1) for w in (3, 7, 14, 28)}
            rows.append(pd.DataFrame(r))
    d = pd.concat(rows)
    d.round(4).to_csv(ROOT / 'site_curves.csv', index=False)
    click.echo(d.groupby(['site', 'source'], sort=False)[
        ['clear', 'any_pass', 'p1_3d', 'p1_7d', 'p1_14d', 'p1_28d']].mean().round(2).to_string())


if __name__ == '__main__':
    cli()
