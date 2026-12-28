#!/usr/bin/env python
"""How long must an event last for a given chance of at least one clear Planet view?

Turns the NSRDB observability model (site_observability.py, docs/observability_model.md) into
thresholds with uncertainty, by the date an event starts, and compares them with the clear views of
crowns on record at BCI (crowns 100% clear). Two questions, one model:

  thresholds  days needed for a chance of 50, 80, 90, 95% of at least one clear view
  chances     chance of at least one clear view for events of 1, 2, 3, 7, ... days

An event of D days starting on day s covers s to s + D - 1. Months are months of the start date.

Model at BCI. P(crown clear | weather), fitted to BCI crowns, is applied to every day of NSRDB on
record and multiplied by the chance of a pass that day. An event is placed on its real dates in every
weather year, so cloudy spells and unusual seasons are kept, and the chance is then averaged over
years. `independent` columns use the average by day of year instead, as `predict` does.

Intervals (--interval, 90% by default):
  fit      fit to resampled years of BCI scenes, resampled weather years, resampled months of passes
  average  the same, plus the error of the model at sites left out of its fit, as a lasting error of
           the site and one of each month, in log odds (sampling error of the test data removed)
  year     the same, for the chance in one single year instead of the average over years
At BCI, `average` is cautious, because the fit has seen BCI.

Crowns. Waiting time from each start date to the next clear view, pooled over crowns, with waits cut off
by the end of the record treated as censored (Kaplan-Meier). Intervals resample whole years, because
crowns share scenes and scenes of a season share weather: 6 years are 6 samples. The BCI fit has used
these same views; `heldout` columns come from the fit to the 21 other sites, which has not.

Independent days. The crown record is compared with itself after shuffling whole days within each month
of each year (removes spells) and within each calendar month over all years (removes unusual seasons too).

Outputs in OUTDIR: thresholds.csv, chances.csv, sources.csv (days for one chance with each source of
uncertainty alone), independence.csv, thresholds_by_day.csv, clear_view_thresholds.png/.pdf, and with
`sites`, thresholds_sites.csv and sites_coverage.csv.

    python scripts/clear_view_thresholds.py site bci --outdir DIR
    python scripts/clear_view_thresholds.py sites --outdir DIR
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

import json
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

import observability_model as om
import site_observability as so

DMAX = 240  # longest event considered, days
MONTH = pd.date_range('2021-01-01', periods=om.DAYS).month.values
NAMES = [pd.Timestamp(2021, m, 1).strftime('%b') for m in range(1, 13)]
WET = np.isin(np.arange(1, 13), range(5, 12))  # BCI rainy season by start month, May-November
BLUE, ORANGE, INK = '#2a78d6', '#d95f02', '#222222'


def logit(p):
    return np.log(p / (1 - p))


def days_needed(p, q):
    """Fewest whole days with a chance of at least q. p: (DMAX, ...), rising along axis 0."""
    ok = p >= q
    return np.where(ok.any(0), ok.argmax(0) + 1.0, np.inf)


def by_month(x):
    """Mean over the start days of each month; x: (..., 365) -> (..., 12)."""
    return np.stack([x[..., MONTH == m].mean(-1) for m in range(1, 13)], -1)


def smooth(x, n=so.SMOOTH):
    """Circular running mean along the last axis."""
    c = np.cumsum(np.concatenate([x[..., -(n // 2) - 1:], x, x[..., :n // 2]], -1), -1)
    return (c[..., n:] - c[..., :-n]) / n


# ---------------------------------------------------------------- model

class DailyWeather:
    """Chance that a crown is clear in a pass on each date on record, for any coefficients."""

    def __init__(self, site, years):
        off = pd.Timedelta(hours=so.config()['sites'][site]['utc_offset'])
        w = so.weather(site, 'nsrdb')
        local = w.index + off
        ok = so.usual_steps(site, 'nsrdb', local)
        w, day = w[ok], local[ok].normalize()
        x = so.design(so.add_variance(w, day))
        keep = (day.year >= years[0]) & (day.year <= years[1])
        self.x, day = x[keep], day[keep]
        self.years = np.unique(day.year)
        self.i, self.days = pd.factorize(day)
        self.n = np.bincount(self.i)
        # position in a (years, 365) table; Feb 29 joins Feb 28 and Dec 31 of leap years is dropped
        d = pd.DatetimeIndex(self.days)
        doy = d.dayofyear.values - 1
        doy = doy - (d.is_leap_year & (doy >= 59))
        self.cell = (d.year.values - self.years[0]) * om.DAYS + doy

    def __call__(self, b, shift=None):
        """(years, 365) chances. `shift` (365) moves the average by day of year, in log odds."""
        def table(eta):
            p = np.bincount(self.i, so.logistic(eta)) / self.n
            size = len(self.years) * om.DAYS
            with np.errstate(invalid='ignore', divide='ignore'):
                t = (np.bincount(self.cell, p, size) / np.bincount(self.cell, minlength=size)
                     ).reshape(-1, om.DAYS)
            return np.where(np.isnan(t), np.nanmean(t, 0), t)
        p = table(self.x @ b)
        if shift is None:
            return p
        # the same change of the average needs a larger change of single, more extreme days
        mean = smooth(p.mean(0))
        gain = mean * (1 - mean) / smooth((p * (1 - p)).mean(0))
        return so.logistic(logit(np.clip(p, 1e-9, 1 - 1e-9)) + shift * gain)


def chance_by_start(v):
    """P(at least one view) for events of 1..DMAX days from each date. v: (years, 365) -> (DMAX, years, 365).

    Events running past the last year go on into the first one.
    """
    flat = np.log1p(-np.clip(v.ravel(), 0, 1 - 1e-12))
    c = np.r_[0, np.cumsum(np.r_[flat, np.resize(flat, DMAX)])]
    s = np.arange(flat.size)
    return np.stack([1 - np.exp(c[s + d] - c[s]) for d in range(1, DMAX + 1)]).reshape(DMAX, *v.shape)


class Passes:
    """Chance of a pass by day of year, refitted to resampled calendar months."""

    def __init__(self, site):
        self.base = 1 - so.pass_chance(site)[:, 0]
        days = pd.date_range(so.COMPLETE_FROM, '2026-11-30')
        k = so.passes_per_day(so.catalog(site).local).reindex(days, fill_value=0).values
        self.multiple = (k > 1).mean()
        self.y = (k > 0).astype(float)
        self.block = pd.factorize(days.strftime('%Y%m'))[0]
        self.x = self.cycle(np.minimum(days.dayofyear.values - 1, om.DAYS - 1))

    @staticmethod
    def cycle(d):
        return np.column_stack([np.ones(len(d))] + [
            f(j * 2 * np.pi * (d + 0.5) / om.DAYS) for j in (1, 2) for f in (np.cos, np.sin)])

    def draw(self, rng):
        n = self.block.max() + 1
        rows = np.concatenate([np.flatnonzero(self.block == b) for b in rng.integers(0, n, n)])
        return so.logistic(self.cycle(np.arange(om.DAYS)) @ so.fit(self.x[rows], self.y[rows]))


def refit_bci(rng, draws):
    """Coefficients of the BCI fit from resampled years of scenes."""
    d = so.bci_scenes()
    x = so.scene_weather('bci', d, so.weather('bci', 'nsrdb'), 'nsrdb')
    ok = x.notna().all(axis=1).values
    d, x = d[ok], so.design(x[ok])
    y, year = d.seen.values, d.local.dt.year.values
    years, out = np.unique(year), []
    for _ in range(draws):
        rows = np.concatenate([np.flatnonzero(year == a) for a in rng.choice(years, len(years))])
        out.append(so.fit(x[rows], y[rows]))
    return np.array(out)


# ---------------------------------------------------------------- error at sites left out

def heldout_error(exclude):
    """Size of the model's error at sites left out of its fit, in log odds.

    From `reliability` (validation/reliability_points.csv): sd of a lasting error of the site, sd of the
    error of a month within it, and correlation of that between neighboring months. The sampling
    error of the measured clear shares, from the spread between weeks, is taken out.
    """
    t = pd.read_csv(so.ROOT / 'validation/reliability_points.csv', parse_dates=['date'])
    t = t[(t.what == 'clear in one pass') & ~t.site.isin(exclude)]
    site2, month2, lag, scale, lag_scale = [], 0, 0, 0, 0
    for _, d in t.groupby('site'):
        eta, y = logit(np.clip(d.predicted.values, 1e-4, 1 - 1e-4)), d.actual.values
        week = pd.factorize(d.date.dt.strftime('%G%V'))[0]
        e = brentq(lambda z: (so.logistic(eta + z) - y).mean(), -8, 8)
        p = so.logistic(eta + e)
        g = (p * (1 - p)).mean()
        site2.append(e ** 2 - (np.bincount(week, y - p) ** 2).sum() / (len(y) * g) ** 2)
        r, w, m = np.full(12, np.nan), np.full(12, np.nan), d.date.dt.month.values
        for k in range(12):
            j = m == k + 1
            if j.sum() < 5:
                continue
            res = y[j] - p[j]
            r[k], w[k] = res.mean(), (p[j] * (1 - p[j])).mean()
            noise = (np.bincount(week[j], res - r[k]) ** 2).sum() / j.sum() ** 2
            month2, scale = month2 + r[k] ** 2 - noise, scale + w[k] ** 2
        both = np.isfinite(r * np.roll(r, 1))
        lag += (r * np.roll(r, 1))[both].sum()
        lag_scale += (w * np.roll(w, 1))[both].sum()
    month_var = max(month2 / scale, 0)
    return {'site_sd': float(np.sqrt(max(np.mean(site2), 0))), 'month_sd': float(np.sqrt(month_var)),
            'month_lag': float(np.clip(lag / lag_scale / month_var, 0, 0.95)) if month_var else 0.0,
            'n_sites': t.site.nunique()}


def draw_error(err, rng):
    """One error by day of year (log odds): lasting part plus months, joined linearly."""
    gap = np.abs(np.arange(12)[:, None] - np.arange(12))
    cov = err['month_lag'] ** np.minimum(gap, 12 - gap)
    val, vec = np.linalg.eigh(cov)
    m = err['month_sd'] * (vec @ (np.sqrt(np.clip(val, 0, None)) * rng.standard_normal(12)))
    mid = (np.arange(12) + 0.5) * om.DAYS / 12
    return err['site_sd'] * rng.standard_normal() + np.interp(
        np.arange(om.DAYS) + 0.5, mid, m, period=om.DAYS)


# ---------------------------------------------------------------- clear views on record

class Record:
    """Waiting times to the next clear view. seen: places x days (bool)."""

    def __init__(self, seen, days):
        self.seen, self.days = seen, days
        self.years, self.y = np.unique(days.year, return_inverse=True)
        self.m = days.month.values - 1

    def tally(self, order=None):
        """Counts by year, start month and wait: views at that wait, and places still waiting."""
        seen = self.seen if order is None else self.seen[:, order]
        nd = seen.shape[1]
        nxt = np.full(len(seen), -1)
        event = np.zeros((len(self.years), 12, DMAX))
        cens = np.zeros((len(self.years), 12, DMAX + 1))
        for d in range(nd - 1, -1, -1):
            nxt[seen[:, d]] = d
            wait = nxt - d  # 0: seen on the start day
            hit = (nxt >= 0) & (wait < DMAX)
            event[self.y[d], self.m[d]] += np.bincount(wait[hit], minlength=DMAX)
            cens[self.y[d], self.m[d], min(nd - d, DMAX)] += (~hit).sum()
        # at risk for a view at wait j: seen at j or later, or not cut off by j
        risk = np.cumsum(event[..., ::-1], -1)[..., ::-1] + np.cumsum(
            cens[..., ::-1], -1)[..., ::-1][..., 1:]
        return event, risk

    @staticmethod
    def chance(event, risk):
        """Kaplan-Meier P(view within D days), D = 1..DMAX on axis 0."""
        with np.errstate(invalid='ignore', divide='ignore'):
            h = np.where(risk > 0, event / risk, 0)
        return np.moveaxis(1 - np.cumprod(1 - h, -1), -1, 0)

    def summary(self, rng, draws):
        """Chance by month (DMAX, 12), draws from resampled years, and single years."""
        e, r = self.tally()
        n = len(self.years)
        w = rng.multinomial(n, np.full(n, 1 / n), draws)
        boot = np.stack([self.chance(np.tensordot(k, e, 1), np.tensordot(k, r, 1)) for k in w])
        return self.chance(e.sum(0), r.sum(0)), boot, self.chance(e, r)


def bci_record(years):
    """Clear views of BCI crowns, without crowns that lie outside many of the scenes."""
    views, days = so.crown_views()
    z = np.load(so.CROWN_SERIES, allow_pickle=True)
    inside = np.bincount(z['obs_crown'][z['obs_n_px'] > 0], minlength=len(views))
    ok = inside >= 0.9 * np.median(inside)
    click.echo(f'crowns: {ok.sum()} of {len(ok)}; {(~ok).sum()} left out, with pixels in under 90% of scenes')
    keep = (days.year >= years[0]) & (days.year <= years[1])
    return Record(views[ok][:, keep] > 0, days[keep]), int(ok.sum())


def mask_record(site):
    """The same for 9 m blocks of a site's box, water years 2024-2026."""
    d = pd.read_csv(so.ROOT / 'validation/clear_fraction.csv')
    d = d[d.site == site].merge(so.catalog(site)[['scene', 'local']])
    days = pd.date_range(so.TEST_START, so.TEST_END, inclusive='left')
    valid = np.array([np.unpackbits(np.frombuffer(bytes.fromhex(x), np.uint8)) for x in d.grid_valid])
    r = Record(so.grid_views(d, days)[valid.mean(0) > 0.5] > 0, days)
    r.years, r.y = np.unique(so.water_year(days), return_inverse=True)
    return r


def independence(record, rng, durations, levels, draws):
    """Crown views as recorded and with whole days shuffled, by season."""
    y, m = record.y, record.m
    e, r = record.tally()
    groups = {'all': np.ones(12, bool), 'May-Nov': WET, 'Dec-Apr': ~WET}
    pool = lambda e, r: {g: record.chance(e[:, k].sum((0, 1)), r[:, k].sum((0, 1)))  # noqa: E731
                         for g, k in groups.items()}
    got, idx, sims = pool(e, r), np.arange(len(y)), {}
    for name, key in (('spells_removed', y * 12 + m), ('spells_and_years_removed', m)):
        runs = []
        for _ in range(draws):
            o = idx.copy()
            for g in np.unique(key):
                j = np.flatnonzero(key == g)
                o[j] = rng.permutation(j)
            runs.append(pool(*record.tally(o)))
        sims[name] = {g: np.stack([q[g] for q in runs]) for g in groups}
    rows = []
    for g in groups:
        todo = [('chance', d, lambda p, d=d: p[..., d - 1]) for d in durations]
        todo += [('days', q, lambda p, q=q: days_needed(np.moveaxis(p, -1, 0), q)) for q in levels]
        for what, at, f in todo:
            row = {'start': g, 'quantity': what, 'at': at, 'recorded': float(f(got[g]))}
            for name, s in sims.items():
                v = f(s[g])
                row |= {name: v.mean(), f'{name}_low': np.quantile(v, .05),
                        f'{name}_high': np.quantile(v, .95),
                        f'{name}_p': (1 + min((v >= row['recorded']).sum(),
                                              (v <= row['recorded']).sum())) / (draws + 1)}
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- commands

def quantiles(x, level):
    """Interval over axis 0, safe for durations that are never reached (inf)."""
    a = (1 - level) / 2
    return (np.quantile(x, a, axis=0, method='lower'), np.quantile(x, 1 - a, axis=0, method='higher'))


def model_draws(wx, passes, coef, coefs, err, rng, draws, use, levels, durations, single):
    """Days needed and chances under resampled sources of uncertainty named in `use`."""
    out = {'days_month': [], 'days_day': [], 'chance_month': []}
    n = len(wx.years)
    for _ in range(draws):
        b = coefs[rng.integers(len(coefs))] if 'fit' in use else coef
        r = passes.draw(rng) if 'passes' in use else passes.base
        p = wx(b, draw_error(err, rng) if 'model' in use else None)
        P = chance_by_start(p * r)
        if single:
            P = P[:, rng.integers(n)]
        elif 'weather' in use:
            P = np.tensordot(P, rng.multinomial(n, np.full(n, 1 / n)) / n, ([1], [0]))
        else:
            P = P.mean(1)
        pm, pd_ = by_month(P), smooth(P)
        out['days_month'].append([days_needed(pm, q) for q in levels])
        out['days_day'].append([days_needed(pd_, q) for q in levels])
        out['chance_month'].append([pm[d - 1] for d in durations])
    return {k: np.array(v) for k, v in out.items()}


def heldout_model(site, chance=None):
    """Chance by start day (DMAX, 365) as a function of an error, from the fit to all other sites.

    `chance`: P(K passes) by day of year, by default from all catalog scenes since July 2023.
    """
    cv = pd.read_csv(so.ROOT / 'validation/cross_validation.csv')
    b = cv[(cv.site == site) & (cv.model == 'all other sites')][['intercept', *so.PREDICTORS]].values[0]
    chance = so.pass_chance(site) if chance is None else chance
    p, r = so.clear_chance(site, 'nsrdb', b), 1 - chance[:, 0]
    return lambda e=0: chance_by_start((so.logistic(logit(p) + e) * r)[None])[:, 0]


common = [
    click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), required=True,
                 help='New directory; existing outputs are not overwritten without --overwrite.'),
    click.option('--level', 'levels', multiple=True, type=float, default=(.5, .8, .9, .95), show_default=True,
                 help='Chance of at least one clear view; repeat for several.'),
    click.option('--days', 'durations', multiple=True, type=click.IntRange(1, DMAX),
                 default=(1, 2, 3, 7, 14, 21, 28, 42), show_default=True, help='Event lengths.'),
    click.option('--interval', default=0.9, show_default=True, help='Coverage of the intervals.'),
    click.option('--draws', default=1000, show_default=True),
    click.option('--seed', default=0, show_default=True),
    click.option('--overwrite', is_flag=True),
]


def with_common(f):
    for opt in reversed(common):
        f = opt(f)
    return f


def check_new(outdir, name, overwrite):
    if (outdir / name).exists() and not overwrite:
        raise click.ClickException(f'{outdir / name} exists; choose a new --outdir or pass --overwrite')
    outdir.mkdir(parents=True, exist_ok=True)


@click.group()
def cli():
    pass


@cli.command()
@click.argument('name', default='bci')
@with_common
@click.option('--years', nargs=2, type=int, default=(2018, 2025), show_default=True,
              help='Weather years; the crown record uses those of them it covers.')
@click.option('--shuffles', default=200, show_default=True)
def site(name, outdir, levels, durations, interval, draws, seed, overwrite, years, shuffles):
    """Thresholds, chances and figure for a site with crown views and its own fit (BCI)."""
    if name != 'bci':
        raise click.ClickException('only BCI has crown views and its own fit; use `sites` for the others')
    check_new(outdir, 'thresholds.csv', overwrite)
    rng = np.random.default_rng(seed)
    wx, passes = DailyWeather(name, years), Passes(name)
    coef, coefs = so.load_coef('nsrdb', 'bci'), refit_bci(rng, 500)
    err = heldout_error([name])
    click.echo(f'weather {wx.years[0]}-{wx.years[-1]}; days with two passes {passes.multiple:.4f}; '
               f'error at held-out sites (log odds) {json.dumps(err)}')
    click.echo('coefficients ' + ', '.join(f'{k} {c:.2f} (sd {s:.2f})' for k, c, s in zip(
        ('intercept', *so.PREDICTORS), coef, coefs.std(0))))
    # best estimates
    P_year = chance_by_start(wx(coef) * passes.base)       # (DMAX, years, 365)
    P = P_year.mean(1)
    v_mean = so.clear_chance(name, 'nsrdb', coef) * passes.base
    P_ind = chance_by_start(v_mean[None])[:, 0]
    exact = om.at_least(so.daily(name, 'nsrdb', coef), 14, 1)[(np.arange(om.DAYS) + 7) % om.DAYS]
    click.echo(f'largest difference from observability_model.at_least, 14 days: '
               f'{np.abs(exact - P_ind[13]).max():.4f}')
    held = heldout_model(name)
    P_held = held()
    # intervals
    args = (wx, passes, coef, coefs, err, rng)
    kinds = {'fit': (('fit', 'weather', 'passes'), False),
             'average': (('fit', 'weather', 'passes', 'model'), False),
             'year': (('fit', 'passes', 'model'), True)}
    sim = {k: model_draws(*args, draws, use, levels, durations, single) for k, (use, single) in kinds.items()}
    held_sim = [by_month(held(draw_error(err, rng))) for _ in range(draws)]
    # crowns
    record, n_crowns = bci_record(years)
    C, C_boot, C_year = record.summary(rng, 2000)
    click.echo(f'crown record {record.years[0]}-{record.years[-1]}')

    M = {'model': by_month(P), 'independent': by_month(P_ind), 'heldout': by_month(P_held), 'crowns': C}

    def table(key, wanted, pick, stored):
        rows = []
        for j, a in enumerate(wanted):
            cols = {k: pick(x, a) for k, x in M.items()}
            iv = {f'model_{k}': quantiles(s[stored][:, j], interval) for k, s in sim.items()}
            iv['heldout'] = quantiles(np.array([pick(x, a) for x in held_sim]), interval)
            iv['crowns'] = quantiles(np.array([pick(x, a) for x in C_boot]), interval)
            single = np.array([pick(C_year[:, y], a) for y in range(C_year.shape[1])])
            iv['crowns_years'] = single.min(0), single.max(0)
            for m in range(12):
                rows.append({'start_month': m + 1, key: a, **{k: c[m] for k, c in cols.items()},
                             **{f'{k}_{side}': b[m] for k, lh in iv.items()
                                for side, b in zip(('low', 'high'), lh)}})
        return pd.DataFrame(rows)

    thr = table('chance', levels, days_needed, 'days_month')
    chances = table('days', durations, lambda p, d: p[d - 1], 'chance_month')
    thr.to_csv(outdir / 'thresholds.csv', index=False)
    chances.round(4).to_csv(outdir / 'chances.csv', index=False)
    day = []
    for j, q in enumerate(levels):
        t = pd.DataFrame({'chance': q, 'start_day_of_year': np.arange(1, om.DAYS + 1),
                          'model': days_needed(smooth(P), q), 'independent': days_needed(P_ind, q),
                          'heldout': days_needed(P_held, q)})
        for k, s in sim.items():
            t[f'model_{k}_low'], t[f'model_{k}_high'] = quantiles(s['days_day'][:, j], interval)
        day.append(t)
    day = pd.concat(day)
    day.to_csv(outdir / 'thresholds_by_day.csv', index=False)
    # one source at a time
    rows = []
    for label, use, single in (('fit to BCI scenes', ('fit',), False), ('weather years', ('weather',), False),
                               ('passes', ('passes',), False), ('error at held-out sites', ('model',), False),
                               ('single year', (), True)):
        s = model_draws(*args, max(draws // 3, 100), use, levels, durations, single)['days_month']
        for j, q in enumerate(levels):
            lo, hi = quantiles(s[:, j], interval)
            rows += [{'source': label, 'chance': q, 'start_month': m + 1, 'low': lo[m], 'high': hi[m]}
                     for m in range(12)]
    pd.DataFrame(rows).to_csv(outdir / 'sources.csv', index=False)
    ind = independence(record, rng, durations, levels, shuffles)
    ind.round(4).to_csv(outdir / 'independence.csv', index=False)
    show = pd.option_context('display.width', 250, 'display.max_columns', 40)
    with show:
        click.echo(thr.to_string(index=False))
        click.echo(chances.round(2).to_string(index=False))
        click.echo(ind.round(3).to_string(index=False))
    draw(outdir, day, thr, chances, P, sim, levels, durations, interval)
    click.echo(f'{n_crowns} crowns; wrote {outdir}')


def draw(outdir, day, thr, chances, P, sim, levels, durations, interval):
    top = [q for q in levels][:4]
    low = [d for d in (3, 7, 14, 28) if d in durations] or list(durations)[:4]
    n = max(len(top), len(low))
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.4), layout='constrained', squeeze=False)
    mid = np.array([np.flatnonzero(MONTH == m).mean() for m in range(1, 13)])
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='0.9', lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 365)
        ax.set_xticks(mid, [x[0] for x in NAMES])
        ax.tick_params(length=0, labelsize=9)
    pct = f'{100 * interval:.0f}%'

    def crowns(ax, t):
        ax.vlines(mid, t.crowns_low, np.minimum(t.crowns_high, DMAX), color=INK, lw=1.4, zorder=4)
        ax.plot(mid, t.crowns, 'o', color=INK, ms=5.5, mec='white', mew=0.8, zorder=5,
                label=f'crowns on record ({pct} interval over years)')

    ticks = [1, 2, 3, 5, 7, 14, 28, 56, 112]
    for ax, q in zip(axes[0], top):
        t = day[day.chance == q]
        x = np.arange(om.DAYS)
        ax.fill_between(x, t.model_year_low, np.minimum(t.model_year_high, DMAX), color=BLUE, alpha=0.15,
                        lw=0, label=f'model, one single year ({pct})')
        ax.fill_between(x, t.model_average_low, np.minimum(t.model_average_high, DMAX), color=BLUE,
                        alpha=0.35, lw=0, label=f'model, average over years ({pct})')
        ax.plot(x, t.model, color=BLUE, lw=2, label='model fitted at BCI')
        ax.plot(x, t.heldout, color=ORANGE, lw=1.6, ls='--', label='model fitted at the 21 other sites')
        crowns(ax, thr[thr.chance == q])
        ax.set_yscale('log')
        ax.set_ylim(1, 130)
        ax.set_yticks(ticks, ticks)
        ax.minorticks_off()
        ax.set_title(f'{100 * q:.0f}% chance', fontsize=10.5)
    axes[0, 0].set_ylabel('days the event must last')
    for ax, d in zip(axes[1], low):
        t, j = chances[chances.days == d], list(durations).index(d)
        lo, hi = quantiles(sim['year']['chance_month'][:, j], interval)
        ax.fill_between(mid, lo, hi, color=BLUE, alpha=0.15, lw=0)
        ax.fill_between(mid, t.model_average_low, t.model_average_high, color=BLUE, alpha=0.35, lw=0)
        ax.plot(mid, t.model, color=BLUE, lw=2)
        ax.plot(mid, t.heldout, color=ORANGE, lw=1.6, ls='--')
        crowns(ax, t)
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0, .25, .5, .75, 1], ['0', '25%', '50%', '75%', '100%'])
        ax.set_title(f'event of {d} days', fontsize=10.5)
        ax.set_xlabel('month the event starts')
    axes[1, 0].set_ylabel('chance of at least one clear view')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=3, frameon=False, fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(outdir / f'clear_view_thresholds.{ext}', dpi=300)
    plt.close(fig)


@cli.command()
@with_common
def sites(outdir, levels, durations, interval, draws, seed, overwrite):
    """Days needed at every measured site, each from a fit to the others, against its cloud masks.

    Predictions are averages by day of year with independent days, as `predict` makes them. Intervals
    hold the error at held-out sites (the target left out of its estimate), not single years. Measured
    values come from 9 m blocks in three water years, with the range of those years. Only scenes that
    cover at least 90% of the box were measured, so there are fewer passes than a crown gets:
    `test_` columns are predicted with the passes of those scenes and are the ones to compare with
    `measured`; `predicted` counts every pass over the box center.
    """
    check_new(outdir, 'thresholds_sites.csv', overwrite)
    rng, rows, cover = np.random.default_rng(seed), [], []
    got = pd.read_csv(so.ROOT / 'validation/clear_fraction.csv')
    for name in so.measured_sites(pd.read_csv(so.ROOT / 'validation/selection.csv'), got):
        held, err = heldout_model(name), heldout_error(['bci', name])
        d = got[got.site == name].merge(so.catalog(name)[['scene', 'time', 'local']])
        test = heldout_model(name, so.pass_chance(name, so.TEST_START, so.TEST_END, d.sort_values('time')))
        best, test_best = by_month(held()), by_month(test())
        errors = [draw_error(err, rng) for _ in range(draws)]
        sim, test_sim = (np.stack([by_month(f(e)) for e in errors]) for f in (held, test))
        real, _, real_year = mask_record(name).summary(rng, 1)
        for q in levels:
            lo, hi = quantiles(np.array([days_needed(s, q) for s in sim]), interval)
            tlo, thi = quantiles(np.array([days_needed(s, q) for s in test_sim]), interval)
            t = days_needed(test_best, q)
            y = np.array([days_needed(real_year[:, k], q) for k in range(real_year.shape[1])])
            for m, a, b in zip(range(12), days_needed(best, q), days_needed(real, q)):
                rows.append({'site': name, 'chance': q, 'start_month': m + 1, 'predicted': a,
                             'low': lo[m], 'high': hi[m], 'test_predicted': t[m],
                             'test_low': tlo[m], 'test_high': thi[m], 'measured': b,
                             'measured_years_low': y[:, m].min(), 'measured_years_high': y[:, m].max()})
        for d in durations:
            lo, hi = quantiles(test_sim[:, d - 1], interval)
            cover += [{'site': name, 'days': d, 'start_month': m + 1, 'predicted': test_best[d - 1, m],
                       'low': lo[m], 'high': hi[m], 'measured': real[d - 1, m]} for m in range(12)]
        click.echo(f'{name} done')
    t, c = pd.DataFrame(rows), pd.DataFrame(cover)
    t.to_csv(outdir / 'thresholds_sites.csv', index=False)
    c = c.assign(inside=(c.measured >= c.low) & (c.measured <= c.high), error=c.predicted - c.measured)
    c.round(4).to_csv(outdir / 'sites_coverage.csv', index=False)
    click.echo(c[c.site != 'bci'].groupby('days').agg(
        inside=('inside', 'mean'), bias=('error', 'mean'), mae=('error', lambda e: e.abs().mean())).round(3).to_string())
    for q in levels:
        u = t[t.chance == q]
        s = []
        for name, d in u.groupby('site', sort=False):
            a, b = d.loc[d.predicted.idxmin()], d.loc[d.predicted.idxmax()]
            s.append({'site': name, **{f'{k}_{f}': r[f] for k, r in (('best', a), ('worst', b))
                                       for f in ('start_month', 'predicted', 'low', 'high', 'test_predicted', 'measured')}})
        click.echo(f'\n{q:.0%}\n' + pd.DataFrame(s).to_string(index=False))


if __name__ == '__main__':
    cli()
