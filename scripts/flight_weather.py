#!/usr/bin/env python
"""Do the drones fly in rain or under cloud, and does weather move the flights?

Compares the weather at each 50-ha drone flight with the same clock time on
nearby days without a flight, using STRI's 5-minute rain gauges (AVA tower and
Clearing) and pyranometers (AVA tower, with Lutz tower for the May 2018 to
January 2019 gap in AVA). All clocks are local (UTC-5); station records are
stamped at the end of their interval.

Three tests:
  during     weather while the drone was flying. Exact photo times exist only
             for the phantom 24782016 flights (EXIF, 2018-04 to 2023-10).
  morning    weather from 9:00 to 12:00 on every flight day (phantom and mavic).
  weekly     since 2023-02 flights are about weekly: was the weather worse on
             days exactly 7 days after a flight when no flight took place?

    python scripts/flight_weather.py --stri /Volumes/Earth03/flower/stri \
        --outdir /Volumes/Earth03/flower/results/flight_weather
"""
import json
import re
from pathlib import Path

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAT, LON = 9.1568, -79.8486
START = 2018
WEEKLY_START = pd.Timestamp('2023-02-01')
NBOOT = 10000
# AVA rain from 2025-07 on is flagged "Bad" (failed calibration), so that
# stretch is dropped; flags vary in case.
UNUSABLE = ('bad', 'missing', 'doubtful')


def read_sensor(path):
    """Usable values of one STRI sensor file since START, by local time."""
    df = pd.read_csv(path, header=0, dtype={0: str, 4: str}, usecols=[0, 2, 4],
                     names=['t', 'date', 'v', 'raw', 'note', 'fail'])
    df = df[df.t.str[6:10].astype(int) >= START]
    df['t'] = pd.to_datetime(df.t, format='%d/%m/%Y %H:%M:%S')
    df = df.drop_duplicates('t').set_index('t').sort_index()
    ok = ~df.note.str.lower().isin(UNUSABLE) & (df.v > -100)
    return df.v[ok]


def clear_sky(t):
    """Haurwitz clear-sky irradiance (W/m2) at local (UTC-5) times t."""
    n = t.dayofyear.values
    hour = t.hour.values + t.minute.values / 60
    b = 2 * np.pi * (n - 81) / 364
    eot = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    dec = np.radians(23.45) * np.sin(2 * np.pi * (284 + n) / 365)
    ha = np.radians(15 * (hour + (4 * (LON + 75) + eot) / 60 - 12))
    lat = np.radians(LAT)
    cz = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    cz = np.where(cz > 0.1, cz, np.nan)
    return 1098 * cz * np.exp(-0.057 / cz)


class Weather:
    def __init__(self, stri):
        self.rain = {'ava': read_sensor(stri / 'ava/bci_ava_ra_elect.csv'),
                     'clearing': read_sensor(stri / 'clearing/bci_cl_ra_elect.csv')}
        self.sun = {}
        for name, half, files in (
                ('ava', 2.5, ('ava/bci_ava_srs_elect.csv', 'ava/bci_ava_srn_elect.csv')),
                ('lutz', 7.5, ('lutz/bci_lutz48m_sre_elect.csv',
                               'lutz/bci_lutz48m_srw_elect.csv'))):
            s = pd.concat([read_sensor(stri / f) for f in files], axis=1).mean(axis=1)
            self.sun[name] = s / clear_sky(s.index - pd.Timedelta(minutes=half))

    @staticmethod
    def _cut(s, a, b, step, need=0.8):
        """Records whose interval overlaps (a, b), or None if too few."""
        x = s.loc[a + pd.Timedelta(seconds=1):b + pd.Timedelta(minutes=step)
                  - pd.Timedelta(seconds=1)].dropna()
        return x if len(x) >= need * (b - a) / pd.Timedelta(minutes=step) else None

    def light(self, a, b):
        """Mean share of clear-sky sunlight; AVA first, then Lutz."""
        for name, step in (('ava', 5), ('lutz', 15)):
            x = self._cut(self.sun[name], a, b, step)
            if x is not None and len(x):
                return x.mean()
        return np.nan

    def mm(self, a, b, gauge):
        x = self._cut(self.rain[gauge], a, b, 5)
        return np.nan if x is None else x.sum()

    def at(self, a, b):
        ava, cl = self.mm(a, b, 'ava'), self.mm(a, b, 'clearing')
        # AVA is at the plot; the Clearing stands in where AVA has no data.
        plot = cl if np.isnan(ava) else ava
        return {'light': self.light(a, b), 'rain_ava': ava, 'rain_clearing': cl,
                'rain_plot': plot,
                'wet': np.nan if np.isnan(plot) else float(plot > 0),
                'wet_1mm': np.nan if np.isnan(plot) else float(plot >= 1)}


def flight_table(stri):
    """All 50-ha flight dates, with first and last photo times where known."""
    ex = pd.read_csv(stri / '24782016/raw_images_metadata.csv', low_memory=False,
                     usecols=['Mission', 'DateTimeOriginal'])
    ex['t'] = pd.to_datetime(ex.DateTimeOriginal, format='%Y:%m:%d %H:%M:%S')
    times = ex.groupby('Mission').t.agg(['min', 'max'])
    rows = {a.normalize(): ('phantom', a, b) for a, b in zip(times['min'], times['max'])}
    for sub, drone in (('C3KW2X/BCI_50ha_timeseries_local_alignment', 'phantom'),
                       ('globus/RGB', 'mavic')):
        for f in (stri / sub).glob('*.tif'):
            m = re.search(r'(20\d\d)_(\d\d)_(\d\d)', f.name)
            if m:
                rows.setdefault(pd.Timestamp('-'.join(m.groups())),
                                (drone, pd.NaT, pd.NaT))
    # 102 mavic missions are listed, a few without an aligned mosaic here.
    meta = pd.read_csv(stri / 'globus/metadata_all.csv', usecols=['year', 'month', 'day'])
    for d in pd.to_datetime(meta.drop_duplicates()):
        rows.setdefault(d, ('mavic', pd.NaT, pd.NaT))
    out = pd.DataFrame([(d, *v) for d, v in rows.items()],
                       columns=['date', 'drone', 'start', 'end'])
    return out.sort_values('date').reset_index(drop=True)


def paired(wx, windows, flight_days, half=15):
    """Weather in each window against the same clock time on days without a
    flight within +/- half days (the mean over those days)."""
    rows = []
    for a, b in windows:
        ctl = [wx.at(a + pd.Timedelta(days=o), b + pd.Timedelta(days=o))
               for o in range(-half, half + 1)
               if a.normalize() + pd.Timedelta(days=o) not in flight_days]
        ctl = pd.DataFrame(ctl)
        ctl['dark'] = (ctl.light < 0.3).where(ctl.light.notna()).astype(float)
        r = wx.at(a, b)
        r['dark'] = np.nan if np.isnan(r['light']) else float(r['light'] < 0.3)
        r.update({f'ctl_{k}': v for k, v in ctl.mean().items()})
        rows.append({'start': a, 'end': b, **r})
    return pd.DataFrame(rows)


def boot(x, rng):
    x = np.asarray(x, float)
    m = rng.choice(x, (NBOOT, len(x))).mean(axis=1)
    return [float(v) for v in np.percentile(m, [2.5, 97.5])]


def summarize(df, rng):
    out = {'n': len(df)}
    for k in ('light', 'dark', 'wet', 'wet_1mm'):
        g = df[[k, f'ctl_{k}']].dropna()
        if len(g):
            out[k] = {'n': len(g), 'flights': g[k].mean(),
                      'other_days': g[f'ctl_{k}'].mean(),
                      'diff_ci95': boot(g[k] - g[f'ctl_{k}'], rng),
                      'count': float(g[k].sum()) if k != 'light' else None,
                      'expected': float(g[f'ctl_{k}'].sum()) if k != 'light' else None}
    return out


def perm_p(a, b, rng):
    """Two-sided permutation p for a difference in means."""
    a, b = np.asarray(a.dropna(), float), np.asarray(b.dropna(), float)
    x, d = np.r_[a, b], abs(a.mean() - b.mean())
    n = 0
    for _ in range(NBOOT):
        p = rng.permutation(x)
        n += abs(p[:len(a)].mean() - p[len(a):].mean()) >= d - 1e-12
    return (n + 1) / (NBOOT + 1)


def perm_p_within(df, col, by, rng):
    """perm_p for flown against skipped days, shuffled only within groups."""
    x = df.dropna(subset=[col])
    v, f = x[col].values.astype(float), x.flown.values.astype(bool)
    groups = [np.flatnonzero((by[x.index] == g).values) for g in by[x.index].unique()]

    def stat(f):
        return sum((v[g][f[g]].mean() - v[g][~f[g]].mean()) * len(g)
                   for g in groups if 0 < f[g].sum() < len(g))
    obs, n = abs(stat(f)), 0
    for _ in range(NBOOT):
        p = f.copy()
        for g in groups:
            p[g] = rng.permutation(f[g])
        n += abs(stat(p)) >= obs - 1e-9
    return (n + 1) / (NBOOT + 1)


@click.command()
@click.option('--stri', type=click.Path(exists=True, path_type=Path), required=True)
@click.option('--outdir', type=click.Path(path_type=Path), required=True)
def main(stri, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    fl = flight_table(stri)
    days = set(fl.date)
    wx = Weather(stri)
    hours = lambda d, a, b: (d + pd.Timedelta(hours=a), d + pd.Timedelta(hours=b))
    res = {'flights': fl.groupby('drone').size().to_dict()}

    timed = fl.dropna(subset=['start'])
    during = paired(wx, list(zip(timed.start, timed.end)), days)
    before = paired(wx, [(a - pd.Timedelta(hours=1), a) for a in timed.start], days)
    res['during'] = summarize(during, rng)
    res['hour_before'] = summarize(before, rng)
    early = pd.DataFrame([wx.at(*hours(d, 8.5, 10.5)) for d in timed.date])
    late = (timed.start.dt.hour >= 11).values
    res['late_starts'] = {
        k: {'late': early[k][late].mean(), 'other': early[k][~late].mean(),
            'n': [int(late.sum()), int((~late).sum())],
            'p': perm_p(early[k][late], early[k][~late], rng)}
        for k in ('light', 'wet')}

    morning = paired(wx, [hours(d, 9, 12) for d in fl.date], days)
    morning['drone'] = fl.drone
    res['morning'] = {'all': summarize(morning, rng)}
    wet = morning.start.dt.month.between(5, 12)
    for k, m in (('phantom', fl.drone == 'phantom'), ('mavic', fl.drone == 'mavic'),
                 ('wet_season', wet), ('dry_season', ~wet)):
        res['morning'][k] = summarize(morning[m.values], rng)

    # Day 7 after each flight, unless the next flight had already come early.
    wk = []
    for d, nxt in zip(fl.date[:-1], fl.date[1:]):
        due = d + pd.Timedelta(days=7)
        if d >= WEEKLY_START and nxt >= due:
            wk.append({'date': due, 'flown': nxt == due, 'days_late': (nxt - due).days,
                       **wx.at(*hours(due, 9, 12))})
    wk = pd.DataFrame(wk)
    f, s = wk[wk.flown], wk[~wk.flown]
    res['weekly'] = {k: {'flown': f[k].mean(), 'skipped': s[k].mean(),
                         'n': [int(f[k].notna().sum()), int(s[k].notna().sum())],
                         'p': perm_p(f[k], s[k], rng),
                         'p_within_quarter': perm_p_within(
                             wk, k, wk.date.dt.to_period('Q').astype(str), rng)}
                     for k in ('light', 'wet', 'wet_1mm')}
    res['weekly']['skip_rate'] = {
        name: {'n': int(m.sum()), 'skipped': int((~wk.flown[m]).sum())}
        for name, m in (('no rain', wk.wet == 0), ('any rain', wk.wet == 1),
                        ('1 mm or more', wk.wet_1mm == 1))}

    during.to_csv(outdir / 'flight_weather_during.csv', index=False)
    morning.to_csv(outdir / 'flight_weather_morning.csv', index=False)
    wk.to_csv(outdir / 'flight_weather_weekly.csv', index=False)
    (outdir / 'flight_weather.json').write_text(json.dumps(res, indent=1))
    click.echo(json.dumps(res, indent=1))
    click.echo('Flights with rain at either gauge while flying:')
    r = during[(during.rain_ava > 0) | (during.rain_clearing > 0)]
    click.echo(r[['start', 'end', 'light', 'rain_ava', 'rain_clearing']].to_string())
    click.echo('(2019-11-28: photos stop from 10:05 to 11:00, around the rain.)')

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    hour = timed.start.dt.hour + timed.start.dt.minute / 60
    for m, c, lab in ((early.wet == 0, '#999999', 'no rain'),
                      (early.wet > 0, '#2a6fbb', 'rain, 8:30-10:30')):
        ax[0].scatter(early.light[m], hour.values[m], s=18, c=c, label=lab)
    ax[0].legend(frameon=False, loc='lower right')
    ax[0].axhline(11, color='k', lw=0.6, ls=':')
    ax[0].set(xlabel='Sunlight 8:30-10:30 (share of clear sky)',
              ylabel='First photo (local hour)')
    ax[0].invert_yaxis()
    bins = np.arange(0, 1.21, 0.1)
    ax[1].hist(morning.light.dropna(), bins, density=True, color='#e0a030', alpha=0.8,
               label='flight days')
    other = [wx.light(*hours(d, 9, 12)) for d in pd.date_range(fl.date.min(), fl.date.max())
             if d not in days]
    ax[1].hist([x for x in other if x == x], bins, density=True, histtype='step',
               color='k', label='all other days')
    ax[1].set(xlabel='Sunlight 9:00-12:00 (share of clear sky)', ylabel='Density')
    ax[1].legend(frameon=False)
    for ext in ('pdf', 'png'):
        fig.savefig(outdir / f'flight_weather.{ext}', dpi=200)


if __name__ == '__main__':
    main()
