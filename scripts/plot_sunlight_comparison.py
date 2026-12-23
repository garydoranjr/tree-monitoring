#!/usr/bin/env python
"""Cloud-free fraction of the 50ha plot against sunlight measured on the ground.

If cloud is what hides the canopy from PlanetScope, the share of the plot that
OmniCloudMask (OCM) calls clear should follow the sunlight reaching the ground
at the time of day the satellites pass. Replaces illumination.py, which
compared the counts of the old visibility classifier with radiation at 10 am,
averaged by day of year.

Sunlight is the clearness index: measured radiation on a horizontal surface
divided by the radiation at the top of the atmosphere at that moment (solar
constant 1361 W/m2, corrected for the Earth-Sun distance, times the cosine of
the solar zenith angle). It needs no clear-sky model.

The figure shows the average year: two-week means of the clear fraction over all
scenes, and of the clearness index averaged over the usual overpass hours on
every day. Those hours hold the middle 90% of scenes unless --hours is given.
Pass times vary by tens of minutes and drift between years, and matching each
scene to its exact 15 minutes agrees no better than that day's mean over the
usual hours, so both are only reported in the JSON.

Inputs: materials/planet_ocm_clear.csv (plot_study_area_figure.py
cloud-seasonality), stri/lutz (Paton 2019, doi:10.25573/data.10042406.v24) to
its end on 2024-03-19, then stri/ava (AVA tower, at the corner of the plot).
Lutz records are averages over 15 minutes and AVA over 5 (averaged here to 15),
stamped at the end of the interval in local time (UTC-5). The two sensors at
each tower are averaged; records marked bad, doubtful or missing are dropped,
as are gap-filled ones.

Typical usage:
    python scripts/plot_sunlight_comparison.py --outdir $OUT
"""
import json
from pathlib import Path

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FLOWER = Path('/Volumes/Earth03/flower')
LAT, LON = 9.1618, -79.8377   # Lutz tower
C_PLANET, C_SUN = '#4c72b0', '#d08a00'
START = '2020-01-01'
MIN_VALID = 0.9


def top_of_atmosphere(local):
    """W/m2 on a horizontal surface above the tower; `local` is UTC-5."""
    t = pd.DatetimeIndex(local)
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (t.dayofyear - 1 + (hour - 12) / 24)
    # Spencer (1971) series for declination, equation of time and distance
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dist = (1.00011 + 0.034221 * np.cos(g) + 0.00128 * np.sin(g) + 0.000719 * np.cos(2 * g)
            + 0.000077 * np.sin(2 * g))
    ha = np.radians((hour * 60 + eot + 4 * (LON + 75)) / 4 - 180)
    lat = np.radians(LAT)
    mu = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    return np.asarray(1361 * dist * np.clip(mu, 0, None))


def load_sensor(folder):
    """15-minute mean radiation of the two Lutz sensors, by interval end."""
    out = []
    for side in ('e', 'w'):
        d = pd.read_csv(folder / f'bci_lutz48m_sr{side}_elect.csv')
        d['t'] = pd.to_datetime(d.datetime, format='%d/%m/%Y %H:%M:%S')
        d = d[d.t >= START]
        bad = d.chk_note.isin(['bad', 'doubtful', 'missing']) | (d.chk_fail == 'Gap Fill')
        out.append(d[~bad & (d.sr >= 0)].drop_duplicates('t').set_index('t').sr.rename(side))
    s = pd.concat(out, axis=1)
    return s, s.mean(axis=1)


def load_ava(folder):
    """15-minute mean radiation of the two AVA sensors, by interval end."""
    out = []
    for side in ('n', 's'):
        d = pd.read_csv(folder / f'bci_ava_sr{side}_elect.csv', usecols=[0, 2, 4, 5],
                        dtype={'datetime': str, 'chk_note': str, 'chk_fail': str})
        d = d[d.datetime.str[6:10] >= START[:4]]
        d['t'] = pd.to_datetime(d.datetime, format='%d/%m/%Y %H:%M:%S')
        bad = (d.chk_note.str.lower().isin(['bad', 'doubtful', 'missing'])
               | d.chk_fail.fillna('').str.startswith('Gap Fill'))
        out.append(d[~bad & (d.sr >= 0)].drop_duplicates('t').set_index('t').sr.rename(side))
    s = pd.concat(out, axis=1).mean(axis=1).sort_index()
    g = s.resample('15min', closed='right', label='right').agg(['mean', 'count'])
    return g['mean'][g['count'] >= 2]


def block_ci(d, fn, n=1000, seed=0):
    """95% interval, resampling year-months."""
    g = [x for _, x in d.groupby(d.local.dt.to_period('M'))]
    rng = np.random.default_rng(seed)
    v = [fn(pd.concat([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(n)]
    return [round(float(q), 3) for q in np.nanpercentile(v, [2.5, 97.5])]


@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option('--sensor-dir', type=click.Path(exists=True, path_type=Path),
              default=FLOWER / 'stri/lutz', show_default=True)
@click.option('--ava-dir', type=click.Path(exists=True, path_type=Path),
              default=FLOWER / 'stri/ava', show_default=True)
@click.option('--hours', type=float, nargs=2, default=None,
              help='Local hours to average sunlight over, e.g. 10.5 11.5. '
                   'Default: the middle 90% of scene times.')
def main(outdir, sensor_dir, ava_dir, hours):
    c = pd.read_csv(outdir / 'materials/planet_ocm_clear.csv').dropna(subset=['clear'])
    c = c[c.valid_px >= MIN_VALID * c.valid_px.max()].copy()
    c['local'] = (pd.to_datetime(c.scene.str[:15], format='%Y%m%d_%H%M%S')
                  - pd.Timedelta(hours=5))
    both, lutz = load_sensor(sensor_dir)
    ava = load_ava(ava_dir)
    day = (ava.index.hour >= 9) & (ava.index.hour < 14)
    pair = pd.concat([lutz, ava[day]], axis=1, keys=['lutz', 'ava']).dropna()
    sr = pd.concat([lutz, ava[ava.index > lutz.index.max()]])
    # both series cover the same span
    sr = sr[sr.index < c.local.max().normalize() + pd.Timedelta(days=1)]
    mid = sr.index - pd.Timedelta(minutes=7.5)
    kt = pd.Series(sr.values / np.where(top_of_atmosphere(mid) > 50, top_of_atmosphere(mid),
                                        np.nan), index=sr.index).dropna()

    # same moment
    c['kt'] = kt.reindex(c.local.dt.ceil('15min')).values
    m = c.dropna(subset=['kt'])
    month = m.local.dt.month
    m = m.assign(clear_anom=m.clear - m.groupby(month).clear.transform('mean'),
                 kt_anom=m.kt - m.groupby(month).kt.transform('mean'))
    pear = lambda d: d.clear.corr(d.kt)  # noqa: E731
    anom = lambda d: d.clear_anom.corr(d.kt_anom)  # noqa: E731

    # the average year, at the hours when most scenes are taken
    lo, hi = hours or c.local.dt.hour.add(c.local.dt.minute / 60).quantile([0.05, 0.95])
    h = (kt.index - pd.Timedelta(minutes=7.5))
    h = h.hour + h.minute / 60
    k = kt[(h >= lo) & (h <= hi)]
    daily = k.groupby(k.index.normalize()).mean()
    c['kt_day'] = daily.reindex(c.local.dt.normalize()).values

    def fortnight(values, dates):
        p = np.minimum((dates.dayofyear - 1) // 14, 25)
        y = pd.Series(values).groupby([dates.year, p]).mean()
        return y.groupby(level=1).mean()
    f_clear = fortnight(c.clear.values, pd.DatetimeIndex(c.local))
    f_kt = fortnight(daily.values, pd.DatetimeIndex(daily.index))

    out = dict(
        scenes=len(c), scenes_matched=len(m), matched_dates=int(m.local.dt.date.nunique()),
        sensor_span=[str(sr.index.min()), str(sr.index.max())],
        matched_span=[str(m.local.min()), str(m.local.max())],
        clear_span=[str(c.local.min()), str(c.local.max())],
        hours_averaged=[round(lo, 2), round(hi, 2)],
        scenes_within_hours=round(float((c.local.dt.hour + c.local.dt.minute / 60)
                                        .between(lo, hi).mean()), 3),
        r_same_moment=round(pear(m), 3), r_same_moment_ci=block_ci(m, pear),
        r_same_day_mean=round(float(c.clear.corr(c.kt_day)), 3),
        ava_over_lutz=round(float(pair.ava.sum() / pair.lutz.sum()), 3),
        spearman=round(m.clear.corr(m.kt, method='spearman'), 3),
        r_month_removed=round(anom(m), 3), r_month_removed_ci=block_ci(m, anom),
        r_fortnights=round(float(f_clear.corr(f_kt)), 3),
        east_west_r=round(float(both.e.corr(both.w)), 4),
        kt_when_clear=round(float(m.kt[m.clear >= 0.9].median()), 3),
        kt_when_cloudy=round(float(m.kt[m.clear <= 0.1].median()), 3),
        n_clear=int((m.clear >= 0.9).sum()), n_cloudy=int((m.clear <= 0.1).sum()))

    fig, a = plt.subplots(figsize=(6, 3.7), constrained_layout=True)
    base = pd.Timestamp('2001-01-01')
    x = [base + pd.Timedelta(days=14 * i + 7) for i in f_clear.index]
    a.axvspan(base, pd.Timestamp('2001-04-30'), color='#f3e2c0', lw=0, zorder=0)
    a.axvspan(pd.Timestamp('2001-12-15'), pd.Timestamp('2002-01-01'), color='#f3e2c0', lw=0,
              zorder=0)
    a.plot(x, 100 * f_clear, 'o-', color=C_PLANET, lw=2, ms=4)
    a.set_ylabel('plot clear of cloud (%)', color=C_PLANET)
    a.set_ylim(0, 85)
    a2 = a.twinx()
    a2.plot(x, f_kt.values, 's-', color=C_SUN, lw=2, ms=4)
    a2.set_ylabel('sunlight reaching the ground\n(share of top of atmosphere)', color=C_SUN)
    # same mean and spread on both axes, so the shapes can be compared
    s, i = np.polyfit(100 * f_clear.values, f_kt.values, 1)
    a2.set_ylim(i, i + 85 * s)
    a.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b'))
    a.set_xlim(base, base + pd.Timedelta(days=365))
    a.tick_params(labelsize=8.5)
    a2.tick_params(labelsize=8.5)
    a.text(0.93, 0.95, f'r = {out["r_fortnights"]:.2f}', transform=a.transAxes, ha='right',
           va='top', fontsize=10)
    for q in (a, a2):
        q.spines['top'].set_visible(False)
    for ext in ('png', 'pdf'):
        fig.savefig(outdir / f'sunlight_comparison.{ext}', dpi=300)
    (outdir / 'materials/sunlight_comparison.json').write_text(json.dumps(out, indent=1))
    m[['scene', 'local', 'clear', 'kt']].to_csv(outdir / 'materials/sunlight_matched.csv',
                                                index=False)
    click.echo(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
