#!/usr/bin/env python
"""How long does a yellow flowering display last on a crown, and what is its chance of a clear Planet view?

Made for Handroanthus guayacan, whose whole crown turns yellow for a few days. The drone flowering
classifier is not used: displays are found in the PlanetScope crown pixel series
(build_crown_pixel_series.py) with a yellow index, on views with every crown pixel clear.

Yellow index of a crown on a day:
  1. mean of each band over the crown, divided by the median over all clear crowns of the scene
  2. half the sum of ln(green) and ln(red), minus ln(blue); median over the day's scenes
  3. minus the crown's own median 11-60 days before and after
Zero is the crown's usual color, and 0.12 is about 13% more green and red against blue. A crown is in
display when the index is at least --threshold.

Bounds. The days in display that were seen give the shortest length the display can have; the clear
views without display on either side give the longest. Views of one crown in display belong to one
display unless a clear view without display, or more than --max-gap days, lies between them.

Length estimate. A display is found only if a clear view falls on it, so long displays are found more
often. `length` fits the shares of displays lasting 1, 2, ... days by maximum likelihood
(self-consistent, no assumed shape), given for each display the start days that agree with its views,
and corrects for the chance of being found. It takes starts as equally likely on all days of the
season. Intervals resample bursts (displays of all crowns within --burst-gap days of each other),
because crowns flower together and share scenes.

Subcommands, in order (all write to --outdir; `clear` needs `length` and `traps`):
  displays   index of every crown and clear day; displays with bounds; false alarm rates
  chips      image strips around displays and random days without display, to check by eye
  length     length estimate from the displays, leaving out any rejected in --review
  drone      drone images and hand labels around each display, as a check on dates
  traps      litter-trap events split by gaps, for all trap species
  clear      chance of a clear view, and of detection, for events of 1, 2, 3, ... days
  figure     bounds of each display and chance of a view; calendar against the traps

Typical usage:
    D=/Volumes/Earth03/flower/figs/20261228_guayacan_display_length
    python scripts/yellow_display_length.py displays --outdir $D
    python scripts/yellow_display_length.py chips --outdir $D
    # look at $D/chips, then write $D/review.csv
    python scripts/yellow_display_length.py length --outdir $D --review $D/review.csv
    python scripts/yellow_display_length.py traps --outdir $D
    python scripts/yellow_display_length.py clear --outdir $D
    python scripts/yellow_display_length.py figure --outdir $D --review $D/review.csv
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

import json
import sys
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trap_species import trap_latin  # noqa: E402

FLOWER = Path('/Volumes/Earth03/flower')
CROWN_SERIES = FLOWER / 'crown_series_20261029/crown_pixel_series.npz'
TRAP_RAW = FLOWER / 'data/BCI_TRAP200_20241002_spcorrected.txt'
GOLD, INK, BLUE = '#e3a400', '#222222', '#2a78d6'
DMAX = 21  # longest display considered, days


def common(f):
    f = click.option('--species', default='Handroanthus guayacan', show_default=True)(f)
    return click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), required=True)(f)


def write(df, path, overwrite=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    click.echo(f'wrote {path} ({len(df)} rows)')


# ---------------------------------------------------------------- index and displays

def crown_views(series, min_pixels, min_crowns):
    """Yellow index before step 3, one row per crown and scene with every pixel clear."""
    z = np.load(series)
    crowns = pd.DataFrame(json.loads(str(z['crowns'])))
    crowns['latin'] = crowns.mnemonic.str.upper().map(trap_latin())
    scenes = pd.DataFrame(json.loads(str(z['scenes'])))
    n, off = z['obs_n_clear'], z['obs_offset']
    ok = (n == z['obs_n_px']) & (n >= min_pixels) & scenes.coreg_ok.values[z['obs_scene']]
    total = np.vstack([np.zeros((1, 4)), np.cumsum(z['pixels'].astype(float), axis=0)])
    mean = (total[off[ok] + n[ok]] - total[off[ok]]) / n[ok][:, None]
    s, c = z['obs_scene'][ok], z['obs_crown'][ok]
    v = pd.DataFrame({'scene': scenes.scene.values[s], 'date': pd.to_datetime(scenes.date).values[s],
                      'tag': crowns.tag.values[c], 'latin': crowns.latin.values[c],
                      'area_m2': crowns.area_m2.values[c], 'pixels': n[ok]})
    v = v[v.groupby('scene').tag.transform('size').values >= min_crowns]
    for i, b in enumerate('BGR'):
        x = pd.Series(np.log(mean[:, i])).loc[v.index]
        v[b] = x - x.groupby(v.scene).transform('median')
    v['raw'] = (v.G + v.R) / 2 - v.B
    return v[v.tag > 0], crowns


def daily_index(v, half=60, skip=10, need=5):
    d = v.groupby(['latin', 'tag', 'date'], as_index=False).agg(
        area_m2=('area_m2', 'first'), pixels=('pixels', 'median'), scenes=('scene', 'size'),
        raw=('raw', 'median'))
    d = d.sort_values(['tag', 'date'], ignore_index=True)
    base = np.full(len(d), np.nan)
    for g in d.groupby('tag').indices.values():
        t, y = d.date.values[g].astype('datetime64[D]').astype(int), d.raw.values[g]
        gap = np.abs(t[:, None] - t)
        for i, k in enumerate((gap <= half) & (gap > skip)):
            if k.sum() >= need:
                base[g[i]] = np.median(y[k])
    d['index'] = d.raw - base
    return d.dropna(subset=['index'])


def find_displays(d, threshold, max_gap, months):
    """Displays with bounds. first/last: days seen in display; before/after: nearest clear days without."""
    rows = []
    for tag, g in d.groupby('tag'):
        t, on = g.date.dt.normalize().values.astype('datetime64[D]').astype(int), g['index'].values >= threshold
        i = 0
        while i < len(g):
            if not on[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(g) and on[j + 1] and t[j + 1] - t[j] <= max_gap:
                j += 1
            before = t[i - 1] if i and not on[i - 1] else None
            after = t[j + 1] if j + 1 < len(g) and not on[j + 1] else None
            r = dict(tag=tag, first=t[i], last=t[j], before=before, after=after, views=j - i + 1,
                     peak=g['index'].values[i:j + 1].max(), at_least=t[j] - t[i] + 1,
                     at_most=after - before - 1 if before is not None and after is not None else np.nan)
            rows.append(r)
            i = j + 1
    e = pd.DataFrame(rows)
    for c in ('first', 'last', 'before', 'after'):
        e[c] = pd.to_datetime(pd.to_numeric(e[c]), unit='D')
    return e[e['first'].dt.month.isin(months)].sort_values(['first', 'tag'], ignore_index=True)


def add_bursts(e, gap):
    """Number the bursts: displays of any crown whose first seen days are at most `gap` days apart."""
    e = e.sort_values('first', ignore_index=True)
    return e.assign(burst=(e['first'].diff().dt.days.fillna(999) > gap).cumsum())


@click.group()
def cli():
    pass


@cli.command()
@common
@click.option('--crown-series', type=click.Path(exists=True, path_type=Path), default=CROWN_SERIES,
              show_default=True)
@click.option('--threshold', default=0.12, show_default=True, help='Yellow index of a crown in display.')
@click.option('--also', multiple=True, type=float, default=(0.08, 0.10, 0.15), show_default=True,
              help='Other thresholds, for the sensitivity table.')
@click.option('--max-gap', default=7, show_default=True, help='Longest gap between views of one display, days.')
@click.option('--burst-gap', default=5, show_default=True)
@click.option('--months', nargs=2, type=int, default=(1, 5), show_default=True, help='Flowering season.')
@click.option('--min-pixels', default=4, show_default=True)
@click.option('--min-crowns', default=100, show_default=True, help='Clear crowns needed in a scene.')
def displays(outdir, species, crown_series, threshold, also, max_gap, burst_gap, months, min_pixels, min_crowns):
    """Index every crown and find the displays of SPECIES."""
    v, crowns = crown_views(crown_series, min_pixels, min_crowns)
    d = daily_index(v)
    own = d[d.latin == species]
    if own.empty:
        raise click.ClickException(f'no crowns of {species} in {crown_series}')
    season = list(range(months[0], months[1] + 1))
    write(own.round(4), outdir / 'index.csv')
    write(v[v.latin == species].round(4), outdir / 'views.csv')
    rows, other = [], d[d.latin != species]
    for t in sorted({threshold, *also}):
        e = add_bursts(find_displays(own, t, max_gap, season), burst_gap)
        both = e.dropna(subset=['at_most'])
        off = ~own.date.dt.month.isin(season)
        rows.append(dict(threshold=t, displays=len(e), crowns=e.tag.nunique(), bursts=e.burst.nunique(),
                         at_least_median=e.at_least.median(), at_least_max=e.at_least.max(),
                         at_most_median=e.at_most.median(), at_most_3=(both.at_most <= 3).sum(),
                         at_most_7=(both.at_most <= 7).sum(), over_14=(both.at_most > 14).sum(),
                         other_species_rate=(other['index'] >= t).mean(),
                         own_off_season=(own['index'][off] >= t).sum(), own_off_season_days=off.sum()))
        if t == threshold:
            write(e, outdir / 'displays.csv')
            click.echo(e.to_string())
    s = pd.DataFrame(rows)
    write(s, outdir / 'thresholds.csv')
    click.echo(s.T.to_string())
    (outdir / 'settings.json').write_text(json.dumps(dict(
        species=species, crown_series=str(crown_series), threshold=threshold, max_gap=max_gap,
        burst_gap=burst_gap, months=months, min_pixels=min_pixels, min_crowns=min_crowns), indent=1))


# ---------------------------------------------------------------- chips

@cli.command()
@common
@click.option('--around', default=16, show_default=True, help='Days shown on each side.')
@click.option('--controls', default=24, show_default=True, help='Random season days without display.')
@click.option('--half', default=24.0, show_default=True, help='Half-width of a chip, m.')
@click.option('--seed', default=0, show_default=True)
def chips(outdir, species, around, controls, half, seed):
    """Strips of Planet chips around each display, and single chips mixing displays and controls."""
    import plot_study_area_figure as sa
    v = pd.read_csv(outdir / 'views.csv', parse_dates=['date'])
    d = pd.read_csv(outdir / 'index.csv', parse_dates=['date'])
    e = pd.read_csv(outdir / 'displays.csv', parse_dates=['first', 'last', 'before', 'after'])
    cfg = json.loads((outdir / 'settings.json').read_text())
    have = set(sa.planet_scenes().scene)
    # the scene of the day whose index is nearest the day's median
    v = v[v.scene.isin(have)].merge(d[['tag', 'date', 'raw', 'index']], on=['tag', 'date'], suffixes=('_scene', ''))
    v = (v.assign(off=(v.raw_scene - v.raw).abs()).sort_values('off').drop_duplicates(['tag', 'date'])
         .sort_values(['tag', 'date']))

    def chip(ax, r, title):
        geom = sa.crownmap().geometry[r.tag]
        box = sa.crown_bounds(geom, 0, min_half=half)
        s = sa.scene_info(r.scene)
        pad = (box[0] - 12, box[1] - 12, box[2] + 12, box[3] + 12)
        arr, ext = sa.read_window(s['sr'], sa.shifted_bounds(pad, s['shift']), [1, 2, 3])
        ax.imshow(sa.planet_rgb(arr, *sa.scene_stretch(s['sr'])), extent=sa.unshift_extent(ext, s['shift']),
                  interpolation='nearest')
        x, y = geom.exterior.xy if geom.geom_type == 'Polygon' else max(geom.geoms, key=lambda g: g.area).exterior.xy
        ax.plot(x, y, color=sa.C_CROWN, lw=0.9)
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[1], box[3])
        ax.set_title(title, fontsize=7, pad=2)
        sa.bare(ax)

    def sheet(rows, cols, name, title):
        n = int(np.ceil(len(rows) / cols))
        fig, axes = plt.subplots(n, cols, figsize=(1.35 * cols, 1.55 * n), squeeze=False)
        for ax in axes.flat[len(rows):]:
            ax.set_axis_off()
        for ax, (r, t) in zip(axes.flat, rows):
            chip(ax, r, t)
        fig.subplots_adjust(0.005, 0.005, 0.995, 0.95 if n > 2 else 0.88, 0.05, 0.16)
        path = outdir / 'chips' / f'{name}.png'
        path.parent.mkdir(exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)

    for i, r in e.iterrows():
        k = v[(v.tag == r.tag) & (v.date >= r['first'] - pd.Timedelta(days=around))
              & (v.date <= r['last'] + pd.Timedelta(days=around))]
        sheet([(q, f'{q.date:%Y-%m-%d}\n{getattr(q, "index_"):.2f}') for q in
               k.rename(columns={'index': 'index_'}).itertuples()], 9, f'display_{i:02d}_{r.tag}', '')
    # blind sheet: every display's peak day and random season days, shuffled; key saved apart
    rng = np.random.default_rng(seed)
    s = v[v.date.dt.month.between(*cfg['months'])]
    peak = [s[(s.tag == r.tag) & s.date.between(r['first'], r['last'])].nlargest(1, 'index') for _, r in e.iterrows()]
    low = s[s['index'] < cfg['threshold']]
    # half from the top tenth of the index below the threshold, half from the rest
    cut = low['index'].quantile(0.9)
    con = [low[low['index'] >= cut].sample(controls // 2, random_state=seed),
           low[low['index'] < cut].sample(controls - controls // 2, random_state=seed)]
    mix = pd.concat([p.assign(kind='display') for p in peak] + [c.assign(kind=k) for c, k in zip(con, ('near', 'control'))])
    mix = mix.iloc[rng.permutation(len(mix))].reset_index(drop=True)
    write(mix[['tag', 'date', 'scene', 'index', 'kind']], outdir / 'chips/blind_key.csv')
    sheet([(q, f'{i}') for i, q in enumerate(mix.itertuples())], 8, 'blind', '')
    click.echo(f'{len(e)} strips and a blind sheet of {len(mix)} in {outdir / "chips"}')

@cli.command()
@common
@click.option('--around', default=10, show_default=True, help='Days before and after the display.')
@click.option('--half', default=16.0, show_default=True)
@click.option('--labels/--no-labels', default=True, show_default=True, help='Add hand labels to the titles.')
def drone(outdir, species, around, half, labels):
    """Cross-check of dates: drone images and hand labels of each displaying crown around its display."""
    import plot_study_area_figure as sa
    import plot_update_figures as pu
    e = pd.read_csv(outdir / 'displays.csv', parse_dates=['first', 'last', 'before', 'after'])
    lab = None
    if labels:
        import make_crown_timeseries_html as m
        lab = m.load_manual_labels()
        lab = lab.assign(date=pd.to_datetime(lab.date)).set_index(['tag', 'date']).fl
    flights = {'phantom': pd.DatetimeIndex(sorted({*pu.drone_dates('phantom-24782016'),
                                                   *pu.drone_dates('phantom-C3KW2X')})),
               'mavic': pd.DatetimeIndex(pu.drone_dates('mavic'))}
    rows, tiles = [], []
    for i, r in e.iterrows():
        pad = pd.Timedelta(days=around)
        for s, days in flights.items():
            for d in days[(days >= r['first'] - pad) & (days <= r['last'] + pad)]:
                fl = lab.get((r.tag, d)) if lab is not None else None
                where = ('in display' if r['first'] <= d <= r['last'] else
                         'outside bounds' if d <= r.before or d >= r.after else 'between bounds')
                rows.append(dict(display=i, tag=r.tag, flight=d, camera=s, when=where,
                                 label={0: 'no', 1: 'maybe', 2: 'yes'}.get(fl, '')))
    t = pd.DataFrame(rows).sort_values(['display', 'flight'], ignore_index=True)
    write(t, outdir / 'drone_check.csv')
    click.echo(t.to_string())
    n = int(np.ceil(len(t) / 8))
    fig, axes = plt.subplots(n, 8, figsize=(12, 1.75 * n), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, r in zip(axes.flat, t.itertuples()):
        geom = sa.crownmap().geometry[r.tag]
        box = sa.crown_bounds(geom, 0, min_half=half)
        try:
            arr, ext = sa.read_window(sa.drone_file(r.camera, r.flight), box, [1, 2, 3, 4], factor=4)
        except Exception as err:  # a mosaic that is missing or has another band count
            click.echo(f'{r.tag} {r.flight:%Y-%m-%d}: {err}')
            continue
        ax.imshow(pu.rgb_display(arr), extent=ext)
        x, y = geom.exterior.xy
        ax.plot(x, y, color=sa.C_CROWN, lw=0.8)
        ax.set_title(f'#{r.display} {r.tag} {r.flight:%Y-%m-%d}\n{r.when} {r.label}', fontsize=7, pad=2)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.97, 0.04, 0.24)
    (outdir / 'chips').mkdir(exist_ok=True)
    fig.savefig(outdir / 'chips/drone.png', dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- length

def starts_with_view(days, season, dmax):
    """Start days of the season for which a display of 1..dmax days holds a clear day, summed."""
    seen = np.zeros(len(season) + dmax, int)
    k = ((pd.DatetimeIndex(days) - season[0]).days).values
    seen[k[(k >= 0) & (k < len(seen))]] = 1
    c = np.r_[0, np.cumsum(seen)]
    s = np.arange(len(season))
    return np.array([(c[s + n] > c[s]).sum() for n in range(1, dmax + 1)])


def matching_starts(first, last, before, after, dmax):
    """For lengths 1..dmax, start days that hold first..last and neither `before` nor `after`."""
    span = (last - first).days + 1
    left = (first - before).days - 1 if pd.notna(before) else dmax   # days it may have begun earlier
    right = (after - last).days - 1 if pd.notna(after) else dmax
    n = np.zeros(dmax)
    for d in range(span, dmax + 1):
        extra = d - span
        n[d - 1] = max(0, min(left, extra) - max(0, extra - right) + 1)
    return n


def fit_lengths(N, A, w, iterations=2000):
    """Shares of displays of each length (maximum likelihood), corrected for the chance of being found."""
    N, w = N[w > 0], w[w > 0]
    q = N / A                                # P(views | length, found)
    g = np.full(len(A), 1 / len(A))          # shares among the displays found
    for _ in range(iterations):
        post = g * q
        post /= post.sum(1, keepdims=True)
        g = w @ post / w.sum()
    f = g / A
    return g, f / f.sum()


def summary(f):
    c, d = np.cumsum(f), np.arange(1, len(f) + 1)
    return dict(mean=(f * d).sum(), median=int(np.searchsorted(c, 0.5 - 1e-9) + 1),
                **{f'share_up_to_{k}': c[k - 1] for k in (1, 2, 3, 4, 7)})


@cli.command()
@common
@click.option('--review', type=click.Path(exists=True, path_type=Path), help='CSV with display, tag, real '
              '(yes, no, uncertain) and the dates seen by eye (eye_first, eye_last, eye_before, eye_after).')
@click.option('--burst-gap', default=5, show_default=True)
@click.option('--draws', default=1000, show_default=True)
@click.option('--seed', default=0, show_default=True)
def length(outdir, species, review, burst_gap, draws, seed):
    """Estimate display length, displays per crown-year and synchrony."""
    cfg = json.loads((outdir / 'settings.json').read_text())
    d = pd.read_csv(outdir / 'index.csv', parse_dates=['date'])
    cols = ['first', 'last', 'before', 'after']
    e = pd.read_csv(outdir / 'displays.csv', parse_dates=cols)
    sets = {f'index >= {t}': add_bursts(find_displays(d, t, cfg['max_gap'], range(cfg['months'][0], cfg['months'][1] + 1)),
                                        burst_gap) for t in (0.08, 0.10, cfg['threshold'], 0.15)}
    main = f"index >= {cfg['threshold']}"
    if review:
        r = pd.read_csv(review, parse_dates=[f'eye_{c}' for c in cols])
        if not (len(r) == len(e) and (r.tag.values == e.tag.values).all()):
            raise click.ClickException('review does not match displays.csv; redo the check by eye')
        e['real'] = r.real.values
        write(e, outdir / 'displays.csv')
        click.echo(f'checked by eye: {r.real.value_counts().to_dict()}')
        ok = r.real == 'yes'
        sets[main + ', confirmed'] = add_bursts(e[ok.values], burst_gap)
        eye = r[ok].assign(**{c: r[f'eye_{c}'] for c in cols})
        sets['by eye, confirmed'] = add_bursts(eye, burst_gap)
    # exposure: start days in season with a clear view, all crowns and years
    A = np.zeros(DMAX)
    total = 0
    for (_, y), g in d.groupby(['tag', d.date.dt.year]):
        season = pd.date_range(f'{y}-{cfg["months"][0]:02d}-01', pd.Timestamp(y, cfg['months'][1], 1) + pd.offsets.MonthEnd())
        if season[-1] <= d.date.max():
            A += starts_with_view(g.date, season, DMAX)
            total += len(season)
    A /= total
    click.echo('chance that a display of 1, 2, 3, 7 days in season is found: '
               + ', '.join(f'{A[k - 1]:.2f}' for k in (1, 2, 3, 7)))
    rng, rows, shares = np.random.default_rng(seed), [], []
    for name, x in sets.items():
        N = np.array([matching_starts(*q, DMAX) for q in x[cols].itertuples(index=False)])
        most = [np.nan if pd.isna(a) or pd.isna(b) else (b - a).days - 1 for a, b in zip(x.before, x.after)]
        least = (x['last'] - x['first']).dt.days + 1
        most = pd.Series(most)
        g, f = fit_lengths(N, A, np.ones(len(x)))
        bursts = x.burst.unique()
        boot = []
        for _ in range(draws):
            k = pd.Series(rng.choice(bursts, len(bursts))).value_counts()
            boot.append(summary(fit_lengths(N, A, x.burst.map(k).fillna(0).values, 300)[1]))
        boot = pd.DataFrame(boot)
        row = dict(displays=name, n=len(x), crowns=x.tag.nunique(), bursts=len(bursts),
                   seen_days_median=least.median(), seen_days_max=least.max(),
                   at_most_known=most.notna().sum(), at_most_median=most.median(),
                   at_most_3=(most <= 3).sum(), at_most_5=(most <= 5).sum(), at_most_7=(most <= 7).sum(),
                   over_7_or_unknown=(~(most <= 7)).sum())
        for k, val in summary(f).items():
            row |= {k: val, f'{k}_low': boot[k].quantile(.05), f'{k}_high': boot[k].quantile(.95)}
        rows.append(row)
        shares.append(pd.DataFrame({'displays': name, 'days': np.arange(1, DMAX + 1), 'share': f, 'share_found': g}))
    t = pd.DataFrame(rows)
    write(t.round(3), outdir / 'length.csv')
    write(pd.concat(shares).round(4), outdir / 'length_shares.csv')
    click.echo(t.round(2).T.to_string())
    # of two clear days k days apart, one of them in display: how often is the other one in display too?
    thr, rows = cfg['threshold'], []
    d['on'] = d['index'] >= thr
    if review:  # by eye, days inside a display count as in display and days of rejected ones do not
        for q in r.itertuples():
            k = (d.tag == q.tag) & d.date.between(q.eye_first, q.eye_last)
            d.loc[k, 'on'] = q.real == 'yes'
    inside = d.date.dt.month.between(*cfg['months'])
    for k in range(1, 11):
        a = d[inside][['tag', 'date', 'on']]
        m = a.merge(a.assign(date=a.date - pd.Timedelta(days=k)), on=['tag', 'date'])
        n = m.on_x.sum() + m.on_y.sum()
        rows.append(dict(days_apart=k, views_in_display=n, other_also=2 * (m.on_x & m.on_y).sum()))
    t = pd.DataFrame(rows)
    t['share'] = t.other_also / t.views_in_display
    write(t.round(3), outdir / 'persistence.csv')
    click.echo(t.round(2).to_string(index=False))
    # synchrony and displays per year
    use = e if not review else e[e.real == 'yes']
    use = add_bursts(use, burst_gap)
    ever, rows = set(use.tag), []
    for b, g in use.groupby('burst'):
        days = d[d.date.between(g['first'].min(), g['last'].max())]
        rows.append(dict(burst=b, first=g['first'].min(), last=g['last'].max(), crowns_in_display=g.tag.nunique(),
                         crowns_with_clear_view=days.tag.nunique(),
                         of_crowns_ever_in_display=len(ever & set(days.tag)), tags=' '.join(map(str, g.tag))))
    s = pd.DataFrame(rows)
    s['share'] = s.crowns_in_display / s.crowns_with_clear_view
    write(s.round(3), outdir / 'bursts.csv')
    click.echo(s.to_string())
    per = use.groupby(['tag', use['first'].dt.year]).size()
    n_years = d[d.date.dt.month.between(*cfg['months'])].groupby(['tag', d.date.dt.year]).ngroups
    click.echo(f'{len(per)} of {n_years} crown-years have a display seen; displays per such crown-year: '
               f'{per.value_counts().to_dict()}; by year {use["first"].dt.year.value_counts().sort_index().to_dict()}')


# ---------------------------------------------------------------- traps

def trap_censuses(raw):
    """Flower counts by species code, trap, trap-year and census, as in get_annual_trap_data.py."""
    from trap_plot import END_DATE, FLOWER_CODES, START_DATE, W_PER_Y, YEARS
    t = pd.read_csv(raw, sep='\t')
    t = t[(t.fecha >= START_DATE) & (t.fecha < END_DATE) & t.part.isin(FLOWER_CODES)]
    dates = np.array(sorted(t.fecha.unique()))
    t['c'] = t.fecha.map({d: i for i, d in enumerate(dates)})
    t = t[t.c < W_PER_Y * YEARS]
    t['year'], t['c'] = t.c // W_PER_Y + int(dates[0][:4]) + 1, t.c % W_PER_Y
    n = t.groupby('sp').trap.nunique()
    t = t[t.sp.isin(n[n >= 10].index)]
    return t.groupby(['sp', 'trap', 'year', 'c']).quantity.sum().reset_index(), dates[:W_PER_Y]


def trap_events(t, dates, gap):
    """Events per trap-year, split where at least `gap` censuses in a row have no flowers (None: no split)."""
    from individual_trap_analysis import get_peak
    rows = []
    for (sp, trap, year), g in t[t.quantity > 0].groupby(['sp', 'trap', 'year']):
        c = np.sort(g.c.values)
        q = np.zeros(len(dates))
        q[g.c.values] = g.quantity.values
        cuts = np.flatnonzero(np.diff(c) > gap) + 1 if gap else []
        for part in np.split(c, cuts):
            one = np.zeros(len(dates))
            one[part] = q[part]
            rows.append(dict(trap=trap, species=sp, year=year, event_length=7 * len(part),
                             event_peak=get_peak(dates, one, len(part)), span=7 * (part[-1] - part[0] + 1)))
    return pd.DataFrame(rows)


@cli.command()
@common
@click.option('--trap-raw', type=click.Path(exists=True, path_type=Path), default=TRAP_RAW, show_default=True)
@click.option('--gap', 'gaps', multiple=True, type=int, default=(1, 2, 4), show_default=True,
              help='Censuses in a row without flowers that end an event; repeat for several.')
@click.option('--reference', type=click.Path(path_type=Path), show_default=True,
              default=FLOWER / 'figs/20261103_presentation/materials/sp_flower_counts_annual_stats.csv',
              help='Current individual_trap_analysis.py output, to check that no split reproduces it.')
def traps(outdir, species, trap_raw, gaps, reference):
    """Trap events split by gaps, all species. Writes files in the individual_trap_analysis.py layout."""
    import plot_phenology_cadence_figures as cf
    t, dates = trap_censuses(trap_raw)
    ev = {0: trap_events(t, dates, None), **{g: trap_events(t, dates, g) for g in gaps}}
    old = pd.read_csv(reference)
    key = ['species', 'trap', 'year', 'event_length', 'event_peak']
    same = (old[key].astype(str).sort_values(key).values == ev[0][key].astype(str).sort_values(key).values).all() \
        if len(old) == len(ev[0]) else False
    click.echo(f'unsplit events: {len(ev[0])}, reference {len(old)}, identical: {same}')
    names, parts = trap_latin(), []
    for g, e in ev.items():
        if g:
            write(e.drop(columns='span'), outdir / f'traps_split{g}.csv')
        x = e.groupby('species').agg(events=('event_length', 'size'), median=('event_length', 'median'),
                                     mean=('event_length', 'mean'), longest=('event_length', 'max'),
                                     single=('event_length', lambda v: (v == 7).mean()))
        parts.append(x.add_suffix(f'_split{g}' if g else '_now'))
    s = pd.concat(parts, axis=1)
    s.insert(0, 'latin', s.index.map(names))
    for g in gaps:
        s[f'change_split{g}'] = s[f'median_split{g}'] - s.median_now
    s = s.sort_values(f'change_split{gaps[0]}').reset_index()
    write(s.round(3), outdir / 'traps_species.csv')
    for g in gaps:
        c = s[f'change_split{g}']
        click.echo(f'gap {g}: events {s.events_now.sum()} -> {s[f"events_split{g}"].sum()}; median length of all events '
                   f'{ev[0].event_length.median():.0f} -> {ev[g].event_length.median():.0f} d; species with a shorter '
                   f'median {(c < 0).sum()} of {len(s)}, by 14 d or more {(c <= -14).sum()}, by half or more '
                   f'{(s[f"median_split{g}"] <= s.median_now / 2).sum()}')
    click.echo(s[['species', 'latin', *[c for c in s if c.startswith(('events', 'median', 'single'))]]]
               .round(2).to_string())
    click.echo('\n' + ev[0][ev[0].species.map(names) == species].groupby('event_length').size().to_string())
    for g in gaps:
        click.echo(ev[g][ev[g].species.map(names) == species].groupby('event_length').size().to_string())
    # what Fig. durations (a) would show
    top = {'now': cf.single_week_share(reference, 15, 3).head(10)}
    for g in gaps:
        top[f'split{g}'] = cf.single_week_share(outdir / f'traps_split{g}.csv', 15, 3).head(10)
    top = pd.concat([x.reset_index().assign(version=k) for k, x in top.items()])
    write(top.round(3), outdir / 'traps_figure_a.csv')
    click.echo(top.round(2).to_string())


# ---------------------------------------------------------------- clear views

@cli.command()
@common
@click.option('--days', 'lengths', multiple=True, type=int, default=(1, 2, 3, 4, 5, 7), show_default=True)
@click.option('--min-clear', multiple=True, type=float, default=(1.0, 0.9), show_default=True)
@click.option('--materials', type=click.Path(exists=True, path_type=Path), show_default=True,
              default=FLOWER / 'figs/20261103_presentation',
              help='Output directory of plot_planet_event_observability.py with the cached detections.')
@click.option('--split', default=1, show_default=True, help='Which traps_split<N>.csv to score besides the current events.')
@click.option('--draws', default=1000, show_default=True)
@click.option('--model-draws', default=300, show_default=True)
@click.option('--seed', default=0, show_default=True)
def clear(outdir, species, lengths, min_clear, materials, split, draws, model_draws, seed):
    """Chance of a clear view, and of detection, for events of 1, 2, 3, ... days at the species' trap dates."""
    import plot_ocm_observability as po
    import plot_planet_event_observability as pe
    rng = np.random.default_rng(seed)
    cr = pe.crown_table(materials)
    predict, _ = pe.detection_model(cr)
    rho = pe.look_correlation(cr)[0]['flowering']
    area = cr.drop_duplicates('tag').groupby('latin').area_m2.median()
    m = materials / 'materials'
    ev = po.load_events(m / 'sp_flower_counts_annual_stats.csv', m / 'decid_summary.csv')
    ev = ev[ev.kind == 'flowering']
    sp = po.load_events(outdir / f'traps_split{split}.csv', m / 'decid_summary.csv')
    sp = sp[sp.kind == 'flowering']
    shows = pd.read_csv(outdir / 'displays.csv', parse_dates=['first', 'last'])
    shows = shows[shows.get('real', pd.Series('yes', shows.index)) == 'yes']
    ny, rows = len(po.YEARS), []

    def score(name, vis, days, doys, D, p=None, skip=None):
        """Mean over events and crowns, with an interval from resampled years."""
        n = np.stack([pe.clear_view_counts(vis, days, q, int(L)).reshape(len(vis), ny) for q, L in zip(doys, D)])
        w = np.ones((len(doys), ny)) if skip is None else np.array([[y != s for y in po.YEARS] for s in skip], float)
        out = {}
        for what, x in (('clear', n > 0), ('detected', None if p is None else
                                           np.stack([pe.p_any_detection(q, rho, k) for q, k in zip(p, n)]))):
            if x is None:
                continue
            x = x.mean(1)  # events x years
            k = np.vstack([np.ones(ny), rng.multinomial(ny, np.full(ny, 1 / ny), draws)])
            v = ((x * w) @ k.T).sum(0) / (w @ k.T).sum(0)
            out |= {what: v[0], f'{what}_low': np.quantile(v[1:], .05), f'{what}_high': np.quantile(v[1:], .95),
                    f'{what}_year_low': x.mean(0).min(), f'{what}_year_high': x.mean(0).max()}
        return dict(source=name, **out)

    for c in min_clear:
        crowns, vis, days = po.visibility(c)
        own = vis[crowns.index[crowns.latin == species]]
        e, x = ev[ev.latin == species], sp[sp.latin == species]
        size = area[species]
        det = lambda q: predict([species] * len(q), ['flowering'] * len(q),  # noqa: E731
                                pe.wet(pd.to_datetime(q.event_peak, format='mixed').dt.month.values), np.full(len(q), size))
        rows.append(dict(min_clear=c, days='trap length', **score('trap dates', own, days, e.doy, e.event_length, det(e))))
        rows.append(dict(min_clear=c, days=f'trap length, split {split}',
                         **score('trap dates', own, days, x.doy, x.event_length, det(x))))
        for L in lengths:
            rows.append(dict(min_clear=c, days=L, **score('trap dates', own, days, e.doy, [L] * len(e), det(e))))
            rows.append(dict(min_clear=c, days=L, **score('trap dates, all crowns', vis, days, e.doy, [L] * len(e))))
            mid = shows['first'] + (shows['last'] - shows['first']) / 2
            rows.append(dict(min_clear=c, days=L, **score('dates of displays seen, own year left out', own, days,
                                                          mid.dt.dayofyear, [L] * len(shows), skip=shows['first'].dt.year)))
    click.echo(f'one view, probability of detection {det(e).mean():.3f}; look correlation {rho:.2f}')
    # NSRDB model of clear_view_thresholds.py, at the same trap dates
    import clear_view_thresholds as cv
    import site_observability as so
    wx, passes = cv.DailyWeather('bci', (2018, 2025)), cv.Passes('bci')
    coef, coefs, err = so.load_coef('nsrdb', 'bci'), cv.refit_bci(rng, 300), cv.heldout_error(['bci'])
    doy = ev[ev.latin == species].doy.values.astype(int) - 1
    at = lambda P: np.array([P[L - 1][..., (doy - L // 2) % 365].mean(-1) for L in lengths])  # noqa: E731
    best = at(cv.chance_by_start(wx(coef) * passes.base)).mean(1)
    n, sims = len(wx.years), []
    for _ in range(model_draws):
        P = at(cv.chance_by_start(wx(coefs[rng.integers(len(coefs))], cv.draw_error(err, rng)) * passes.draw(rng)))
        sims.append(P @ rng.multinomial(n, np.full(n, 1 / n)) / n)
    lo, hi = np.quantile(sims, [.05, .95], axis=0)
    rows += [dict(min_clear=1.0, days=L, source='NSRDB model, trap dates', clear=b, clear_low=a, clear_high=z)
             for L, b, a, z in zip(lengths, best, lo, hi)]
    t = pd.DataFrame(rows).sort_values(['min_clear', 'source'], ascending=[False, True], kind='stable')
    write(t.round(3), outdir / 'clear_view.csv')
    with pd.option_context('display.width', 250):
        click.echo(t.round(2).to_string(index=False))
    # Table 1, days and event columns, if events were split
    crowns, vis, days = po.visibility(min_clear[0])
    out = []
    published = json.loads((m / 'planet_event_observability.json').read_text())['rows']
    for latin in [q['latin'] for q in published if q['kind'] == 'flowering']:
        v, r = vis[crowns.index[crowns.latin == latin]], dict(latin=latin)
        for k, q in (('now', ev[ev.latin == latin]), ('split', sp[sp.latin == latin])):
            p = predict([latin] * len(q), ['flowering'] * len(q),
                        pe.wet(pd.to_datetime(q.event_peak, format='mixed').dt.month.values), np.full(len(q), area[latin]))
            z = score('', v, days, q.doy, q.event_length, p)
            r |= {f'events_{k}': len(q), f'days_{k}': q.event_length.median(), f'clear_{k}': z['clear'],
                  f'event_{k}': z['detected']}
        out.append(r)
    out = pd.DataFrame(out)
    write(out.round(3), outdir / f'table1_split{split}.csv')
    click.echo(out.round(2).to_string(index=False))


# ---------------------------------------------------------------- figures

@cli.command()
@common
@click.option('--review', type=click.Path(exists=True, path_type=Path), required=True)
@click.option('--band', nargs=2, type=float, default=(2, 4), show_default=True, help='Display length to shade, days.')
@click.option('--trap-raw', type=click.Path(exists=True, path_type=Path), default=TRAP_RAW, show_default=True)
def figure(outdir, species, review, band, trap_raw):
    """Display bounds and chance of a clear view; calendar of displays against trap flowers."""
    name = ' '.join(f'$\\it{{{w}}}$' for w in species.split())
    d = pd.read_csv(outdir / 'index.csv', parse_dates=['date'])
    cols = ['eye_first', 'eye_last', 'eye_before', 'eye_after']
    r = pd.read_csv(review, parse_dates=cols)
    r = r[r.real == 'yes'].sort_values(['eye_first', 'tag'], ignore_index=True)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5.4), width_ratios=[1.25, 1], layout='constrained')
    lim = (-13, 17)
    for i, q in enumerate(r.itertuples()):
        y = len(r) - 1 - i
        rel = lambda t, q=q: (t - q.eye_first).days  # noqa: E731
        lo = rel(q.eye_before) + 1 if pd.notna(q.eye_before) else lim[0] - 1
        hi = rel(q.eye_after) if pd.notna(q.eye_after) else lim[1] + 1
        ax.barh(y, hi - lo, left=lo, height=0.62, color='#f6e3ad', lw=0)
        ax.barh(y, rel(q.eye_last) + 1, left=0, height=0.62, color=GOLD, lw=0)
        g = d[(d.tag == q.tag)]
        k = (g.date - q.eye_first).dt.days
        on = (g.date >= q.eye_first) & (g.date <= q.eye_last)
        ax.plot(k[~on] + 0.5, np.full((~on).sum(), y), 'o', ms=3.4, mfc='white', mec='0.45', mew=0.8, clip_on=True)
        ax.plot(k[on] + 0.5, np.full(on.sum(), y), 'o', ms=3.8, color=INK, clip_on=True)
    ax.set_yticks(range(len(r) - 1, -1, -1), [f'{q.eye_first:%Y-%m-%d}  crown {q.tag}' for q in r.itertuples()], fontsize=8)
    ax.set_xlim(*lim)
    ax.set_xticks(np.arange(-10, 16, 5) + 0.5, np.arange(-10, 16, 5))
    ax.set_xlabel('days from the first view in display')
    ax.set_title('(a) Displays seen in PlanetScope', loc='left', fontsize=10.5)
    h = [plt.Rectangle((0, 0), 1, 1, color=GOLD), plt.Rectangle((0, 0), 1, 1, color='#f6e3ad'),
         plt.Line2D([], [], marker='o', ls='', ms=4, color=INK),
         plt.Line2D([], [], marker='o', ls='', ms=4, mfc='white', mec='0.45')]
    ax.legend(h, ['shortest possible display', 'longest possible display', 'clear view, yellow', 'clear view, not yellow'],
              loc='upper center', bbox_to_anchor=(0.45, -0.1), ncol=2, fontsize=8, frameon=False,
              columnspacing=1.1, handletextpad=0.5)

    t = pd.read_csv(outdir / 'clear_view.csv')
    t = t[t.min_clear == 1]
    paper = t[(t.days == 'trap length') & (t.source == 'trap dates')].iloc[0]
    t = t[~t.days.astype(str).str.startswith('trap')].assign(days=lambda q: q.days.astype(int)).sort_values('days')
    bx.axvspan(*band, color=GOLD, alpha=0.18, lw=0)
    for source, color, dx, label in (('trap dates', INK, -0.05, 'clear view: crowns on record'),
                                     ('NSRDB model, trap dates', BLUE, 0.05, 'clear view: weather model')):
        q = t[t.source == source]
        bx.errorbar(q.days + dx, q.clear, [q.clear - q.clear_low, q.clear_high - q.clear], color=color, lw=2,
                    elinewidth=1, marker='o', ms=5, capsize=2, label=label)
    q = t[t.source == 'trap dates']
    bx.errorbar(q.days, q.detected, [q.detected - q.detected_low, q.detected_high - q.detected], color='#c2410c', lw=2,
                elinewidth=1, marker='s', ms=5, capsize=2, label='event detected (model)')
    bx.axhline(paper.clear, color=INK, lw=1, ls=':')
    bx.axhline(paper.detected, color='#c2410c', lw=1, ls=':')
    bx.text(0.75, paper.clear + 0.012, f'clear, trap lengths: {paper.clear:.2f}', fontsize=8, color=INK)
    bx.text(4.6, paper.detected + 0.012, f'detected, trap lengths: {paper.detected:.2f}', fontsize=8, color='#c2410c')
    bx.set_xlim(0.7, 7.3)
    bx.set_ylim(0, 1)
    bx.set_xlabel('display length (days)')
    bx.set_ylabel('probability')
    bx.set_title('(b) Chance of observing a display', loc='left', fontsize=10.5)
    bx.legend(loc='upper center', bbox_to_anchor=(0.45, -0.1), ncol=2, fontsize=8, frameon=False,
              columnspacing=1.1, handletextpad=0.5)
    bx.grid(axis='y', color='0.9')
    for a in (ax, bx):
        a.spines[['top', 'right']].set_visible(False)
    for ext in ('png', 'pdf'):
        fig.savefig(outdir / f'display_length.{ext}', dpi=250)
    plt.close(fig)

    raw = pd.read_csv(trap_raw, sep='\t', parse_dates=['fecha'])
    codes = {c for c, latin in trap_latin().items() if latin == species}
    f = raw[raw.sp.isin(codes) & raw.part.isin([6, 9])].groupby('fecha').trap.nunique()
    years = sorted(r.eye_first.dt.year.unique())
    crowns = sorted(r.tag.unique(), key=lambda x: r.eye_first[r.tag == x].min())
    fig, axes = plt.subplots(len(years), 1, figsize=(9, 1.75 * len(years) + 0.8), sharex=True, layout='constrained')
    for ax, y in zip(np.atleast_1d(axes), years):
        origin = pd.Timestamp(y, 1, 1)
        for i, tag in enumerate(crowns):
            g = d[(d.tag == tag) & (d.date.dt.year == y)]
            ax.plot((g.date - origin).dt.days, np.full(len(g), i), 'o', ms=2.4, color='0.75', zorder=1)
            for q in r[(r.tag == tag) & (r.eye_first.dt.year == y)].itertuples():
                ax.barh(i, (q.eye_last - q.eye_first).days + 1, left=(q.eye_first - origin).days - 0.5, height=0.8,
                        color=GOLD, zorder=2)
        ax.set_yticks(range(len(crowns)), crowns, fontsize=7)
        ax.set_ylim(-0.7, len(crowns) - 0.3)
        ax.set_ylabel(y, fontsize=10)
        bx = ax.twinx()
        g = f[f.index.year == y]
        bx.bar((g.index - origin).days, g.values, width=1.2, color=BLUE, alpha=0.55, zorder=0)
        bx.set_ylim(0, 18)
        bx.set_yticks([0, 5, 10])
        bx.tick_params(labelsize=7, colors=BLUE)
        for a in (ax, bx):
            a.spines[['top']].set_visible(False)
        ax.set_zorder(bx.get_zorder() + 1)
        ax.patch.set_visible(False)
    m = [pd.Timestamp(2021, k, 1).dayofyear - 1 for k in range(2, 7)]
    ax.set_xlim(m[0] - 3, m[-1] - 8)
    ax.set_xticks(m[:-1], ['1 Feb', '1 Mar', '1 Apr', '1 May'])
    np.atleast_1d(axes)[0].set_title(f'{name}: displays by crown (gold, left) and traps with flowers (blue, right)',
                                     fontsize=10, loc='left')
    for ext in ('png', 'pdf'):
        fig.savefig(outdir / f'display_calendar.{ext}', dpi=250)
    plt.close(fig)
    click.echo(f'wrote {outdir}/display_length and display_calendar')



if __name__ == '__main__':
    cli()
