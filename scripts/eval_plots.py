#!/usr/bin/env python
"""Matching evaluation figures for the drone classifier and the PlanetScope detector.

One module draws the same five figures for both scales, with the same unit
(crown-dates), measures, species order, crown-size bins, colors, axis ranges
and interval method:

  {scale}_eval_curves      precision-recall and ROC, with thin species curves
  {scale}_eval_by_species  precision and recall by species
  {scale}_eval_by_size     six measures by crown area
  {scale}_eval_by_season   six measures in the dry and wet season
  {scale}_eval_by_split    six measures by validation split

plus captions_{scale}.md, with the numbers filled in, and in materials/ the
measures behind every point ({scale}_eval_metrics.csv) and the crown-date table
({scale}_crown_dates.csv.gz).

Crown-date table (one row per crown-date, event type and scoring):
  tag, date, latin, area_m2, season (dry = December-April, by flight date),
  split, scoring, event_type (flowering, leafless, either), truth (0/1), score
  (used for curves, average precision and AUROC) and called (the yes/no call).

What each scale is scored on:
  drone   truth: hand labels. The score is the crown-mean probability of that
          event type, called at >= 0.5; negatives are all other crown-dates.
          'either' takes the larger of the two probabilities. Splits: 'area',
          the eastern test split of the training labels; 'new', the June 2026
          labels, never used in training, but 81% of them are on dates and
          19% on crowns with training labels, so NOT a test on held-out dates.
  planet  truth: drone labels (the event mask covers >= 50% of the crown), typed
          by the larger drone probability. The detector has one event class, so
          there is one score per crown-date; flowering and leafless are each
          tested against crown-dates with no event, and share one false alarm
          rate. Two scorings:
            detections  called when detections scoring >= 0.05 cover >= 50% of
                        the crown (as in the paper); score is the mean over the
                        crown of the best detection score, 0 where none
            box         the box head's probability for each mapped crown
                        (planet_pr_sweep.py), called at >= 0.5; closest to the
                        drone classifier, which is also given the outlines
          Splits: 'dates' (six temporal folds), 'area' (east of the plot;
          detections only).

Intervals are 95%, from resampling whole crowns; for a rate of exactly 0 or 1,
which resampling cannot vary, a Wilson interval with n = the number of crowns.
Crowns on one flight share its errors, which these intervals do not include.

Typical usage:
    python scripts/eval_plots.py drone  --outdir $OUT
    python scripts/eval_plots.py planet --outdir $OUT
    python scripts/eval_plots.py check  --outdir $OUT   # against the older figures' tables

After retraining, pass the new tables (see --help): the joined hand labels of
compare_classifications_to_gt.py, the drone classifications, and the materials
folder of the Planet evaluation (plot_temporal_eval.py, plot_spatial_eval.py,
plot_planet_event_observability.py species-eval, planet_pr_sweep.py combine).
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

FLOWER = Path('/Volumes/Earth03/flower')
FIGS = FLOWER / 'figs'
DRONE_LABELS = FIGS / '20261103_presentation/materials/drone_eval_heldout/gt_vs_ml_joined.csv'
DRONE_NC4 = FLOWER / 'results/crown_classifications.nc4'
MAVIC_NC4 = FLOWER / 'results/crown_classifications_mavic.nc4'
PLANET_MATERIALS = FIGS / '20261228_paper_clear100/materials'

TYPES = ('flowering', 'leafless', 'either')
COLOR = {'flowering': '#d6604d', 'leafless': '#8c510a', 'either': '0.35'}
LABEL = {'flowering': 'flowering', 'leafless': 'leafless', 'either': 'either event'}
SIZE_BINS = [36, 50, 100, 200, 400, 800, 1600]  # m2, right edge included
DRY_MONTHS = (12, 1, 2, 3, 4)
MIN_POSITIVES = 10  # crown-dates in the event, to show a group
MIN_CROWNS = 4       # and crowns they come from, to show a species
MEASURES = [('recall', 'recall'), ('precision', 'precision'),
            ('false_alarm', 'false alarm rate'), ('ap', 'average precision'),
            ('auroc', 'area under ROC curve'), ('positive_rate', 'share of positives')]
KEEP = ['tag', 'date', 'latin', 'area_m2', 'season', 'split', 'scoring', 'event_type',
        'truth', 'score', 'called']


@dataclass
class Scale:
    """A tidy crown-date table and how to describe it."""
    name: str
    title: str
    truth: str                 # what the scores are measured against
    rules: dict                # scoring -> how a crown-date is called
    main: str                  # split of the curve, species, size and season figures
    curve_scoring: str         # scoring of the curve figure
    scoring: str               # scoring of the other figures
    splits: dict               # split -> axis label
    df: pd.DataFrame = field(repr=False, default=None)
    one_class: bool = False    # one score for every event type


# ------------------------------------------------------------------ measures

def curve_points(y, s, w=None):
    """Weighted cumulative true and false positives at each distinct score, high to low."""
    order = np.argsort(-s, kind='stable')
    ss = s[order]
    ends = np.append(np.flatnonzero(np.diff(ss)), len(ss) - 1)
    w = np.ones(len(y)) if w is None else w
    wy = (w * y)[order]
    tp = np.cumsum(wy)[ends]
    fp = np.cumsum(w[order] - wy)[ends]
    return tp, fp, ss[ends]


def rank_measures(tp, fp):
    """Average precision and AUROC from cumulative counts (as scikit-learn's)."""
    if tp[-1] <= 0 or fp[-1] <= 0:
        return np.nan, np.nan
    r = np.concatenate([[0], tp / tp[-1]])
    f = np.concatenate([[0], fp / fp[-1]])
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
    return float(np.sum(np.diff(r) * p)), float(np.sum(np.diff(f) * (r[1:] + r[:-1]) / 2))


def wilson(p, n, z=1.96):
    mid = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return max(mid - half, 0.0), min(mid + half, 1.0)


def measures(d, n_boot=1000, seed=0):
    """Every measure with its 95% interval, for one group of crown-dates."""
    y = d.truth.to_numpy(float)
    c = d.called.to_numpy(float)
    s = d.score.to_numpy(float)
    _, crown = np.unique(d.tag.to_numpy(), return_inverse=True)
    k = crown.max() + 1
    # per-crown sums: positives, negatives, true positives, false positives
    cnt = np.stack([np.bincount(crown, v, k) for v in (y, 1 - y, y * c, (1 - y) * c)], 1)

    def rates(t):
        pos, neg, tp, fp = np.moveaxis(np.asarray(t, float), -1, 0)
        with np.errstate(all='ignore'):
            return dict(recall=tp / pos, precision=tp / (tp + fp), false_alarm=fp / neg,
                        positive_rate=pos / (pos + neg))

    tot = cnt.sum(0)
    out = dict(n=len(d), positives=int(tot[0]), tp=int(tot[2]), calls=int(tot[2] + tot[3]),
               crowns=k, event_crowns=int((cnt[:, 0] > 0).sum()))
    est = {m: float(v) for m, v in rates(tot).items()}
    est['ap'], est['auroc'] = rank_measures(*curve_points(y, s)[:2])
    lohi = {m: (np.nan, np.nan) for m in est}
    if n_boot:
        rng = np.random.default_rng(seed)
        W = rng.multinomial(k, np.full(k, 1 / k), size=n_boot).astype(float)
        draws = rates(W @ cnt)
        if np.isfinite(est['auroc']):
            order = np.argsort(-s, kind='stable')
            ss, yo, co = s[order], y[order], crown[order]
            ends = np.append(np.flatnonzero(np.diff(ss)), len(ss) - 1)
            r = np.empty((n_boot, 2))
            for b in range(n_boot):
                w = W[b][co]
                ctp = np.cumsum(w * yo)[ends]
                r[b] = rank_measures(ctp, np.cumsum(w)[ends] - ctp)
            draws['ap'], draws['auroc'] = r.T
        crowns_in = dict(recall=cnt[:, 0], precision=cnt[:, 2] + cnt[:, 3],
                         false_alarm=cnt[:, 1], positive_rate=cnt[:, 0] + cnt[:, 1])
        for m, v in est.items():
            if not np.isfinite(v):
                continue
            if m in crowns_in and v in (0.0, 1.0):
                lohi[m] = wilson(v, int((crowns_in[m] > 0).sum()))
            else:
                lohi[m] = tuple(np.nanpercentile(draws[m], [2.5, 97.5]))
    for m, v in est.items():
        out[m] = v
        out[f'{m}_lo'], out[f'{m}_hi'] = lohi[m]
    return out


def grouped(d, by, n_boot):
    """measures() for each value of a column and event type."""
    rows = [dict(by=by, group=g, event_type=t, **measures(e, n_boot))
            for (g, t), e in d.dropna(subset=[by]).groupby([by, 'event_type'], observed=True)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ adapters

def season(dates):
    m = pd.to_datetime(dates, format='%Y_%m_%d').dt.month
    return np.where(m.isin(DRY_MONTHS), 'dry', 'wet')


def synonyms(latin):
    from plot_planet_event_observability import SYNONYMS
    return latin.replace(SYNONYMS)


def _drone_long(d, split):
    """Hand-labeled crown-dates (flowering 1/0/NaN, deciduous 1/0) to the tidy table."""
    pf, pdc = d.flowering_probability, d.deciduous_probability
    fl, de = d.flowering, d.deciduous
    either = np.where((fl == 1) | (de == 1), 1.0, np.where(fl.isna(), np.nan, 0.0))
    base = d[['tag', 'date', 'latin', 'area_m2']].assign(split=split, scoring='classifier')
    parts = [base.assign(event_type=t, truth=y, score=s) for t, y, s in (
        ('flowering', fl, pf), ('leafless', de, pdc), ('either', either, np.maximum(pf, pdc)))]
    out = pd.concat(parts, ignore_index=True).dropna(subset=['truth', 'score'])
    out['called'] = out.score >= 0.5
    return out


def drone_table(labels=DRONE_LABELS, nc4=DRONE_NC4):
    """The June 2026 labels (compare_classifications_to_gt.py) and the eastern test split."""
    import plot_drone_classifier_eval as dc
    d = pd.read_csv(labels, low_memory=False)
    d = d[d.segmentation == 'good'].rename(columns={'crown_area': 'area_m2'})
    fl = d.isFlowering.fillna('no')
    d['flowering'] = np.where(fl == 'yes', 1, np.where(fl == 'maybe', np.nan, 0))
    d['deciduous'] = (d.leafing < 50).astype(float)
    te = dc.attach_scores(dc.training_labels(), nc4)
    te = te[te.split == 'test'].copy()
    te['area_m2'] = te.tag.map(d.groupby('tag').area_m2.median())
    df = pd.concat([_drone_long(d, 'new'), _drone_long(te, 'area')], ignore_index=True)
    df['latin'] = synonyms(df.latin.replace('', np.nan))
    df['season'] = season(df.date)
    return Scale('drone', 'Drone classifier', 'hand labels',
                 {'classifier': 'called at a probability ≥ 0.5'}, 'new', 'classifier',
                 'classifier', {'area': 'held-out area\n(east)', 'new': 'labels added\nJune 2026'},
                 df[KEEP])


def _planet_long(d, split, scoring, score, called):
    base = d[['tag', 'date', 'latin', 'area_m2']].assign(
        split=split, scoring=scoring, score=np.asarray(score, float), called=np.asarray(called))
    none = (d.kind == 'none').to_numpy()
    parts = []
    for t, kind in (('flowering', 'flowering'), ('leafless', 'deciduous'), ('either', None)):
        pos = ~none if kind is None else (d.kind == kind).to_numpy()
        parts.append(base[pos | none].assign(event_type=t, truth=pos[pos | none].astype(float)))
    return pd.concat(parts, ignore_index=True)


def planet_table(materials=PLANET_MATERIALS, nc4s=(DRONE_NC4, MAVIC_NC4)):
    """Held-out dates (both scorings) and the held-out east (detections)."""
    import xarray as xr
    m = Path(materials)
    keys = ['chip', 'window', 'tag']
    cr = pd.read_pickle(m / 'temporal_eval_crowns_species.pkl')
    parts = [_planet_long(cr, 'dates', 'detections', cr.score_mean, cr.det)]
    box = pd.read_csv(m / 'pr_sweep/crowns.csv.gz', usecols=keys + ['event', 'box_score'])
    box = box.merge(cr.drop(columns='event').drop_duplicates(keys), on=keys, validate='1:1')
    parts.append(_planet_long(box, 'dates', 'box', box.box_score, box.box_score >= 0.5))
    sp = pd.read_csv(m / 'spatial_eval_crowns.csv')
    prob, latin = [], None
    for f in nc4s:
        with xr.open_dataset(f) as ds:
            latin = ds.species.to_series() if latin is None else latin
            p = ds[['flowering_probability', 'deciduous_probability']].to_dataframe().reset_index()
        prob.append(p.assign(date=pd.to_datetime(p.date).dt.strftime('%Y_%m_%d')))
    prob = pd.concat(prob)[['tag', 'date', 'flowering_probability', 'deciduous_probability']]
    sp = sp.merge(prob.drop_duplicates(['tag', 'date']), on=['tag', 'date'], how='left')
    if sp.flowering_probability[sp.event].isna().any():
        raise click.ClickException('event crown-dates without a drone probability: check nc4s')
    sp['latin'] = sp.tag.map(latin)
    sp['area_m2'] = sp.px * 0.75 ** 2
    sp['kind'] = np.where(~sp.event, 'none', np.where(
        sp.flowering_probability >= sp.deciduous_probability, 'flowering', 'deciduous'))
    parts.append(_planet_long(sp, 'area', 'detections', sp.score_mean, sp.pred_frac >= 0.5))
    df = pd.concat(parts, ignore_index=True)
    df['latin'] = synonyms(df.latin.replace('', np.nan))
    df['season'] = season(df.date)
    return Scale('planet', 'PlanetScope detector', 'drone labels',
                 {'detections': 'called when detections scoring ≥ 0.05 cover ≥ 50% of the crown',
                  'box': 'called at a box-head score ≥ 0.5 for each mapped crown'},
                 'dates', 'box', 'detections',
                 {'area': 'held-out area\n(east)', 'dates': 'held-out\ndates'},
                 df[KEEP], one_class=True)


def select(sc, split=None, scoring=None):
    d = sc.df[(sc.df.split == (split or sc.main)) & (sc.df.scoring == (scoring or sc.scoring))]
    return d.assign(size_bin=pd.cut(d.area_m2, SIZE_BINS))


def enough(t):
    """Rows of a species table with enough positives, from enough crowns, to show."""
    return t[(t.positives >= MIN_POSITIVES) & (t.event_crowns >= MIN_CROWNS)]


def shared_species(scales):
    """Species with enough positives for an event type at every scale, one order for all.

    Ordered by leafless recall averaged over the scales; species without
    enough leafless crown-dates at any scale come last.
    """
    rec, sets = [], []
    for sc in scales:
        d = select(sc)
        d = d[(d.truth == 1) & (d.event_type != 'either')]
        g = d.groupby(['latin', 'event_type']).agg(
            positives=('called', 'size'), event_crowns=('tag', 'nunique'), recall=('called', 'mean'))
        g = enough(g).recall.unstack()
        sets.append(set(g.index))
        rec.append(g.leafless)
    order = pd.concat(rec, axis=1).mean(axis=1).reindex(sorted(set.intersection(*sets)))
    return list(order.sort_values(ascending=False, na_position='last').index)


# ------------------------------------------------------------------ panels

def species_label(latin, short=False):
    """Italic binomial; short keeps the genus and abbreviates the epithet."""
    words = latin.split()
    if short and len(words) > 1 and len(words[1]) > 5:
        return f'$\\it{{{words[0]}}}$ $\\it{{{words[1][:4]}}}$.'
    return ' '.join(f'$\\it{{{w}}}$' for w in words)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def save(fig, outdir, name):
    for ext in ('png', 'pdf'):
        fig.savefig(outdir / f'{name}.{ext}', dpi=300)
    plt.close(fig)
    click.echo(f'Wrote {outdir / name}.png/.pdf')


def footer(fig, sc, scoring, y=0.012):
    """The truth and the score cutoff, stated on every figure."""
    fig.text(0.5, y, f'{sc.title}, scored against {sc.truth}; {sc.rules[scoring]}',
             ha='center', va='bottom', fontsize=9, color='0.25')


def draw_curve(ax, d, kind, **kw):
    """Precision-recall or ROC curve. Crown-dates with a score of 0 cannot be ranked, so
    the curve stops at the last score above 0 (a ROC goes on as a dotted straight line)."""
    tp, fp, t = curve_points(d.truth.to_numpy(float), d.score.to_numpy(float))
    k = t > 0
    if kind == 'pr':
        r, p = tp / tp[-1], tp / (tp + fp)
        ax.plot(np.append(0, r[k]), np.append(p[k][:1], p[k]), **kw)
        return
    x, y = np.append(0, fp[k] / fp[-1]), np.append(0, tp[k] / tp[-1])
    ax.plot(x, y, **kw)
    if not k.all():
        ax.plot([x[-1], 1], [y[-1], 1], color=kw['color'], lw=0.8, ls=':', alpha=0.8)


def curve_axis(ax, kind, left, bottom=True):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style(ax)
    if bottom:
        ax.set_xlabel('recall' if kind == 'pr' else 'false alarm rate', fontsize=10)
    if left:
        ax.set_ylabel('precision' if kind == 'pr' else 'recall', fontsize=10)


def fig_curves(sc, outdir, table, sp_table, scoring, name):
    """Precision-recall (top) and ROC (bottom) by event type, thin species curves behind."""
    d = select(sc, scoring=scoring)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.6))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.135, top=0.955, wspace=0.17,
                        hspace=0.27)
    for j, t in enumerate(TYPES):
        e = d[d.event_type == t]
        m = table[table.event_type == t].iloc[0]
        q = enough(sp_table[sp_table.event_type == t])
        q = q.sort_values('ap', ascending=False)
        for i, kind in enumerate(('pr', 'roc')):
            ax = axes[i, j]
            for k, s in enumerate(q.group):
                end = {0: '--', len(q) - 1: ':'}.get(k) if t != 'either' else None
                draw_curve(ax, e[e.latin == s], kind, color=COLOR[t], ls=end or '-',
                           lw=1.3 if end else 0.6, alpha=0.95 if end else 0.3)
            draw_curve(ax, e, kind, color='k', lw=2.4)
            x, y = (m.recall, m.precision) if kind == 'pr' else (m.false_alarm, m.recall)
            ax.plot(x, y, 'o', color='k', mec='w', ms=8, zorder=6)
            curve_axis(ax, kind, j == 0)
            if kind == 'pr':
                ax.axhline(m.positive_rate, color='0.4', lw=1, ls=(0, (1, 2)))
                ax.set_title(f'{LABEL[t]} ({m.positives:,} of {m.n:,})', fontsize=10.5,
                             loc='left')
            else:
                ax.plot([0, 1], [0, 1], color='0.4', lw=1, ls=(0, (1, 2)))
            lab = 'AP' if kind == 'pr' else 'AUROC'
            col = lab.lower()
            h = [Line2D([], [], color='k', lw=2.4, label=f'all species, {lab} {m[col]:.2f}')]
            if len(q) > 1 and t != 'either':
                for k, ls in ((0, '--'), (-1, ':')):
                    h.append(Line2D([], [], color=COLOR[t], lw=1.3, ls=ls,
                                    label=f'{species_label(q.group.iloc[k], True)}, '
                                          f'{q[col].iloc[k]:.2f}'))
            h.append(Line2D([], [], color=COLOR[t], lw=0.6, alpha=0.6,
                            label=f'{len(q)} species'))
            ax.legend(handles=h, fontsize=7.5, framealpha=0.9, handlelength=1.8,
                      loc='lower right' if kind == 'roc' else
                      ('lower left' if t == 'leafless' else 'upper right'))
    h = [Line2D([], [], marker='o', color='k', mec='w', ls='', ms=8, label='the yes/no call'),
         Line2D([], [], color='0.4', lw=1, ls=(0, (1, 2)), label='chance')]
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 0.03), ncol=2, fontsize=9,
               frameon=False)
    footer(fig, sc, scoring)
    save(fig, outdir, name)


def fig_species(sc, outdir, table, order, scoring, name):
    """Recall and precision by species, bars with intervals."""
    pos = {s: i for i, s in enumerate(order[::-1])}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 1.7 + 0.31 * len(order)), sharey=True)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.215, right=0.985, bottom=1.15 / h, top=1 - 0.12 / h,
                        wspace=0.05)
    ok = enough(table[table.group.isin(order)])
    for ax, col in zip(axes, ('recall', 'precision')):
        for t, off in (('flowering', 0.19), ('leafless', -0.19)):
            e = ok[ok.event_type == t]
            y = e.group.map(pos).to_numpy() + off
            ax.barh(y, e[col], height=0.35, color=COLOR[t])
            ax.hlines(y, e[f'{col}_lo'], e[f'{col}_hi'], color='0.2', lw=0.9)
            if col == 'recall':
                if not sc.one_class:
                    ax.plot(e.false_alarm, y, 'k|', ms=7, mew=1.8)
                for yi, hi, v, n in zip(y, e.recall_hi, e.recall, e.positives):
                    ax.text(np.nanmax([hi, v]) + 0.012, yi, f'{n:,}', va='center', fontsize=7,
                            color='0.35')
            else:
                ax.plot(e.positive_rate, y, '|', color='k', ms=7, mew=1.3)
                for yi in y[e.precision.isna()]:
                    ax.text(0.01, yi, 'no calls', va='center', fontsize=7, color='0.35')
        if col == 'recall' and sc.one_class:  # one score, so one rate per species
            e = table[(table.event_type == 'either') & table.group.isin(order)]
            ax.plot(e.false_alarm, e.group.map(pos), 'k|', ms=14, mew=1.8)
        ax.set_xlim(0, 1.09)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel(col, fontsize=10)
        style(ax)
        ax.grid(False, axis='y')
    axes[0].set_yticks(range(len(order)), [species_label(s) for s in order[::-1]], fontsize=9)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    h_ = [Patch(color=COLOR[t], label=LABEL[t]) for t in ('flowering', 'leafless')]
    h_ += [Line2D([], [], color='0.2', lw=0.9, label='95% interval'),
           Line2D([], [], marker='|', color='k', ls='', ms=8, mew=1.8,
                  label='false alarm rate (left)'),
           Line2D([], [], marker='|', color='k', ls='', ms=8, mew=1.3,
                  label='share of positives (right)')]
    fig.legend(handles=h_, loc='lower center', bbox_to_anchor=(0.5, 0.27 / h), ncol=5,
               fontsize=9, frameon=False, handlelength=1.4, columnspacing=1.4)
    footer(fig, sc, scoring, 0.08 / h)
    save(fig, outdir, name)


# upper axis limits, the same for both scales; other measures run from 0 to 1
TOP = {'size_bin': {'false_alarm': 0.25, 'positive_rate': 0.30},
       'season': {'false_alarm': 0.10, 'positive_rate': 0.10},
       'split': {'false_alarm': 0.10, 'positive_rate': 0.85}}


def fig_measures(sc, outdir, table, by, groups, scoring, name):
    """The six measures by crown size (lines), season or validation split (points)."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.3), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.185 if by == 'size_bin' else 0.17,
                        top=0.95, wspace=0.2, hspace=0.16)
    table = table[table.positives >= MIN_POSITIVES]
    log = by == 'size_bin'
    for ax, (col, label) in zip(axes.ravel(), MEASURES):
        for j, t in enumerate(TYPES):
            if sc.one_class and col == 'false_alarm' and t != 'either':
                continue  # one score: every type has the false alarm rate of 'either'
            e = table[table.event_type == t].set_index('group').reindex(groups)
            if log:
                x = np.array([np.sqrt(b.left * b.right) for b in groups])
                ax.plot(x, e[col], 'o' + ('--' if t == 'either' else '-'), color=COLOR[t],
                        lw=1.2 if t == 'either' else 2, ms=3.5 if t == 'either' else 5)
                if t != 'either' or (sc.one_class and col == 'false_alarm'):
                    ax.fill_between(x, e[f'{col}_lo'], e[f'{col}_hi'], color=COLOR[t],
                                    alpha=0.15, lw=0)
            else:
                x = np.arange(len(groups)) + (j - 1) * 0.27
                ax.vlines(x, e[f'{col}_lo'], e[f'{col}_hi'], color=COLOR[t], lw=1.6)
                ax.plot(x, e[col], 'o', color=COLOR[t], ms=7)
                for xi, v, hi in zip(x, e[col], e[f'{col}_hi']):
                    if np.isfinite(v):  # above the interval and the marker
                        ax.annotate(f'{v:.3f}' if col in TOP[by] else f'{v:.2f}',
                                    (xi, max(v, hi)), xytext=(0, 5), fontsize=8,
                                    textcoords='offset points', ha='center', color='0.25')
        top = TOP[by].get(col)
        low = 0.5 if col == 'auroc' else 0
        ax.set_ylim(low, top or (1.03 if log else 1 + 0.1 * (1 - low)))
        if not top:
            ax.set_yticks(np.arange(low, 1.01, 0.1 if low else 0.2))
        ax.set_title(label, fontsize=10.5, loc='left')
        style(ax)
    for ax in axes[1]:
        if log:
            ax.set_xscale('log')
            ax.set_xlim(38, 1300)
            ax.set_xticks([50, 100, 200, 400, 800], ['50', '100', '200', '400', '800'])
            ax.minorticks_off()
            ax.set_xlabel('crown area (m²)', fontsize=10)
        else:
            ax.set_xlim(-0.5, len(groups) - 0.5)
            lab = sc.splits if by == 'split' else {'dry': 'dry season\n(Dec-Apr)',
                                                   'wet': 'wet season\n(May-Nov)'}
            ax.set_xticks(range(len(groups)), [lab[g] for g in groups], fontsize=9)
    h = [Line2D([], [], color=COLOR[t], marker='o', lw=2, label=LABEL[t]) for t in TYPES]
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 0.035), ncol=3, fontsize=9,
               frameon=False)
    footer(fig, sc, scoring)
    save(fig, outdir, name)


# ------------------------------------------------------------------ captions

def span(d):
    t = pd.to_datetime(d.date, format='%Y_%m_%d')
    return f'{t.min():%B %Y}-{t.max():%B %Y}'


INTERVAL = ('Intervals are 95%, from resampling crowns (Wilson intervals on the number of crowns '
            'where a rate is 0 or 1); errors shared by the crowns of one flight are not included.')


def captions(sc, T, order, scoring):
    """One caption per figure, numbers filled in from the tables."""
    drone = sc.name == 'drone'
    d = select(sc)
    main, sp, size, sea, split = (T[k] for k in ('all', 'latin', 'size_bin', 'season', 'split'))
    who = 'drone classifier (Phantom flights)' if drone else 'PlanetScope detector'
    data = ('hand labels added in June 2026 and never used for training' if drone else
            'drone labels on dates held out in six-fold cross-validation')
    if drone:
        rule = 'a crown-date is called when its mean probability is at least 0.5'
        size_note = ' Crowns of every size are included.'
        either = ' "Either" takes the larger of the two probabilities.'
        neg = ''
        limit = (' The labels come from the same years and the same plot as the training labels, '
                 'so this is not a test on held-out dates or crowns.')
    else:
        rule = ('a crown-date is called when at least half the crown lies under detections scoring '
                'at least 0.05' if scoring == 'detections' else
                'the detector is given the bounding box of each mapped crown, and a crown-date is '
                'called at a score of at least 0.5')
        neg = (' The detector has one class for all events, so flowering and leafless crown-dates '
               'are each tested against crown-dates with no event and share one false alarm rate.')
        size_note = (' Crown-dates are at least 90% inside the image window, entirely clear of cloud '
                     'and shadow, and at least 36 square meters.')
        limit = either = ''
    cov = span(d)
    count = lambda t, tab=main: tab[tab.event_type == t].iloc[0]
    n = ', '.join(f'{count(t).positives:,} of {count(t).n:,} {w}' for t, w in
                  (('flowering', 'crown-dates flowering'), ('leafless', 'leafless')))
    six = ('recall, precision, false alarm rate (share of crown-dates without the event that are '
           'called), average precision, area under the ROC curve, and the share of crown-dates '
           'in the event, which average precision and precision depend on')
    series = ('flowering (red), leafless (brown), and either event (gray)')
    out = {}
    c = T['curves_all']
    ns = {t: int((enough(T['curves_latin']).event_type == t).sum()) for t in TYPES}
    crule = rule if drone else ('each crown-date is scored by giving the detector the bounding box '
                                'of the mapped crown')
    out['curves'] = (
        f'Precision against recall (top) and recall against false alarm rate (bottom) of the {who} '
        f'for flowering (left), leafless (center), and either event (right), scored per crown-date '
        f'against {data}, {cov}; {crule}. Black lines pool all species, and dots mark a score of '
        f'0.5; thin lines are species with at least {MIN_POSITIVES} positive crown-dates '
        f'on at least {MIN_CROWNS} crowns '
        f'({ns["flowering"]} for flowering, {ns["leafless"]} for leafless, {ns["either"]} for '
        f'either), with the highest (dashed) and lowest (dotted) average precision (AP) named. '
        f'Positives are {count("flowering", c).positives:,} of {count("flowering", c).n:,} '
        f'crown-dates for flowering and {count("leafless", c).positives:,} of '
        f'{count("leafless", c).n:,} for leafless. Gray dotted lines are chance: the share of '
        f'positives (top) and the diagonal (bottom).{either}{neg}{size_note}{limit}')
    fa = 'one for each event type' if drone else 'one per species'
    out['by_species'] = (
        f'Recall (left) and precision (right) of the {who} by species for flowering (red) and '
        f'leafless (brown) crown-dates, scored against {data}, {cov}; {rule}. Numbers are positive '
        f'crown-dates, thick ticks on the left the false alarm rate ({fa}), and thin ticks on the '
        f'right the share of positives, which is the precision of random guessing. The '
        f'{len(order)} species are those with at least {MIN_POSITIVES} positive crown-dates on at '
        f'least {MIN_CROWNS} crowns for an event type at both the drone and the PlanetScope scale, in the same order in both '
        f'figures (mean leafless recall of the two); an event type with fewer is left out. '
        f'{INTERVAL}{neg}{size_note}{limit}')
    out['by_size'] = (
        f'Performance of the {who} by crown area for {series}, scored per crown-date against '
        f'{data}, {cov}; {rule}. Panels show {six}. Bins are 36-50, 50-100, 100-200, 200-400, '
        f'400-800, and 800-1,600 square meters, plotted at their geometric centers; bins with '
        f'fewer than {MIN_POSITIVES} positive crown-dates are left out. Shading shows intervals '
        f'for flowering and leafless. {INTERVAL}{either}{neg}{limit}')
    sn = '; '.join(f'{w} season: ' + ', '.join(
        f'{int(sea[(sea.group == g) & (sea.event_type == t)].positives.iloc[0]):,} {LABEL[t]}'
        for t in ('flowering', 'leafless')) for g, w in (('dry', 'dry'), ('wet', 'wet')))
    out['by_season'] = (
        f'Performance of the {who} in the dry season (December-April) and wet season '
        f'(May-November, by drone flight date) for {series}, scored per crown-date against '
        f'{data}, {cov}; {rule}. Panels show {six}. Numbers of positive crown-dates are, for the {sn}. '
        f'{INTERVAL}{either}{neg}{size_note}{limit}')
    a = split[split.group == 'area'].set_index('event_type')
    asel = select(sc, 'area')
    if drone:
        both = (f'the eastern fifth of the original labels, held out of training by area '
                f'({int(a.positives["flowering"])} flowering of {int(a.n["flowering"])} crown-dates and '
                f'{int(a.positives["leafless"])} leafless of {int(a.n["leafless"])}, {span(asel)}), '
                f'and the labels added in June 2026 ({n}, {cov}), which were not used for training '
                f'but come from the same years and plot. The original labels are far richer '
                f'in events, so precision and average precision cannot be compared between the two '
                f'sets. No set of labels on held-out dates exists yet for the drone classifier')
    else:
        both = (f'the east of the plot, held out by area but on dates also used in training ({int(a.positives["flowering"]):,} '
                f'flowering and {int(a.positives["leafless"]):,} leafless of {int(a.n["either"]):,} '
                f'crown-dates, {span(asel)}), and dates held out in six-fold cross-validation ({n}, '
                f'{cov}). The two use different training chips, so the difference is not due to '
                f'the split alone')
    out['by_split'] = (
        f'Performance of the {who} by validation split for {series}, scored per crown-date against '
        f'{sc.truth}; {rule}. Splits are {both}. Panels show {six}. {INTERVAL}{either}{neg}{size_note}')
    return out


# ------------------------------------------------------------------ commands

def tables(sc, scoring, n_boot):
    """The measures behind every figure, for one scoring."""
    d = select(sc, scoring=scoring)
    s = sc.df[sc.df.scoring == scoring]
    return {'all': grouped(d.assign(all='all'), 'all', n_boot),
            'latin': grouped(d, 'latin', n_boot), 'size_bin': grouped(d, 'size_bin', n_boot),
            'season': grouped(d, 'season', n_boot), 'split': grouped(s, 'split', n_boot)}


def draw(sc, outdir, order, n_boot):
    mat = outdir / 'materials'
    mat.mkdir(parents=True, exist_ok=True)
    T = {s: tables(sc, s, n_boot) for s in dict.fromkeys([sc.scoring, sc.curve_scoring])}
    pd.concat([t.assign(scoring=s) for s, ts in T.items() for t in ts.values()]).to_csv(
        mat / f'{sc.name}_eval_metrics.csv', index=False)
    sc.df.to_csv(mat / f'{sc.name}_crown_dates.csv.gz', index=False)
    curve = T[sc.curve_scoring]
    fig_curves(sc, outdir, curve['all'], curve['latin'], sc.curve_scoring,
               f'{sc.name}_eval_curves')
    text = []
    for s, t in T.items():
        tail = '' if s == sc.scoring else f'_{s}'
        bins = [pd.Interval(a, b) for a, b in zip(SIZE_BINS[:-1], SIZE_BINS[1:])]
        fig_species(sc, outdir, t['latin'], order, s, f'{sc.name}_eval_by_species{tail}')
        fig_measures(sc, outdir, t['size_bin'], 'size_bin', bins, s,
                     f'{sc.name}_eval_by_size{tail}')
        fig_measures(sc, outdir, t['season'], 'season', ['dry', 'wet'], s,
                     f'{sc.name}_eval_by_season{tail}')
        if not tail:
            fig_measures(sc, outdir, t['split'], 'split', list(sc.splits), s,
                         f'{sc.name}_eval_by_split')
        cap = captions(sc, {**t, 'split': T[sc.scoring]['split'], 'curves_all': curve['all'],
                            'curves_latin': curve['latin']}, order, s)
        text += [f'**{sc.name}_eval_{k}{tail}**\n\n{v}\n' for k, v in cap.items()
                 if not (tail and k in ('curves', 'by_split'))]
    (outdir / f'captions_{sc.name}.md').write_text('\n'.join(text))
    show = ['group', 'event_type', 'n', 'positives', 'crowns'] + [m for m, _ in MEASURES]
    for s, t in T.items():
        for k in ('split', 'season', 'size_bin'):
            click.echo(f'\n{sc.name}, {s}, by {k}')
            click.echo(t[k][show].round(3).to_string(index=False))


OPTIONS = [
    click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), required=True),
    click.option('--labels', type=click.Path(exists=True, path_type=Path), default=DRONE_LABELS,
                 show_default=True, help='gt_vs_ml_joined.csv of compare_classifications_to_gt.py'),
    click.option('--nc4', type=click.Path(exists=True, path_type=Path), default=DRONE_NC4,
                 show_default=True, help='Phantom crown classifications.'),
    click.option('--mavic-nc4', type=click.Path(exists=True, path_type=Path), default=MAVIC_NC4,
                 show_default=True, help='Mavic crown classifications (types Planet events).'),
    click.option('--planet-materials', type=click.Path(exists=True, path_type=Path),
                 default=PLANET_MATERIALS, show_default=True,
                 help='Folder with temporal_eval_crowns_species.pkl, spatial_eval_crowns.csv and '
                      'pr_sweep/crowns.csv.gz.'),
    click.option('--n-boot', default=1000, show_default=True)]


def with_options(f):
    for o in reversed(OPTIONS):
        f = o(f)
    return f


@click.group()
def cli():
    pass


def _run(which, outdir, labels, nc4, mavic_nc4, planet_materials, n_boot):
    # both tables are read either way: the species shown and their order are shared
    scales = {'drone': drone_table(labels, nc4),
              'planet': planet_table(planet_materials, (nc4, mavic_nc4))}
    draw(scales[which], outdir, shared_species(scales.values()), n_boot)


@cli.command()
@with_options
def drone(**kw):
    """Draw the drone set."""
    _run('drone', **kw)


@cli.command()
@with_options
def planet(**kw):
    """Draw the PlanetScope set."""
    _run('planet', **kw)


@cli.command()
@click.option('--outdir', type=click.Path(exists=True, path_type=Path), required=True)
@click.option('--drone-old', type=click.Path(exists=True, path_type=Path),
              default=FIGS / '20261223_paper/materials', show_default=True)
@click.option('--planet-old', type=click.Path(exists=True, path_type=Path),
              default=PLANET_MATERIALS, show_default=True)
@click.option('--planet-size', type=click.Path(exists=True, path_type=Path),
              default=PLANET_MATERIALS.parent / 'fits/materials/planet_eval_crown_size.csv',
              show_default=True)
@click.option('--tol', default=1e-6, show_default=True)
def check(outdir, drone_old, planet_old, planet_size, tol):
    """Compare the measures with the tables of the older figure scripts.

    Known differences, on the December 2026 tables: planet_eval_crown_size puts
    a crown on a bin edge in the upper bin (here the lower, as in the species
    figures) and ranks crowns by the highest detection score on the crown (here
    the mean, as in temporal_eval); crowns with no species name are not a species.
    """
    mat = outdir / 'materials'
    new = pd.concat([pd.read_csv(mat / f'{s}_eval_metrics.csv').assign(scale=s)
                     for s in ('drone', 'planet')])
    new = new.set_index(['scale', 'scoring', 'by', 'group', 'event_type']).sort_index()
    rows = []

    def add(source, key, **values):
        for m, old in values.items():
            old = np.nan if old is None else float(old)
            v = float(new.loc[key, m]) if key in new.index else np.nan
            rows.append(dict(source=source, scale=key[0], scoring=key[1], by=key[2], group=key[3],
                             event_type=key[4], measure=m, old=old, new=v,
                             same=bool(np.isclose(v, old, atol=tol, equal_nan=True))))

    T = {'flowering': 'flowering', 'deciduous': 'leafless'}
    cols = ['n', 'positives', 'tp', 'calls', 'recall', 'precision', 'false_alarm', 'ap', 'auroc']
    for f, by in (('drone_eval_by_species', 'latin'), ('drone_eval_by_size', 'size_bin')):
        for r in pd.read_csv(drone_old / f'{f}.csv').itertuples():
            add(f, ('drone', 'classifier', by, r.group, T[r.kind]),
                **{c: getattr(r, c) for c in cols})
    counts = json.loads((drone_old / 'drone_classifier_counts.json').read_text())['metrics']
    for k, v in counts.items():
        kind, name = k.split(' | ')
        add('drone_classifier_pr/roc', ('drone', 'classifier', 'split',
                                        'area' if 'test' in name else 'new', T[kind]),
            **{c: v[c] for c in ('n', 'positives', 'ap', 'auroc', 'precision', 'recall')})

    det = lambda by, g, t: ('planet', 'detections', by, g, t)
    j = json.loads((planet_old / 'planet_species_detection.json').read_text())
    for r in j['by_kind']:
        add('planet_species_detection', det('split', 'dates', T[r['kind']]),
            positives=r['dates'], recall=r['detected'])
    for r in j['by_kind_season']:
        add('planet_species_detection', det('season', 'wet' if r['wet'] else 'dry', T[r['kind']]),
            positives=r['size'], recall=r['mean'])
    add('planet_species_detection', det('split', 'dates', 'either'),
        false_alarm=j['false_alarm'], precision=j['precision'])
    for r in j['species']:
        for kind, t in T.items():
            if r[f'{kind}_dates']:
                add('planet_species_detection', det('latin', r['latin'], t),
                    positives=r[f'{kind}_dates'], recall=r[f'{kind}_det'],
                    false_alarm=r['false_alarm'])
    for f, g in (('temporal_eval', 'dates'), ('spatial_eval', 'area')):
        j = json.loads((planet_old / f'{f}.json').read_text())
        add(f, det('split', g, 'either'), n=j['n_crowns'], positives=j['n_crown_events'],
            ap=j['crown_ap'], auroc=j['crown_auroc'])
    j = json.loads((planet_old / 'pr_sweep/pr_sweep.json').read_text())
    add('planet_pr_sweep', ('planet', 'box', 'split', 'dates', 'either'), n=j['n_crowns'],
        positives=j['n_events'], ap=j['crown_ap_box'], auroc=j['crown_auroc_box'])
    z = pd.read_csv(planet_size)
    for r in z[z.source == 'temporal'].itertuples():
        g = f'({int(r.lo)}, {int(r.hi)}]'
        add('planet_eval_crown_size', det('size_bin', g, 'either'), n=r.n,
            false_alarm=r.false_alarm, precision=r.precision, ap=r.ap, auroc=r.auroc)
        for kind, t in T.items():
            if np.isfinite(getattr(r, f'recall_{kind}')):
                add('planet_eval_crown_size', det('size_bin', g, t),
                    positives=getattr(r, f'n_{kind}'), recall=getattr(r, f'recall_{kind}'))
    out = pd.DataFrame(rows)
    out.to_csv(mat / 'check_against_older_figures.csv', index=False)
    click.echo(out.groupby('source', sort=False).same.agg(['size', 'sum']).rename(
        columns={'size': 'compared', 'sum': 'same'}).to_string())
    click.echo(out[~out.same].drop(columns='same').round(4).to_string(index=False))


if __name__ == '__main__':
    cli()
