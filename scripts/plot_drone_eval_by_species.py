#!/usr/bin/env python
"""Drone classifier performance by species and by crown size.

Companion of plot_planet_event_observability.py species-eval, with the same
colors, crown-size bins and measures, so the drone and PlanetScope figures can
be read side by side. The labels are the held-out June 2026 set
(gt_vs_ml_joined.csv, segmentation good) used in plot_drone_classifier_eval.py.
A crown is called flowering or leafless when its probability is >= 0.5.

drone_species_detection.{png,pdf}  recall per species with 95% Wilson
                                   intervals, and false alarm rate; recall,
                                   precision and false alarms by crown size
drone_species_pr.{png,pdf}         precision-recall per species (thin) behind
                                   the curve of all species (thick)

Typical usage:
    python scripts/plot_drone_eval_by_species.py --outdir $OUT
"""
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

import sys
from pathlib import Path

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_ocm_observability as po  # noqa: E402
from plot_planet_event_observability import KINDS, SYNONYMS  # noqa: E402

THRESHOLD = 0.5
BINS = [36, 50, 100, 200, 400, 800, 1600]  # as species-eval
SCORE = {'flowering': 'flowering_probability', 'deciduous': 'deciduous_probability'}


def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return mid - half, mid + half


def load(path):
    d = pd.read_csv(path)
    d = d[d.segmentation == 'good'].copy()
    fl = d.isFlowering.fillna('no')
    d['flowering'] = np.where(fl == 'yes', 1, np.where(fl == 'maybe', np.nan, 0))
    d['deciduous'] = (d.leafing < 50).astype(float)
    d['latin'] = d.latin.replace(SYNONYMS)
    return d


def measures(y, s):
    call = s >= THRESHOLD
    tp = int((call & (y == 1)).sum())
    n = int((y == 1).sum())
    both = 0 < n < len(y)
    return dict(n=len(y), positives=n, tp=tp, calls=int(call.sum()),
                recall=tp / n if n else np.nan,
                precision=tp / call.sum() if call.any() else np.nan,
                false_alarm=(call & (y == 0)).sum() / max((y == 0).sum(), 1),
                positive_rate=n / len(y),
                ap=average_precision_score(y, s) if both else np.nan,
                auroc=roc_auc_score(y, s) if both else np.nan)


def table(d, by):
    rows = []
    for kind, col in SCORE.items():
        e = d.dropna(subset=[kind, col, by])
        for key, g in e.groupby(by, observed=True):
            rows.append(dict(kind=kind, group=key, crowns=g.tag.nunique(),
                             event_crowns=g.tag[g[kind] == 1].nunique(),
                             **measures(g[kind].values.astype(int), g[col].values)))
    return pd.DataFrame(rows)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=9)


def save(fig, outdir, name):
    for ext in ('png', 'pdf'):
        fig.savefig(outdir / f'{name}.{ext}', dpi=300)
    plt.close(fig)
    click.echo(f'Wrote {outdir / name}.png/.pdf')


@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option('--labels', type=click.Path(exists=True, path_type=Path),
              default=po.DEFAULT_OUT / 'materials/drone_eval_heldout/gt_vs_ml_joined.csv',
              show_default=True)
@click.option('--min-positives', default=10, show_default=True,
              help='Positive crown-dates needed to show an event type for a species.')
@click.option('--max-species', default=18, show_default=True)
def main(outdir, labels, min_positives, max_species):
    d = load(labels)
    d['bin'] = pd.cut(d.crown_area, BINS)
    sp, size = table(d, 'latin'), table(d, 'bin')
    sp.sort_values(['kind', 'positives'], ascending=[True, False]).to_csv(
        outdir / 'materials/drone_eval_by_species.csv', index=False)
    size.to_csv(outdir / 'materials/drone_eval_by_size.csv', index=False)
    ok = sp[sp.positives >= min_positives]

    # ---- recall by species, measures by crown size ----
    total = ok.groupby('group').positives.sum().nlargest(max_species)
    dec = ok[ok.kind == 'deciduous'].set_index('group').recall
    order = sorted(total.index, key=lambda s: dec.get(s, -1))
    fig = plt.figure(figsize=(12.5, 6))
    ax = fig.add_axes([0.2, 0.12, 0.36, 0.84])
    for kind, color, label in KINDS:
        off = 0.17 if kind == 'flowering' else -0.17
        e = ok[(ok.kind == kind) & ok.group.isin(order)]
        y = np.array([order.index(s) for s in e.group]) + off
        lo, hi = wilson(e.tp.values, e.positives.values)
        ax.barh(y, e.recall, height=0.32, color=color, label=f'{label} crown-dates')
        ax.hlines(y, lo, hi, color='0.25', lw=0.9)
        for yi, h, r in zip(y, hi, e.itertuples()):
            ax.text(max(h, r.recall) + 0.012, yi, f'{r.positives:,}', va='center', fontsize=7,
                    color='0.35')
        ax.plot(e.false_alarm, y, 'k|', ms=7, mew=1.8,
                label='false alarm rate' if kind == 'flowering' else None)
    ax.set_yticks(range(len(order)), [po.italic(s) for s in order], fontsize=9)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel('recall (share of labeled events called)', fontsize=10)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.4, -0.075), ncol=3, fontsize=8.5,
              frameon=False, handlelength=1.4, columnspacing=1.0)
    style(ax)
    ax.grid(False, axis='y')
    for i, (col, name) in enumerate((('recall', 'recall'), ('precision', 'precision'),
                                     ('false_alarm', 'false alarm rate'))):
        a = fig.add_axes([0.66, 0.70 - 0.29 * i, 0.32, 0.25])
        for kind, color, label in KINDS:
            e = size[(size.kind == kind) & (size.positives >= min_positives)]
            mid = [np.sqrt(b.left * b.right) for b in e.group]
            a.plot(mid, e[col], 'o-', color=color, lw=2, ms=5, label=label)
            if i == 0:
                for x, v, n in zip(mid, e[col], e.positives):
                    a.annotate(f'{n:,}', (x, v), xytext=(0, 6), textcoords='offset points',
                               ha='center', fontsize=7, color='0.35')
        a.set_xscale('log')
        a.set_xlim(38, 1450)
        a.set_xticks([50, 100, 200, 400, 800], ['50', '100', '200', '400', '800'])
        a.minorticks_off()
        a.set_ylabel(name, fontsize=9.5)
        a.set_ylim(0, 1.08 if col != 'false_alarm' else 0.05)
        style(a)
        if i == 0:
            a.legend(fontsize=8, frameon=False, loc='lower right', ncol=2)
        if i < 2:
            a.set_xticklabels([])
        else:
            a.set_xlabel('crown area (m²)', fontsize=9.5)
    save(fig, outdir, 'drone_species_detection')

    # ---- precision-recall per species ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.12, top=0.92, wspace=0.06)
    for ax, (kind, color, label) in zip(axes, KINDS):
        col = SCORE[kind]
        e = d.dropna(subset=[kind, col])
        t = ok[ok.kind == kind].sort_values('ap', ascending=False)
        for s in t.group:
            g = e[e.latin == s]
            p, r, _ = precision_recall_curve(g[kind], g[col])
            ends = s in (t.group.iloc[0], t.group.iloc[-1])
            ax.plot(r, p, color=color, lw=1.4 if ends else 0.7, alpha=0.9 if ends else 0.35,
                    ls={t.group.iloc[0]: '--', t.group.iloc[-1]: ':'}.get(s, '-'),
                    drawstyle='steps-post',
                    label=f'{po.italic(s)} (AP {t[t.group == s].ap.iloc[0]:.2f})' if ends
                    else None)
        a = measures(e[kind].values.astype(int), e[col].values)
        p, r, _ = precision_recall_curve(e[kind], e[col])
        ax.plot(r, p, color='k', lw=2.4, drawstyle='steps-post',
                label=f'all species (AP {a["ap"]:.2f})')
        ax.plot(a['recall'], a['precision'], 'o', color='k', ms=7, zorder=5)
        ax.set_title(f'{label} ({len(t)} species with at least {min_positives} events)',
                     fontsize=10.5, loc='left')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel('recall', fontsize=10)
        style(ax)
        ax.legend(fontsize=8, loc='upper right' if kind == 'flowering' else 'lower left',
                  framealpha=0.9)
    axes[0].set_ylabel('precision', fontsize=10)
    save(fig, outdir, 'drone_species_pr')
    click.echo(ok.sort_values(['kind', 'ap'], ascending=False).round(3).to_string())
    click.echo(size.round(3).to_string())


if __name__ == '__main__':
    main()
