#!/usr/bin/env python
"""Table of drone-PlanetScope correlations by species, from held-out dates.

Each cell is the Pearson correlation over dates between the share of a species'
crowns the PlanetScope detector flags and the share the drone labels as
flowering, leafless, or in either event. The numbers are the held-out ones of
plot_planet_drone_timing.py (materials/timing_held_out_species.csv: every date
scored by a model that did not train on it), not the full-record ones of
individual_phenology.py. Columns need at least 20 crown-dates of the event.

A second figure shows the scatter plot and series behind three cells.

Typical usage:
    python scripts/plot_species_correlation_table.py --outdir $OUT
"""
from pathlib import Path

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import plot_planet_drone_timing as pt  # noqa: E402
from plot_ocm_observability import italic  # noqa: E402

dp = pt.dp
COLS = (('r_event', 'n_events', 'Either'), ('r_decid', 'n_decid', 'Leafless'),
        ('r_flower', 'n_flower', 'Flowering'))
EXAMPLES = (('Dipteryx oleifera', 'decid', 'leafless'),
            ('Jacaranda copaia', 'flower', 'flowering'),
            ('Handroanthus guayacan', 'flower', 'flowering'))


def draw_table(sp, outdir):
    sp = sp.sort_values('r_event', ascending=False).reset_index(drop=True)
    half = int(np.ceil(len(sp) / 2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.235 * half + 1.0))
    fig.subplots_adjust(left=0.2, right=0.93, top=0.91, bottom=0.02, wspace=1.0)
    for ax, part in zip(axes, (sp[:half], sp[half:])):
        v = part[[c[0] for c in COLS]].values
        im = ax.imshow(v, cmap='RdBu', vmin=-1, vmax=1, aspect='auto')
        for i, r in enumerate(part.itertuples()):
            for j, (c, n, _) in enumerate(COLS):
                x = getattr(r, c)
                if np.isnan(x):
                    ax.text(j, i, f'–  ({getattr(r, n)})', ha='center', va='center', fontsize=7,
                            color='0.55')
                else:
                    ax.text(j, i, f'{round(x, 2) + 0:.2f}  ({getattr(r, n)})', ha='center', va='center',
                            fontsize=7.5, color='white' if abs(x) > 0.65 else 'black')
        ax.set_yticks(range(len(part)), [italic(s) for s in part.species], fontsize=8)
        ax.set_xticks(range(3), [c[2] for c in COLS], fontsize=9)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_ylim(half - 0.5, -0.5)
        ax.set_facecolor('white')
        ax.spines[:].set_visible(False)
    cax = fig.add_axes([0.945, 0.3, 0.012, 0.4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('correlation (r)', fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    dp.save(fig, outdir, 'species_correlation_table')


def draw_examples(a, sp, outdir):
    fig, axes = plt.subplots(len(EXAMPLES), 2, figsize=(10, 7), constrained_layout=True,
                             gridspec_kw={'width_ratios': [1, 2.6]})
    for (S, T), (name, col, label) in zip(axes, EXAMPLES):
        q = pt.dated_shares(a[a.latin == name], pt.MIN_CROWNS)
        color = dp.C_DECID if col == 'decid' else dp.C_FLOWER
        S.scatter(100 * q[col], 100 * q.planet, s=16, color=color, alpha=0.7, lw=0)
        S.set(xlim=(-4, 104), ylim=(-4, 104), xlabel=f'drone: crowns {label} (%)',
              ylabel='PlanetScope:\ncrowns flagged (%)')
        S.plot([0, 100], [0, 100], color='0.75', lw=0.8, zorder=0)
        T.plot(q.index, 100 * q[col], 'o-', color=color, ms=3.5, lw=0.9, label=f'drone, {label}')
        T.plot(q.index, 100 * q.planet, 's-', color=dp.C_PLANET, ms=3.5, lw=0.9,
               label='PlanetScope, any event')
        T.set_ylim(-4, 104)
        T.set_ylabel('crowns (%)')
        r = sp.set_index('species').loc[name, f'r_{col}']
        S.set_title(f'{italic(name)}, {label} (r = {r:.2f})', loc='left', fontsize=9.5)
        T.legend(frameon=False, fontsize=8, ncol=2, loc='lower right', bbox_to_anchor=(1, 1),
                 borderaxespad=0)
        for x in (S, T):
            dp.style(x)
            x.tick_params(labelsize=8)
    dp.save(fig, outdir, 'species_correlation_examples')


@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option('--cv-materials', type=click.Path(exists=True, path_type=Path), default=dp.PRES,
              show_default=True, help='Folder with the temporal evaluation crown tables.')
def main(outdir, cv_materials):
    a = pt.load_cv(cv_materials)
    sp = pt.species_table(a)
    sp.to_csv(outdir / 'materials/species_correlation_table.csv', index=False)
    draw_table(sp, outdir)
    draw_examples(a, sp, outdir)
    click.echo(f'{len(sp)} species; ' + '; '.join(
        f'{lab}: n {sp[c].notna().sum()}, median {sp[c].median():.2f}' for c, _, lab in COLS))


if __name__ == '__main__':
    main()
