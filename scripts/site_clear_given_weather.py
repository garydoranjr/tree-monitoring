#!/usr/bin/env python
"""Clear share of Planet scenes at each observability site given the CERES weather of the hour.

Asks whether a site is less clear than others under the same weather, scene by scene, rather than
on average. Each masked scene (site_cloud_patches.py) is matched to the CERES SYN1deg hour that holds
it (fetch_ceres.py), whose clearness index is surface over top-of-atmosphere sunlight. NSRDB would be
finer, but over Australia and Asia it ends in 2020, before the test scenes. Prints, for one site
against the pooled others in bins of clearness index, the share of 9 m blocks seen and the share of
scenes more than 95% obscured; then for every site the measured clear share against the share the
other sites have at the same clearness.

    python scripts/site_clear_given_weather.py --site robson_creek \\
        --patches /scratch/tree-monitoring/observability_sites/cloud_patches.csv \\
        --ceres /scratch/tree-monitoring/observability_sites/ceres
"""
from pathlib import Path

import click
import pandas as pd

KT_BINS = [0, .3, .45, .55, .65, .75, 1.2]
OVERCAST = 0.95


def scenes(patches, ceres):
    d = pd.read_csv(patches)
    d = d[d.valid > 0.5].copy()
    d['time'] = pd.to_datetime(d.scene.str[:15], format='%Y%m%d_%H%M%S').dt.floor('h')
    out = []
    for site, g in d.groupby('site'):
        c = pd.read_csv(ceres / f'{site}.csv', index_col='time', parse_dates=True)
        c['kt'] = c.sw / c.toa
        out.append(g.join(c[['kt']], on='time'))
    d = pd.concat(out).dropna(subset=['kt'])
    d['overcast'] = d.obscured > OVERCAST
    d['bin'] = pd.cut(d.kt, KT_BINS)
    return d


def expected(d, site):
    """Mean clear share the other sites have at this site's clearness, scene by scene."""
    others = d[d.site != site].groupby('bin', observed=True).block.mean()
    return d[d.site == site].bin.map(others).astype(float).mean()


@click.command()
@click.option('--site', default='robson_creek', show_default=True)
@click.option('--patches', type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option('--ceres', type=click.Path(file_okay=False, path_type=Path), required=True)
def main(site, patches, ceres):
    pd.set_option('display.width', 200)
    d = scenes(patches, ceres)
    agg = dict(n=('block', 'size'), seen=('block', 'mean'), overcast=('overcast', 'mean'))
    one = d[d.site == site].groupby('bin', observed=True).agg(**agg)
    rest = d[d.site != site].groupby('bin', observed=True).agg(**agg)
    click.echo(pd.concat({site: one, 'other sites': rest}, axis=1).round(2).to_string())
    s = d.groupby('site').agg(n=('block', 'size'), kt=('kt', 'mean'), measured=('block', 'mean'),
                              overcast=('overcast', 'mean'))
    s['expected'] = [expected(d, x) for x in s.index]
    s['gap'] = s.measured - s.expected
    click.echo(s.sort_values('gap').round(3).to_string())


if __name__ == '__main__':
    main()
