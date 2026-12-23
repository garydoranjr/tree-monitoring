#!/usr/bin/env python
"""List every PlanetScope scene in Planet's catalog over the observability sites.

Unlike config/planet_search.yml, which selects scenes to download, this search has no filter on
publishing stage, quality, instrument, assets or cloud. Scenes left out there are mostly cloudy, so
the downloaded archive understates how often the satellites pass. Only metadata is requested;
nothing is ordered.

For each site of config/observability_sites.yml, OUTDIR/<site>.csv gets one row per scene that
touches the site's box: id, time of acquisition (UTC), satellite, instrument, publishing stage,
quality category, cloud_cover (Planet's estimate), whether a 4-band orthorectified product exists,
whether the footprint contains the box center, the share of the box covered, and the footprint (WKT).

Until about mid-2023 Planet left many cloudy scenes out of the catalog altogether, so pass rates
should come from later years (see docs/observability_model.md).

Needs PL_API_KEY in the environment and shapely (the `flower` conda environment).

    python scripts/planet_catalog.py --start 2016-07-01 --end 2026-12-01
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click
import numpy as np
import pandas as pd
import requests
import yaml
from shapely.geometry import Point, box, mapping, shape

REPO = Path(__file__).resolve().parent.parent
SITES_YML = REPO / 'config/observability_sites.yml'
DEFAULT_OUT = Path('/Volumes/Earth03/flower/observability_model/catalog')
URL = 'https://api.planet.com/data/v1/quick-search?_page_size=250&_sort=acquired asc'
KM_PER_DEG = 111.32


def site_box(cfg, site):
    """The site's square box in longitude and latitude."""
    lon, lat = cfg['sites'][site]['center']
    dy = cfg['box_km'] / 2 / KM_PER_DEG
    dx = dy / np.cos(np.radians(lat))
    return box(lon - dx, lat - dy, lon + dx, lat + dy)


def request(method, url, **kw):
    for attempt in range(7):
        r = requests.request(method, url, auth=(os.environ['PL_API_KEY'], ''), timeout=60, **kw)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise click.ClickException('Planet API: retries exhausted')


def search(geom, start, end):
    """All PSScene items touching geom, acquired in [start, end)."""
    rng = {'gte': f'{start:%Y-%m-%dT00:00:00Z}', 'lt': f'{end:%Y-%m-%dT00:00:00Z}'}
    body = {'item_types': ['PSScene'], 'filter': {'type': 'AndFilter', 'config': [
        {'type': 'GeometryFilter', 'field_name': 'geometry', 'config': mapping(geom)},
        {'type': 'DateRangeFilter', 'field_name': 'acquired', 'config': rng}]}}
    page, items = request('POST', URL, json=body), []
    while page['features']:
        items += page['features']
        if not page['_links'].get('_next'):
            break
        page = request('GET', page['_links']['_next'])
    return items


def table(items, geom):
    center, rows = geom.centroid, []
    for i in items:
        p, foot = i['properties'], shape(i['geometry'])
        rows.append({
            'scene': i['id'], 'acquired': p['acquired'], 'satellite': p['satellite_id'],
            'instrument': p['instrument'], 'publishing_stage': p['publishing_stage'],
            'quality_category': p['quality_category'], 'cloud_cover': p['cloud_cover'],
            'has_ortho_4b': 'ortho_analytic_4b' in i.get('assets', []),
            'covers_center': foot.contains(Point(center)),
            'box_share': round(foot.intersection(geom).area / geom.area, 4),
            'footprint': foot.wkt})
    return pd.DataFrame(rows).drop_duplicates('scene').sort_values('acquired')


@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path),
              default=DEFAULT_OUT, show_default=True)
@click.option('--site', 'only', multiple=True, help='Site key; repeatable. Default: all.')
@click.option('--start', type=click.DateTime(['%Y-%m-%d']), default='2016-07-01', show_default=True)
@click.option('--end', type=click.DateTime(['%Y-%m-%d']), required=True, help='First day left out.')
def main(outdir, only, start, end):
    cfg = yaml.safe_load(SITES_YML.read_text())
    outdir.mkdir(parents=True, exist_ok=True)
    edges = [start, *(d for d in pd.date_range(start, end, freq='YS') if start < d < end), end]
    jobs = [(s, a, b) for s in (only or cfg['sites']) for a, b in zip(edges[:-1], edges[1:])]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda j: search(site_box(cfg, j[0]), j[1], j[2]), jobs))
    for s in dict.fromkeys(j[0] for j in jobs):
        d = table([i for j, g in zip(jobs, got) if j[0] == s for i in g], site_box(cfg, s))
        d.to_csv(outdir / f'{s}.csv', index=False)
        click.echo(f'{s}: {len(d):,} scenes, {d.covers_center.sum():,} over the box center')


if __name__ == '__main__':
    main()
