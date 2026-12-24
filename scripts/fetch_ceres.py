#!/usr/bin/env python
"""Fetch hourly CERES cloud amount and sunlight over the observability sites.

CERES SYN1deg (about 110 km) through NASA's POWER API, which needs no key. It covers the whole
globe from 2001, so it can stand in where the finer NSRDB has no data. OUTDIR/<site>.csv has one
row per hour from 08:00 to 12:00 UTC-based local standard time: time (UTC, start of the hour),
cloud_amount (%), sw (W/m2 at the surface), sw_clear (the same without cloud) and toa.

    python scripts/fetch_ceres.py --start 2005 --end 2025
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click
import pandas as pd
import requests
import yaml

REPO = Path(__file__).resolve().parent.parent
SITES_YML = REPO / 'config/observability_sites.yml'
DEFAULT_OUT = Path('/Volumes/Earth03/flower/observability_model/ceres')
URL = 'https://power.larc.nasa.gov/api/temporal/hourly/point'
PARAMS = {'CLOUD_AMT': 'cloud_amount', 'ALLSKY_SFC_SW_DWN': 'sw', 'CLRSKY_SFC_SW_DWN': 'sw_clear',
          'TOA_SW_DWN': 'toa'}


def fetch(lon, lat, year):
    q = {'parameters': ','.join(PARAMS), 'community': 'RE', 'longitude': lon, 'latitude': lat,
         'start': f'{year}0101', 'end': f'{year}1231', 'format': 'JSON', 'time-standard': 'UTC'}
    for attempt in range(6):
        try:
            r = requests.get(URL, params=q, timeout=120)
        except requests.ConnectionError:  # brief DNS or network failure
            time.sleep(3 * 2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(3 * 2 ** attempt)
            continue
        r.raise_for_status()
        d = pd.DataFrame(r.json()['properties']['parameter']).rename(columns=PARAMS)
        d.index = pd.to_datetime(d.index, format='%Y%m%d%H')
        return d.where(d > -900)
    raise click.ClickException('POWER API: retries exhausted')


@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_OUT,
              show_default=True)
@click.option('--start', default=2005, show_default=True)
@click.option('--end', default=2025, show_default=True, help='Last year, included.')
@click.option('--site', 'sites', multiple=True, help='Site key; repeatable. Default: all.')
def main(outdir, start, end, sites):
    cfg = yaml.safe_load(SITES_YML.read_text())
    if sites:
        cfg['sites'] = {s: cfg['sites'][s] for s in sites}
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, y) for s in cfg['sites'] for y in range(start, end + 1)]
    with ThreadPoolExecutor(5) as ex:
        got = list(ex.map(lambda j: fetch(*cfg['sites'][j[0]]['center'], j[1]), jobs))
    for s, c in cfg['sites'].items():
        d = pd.concat([g for j, g in zip(jobs, got) if j[0] == s]).sort_index()
        hour = (d.index + pd.Timedelta(hours=c['utc_offset'])).hour
        d = d[(hour >= 8) & (hour <= 12)]
        d.round(2).to_csv(outdir / f'{s}.csv', index_label='time')
        click.echo(f'{s}: {len(d):,} hours, cloud amount present in '
                   f'{d.cloud_amount.notna().mean():.0%}')


if __name__ == '__main__':
    main()
