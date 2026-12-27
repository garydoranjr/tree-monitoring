#!/usr/bin/env python
"""Fetch NSRDB cloud type and sunlight over the observability sites, for morning hours.

The National Solar Radiation Database keeps one uncompressed HDF5 file per variable group and year
in a public bucket (no key needed). The files are up to terabytes, so this reads only the byte
ranges for a site's pixels and hours. The GOES files (Americas) cover 2018-2025, Meteosat (Africa)
2005-2022 and Himawari-8 (Asia) 2016-2020; config/observability_sites.yml says which one each site
uses. The years need not match Planet's, since the model uses averages over years.

All sites are put on Meteosat's 4 km grid (0.04 degrees), so that how much sunlight varies within a cell
means the same everywhere. The 2 km pixels of GOES and Himawari-8 fit it exactly, four to a cell. For
each site OUTDIR/<site>.npz gets every pixel of every 4 km cell whose center is in the site's box, for
every time step from 08:30 to 12:30 local standard time:
  time        UTC, start of the step as given by NSRDB
  gid, lon, lat   pixels, in no particular order; cell_4km() says which cell each is in
  cloud_type  time x pixel, NSRDB code (0 clear, 1 probably clear, 2 and up cloud or fog,
              negative or 15 missing)
  ghi         time x pixel, W/m2 on a horizontal surface
  clearsky_ghi    only with --add: the same if there were no cloud, from NSRDB's clear-sky model

    python scripts/fetch_nsrdb.py --workers 6
    python scripts/fetch_nsrdb.py --add clearsky_ghi    # one more variable for existing files
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import click
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
SITES_YML = REPO / 'config/observability_sites.yml'
DEFAULT_OUT = Path('/Volumes/Earth03/flower/observability_model/nsrdb_4km')
BUCKET = 'https://nrel-pds-nsrdb.s3.amazonaws.com/'
KM_PER_DEG = 111.32
CELL, LAT_EDGE = 0.04, 0.03   # Meteosat's grid: cell size and the edge of a row, degrees
PARTS = {'goes': 4, 'himawari8': 4, 'msg': 1}  # pixels per 4 km cell
HOURS = (8.5, 12.5)  # holds the middle 90% of Planet passes at every site (Chamela to 12:20)
VARIABLES = {'cloud_type': 'clouds', 'ghi': 'irradiance', 'clearsky_ghi': 'clearsky'}


class LoggedFile:
    """File wrapper that remembers where the last read was, to learn where a chunk starts."""

    def __init__(self, f):
        self.f, self.last = f, None

    def read(self, n=-1):
        self.last = self.f.tell()
        return self.f.read(n)

    def readinto(self, b):
        self.last = self.f.tell()
        return self.f.readinto(b)

    def __getattr__(self, name):
        return getattr(self.f, name)


def open_h5(url, block=2 ** 16):
    import fsspec
    import h5py
    f = LoggedFile(fsspec.filesystem('https').open(url, 'rb', block_size=block,
                                                   cache_type='blockcache'))
    return f, h5py.File(f, 'r', rdcc_nbytes=0)


def coordinates(url, workers=12):
    """Longitude and latitude of every pixel of a file, read in parallel."""
    import requests
    _, h = open_h5(url)
    d = h['coordinates'] if 'coordinates' in h else h['meta']
    if d.id.get_offset() is None:  # chunked: leave it to HDF5
        c = open_h5(url, 2 ** 23)[1][d.name][:]
    else:
        start, total = d.id.get_offset(), d.size * d.dtype.itemsize
        step = 2 ** 23

        def fetch(a):
            b = min(a + step, total)
            r = requests.get(url, timeout=120,
                             headers={'Range': f'bytes={start + a}-{start + b - 1}'})
            r.raise_for_status()
            return r.content

        with ThreadPoolExecutor(workers) as ex:
            c = np.frombuffer(b''.join(ex.map(fetch, range(0, total, step))),
                              d.dtype).reshape(d.shape)
    for i in (0, d.shape[0] // 2, d.shape[0] - 1):
        if not np.array_equal(np.asarray(d[i]), c[i]):
            raise ValueError(f'{url}: coordinates misread')
    if c.dtype.names:
        return c['longitude'].astype(float), c['latitude'].astype(float)
    return c[:, 1].astype(float), c[:, 0].astype(float)


def cell_4km(lon, lat):
    """Column and row of the Meteosat grid cell that holds each pixel, and the cell's center."""
    # pixel centers lie well inside cells; the small shift only guards against rounding
    i, j = np.floor((lon + 1e-4) / CELL), np.floor((lat - LAT_EDGE + 1e-4) / CELL)
    return i, j, (i + .5) * CELL, LAT_EDGE + (j + .5) * CELL


def find_pixels(cfg, source):
    """{site: (gid, lon, lat)} of the pixels of every 4 km cell with its center in the box."""
    src = cfg['nsrdb'][source]
    lon, lat = coordinates(f"{BUCKET}{src['prefix']}clouds_{src['years'][1]}.h5")
    col, row, cx, cy = cell_4km(lon, lat)
    out = {}
    for site, s in cfg['sites'].items():
        if s['nsrdb'] != source:
            continue
        x, y = s['center']
        dx = (cx - x) * np.cos(np.radians(y)) * KM_PER_DEG
        dy = (cy - y) * KM_PER_DEG
        i = np.flatnonzero(np.maximum(abs(dx), abs(dy)) <= cfg['box_km'] / 2)
        n = np.unique(np.column_stack([col[i], row[i]]), axis=0, return_counts=True)[1]
        if set(n) != {PARTS[source]}:
            raise ValueError(f'{site}: 4 km cells have {set(n)} pixels, not {PARTS[source]}')
        out[site] = (i, lon[i], lat[i])
    return out


def read_year(job):
    """One variable and year at all the pixels of one file set: (time, time x pixel)."""
    import requests
    url, var, gids, keep_hours = job
    log, h = open_h5(url)
    d = h[var]
    if d.compression or d.dtype.kind not in 'iu':
        raise ValueError(f'{url}: {var} is not a plain integer array')
    t_chunk, g_chunk = d.chunks
    size = d.dtype.itemsize
    time = pd.to_datetime(h['time_index'][:].astype(str), utc=True).tz_localize(None)
    hour = np.asarray(time.hour + time.minute / 60)
    want = np.zeros(len(time), bool)
    for lo, hi in keep_hours:  # UTC, may wrap past midnight
        want |= (hour - lo) % 24 <= hi - lo
    keep = np.flatnonzero(want)
    cut = (np.diff(keep) > 1) | (np.diff(keep // t_chunk) > 0)
    runs = np.split(keep, np.flatnonzero(cut) + 1)
    cols = np.unique(gids // g_chunk)
    start = {}
    for k in np.unique(keep // t_chunk):
        for c in cols:
            d[int(k) * t_chunk, int(c) * g_chunk]
            start[k, c] = log.last
    out = np.full((len(time), len(gids)), -32000, np.int32)
    session = requests.Session()
    session.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=16, max_retries=5))

    def fetch(job):
        run, c = job
        off = start[run[0] // t_chunk, c] + int(run[0] % t_chunk) * g_chunk * size
        r = session.get(url, timeout=60, headers={
            'Range': f'bytes={off}-{off + len(run) * g_chunk * size - 1}'})
        r.raise_for_status()
        block = np.frombuffer(r.content, d.dtype).reshape(len(run), g_chunk)
        j = np.flatnonzero(gids // g_chunk == c)
        out[np.ix_(run, j)] = block[:, gids[j] % g_chunk]

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(fetch, [(r, c) for r in runs for c in cols]))
    for i in keep[[1, len(keep) // 2, -2]]:  # compare with ordinary reads
        for j in (0, len(gids) - 1):
            if d[int(i), int(gids[j])] != out[i, j]:
                raise ValueError(f'{url}: byte-range read disagrees with HDF5')
    return time[keep], out[keep]


@click.command()
@click.option('--outdir', type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_OUT,
              show_default=True)
@click.option('--source', 'only', multiple=True, help='goes, msg or himawari8. Default: all.')
@click.option('--site', 'sites', multiple=True, help='Site key; repeatable. Default: all.')
@click.option('--add', type=click.Choice(list(VARIABLES)),
              help='Fetch only this variable, for the pixels and times of the existing site files.')
@click.option('--workers', default=6, show_default=True)
def main(outdir, only, sites, add, workers):
    cfg = yaml.safe_load(SITES_YML.read_text())
    if sites:
        cfg['sites'] = {s: cfg['sites'][s] for s in sites}
    outdir.mkdir(parents=True, exist_ok=True)
    for source in only or [x for x in cfg['nsrdb']
                           if any(s['nsrdb'] == x for s in cfg['sites'].values())]:
        src = cfg['nsrdb'][source]
        old = {}
        if add:
            old = {k: dict(np.load(outdir / f'{k}.npz')) for k, s in cfg['sites'].items()
                   if s['nsrdb'] == source}
            pixels = {k: (z['gid'], z['lon'], z['lat']) for k, z in old.items()}
        else:
            pixels = find_pixels(cfg, source)
        variables = [add] if add else ['cloud_type', 'ghi']  # clearsky_ghi is not used
        click.echo(f'{source}: ' + ', '.join(f'{s} {len(p[0])} pixels' for s, p in pixels.items()))
        gids = np.unique(np.concatenate([p[0] for p in pixels.values()]))
        offs = {cfg['sites'][s]['utc_offset'] for s in pixels}
        hours = [((HOURS[0] - o) % 24, (HOURS[0] - o) % 24 + HOURS[1] - HOURS[0]) for o in offs]
        years = range(src['years'][0], src['years'][1] + 1)
        jobs = [(f"{BUCKET}{src['prefix']}{f}_{y}.h5", v, gids, hours)
                for v, f in VARIABLES.items() if v in variables for y in years]
        got = {v: [] for v in variables}
        with ProcessPoolExecutor(workers) as ex:
            for job, r in zip(jobs, ex.map(read_year, jobs)):
                got[job[1]].append(r)
                click.echo(f'{Path(job[0]).name} {job[1]}: {len(r[0]):,} steps')
        for site, (gid, lon, lat) in pixels.items():
            times = [pd.DatetimeIndex(np.concatenate([t for t, _ in g])) for g in got.values()]
            time = times[0]
            if not all(time.equals(t) for t in times):
                raise click.ClickException('the variables have different times')
            local = time + pd.Timedelta(hours=cfg['sites'][site]['utc_offset'])
            h = local.hour + local.minute / 60
            ok, j = (h >= HOURS[0]) & (h <= HOURS[1]), np.searchsorted(gids, gid)
            new = {v: np.concatenate([x for _, x in g])[ok][:, j] for v, g in got.items()}
            if add and not np.array_equal(old[site]['time'], time[ok].values):
                raise click.ClickException(f'{site}: times differ from the existing file')
            part = outdir / f'{site}.part.npz'
            np.savez_compressed(part, **{**old.get(site, {}), 'time': time[ok].values, 'gid': gid,
                                         'lon': lon, 'lat': lat, **new})
            part.replace(outdir / f'{site}.npz')
            click.echo(f'{site}: {len(gid)} pixels, {ok.sum():,} steps')


if __name__ == '__main__':
    main()
