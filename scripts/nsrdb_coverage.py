#!/usr/bin/env python
"""Where NSRDB has data, from the pixel coordinates in its own files, against CERES (everywhere).

  fetch   count the pixels of every NSRDB product in each 0.1 degree cell of the globe and measure
          their spacing. Writes OUT/<product>.npz. Base conda environment (h5py).
  plot    map the finest source available on land. `flower` conda environment (cartopy).

NSRDB has land pixels only, apart from some coastal water and lakes. CERES SYN1deg covers the whole
globe at 1 degree, so it fills whatever NSRDB leaves out.

    python scripts/nsrdb_coverage.py fetch
    python scripts/nsrdb_coverage.py plot --south -30 --north 30
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import click
import numpy as np

DEFAULT_OUT = Path('/Volumes/Earth03/flower/observability_model/coverage')
CELL = 0.1
# product: (file of its last year, first year, last year, minutes between time steps)
PRODUCTS = {
    'goes': ('GOES/full_disc/v4.0.0/nsrdb_full_disc_clouds_2025.h5', 2018, 2025, 10),
    'msg': ('msg/v1.0.0/msg_clouds_2022.h5', 2005, 2022, 15),
    'meteosat_iodc': ('meteosat/meteosat_clouds_2019.h5', 2017, 2019, 15),
    'himawari8': ('himawari/himawari8_clouds_2020.h5', 2016, 2020, 10),
    'himawari7': ('himawari/himawari7_clouds_2015.h5', 2011, 2015, 30),
    'polar': ('polar/v4.0.0/nsrdb_polar_clouds_2025.h5', 2002, 2025, 60),
    'india': ('india/nsrdb_india_2014.h5', 2000, 2014, 60),
}


def spacing_km(lon, lat, n=1500):
    """Median distance to the nearest other pixel, by 10 degree band of latitude."""
    from scipy.spatial import cKDTree
    a, o = np.radians(lat), np.radians(lon)
    xyz = 6371 * np.column_stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)])
    i = np.random.default_rng(0).choice(len(lon), min(n * 6, len(lon)), replace=False)
    d = cKDTree(xyz).query(xyz[i], 2)[0][:, 1]
    band = np.floor(lat[i] / 10).astype(int) * 10
    return {int(b): round(float(np.median(d[band == b])), 2) for b in np.unique(band)}


def survey(job):
    from fetch_nsrdb import BUCKET, coordinates
    name, out = job
    path, first, last, minutes = PRODUCTS[name]
    lon, lat = coordinates(BUCKET + path, workers=4)
    ok = (abs(lon) <= 180) & (abs(lat) <= 90)
    lon, lat = lon[ok], lat[ok]
    count, _, _ = np.histogram2d(lat, lon, [round(180 / CELL), round(360 / CELL)],
                                 [[-90, 90], [-180, 180]])
    km = spacing_km(lon, lat)
    np.savez_compressed(out / f'{name}.npz', count=count.astype(np.uint16), years=(first, last),
                        minutes=minutes, pixels=len(lon), band=list(km), km=list(km.values()))
    return (f'{name}: {len(lon):,} pixels ({(~ok).sum()} bad), lon {lon.min():.1f} to '
            f'{lon.max():.1f}, lat {lat.min():.1f} to {lat.max():.1f}, km by latitude {km}')


@click.group()
def cli():
    pass


@cli.command()
@click.option('--out', type=click.Path(file_okay=False, path_type=Path), default=DEFAULT_OUT)
def fetch(out):
    """Survey every product."""
    out.mkdir(parents=True, exist_ok=True)
    todo = [(p, out) for p in PRODUCTS if not (out / f'{p}.npz').exists()]
    with ProcessPoolExecutor(4) as ex:
        for line in ex.map(survey, todo):
            click.echo(line)



# finest first; of two sets with the same pixel size, the one with more years
SOURCES = [
    ('goes', 'GOES', '#257de0'),
    ('himawari8', 'Himawari-8', '#f47230'),
    ('polar', 'Polar orbiters', '#6b3fa0'),
    ('msg', 'Meteosat', '#00b894'),
    ('meteosat_iodc', 'Meteosat Indian Ocean', '#a3195b'),
]
CERES = '#4a4a48'


def land_mask():
    """Land by cell center, north to south as in the count grids (south first)."""
    import cartopy.io.shapereader as shp
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    path = shp.natural_earth(resolution='10m', category='physical', name='land')
    m = rasterize(list(shp.Reader(path).geometries()), (round(180 / CELL), round(360 / CELL)),
                  transform=from_origin(-180, 90, CELL, CELL))
    return m[::-1].astype(bool)


@cli.command()
@click.option('--south', default=-30.0, show_default=True)
@click.option('--north', default=30.0, show_default=True)
@click.option('--data', type=click.Path(path_type=Path), default=DEFAULT_OUT)
@click.option('--out', type=click.Path(path_type=Path), required=True,
              help='Figure, without extension: a png and a pdf are written.')
def plot(south, north, data, out):
    """Map the finest source on land and print the share of land area it covers."""
    import cartopy.crs as ccrs
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import yaml
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from scipy.ndimage import binary_dilation
    land = land_mask()
    lat = -90 + CELL * (np.arange(land.shape[0]) + 0.5)
    area = np.repeat(np.cos(np.radians(lat))[:, None], land.shape[1], 1)
    region = land & ((lat > south) & (lat < north))[:, None]
    best = np.where(land, len(SOURCES), -1)
    labels = []
    for i, (name, label, _) in enumerate(SOURCES):
        z = np.load(data / f'{name}.npz')
        # neighboring cells close the gaps left where pixels are wider than a cell
        here = binary_dilation(z['count'] > 0, np.ones((3, 3)))
        best[here & (best == len(SOURCES))] = i
        inside = (z['band'] >= south) & (z['band'] < north)
        km = z['km'][inside]
        size = f'{round(np.median(km))} km' if len(km) else ''
        labels.append(f"{label}: {size}, {z['minutes']} min, {z['years'][0]}-{z['years'][1]}")
        both = (area * (region & here)).sum() / (area * region).sum()
        click.echo(f'{label}: in {both:.1%} of land, finest in '
                   f'{(area * (region & (best == i))).sum() / (area * region).sum():.1%}')
    left = region & (best == len(SOURCES))
    click.echo(f'CERES only: {(area * left).sum() / (area * region).sum():.2%}')
    labels.append('CERES only: 1\N{DEGREE SIGN} (about 111 km), 60 min, 2001 on')
    used = [i for i in range(len(SOURCES) + 1) if (region & (best == i)).any()]
    rows = (lat > south) & (lat < north)
    height = 12 * (north - south) / 360 + 0.75
    fig = plt.figure(figsize=(12, height), layout='constrained')
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    ax.set_extent([-180, 180, south, north], ccrs.PlateCarree())
    colors = [c for _, _, c in SOURCES] + [CERES]
    ax.imshow(np.ma.masked_less(best[rows], 0), origin='lower', extent=[-180, 180, south, north],
              cmap=ListedColormap(colors), vmin=-0.5, vmax=len(colors) - 0.5,
              interpolation='nearest', transform=ccrs.PlateCarree())
    ax.coastlines('110m' if north > 40 else '50m', lw=0.3, color='#0b0b0b')
    g = ax.gridlines(draw_labels=['left', 'bottom'], lw=0.4, color='#e1e0d9',
                     xlocs=range(-180, 181, 30), ylocs=range(-90, 91, 15))
    g.xlabel_style = g.ylabel_style = {'size': 8}
    sites = yaml.safe_load((Path(__file__).resolve().parent.parent
                            / 'config/observability_sites.yml').read_text())['sites']
    for s in sites.values():
        ax.plot(*s['center'], 'o', ms=6, mfc='white', mec='#0b0b0b', mew=1.4)
        if north <= 40:
            west = s['center'][0] in (11.55, -79.8461)
            ax.annotate(s['name'].split(',')[0], s['center'], (-6 if west else 6, 5),
                        textcoords='offset points', ha='right' if west else 'left', fontsize=8,
                        bbox={'fc': 'white', 'ec': 'none', 'alpha': 0.8, 'pad': 0.8})
    handles = [Patch(color=colors[i], label=labels[i]) for i in used]
    handles.append(plt.Line2D([], [], ls='', marker='o', ms=6, mfc='white', mec='#0b0b0b', mew=1.4,
                              label='Sites used to fit the model'))
    fig.legend(handles=handles, loc='outside upper center', ncols=3, frameon=False, fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=200)
        click.echo(f'{out}.{ext}')


if __name__ == '__main__':
    cli()
