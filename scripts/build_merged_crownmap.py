#!/usr/bin/env python
"""Merge every 50-ha crown source into one per-date crown map with provenance.

One row per crown tag x drone date. Each row's outline comes from the first
of these sources that has the crown on that date:

  1. paulino           vicente_202610/latest_paulino_label.gpkg, minus rows
                       flagged ignore or never checked, translated by the
                       median offset to the dated map (its outlines sit about
                       2.9 m north and 0.7 m west of their crowns)
  2. flowering_dataset vicente_202509/flowering_dataset.gpkg
  3. stri_dated        crowns_20240803/BCI_50ha_crownmap_timeseries.shp, then
                       results/crowns_mavic_dates.gpkg for the mavic dates
  4. avuelo            AVUELO 2025 (doi:10.3334/ORNLDAAC/2517), one outline
                       per crown, used on every date
  5. stri_2022_09_29   2022-09-29 improved map (doi:10.25573/data.24784053),
                       one outline per crown, used on every date

Species, liana load, illumination and DBH are per crown: AVUELO (p50 rows)
first, then the 2022 map; AVUELO's -9999 and a DBH <= 0 count as missing.
The 2015 crown map is deliberately not a source: it stores "no liana data"
as 0. A tag that belongs to more than one crown in a source is skipped in
that source, so the crown falls through to the next one. The `provenance`
column is a JSON object naming the source of the geometry and of each
attribute.

Typical usage:
    python scripts/build_merged_crownmap.py \
        /Volumes/Earth03/flower/results/crowns_merged_dates.gpkg
"""
import json
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd

from compare_classifications_to_gt import (
    load_crownmap,
    load_labels_gpkg,
    snap_labels_to_crownmap,
)

FLOWER = Path('/Volumes/Earth03/flower')
CRS = 'EPSG:32617'
AVUELO_DOI = '10.3334/ORNLDAAC/2517'
STRI_2022_DOI = '10.25573/data.24784053'
ATTRS = ['latin', 'sp_code', 'liana', 'illumination', 'dbh_mm']


def rel(path):
    """Path relative to FLOWER where possible, for provenance."""
    try:
        return str(Path(path).relative_to(FLOWER))
    except ValueError:
        return str(path)


def unique_tags(df, key):
    """Rows whose tag belongs to only one crown (key) in this source."""
    n = df.groupby('tag')[key].nunique()
    return df[df['tag'].isin(n.index[n == 1])]


def load_dated(paths):
    """Dated-map tier: (tag, date, geometry, geom_prov), first path wins."""
    parts = []
    for path in paths:
        crowns, _ = load_crownmap(str(path))
        parts.append(crowns.assign(geom_prov=json.dumps(
            {'source': 'stri_dated', 'file': rel(path)})))
    out = pd.concat(parts, ignore_index=True).drop_duplicates(['tag', 'date'])
    return out[['tag', 'date', 'geometry', 'geom_prov']]


def load_paulino(path, dated):
    """Paulino tier, shifted onto the dated map by the median centroid offset."""
    _, labels, _, counts = load_labels_gpkg(str(path))
    labels = labels.to_crs(CRS)
    _, stats = snap_labels_to_crownmap(labels, dated)
    dx, dy = stats['median_dx'], stats['median_dy']
    labels = labels.set_geometry(labels.geometry.translate(-dx, -dy))
    labels = unique_tags(labels, 'GlobalID').drop_duplicates(['tag', 'date'])
    prov = json.dumps({'source': 'paulino', 'file': rel(path),
                       'shift_m': [round(-dx, 3), round(-dy, 3)],
                       'shift_from_n_matched': stats['snapped']})
    click.echo(f'paulino: kept {counts["kept"]:,} of {counts["rows"]:,} rows '
               f'({counts["ignored"]} ignored, {counts["unchecked"]:,} unchecked); '
               f'shift ({-dx:+.2f}, {-dy:+.2f}) m from {stats["snapped"]:,} matches')
    return labels.assign(geom_prov=prov)[['tag', 'date', 'geometry', 'geom_prov']]


def load_flowering_dataset(path):
    """flowering_dataset tier: Vicente's tagged crown-date outlines."""
    g = gpd.read_file(path, layer='flowering_dataset').to_crs(CRS)
    g = g.dropna(subset=['tag'])
    g['tag'] = g['tag'].astype(int)
    g['uuid'] = g['polygon_id'].str.rsplit('_', n=1).str[0]
    g = unique_tags(g, 'uuid').drop_duplicates(['tag', 'date'])
    prov = json.dumps({'source': 'flowering_dataset', 'file': rel(path)})
    return g.assign(geom_prov=prov)[['tag', 'date', 'geometry', 'geom_prov']]


def na(s):
    """Blank strings and 'NA' as missing."""
    s = s.astype('string').str.strip()
    return s.mask(s.isin(['', 'NA', 'None', 'nan']))


def load_avuelo(path):
    """Per tag from AVUELO p50: outline and attributes, -9999 as missing."""
    g = gpd.read_file(path).to_crs(CRS)
    g = g[g['Plot'] == 'p50'].copy()
    g['tag'] = g['Tag'].astype(int)
    g = g[~g['tag'].duplicated(keep=False)].set_index('tag')
    a = pd.DataFrame(index=g.index)
    a['latin'] = na(g['SpeciesName'])
    a['sp_code'] = na(g['Sp6'])
    a['liana'] = g['Liana'].where(g['Liana'] >= 0)
    a['illumination'] = g['Illumination'].where(g['Illumination'] >= 0)
    a['dbh_mm'] = g['Dbh_mm'].where(g['Dbh_mm'] > 0)
    a['survey'] = na(g['Dataset_CrownLightLiana'])
    a['census_date'] = na(g['Census_date_CrownLightLiana'])
    return g.geometry, a


def load_2022(path):
    """Per tag from the 2022-09-29 map: outline and attributes."""
    g = gpd.read_file(path).to_crs(CRS)
    g['tag'] = pd.to_numeric(g['tag'], errors='coerce')
    g = g[g['tag'].notna() & (g['tag'] != -9999)].copy()
    g['tag'] = g['tag'].astype(int)
    g = g[~g['tag'].duplicated(keep=False)].set_index('tag')
    a = pd.DataFrame(index=g.index)
    a['latin'] = na(g['latin'])
    a['sp_code'] = na(g['mnemonic']).str.upper()
    a['liana'] = pd.to_numeric(g['lianas'], errors='coerce')
    a['illumination'] = pd.to_numeric(g['iluminatio'], errors='coerce')
    a['dbh_mm'] = np.nan
    return g.geometry, a


def merge_attributes(av, s22):
    """Per tag: AVUELO value if present, else 2022; dict provenance per tag."""
    tags = av.index.union(s22.index)
    av, s22 = av.reindex(tags), s22.reindex(tags)
    out = pd.DataFrame(index=tags)
    prov = {t: {} for t in tags}
    for col in ATTRS:
        use_av = av[col].notna()
        use_22 = ~use_av & s22[col].notna()
        out[col] = av[col].where(use_av, s22[col])
        for t, a, b in zip(tags, use_av, use_22):
            if a:
                p = {'source': 'avuelo', 'doi': AVUELO_DOI}
                if col in ('liana', 'illumination'):
                    p['survey'] = av.at[t, 'survey']
                    p['census_date'] = av.at[t, 'census_date']
                    p = {k: (None if pd.isna(v) else v) for k, v in p.items()}
            elif b:
                p = {'source': 'stri_2022_09_29', 'doi': STRI_2022_DOI}
            else:
                p = {'source': None}
            prov[t][col] = p
    out['liana'] = out['liana'].astype('Int64')
    out['illumination'] = out['illumination'].astype('Int64')
    return out, prov


@click.command()
@click.argument('output', type=click.Path(dir_okay=False, path_type=Path))
@click.option('--paulino', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=FLOWER / 'vicente_202610/latest_paulino_label.gpkg', show_default=True)
@click.option('--flowering-dataset', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=FLOWER / 'vicente_202509/flowering_dataset.gpkg', show_default=True)
@click.option('--dated', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              multiple=True, show_default=True,
              default=[FLOWER / 'crowns_20240803/BCI_50ha_crownmap_timeseries.shp',
                       FLOWER / 'results/crowns_mavic_dates.gpkg'],
              help='Dated crown map(s), in priority order; repeat the option.')
@click.option('--avuelo', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=FLOWER / 'stri/avuelo/AVUELO_combined_crownmaps_2025.gpkg',
              show_default=True)
@click.option('--crownmap-2022', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=FLOWER / 'stri/24784053/BCI_50ha_2022_09_29_crownmap_improved/'
                               'BCI_50ha_2022_09_29_crownmap_improved.shp',
              show_default=True)
def main(output, paulino, flowering_dataset, dated, avuelo, crownmap_2022):
    dated_tier = load_dated(dated)
    tiers = [load_paulino(paulino, dated_tier),
             load_flowering_dataset(flowering_dataset),
             dated_tier]
    dynamic = (pd.concat(tiers, ignore_index=True)
               .drop_duplicates(['tag', 'date']).set_index(['tag', 'date']))

    av_geom, av_attr = load_avuelo(avuelo)
    g22_geom, g22_attr = load_2022(crownmap_2022)
    attrs, attr_prov = merge_attributes(av_attr, g22_attr)

    tags = (dynamic.index.get_level_values('tag').unique()
            .union(av_geom.index).union(g22_geom.index))
    dates = sorted(dynamic.index.get_level_values('date').unique())
    grid = pd.MultiIndex.from_product([tags, dates], names=['tag', 'date'])
    out = dynamic.reindex(grid).reset_index()

    for geom, name, doi in [(av_geom, 'avuelo', AVUELO_DOI),
                            (g22_geom, 'stri_2022_09_29', STRI_2022_DOI)]:
        fill = out['geometry'].isna() & out['tag'].isin(geom.index)
        out.loc[fill, 'geometry'] = geom.reindex(out.loc[fill, 'tag']).values
        out.loc[fill, 'geom_prov'] = json.dumps(
            {'source': name, 'file': rel(avuelo if name == 'avuelo' else crownmap_2022),
             'doi': doi, 'static': True})
    out = out[out['geometry'].notna()].copy()
    out['geometry_source'] = out['geom_prov'].map(lambda p: json.loads(p)['source'])

    out = out.join(attrs, on='tag')
    out = gpd.GeoDataFrame(out, geometry='geometry', crs=CRS)
    out['crown_area_m2'] = out.geometry.area
    geom_prov = {p: json.loads(p) for p in out['geom_prov'].unique()}
    no_attr = {c: {'source': None} for c in ATTRS}
    out['provenance'] = [json.dumps({'geometry': geom_prov[g], **attr_prov.get(t, no_attr)})
                         for g, t in zip(out['geom_prov'], out['tag'])]
    out = out[['tag', 'date', 'latin', 'sp_code', 'liana', 'illumination', 'dbh_mm',
               'crown_area_m2', 'geometry_source', 'provenance', 'geometry']]
    out.to_file(output, driver='GPKG')

    click.echo(f'Wrote {output}: {len(out):,} crown-dates, {out["tag"].nunique():,} tags x '
               f'{len(dates)} dates ({dates[0]} .. {dates[-1]})')
    click.echo('geometry source (crown-dates):')
    for s, n in out['geometry_source'].value_counts().items():
        click.echo(f'  {s:18s} {n:9,}')
    click.echo('attribute source (tags):')
    per_tag = pd.DataFrame({c: [attr_prov[t][c]['source'] if t in attr_prov else None
                                for t in tags] for c in ATTRS}, index=tags)
    click.echo(per_tag.apply(lambda s: s.fillna('none').value_counts()).fillna(0)
               .astype(int).to_string())


if __name__ == '__main__':
    main()
