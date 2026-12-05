#!/usr/bin/env python
"""Create the labeling tool's database from the existing project data.

Imports, into labeling/data/labeling.db:

- crowns: the 2,345 crowns of STRI's dated crown map
  (crowns_20240803/BCI_50ha_crownmap_timeseries.shp), keyed by GlobalID, with
  the eastern-20% holdout flag of scripts/vicente_dataset_geo_split.py;
- outlines: one per crown per phantom flight from the same map, simplified
  (default 0.15 m) so they are practical to edit by hand. Mavic flights get
  no rows: they inherit the last phantom outline, as
  scripts/make_mavic_crown_dates.py does;
- labels: Vicente's crown-date labels and Paulino's checked (still
  unverified) ones;
- predictions: the deployed drone classifier's per-crown probabilities
  (results/crown_classifications*.nc4), for crowns with a unique tag;
- the label queues (see task_queue.py).

Re-running rebuilds the imported rows and keeps labels and outline edits made
in the tool.

    python labeling/build_db.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import db  # noqa: E402
import task_queue  # noqa: E402

BASELINE_MODEL = 'drone_geo_epoch_020'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def ring(geom, tolerance):
    """Simplified exterior ring of a (multi)polygon as rounded [x, y] pairs."""
    if geom.geom_type == 'MultiPolygon':
        geom = max(geom.geoms, key=lambda g: g.area)
    simple = geom.simplify(tolerance, preserve_topology=True)
    if simple.is_empty or simple.geom_type != 'Polygon':
        simple = geom
    return json.dumps(np.round(np.asarray(simple.exterior.coords), 2).tolist(),
                      separators=(',', ':'))


def holdout_easting(train_gpkg):
    """Easting above which crowns are test data: the 80th percentile of the
    training chips' centroids, as in vicente_dataset_geo_split.py."""
    chips = gpd.read_file(train_gpkg, layer='flowering_dataset')
    if chips.crs is not None and chips.crs.to_epsg() != 32617:
        chips = chips.to_crs(epsg=32617)
    return float(np.quantile(chips.geometry.centroid.x.values, 0.8))


def import_crowns_outlines(con, dated, train_gpkg, tolerance):
    click.echo('reading dated crown map ...')
    gdf = gpd.read_file(dated)
    # A few crown-dates carry no geometry; the crown inherits its outline
    # from the previous flight on those dates.
    empty = gdf.geometry.isna() | gdf.geometry.is_empty
    click.echo(f'{int(empty.sum())} crown-dates without a geometry skipped')
    gdf = gdf[~empty].copy()
    gdf['date'] = gdf['date'].str.replace('_', '-')
    gdf['tag'] = pd.to_numeric(gdf['tag'], errors='coerce')
    last = gdf.sort_values('date').drop_duplicates('GlobalID', keep='last')
    shared = last['tag'].duplicated(keep=False) & last['tag'].notna()
    threshold = holdout_easting(train_gpkg)
    cent = last.geometry.centroid
    con.execute('DELETE FROM crowns')
    con.executemany(
        'INSERT INTO crowns VALUES (?,?,?,?,?,?,?)',
        [(r.GlobalID, None if pd.isna(r.tag) else int(r.tag), int(s), r.latin,
          round(c.x, 2), round(c.y, 2), int(c.x > threshold))
         for r, s, c in zip(last.itertuples(), shared, cent)])
    con.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)',
                ('holdout_easting', str(threshold)))
    click.echo(f'{len(last)} crowns; holdout east of {threshold:.1f} m')

    con.execute("DELETE FROM outlines WHERE version = 0")
    stamp = now()
    con.executemany(
        'INSERT INTO outlines (crown_id, date, version, source, user, coords,'
        ' stri_score, stri_iou, created_at) VALUES (?,?,0,?,NULL,?,?,?,?)',
        [(r.GlobalID, r.date, 'stri', ring(r.geometry, tolerance), r.score,
          r.iou, stamp) for r in gdf.itertuples()])
    click.echo(f'{len(gdf)} outlines on {gdf["date"].nunique()} flights')


def import_mosaics(con):
    import crown_viewer_imagery as cv
    from plot_crown_species_comparison import PHANTOM_END
    con.execute('DELETE FROM mosaics')
    rows = [(f'{pd.Timestamp(d):%Y-%m-%d}',
             'mavic' if pd.Timestamp(d) > PHANTOM_END else 'phantom')
            for d in cv.flight_dates()]
    con.executemany('INSERT INTO mosaics VALUES (?, ?)', rows)
    click.echo(f'{len(rows)} flights')


def import_labels(con, vicente, paulino):
    from compare_classifications_to_gt import load_labels_gpkg
    known = {r[0] for r in con.execute('SELECT crown_id FROM crowns')}
    con.execute("DELETE FROM labels WHERE source != 'tool'")
    stamp = now()
    lab = pd.read_csv(vicente)
    lab = lab[lab['globalId'].isin(known)]
    con.executemany(
        'INSERT INTO labels (crown_id, date, user, source, is_flowering,'
        ' flowering_intensity, leafing, segmentation, created_at)'
        ' VALUES (?,?,?,?,?,?,?,?,?)',
        [(r.globalId, r.date.replace('_', '-'), 'vicente', 'vicente_20260618',
          r.isFlowering, r.floweringIntensity, r.leafing, r.segmentation,
          stamp) for r in lab.itertuples()])
    click.echo(f'{len(lab)} labels from {Path(vicente).name}')
    gt, _, _, counts = load_labels_gpkg(paulino)
    gt = gt[gt['globalId'].isin(known)]
    con.executemany(
        'INSERT INTO labels (crown_id, date, user, source, is_flowering,'
        ' leafing, segmentation, created_at) VALUES (?,?,?,?,?,?,?,?)',
        [(r.globalId, r.date.replace('_', '-'), 'paulino', 'paulino_202610',
          r.isFlowering, r.leafing, r.segmentation, stamp)
         for r in gt.itertuples()])
    click.echo(f'{len(gt)} checked labels from {Path(paulino).name} '
               f'({counts["unchecked"]} unchecked rows left out)')


def import_predictions(con, nc4s):
    from make_crown_timeseries_html import load_drone
    dates, pf, pd_, _ = load_drone(nc4s)
    by_tag = {r['tag']: r['crown_id'] for r in con.execute(
        'SELECT tag, crown_id FROM crowns WHERE tag_shared = 0')}
    con.execute('DELETE FROM predictions WHERE model = ?', (BASELINE_MODEL,))
    labels = [f'{pd.Timestamp(d):%Y-%m-%d}' for d in dates]
    rows = []
    for tag in pf.index:
        crown = by_tag.get(int(tag))
        if crown is None:
            continue
        for d, f, dd in zip(labels, pf.loc[tag].values, pd_.loc[tag].values):
            if not (np.isnan(f) and np.isnan(dd)):
                rows.append((crown, d, BASELINE_MODEL,
                             None if np.isnan(f) else round(float(f), 4),
                             None if np.isnan(dd) else round(float(dd), 4)))
    con.executemany('INSERT INTO predictions VALUES (?,?,?,?,?)', rows)
    con.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)',
                ('deployed_model', BASELINE_MODEL))
    click.echo(f'{len(rows)} predictions for {len({r[0] for r in rows})} crowns')


@click.command()
@click.option('--data-dir', default=str(db.DATA_DIR), show_default=True,
              help='Directory holding cogs/.')
@click.option('--db', 'db_path', default=str(db.DB_PATH), show_default=True)
@click.option('--simplify', default=0.15, show_default=True,
              help='Outline simplification tolerance in meters.')
@click.option('--queue-size', default=2000, show_default=True)
def main(data_dir, db_path, simplify, queue_size):
    from make_crown_timeseries_html import (
        DATED_CROWNS, LABELS, NC4S, PAULINO, TRAIN_GPKG)
    data_dir = Path(data_dir)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = db.init(db_path)
    with con:
        import_mosaics(con)
        import_crowns_outlines(con, DATED_CROWNS, TRAIN_GPKG, simplify)
        import_labels(con, LABELS, PAULINO)
        import_predictions(con, NC4S)
    counts = task_queue.rebuild(con, data_dir / 'cogs', size=queue_size)
    click.echo(f'queues: {counts}')
    con.close()


if __name__ == '__main__':
    main()
