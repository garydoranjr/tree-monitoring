#!/usr/bin/env python
"""Build the static files of the results viewer (portal/static/results).

The viewer compares, crown by crown, the drone classifier with the temporal
Planet Mask R-CNN and with the labels made by eye. Everything it shows is a
static file, so hosted it needs only S3:

  <data-dir>/results/<run>/data.json    per-crown drone and Planet series,
                                        manual labels, scenes and outlines
                                        (make_crown_timeseries_html.build_data)
  <data-dir>/results/runs.json          the runs the page can show
  <data-dir>/planet/<run>/<scene>/      rgb.webp, score.webp, cloud.webp: the
                                        Planet scene, its detection scores and
                                        its cloud mask on the viewer grid
                                        (crown_viewer_imagery.py renders them,
                                        as serve_crown_timeseries.py did live)

  <data-dir>/planet/<run>/align.json    how far each scene's layers were moved
                                        to lie on the drone mosaic (align.py)

The drone layer is the labeling tool's mosaics (<data-dir>/cogs, global
alignment), so nothing is rendered for it here. The Planet layers are
registered to those mosaics scene by scene: the apply run's own
coregistration leaves a third of the scenes tens of meters off.

    python portal/results/build.py                 # the calibrated apply run
    python portal/results/build.py --only data     # data.json alone
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import click
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO))

from portal.labeling.db import DATA_DIR  # noqa: E402

FLOWER = Path('/Volumes/Earth03/flower')
LAYERS = ('rgb', 'score', 'cloud')


def planet_inputs(scene, coreg, coreg_ok, apply_dir, planet_dir):
    """(Planet scene, prediction raster, shift) as serve_crown_timeseries.py
    chooses them: coregistered scenes are shown in crown-map geometry.

    `coreg_ok` is the run's own verdict (scene_summary.csv). The
    coregistration log can come from another run and call a scene
    coregistered that this run did not, in which case there is no
    pred_coreg.tif and the scene is shown in its raw geometry."""
    r = coreg[scene]
    if coreg_ok:
        pred = os.path.join(apply_dir, 'pred', f'{scene}.pred_coreg.tif')
        shift = (r['x_shift_m'], r['y_shift_m'])
    else:
        pred = os.path.join(apply_dir, 'pred', f'{scene}.pred.tif')
        shift = (0.0, 0.0)
    return os.path.join(planet_dir, r['planet_rel']), pred, shift


def render_scene(scene, src, pred, shift, bounds, out_dir, drone_cog):
    """Render a scene's three layers, registered to the drone mosaic of the
    nearest flight. Returns the registration record of align.json.

    The scene is first rendered as the apply run placed it (`shift`, already
    applied in pred_coreg.tif), the remaining offset to the drone image is
    measured, and the layers are rendered again moved by it. A scene whose
    offset cannot be measured (too cloudy, say) stays where the run put it."""
    import crown_viewer_imagery as cv
    from portal.results import align
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = cv.PLANET_RES
    rgba = cv.render_planet_rgb(src, pred, (0.0, 0.0), bounds, shift)
    clear = cv.render_planet_cloud(pred, bounds)[..., 3] == 0
    height, width = clear.shape
    rec = align.estimate_offset(
        rgba, clear, align.drone_gray(str(drone_cog), tuple(bounds), width, height), res)
    rec['flight'] = Path(drone_cog).stem
    # _to_grid moves a raster by -shift, so moving it by (dx, dy) subtracts.
    move = (-rec['dx'], -rec['dy']) if rec['ok'] else (0.0, 0.0)
    renders = {
        'rgb': lambda: rgba if move == (0.0, 0.0) else cv.render_planet_rgb(
            src, pred, move, bounds, (shift[0] + move[0], shift[1] + move[1])),
        'score': lambda: cv.render_planet_score(pred, bounds, move),
        'cloud': lambda: cv.render_planet_cloud(pred, bounds, move),
    }
    for layer, render in renders.items():
        out = out_dir / f'{layer}.webp'
        tmp = out.with_suffix('.tmp')
        tmp.write_bytes(cv.encode_webp(render(), quality=95))
        tmp.rename(out)
    return rec


def add_alignment(scenes, align_path):
    """Put the image registration of align.json into data.json's scene table:
    `aligned` (1 when the layers were registered to the drone mosaic) and
    `moved` (meters the layers were moved from where the apply run put them)."""
    recs = json.loads(align_path.read_text()) if align_path.exists() else {}
    scenes['aligned'] = [int(recs.get(s, {}).get('ok', False)) for s in scenes['name']]
    scenes['moved'] = [round((r['dx'] ** 2 + r['dy'] ** 2) ** 0.5, 1) if r.get('ok') else 0.0
                       for r in (recs.get(s, {}) for s in scenes['name'])]


def no_nan(x):
    """NaN (a crown with no species code, say) is not valid JSON: use null."""
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [no_nan(v) for v in x]
    return None if isinstance(x, float) and x != x else x


@click.command()
@click.option('--run', default='cal', show_default=True,
              help='Short name of this result set; its files go under it.')
@click.option('--title', default='Temporal Planet model, MODIS-calibrated scenes',
              show_default=True)
@click.option('--apply-dir', default=str(FLOWER / '202610_temporal_apply_cal'),
              show_default=True, type=click.Path(exists=True, file_okay=False))
@click.option('--planet-dir', default=str(FLOWER / 'planet_clipped_calfill/4band'),
              show_default=True, type=click.Path(exists=True, file_okay=False),
              help='Planet 4-band scenes the apply run read (planet_rel paths).')
@click.option('--coreg-json', show_default=True,
              default=str(FLOWER / '202610_temporal_apply/coreg_nearest_drone.json'),
              type=click.Path(exists=True, dir_okay=False),
              help='Coregistration log the apply run\'s shifts come from '
                   '(after apply_planet_maskrcnn.py rescore).')
@click.option('--data-dir', default=str(DATA_DIR), show_default=True)
@click.option('--only', type=click.Choice(['data', 'planet']),
              help='Build one part only.')
@click.option('--jobs', default=3, show_default=True)
@click.option('--force', is_flag=True, help='Render every Planet scene again.')
def main(run, title, apply_dir, planet_dir, coreg_json, data_dir, only, jobs, force):
    import crown_viewer_imagery as cv
    from make_crown_timeseries_html import (
        CROWNMAP, NC4S, build_data, load_manual_labels)
    data_dir = Path(data_dir)
    bounds = [float(v) for v in cv.grid_bounds(CROWNMAP)]
    out_dir = data_dir / 'results' / run
    out_dir.mkdir(parents=True, exist_ok=True)
    layer_dir = data_dir / 'planet' / run
    align_path = layer_dir / 'align.json'

    if only != 'planet':
        data = build_data(apply_dir, CROWNMAP, NC4S, manual=load_manual_labels())
        data['grid'] = bounds
        data['planetBase'] = f'/planet/{run}'
        data['run'] = {'id': run, 'title': title,
                       'applyDir': Path(apply_dir).name}
        add_alignment(data['scenes'], align_path)
        out = out_dir / 'data.json'
        out.write_text(json.dumps(no_nan(data), separators=(',', ':'),
                                  allow_nan=False))
        click.echo(f'wrote {out} ({out.stat().st_size / 1e6:.1f} MB)')
        index = data_dir / 'results' / 'runs.json'
        runs = json.loads(index.read_text()) if index.exists() else {'runs': []}
        runs['runs'] = [r for r in runs['runs'] if r['id'] != run] + [data['run']]
        runs.setdefault('default', run)
        index.write_text(json.dumps(runs, indent=1))

    if only != 'data':
        data = json.loads((out_dir / 'data.json').read_text())
        sc = data['scenes']
        scenes, ok = sc['name'], dict(zip(sc['name'], sc['coreg']))
        with open(coreg_json) as fh:
            coreg = {r['scene']: r for r in json.load(fh)}
        flights = np.array(data['droneDates'], dtype='datetime64[D]')

        def cog(scene):  # the flight the page shows with this scene
            day = np.datetime64(sc['date'][sc['name'].index(scene)][:10])
            return data_dir / 'cogs' / f'{flights[np.abs(flights - day).argmin()]}.tif'

        recs = {} if force or not align_path.exists() else json.loads(align_path.read_text())
        todo = [s for s in scenes if s in coreg and not (s in recs and all(
            (layer_dir / s / f'{k}.webp').exists() for k in LAYERS))]
        click.echo(f'{len(scenes)} scenes, {len(todo)} to render, '
                   f'{sum(s not in coreg for s in scenes)} without a '
                   f'coregistration record (skipped)')
        failed = []
        with ProcessPoolExecutor(jobs) as pool:
            futs = {pool.submit(render_scene, s,
                                *planet_inputs(s, coreg, ok[s], apply_dir, planet_dir),
                                bounds, layer_dir / s, cog(s)): s
                    for s in sorted(todo, key=lambda s: str(cog(s)))}
            for n, f in enumerate(as_completed(futs), 1):
                try:
                    recs[futs[f]] = f.result()
                except Exception as e:  # keep going; report at the end
                    failed.append(futs[f])
                    click.echo(f'{futs[f]} FAILED: {e!r}')
                if n % 50 == 0 or n == len(futs):
                    click.echo(f'[{n}/{len(todo)}]')
                    align_path.write_text(json.dumps(recs, indent=0, sort_keys=True))
        add_alignment(sc, align_path)
        (out_dir / 'data.json').write_text(
            json.dumps(no_nan(data), separators=(',', ':'), allow_nan=False))
        good = [r for r in recs.values() if r['ok']]
        click.echo(f'{len(good)} of {len(recs)} scenes registered to the drone '
                   f'mosaic; {sum((r["dx"] ** 2 + r["dy"] ** 2) ** 0.5 > 5 for r in good)} '
                   f'moved more than 5 m')
        size = sum(p.stat().st_size for p in layer_dir.rglob('*.webp'))
        click.echo(f'Planet layers: {size / 1e6:.0f} MB in {layer_dir}')
        if failed:
            raise click.ClickException(f'{len(failed)} scenes failed')


if __name__ == '__main__':
    main()
