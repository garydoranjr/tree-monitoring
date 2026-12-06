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

The drone layer is the labeling tool's mosaics (<data-dir>/cogs, global
alignment), so nothing is rendered for it here.

    python portal/results/build.py                 # the calibrated apply run
    python portal/results/build.py --only data     # data.json alone
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import click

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


def render_scene(scene, src, pred, shift, bounds, out_dir):
    import crown_viewer_imagery as cv
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    renders = {
        'rgb': lambda: cv.render_planet_rgb(src, pred, (0.0, 0.0), bounds, shift),
        'score': lambda: cv.render_planet_score(pred, bounds),
        'cloud': lambda: cv.render_planet_cloud(pred, bounds),
    }
    for layer, render in renders.items():
        out = out_dir / f'{layer}.webp'
        if out.exists():
            continue
        tmp = out.with_suffix('.tmp')
        tmp.write_bytes(cv.encode_webp(render(), quality=95))
        tmp.rename(out)
    return scene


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
              help='Coregistration log the apply run read.')
@click.option('--data-dir', default=str(DATA_DIR), show_default=True)
@click.option('--only', type=click.Choice(['data', 'planet']),
              help='Build one part only.')
@click.option('--jobs', default=3, show_default=True)
def main(run, title, apply_dir, planet_dir, coreg_json, data_dir, only, jobs):
    import crown_viewer_imagery as cv
    from make_crown_timeseries_html import (
        CROWNMAP, NC4S, build_data, load_manual_labels)
    data_dir = Path(data_dir)
    bounds = [float(v) for v in cv.grid_bounds(CROWNMAP)]
    out_dir = data_dir / 'results' / run
    out_dir.mkdir(parents=True, exist_ok=True)

    if only != 'planet':
        data = build_data(apply_dir, CROWNMAP, NC4S, manual=load_manual_labels())
        data['grid'] = bounds
        data['planetBase'] = f'/planet/{run}'
        data['run'] = {'id': run, 'title': title,
                       'applyDir': Path(apply_dir).name}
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
        sc = json.loads((out_dir / 'data.json').read_text())['scenes']
        scenes, ok = sc['name'], dict(zip(sc['name'], sc['coreg']))
        with open(coreg_json) as fh:
            coreg = {r['scene']: r for r in json.load(fh)}
        layer_dir = data_dir / 'planet' / run
        todo = [s for s in scenes if s in coreg and not all(
            (layer_dir / s / f'{k}.webp').exists() for k in LAYERS)]
        click.echo(f'{len(scenes)} scenes, {len(todo)} to render, '
                   f'{sum(s not in coreg for s in scenes)} without a '
                   f'coregistration record (skipped)')
        failed = []
        with ProcessPoolExecutor(jobs) as pool:
            futs = {pool.submit(render_scene, s,
                                *planet_inputs(s, coreg, ok[s], apply_dir, planet_dir),
                                bounds, layer_dir / s): s for s in todo}
            for n, f in enumerate(as_completed(futs), 1):
                try:
                    f.result()
                except Exception as e:  # keep going; report at the end
                    failed.append(futs[f])
                    click.echo(f'{futs[f]} FAILED: {e!r}')
                if n % 50 == 0:
                    click.echo(f'[{n}/{len(todo)}]')
        size = sum(p.stat().st_size for p in layer_dir.rglob('*.webp'))
        click.echo(f'Planet layers: {size / 1e6:.0f} MB in {layer_dir}')
        if failed:
            raise click.ClickException(f'{len(failed)} scenes failed')


if __name__ == '__main__':
    main()
