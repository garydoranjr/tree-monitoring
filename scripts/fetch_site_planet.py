#!/usr/bin/env python
"""Cloud masks of Planet scenes at the observability sites: order, download, mask, delete.

Used to test site_observability.py away from BCI. Each image is needed only until its
OmniCloudMask raster exists, so scenes are handled one by one and take little disk space.

  order    choose the scenes and submit the orders. Every catalog scene (planet_catalog.py) of
           --start to --end that covers at least 90% of a site's box and has a 4-band product, cloudy
           and "preview" scenes included. Safe to repeat: orders already placed are not repeated, and
           scenes of a wider --start to --end or another --site are added to the earlier ones.
  process  download each scene, check it against its published checksum, write its mask, and delete
           the image. Waits for orders that are not ready.
  images   only download the images, and keep them all (about 720 GB). Needs no masking software or
           GPU, so it also runs on gattaca2 (docs/gattaca2_cluster.md). Safe to stop and repeat.
  mask     mask images that `images` downloaded, keeping them; for a GPU node on gattaca2. Safe to
           stop and repeat.
  status   what is done and what is left.
  pause    ask a running `process` to stop once the scenes in hand are finished.

Stopping is always safe: `pause`, Ctrl-C, closing the laptop, a lost connection or a crash. Run
`process` again to go on. Nothing is kept in memory: a scene is done when its mask is readable, a
part-downloaded file resumes where it stopped, and an image is deleted only after its mask has been
written and read back. Planet keeps finished orders for a limited time, so do not pause for months.

Files in OUTDIR:
  selection.csv        site, scene and order name of every scene chosen
  orders.json          order name -> Planet order id
  ocm/<site>/<scene>_ocm.tif   masks, as written by cloud_mask_planet.py
  unavailable.csv      scenes Planet did not deliver

Images in hand wait in --staging, on the internal disk: an external hard drive that takes the
downloads and gives them back for masking is several times slower than the masking itself. It is the
only place `process` deletes from.

Needs PL_API_KEY and the `flower` conda environment:

    export KMP_DUPLICATE_LIB_OK=TRUE
    python scripts/fetch_site_planet.py order
    python scripts/fetch_site_planet.py process
"""
import fcntl
import hashlib
import json
import os
import queue
import shutil
import signal
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click
import pandas as pd
import requests
import yaml
from shapely.geometry import mapping

from planet_catalog import SITES_YML, site_box

ROOT = Path('/Volumes/Earth03/flower/observability_model')
DEFAULT_OUT = ROOT / 'validation'
ORDERS = 'https://api.planet.com/compute/ops/orders/v2'
ORDER_SIZE = 100
MIN_BOX_SHARE = 0.9
IN_HAND = 24          # images waiting for a mask, at most
DOWNLOADERS = 4
MIN_FREE_GB = 250     # stop rather than fill the drive
MIN_FREE_STAGING_GB = 15
STAGING = Path.home() / '.cache/observability_site_images'
ENDED = ('success', 'partial', 'failed', 'cancelled')
stop = threading.Event()


def api(method, url, **kw):
    """Planet API call that waits out network trouble and rate limits, unless stopping."""
    wait = 2
    while not stop.is_set():
        try:
            r = requests.request(method, url, auth=(os.environ['PL_API_KEY'], ''), timeout=60, **kw)
            if r.status_code != 429 and r.status_code < 500:
                if not r.ok:
                    raise click.ClickException(f'Planet API {r.status_code}: {r.text[:500]}')
                return r.json()
        except (requests.ConnectionError, requests.Timeout):
            pass
        stop.wait(wait)
        wait = min(wait * 2, 120)
    raise InterruptedError


def write_atomic(path, text):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def mask_path(outdir, site, scene):
    return outdir / 'ocm' / site / f'{scene}_ocm.tif'


def is_done(path):
    from util import is_readable_raster
    return path.exists() and is_readable_raster(path)


def load(outdir):
    if not (outdir / 'selection.csv').exists():
        raise click.ClickException('nothing selected yet; run `order` first')
    sel = pd.read_csv(outdir / 'selection.csv')
    p = outdir / 'orders.json'
    return sel, json.loads(p.read_text()) if p.exists() else {}


@click.group()
def cli():
    pass


out_option = click.option('--outdir', type=click.Path(file_okay=False, path_type=Path),
                          default=DEFAULT_OUT, show_default=True)


@cli.command()
@out_option
@click.option('--site', 'sites', multiple=True, help='Site key; repeatable. Default: all.')
@click.option('--start', default='2023-10-01', show_default=True, help='UTC.')
@click.option('--end', default='2026-10-01', show_default=True, help='First day left out.')
@click.option('--dry-run', is_flag=True, help='Choose the scenes but order nothing.')
def order(outdir, sites, start, end, dry_run):
    """Choose the scenes and submit the orders."""
    cfg = yaml.safe_load(SITES_YML.read_text())
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / 'selection.csv'
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=['site', 'scene', 'order'])
    rows = [old]
    for site in sites or cfg['sites']:
        d = pd.read_csv(ROOT / f'catalog/{site}.csv')
        have = old[old.site == site]
        d = d[(d.acquired >= start) & (d.acquired < end) & d.has_ortho_4b
              & (d.box_share >= MIN_BOX_SHARE) & ~d.scene.isin(have.scene)
              ].sort_values('acquired').reset_index(drop=True)
        first = have.order.str.rsplit('_', n=1).str[-1].astype(int).max() + 1 if len(have) else 1
        rows.append(pd.DataFrame({
            'site': site, 'scene': d.scene, 'acquired': d.acquired,
            'publishing_stage': d.publishing_stage, 'cloud_cover': d.cloud_cover,
            'order': [f'observability_{site}_{first + i // ORDER_SIZE:02d}' for i in d.index]}))
    new = sum(map(len, rows[1:]))
    click.echo(f'{len(old):,} scenes chosen before, {new:,} new')
    if new:
        sel = pd.concat([x for x in rows if len(x)], ignore_index=True)
        if not dry_run:
            write_atomic(path, sel.to_csv(index=False))
    else:
        sel = old
    click.echo(sel.groupby('site', sort=False).agg(
        scenes=('scene', 'size'), orders=('order', 'nunique')).to_string())
    if dry_run:
        return
    _, orders = load(outdir)
    placed, url = {}, ORDERS + '?page_size=100&name__contains=observability_'
    missing = set(sel.order) - set(orders)
    while url and missing:  # adopt orders placed just before a crash
        page = api('GET', url)
        placed |= {o['name']: o['id'] for o in page['orders']
                   if o['name'] in missing and o['state'] not in ('failed', 'cancelled')}
        url = page['_links'].get('next')
    for name, g in sel.groupby('order', sort=False):
        if name in orders:
            continue
        if name not in placed:
            site = g.site.iloc[0]
            placed[name] = api('POST', ORDERS, json={
                'name': name, 'order_type': 'partial',
                'products': [{'item_ids': g.scene.tolist(), 'item_type': 'PSScene',
                              'product_bundle': 'analytic_udm2'}],
                'tools': [{'clip': {'aoi': mapping(site_box(cfg, site))}}]})['id']
        orders[name] = placed[name]
        write_atomic(outdir / 'orders.json', json.dumps(orders, indent=1))
        click.echo(f'{name}: {len(g)} scenes, order {orders[name]}')
    click.echo(f'{len(orders)} orders placed')


def delivered(order_id):
    """(state, {scene: (file name, link)}, {file name: checksum}) of one order."""
    o = api('GET', f'{ORDERS}/{order_id}')
    files, sums = {}, {}
    if o['state'] in ('success', 'partial'):
        for r in o['_links'].get('results') or []:
            base = r['name'].rsplit('/', 1)[-1]
            if base.endswith('_AnalyticMS_clip.tif'):
                files[base.split('_3B_')[0]] = (r['name'], r['location'])
            elif base == 'manifest.json':
                m = requests.get(r['location'], timeout=120)
                m.raise_for_status()
                for f in m.json()['files']:
                    sums[f['path'].rsplit('/', 1)[-1]] = f['digests']['md5']
    return o['state'], files, sums


def download(link, md5, path):
    """Fetch to path, going on from a partial file; True if complete and correct."""
    part = path.with_name(path.name + '.part')
    have = part.stat().st_size if part.exists() else 0
    r = requests.get(link, stream=True, timeout=60,
                     headers={'Range': f'bytes={have}-'} if have else {})
    if r.status_code not in (200, 206, 416):
        r.raise_for_status()
    if r.status_code != 416:
        with open(part, 'ab' if r.status_code == 206 else 'wb') as f:
            for block in r.iter_content(2 ** 20):
                f.write(block)
                if stop.is_set():
                    return False
    if md5 is not None:
        h = hashlib.md5()
        with open(part, 'rb') as f:
            while block := f.read(2 ** 22):
                h.update(block)
        if h.hexdigest() != md5:
            part.unlink()  # damaged: start this file again
            return False
    os.replace(part, path)
    return True


def downloader(todo, ready, staging, room):
    """Worker: take scenes from `todo`, put local images on `ready`."""
    while not stop.is_set():
        try:
            site, scene, link, md5, tries = todo.get(timeout=1)
        except queue.Empty:
            continue
        path = staging / site / f'{scene}_4band.tif'
        while not stop.is_set() and not room.acquire(timeout=1):
            pass
        if stop.is_set():
            return
        try:
            ok = path.exists() or download(link, md5, path)
        except (requests.RequestException, OSError) as e:
            ok = False
            if tries >= 5:
                click.echo(f'{scene}: {type(e).__name__}')
        if ok:
            ready.put((site, scene, path))
            continue
        room.release()
        if not stop.is_set():
            stop.wait(min(2 ** tries, 60))
            # links expire, so after a few failures the main loop asks for new ones
            ready.put((site, scene, None)) if tries >= 5 else todo.put(
                (site, scene, link, md5, tries + 1))


@cli.command()
@out_option
@click.option('--staging', type=click.Path(file_okay=False, path_type=Path), default=STAGING,
              show_default=True, help='Where images wait for their mask; needs about 2 GB.')
@click.option('--limit', type=int, default=None, help='Stop after this many scenes.')
def process(outdir, staging, limit):
    """Download, mask and delete, scene by scene, until all are done."""
    from cloud_mask_planet import mask_one
    sel, orders = load(outdir)
    lock = open(outdir / '.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise click.ClickException('already running')
    pause = outdir / 'PAUSE'
    pause.unlink(missing_ok=True)
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    left = {(r.site, r.scene): r.order for r in sel.itertuples()
            if not is_done(mask_path(outdir, r.site, r.scene))}
    absent = outdir / 'unavailable.csv'
    if absent.exists():
        for r in pd.read_csv(absent).itertuples():
            left.pop((r.site, r.scene), None)
    click.echo(f'{len(left):,} of {len(sel):,} scenes to do')
    for site in sel.site.unique():
        (staging / site).mkdir(parents=True, exist_ok=True)
        (outdir / 'ocm' / site).mkdir(parents=True, exist_ok=True)
        for f in (staging / site).glob('*_4band.tif'):  # masked, but not yet deleted
            if is_done(mask_path(outdir, site, f.name[:-len('_4band.tif')])):
                f.unlink()
    todo, ready, room = queue.Queue(), queue.Queue(), threading.Semaphore(IN_HAND)
    workers = [threading.Thread(target=downloader, args=(todo, ready, staging, room), daemon=True)
               for _ in range(DOWNLOADERS)]
    for w in workers:
        w.start()
    queued, failed, looked, n, t0 = set(), {}, 0, 0, time.time()

    def queue_orders():
        """Queue the scenes of finished orders."""
        for name in sorted({o for k, o in left.items() if k not in queued}):
            if name not in orders:
                continue
            try:
                state, files, sums = delivered(orders[name])
            except (requests.RequestException, ValueError):  # try again in a minute
                continue
            if state not in ENDED:
                continue
            for (site, scene), o in list(left.items()):
                if o != name or (site, scene) in queued:
                    continue
                if scene in files:
                    file, link = files[scene]
                    todo.put((site, scene, link, sums.get(file.rsplit('/', 1)[-1]), 0))
                    queued.add((site, scene))
                else:
                    with open(absent, 'a') as f:
                        if f.tell() == 0:
                            f.write('site,scene,order,state\n')
                        f.write(f'{site},{scene},{name},{state}\n')
                    del left[site, scene]
            click.echo(f'{name}: {state}, {len(files)} images')

    try:
        while left and not stop.is_set():
            if pause.exists():
                click.echo('pause asked for')
                stop.set()
                break
            free = shutil.disk_usage(outdir).free / 1e9
            inside = shutil.disk_usage(staging).free / 1e9
            if free < MIN_FREE_GB or inside < MIN_FREE_STAGING_GB:
                click.echo(f'only {free:.0f} GB free, {inside:.0f} GB for images: stopping')
                stop.set()
                break
            if len(queued) < len(left) and time.time() - looked > 60:
                queue_orders()
                looked = time.time()
            try:
                site, scene, path = ready.get(timeout=2)
            except queue.Empty:
                continue
            key, out = (site, scene), mask_path(outdir, site, scene)
            if path is None:  # ask for a new link
                queued.discard(key)
                continue
            try:
                # masking writes many small pieces, which is slow on an external drive: work on the
                # internal disk and copy the finished mask over
                with tempfile.TemporaryDirectory(prefix='site_planet_') as tmp:
                    made = Path(tmp) / 'ocm' / out.name
                    mask_one(path, made)
                    new = out.with_name(out.name + '.new')  # a crash leaves no half mask in place
                    shutil.copyfile(made, new)
                if not is_done(new):
                    raise OSError('mask not readable')
                os.replace(new, out)
            except Exception as e:  # keep the image and go on; a rerun tries again
                failed[key] = repr(e)
                click.echo(f'{scene}: mask failed, image kept: {e!r}')
                left.pop(key), queued.discard(key), room.release()
                continue
            path.unlink()
            room.release()
            left.pop(key), queued.discard(key)
            n += 1
            if n % 25 == 0 or n == limit:
                rate = n / (time.time() - t0) * 3600
                click.echo(f'{time.strftime("%H:%M")} {n:,} done this run, {len(left):,} left, '
                           f'{rate:.0f} per hour')
            if n == limit:
                stop.set()
    except InterruptedError:
        pass
    finally:
        stop.set()
        for w in workers:
            w.join(timeout=90)
    click.echo(f'stopped: {n:,} done this run, {len(left):,} left, {len(failed)} masks failed'
               if left or failed else 'all done')


@cli.command()
@out_option
@click.option('--dest', type=click.Path(file_okay=False, path_type=Path), required=True,
              help='Images go to DEST/<site>/. Must not be the folder that `process` clears.')
@click.option('--site', 'sites', multiple=True, help='Default: all.')
@click.option('--limit', type=int, help='Stop after this many images.')
def images(outdir, dest, sites, limit):
    """Download every ordered image to DEST and keep it."""
    if dest.resolve() == STAGING.resolve():
        raise click.ClickException('`process` deletes from this folder; choose another')
    sel, orders = load(outdir)
    if sites:
        sel = sel[sel.site.isin(sites)]
    dest.mkdir(parents=True, exist_ok=True)
    lock = open(dest / '.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise click.ClickException('already running')
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    # a file gets its final name only after its checksum matched, so its presence means done
    left = {r.scene: (r.order, dest / r.site / f'{r.scene}_4band.tif') for r in sel.itertuples()}
    left = {k: v for k, v in left.items() if not v[1].exists()}
    click.echo(f'{len(left):,} of {len(sel):,} images to do')
    n, wait, absent = 0, 5, set()

    def get(scene, link, md5):
        try:
            return scene, not stop.is_set() and download(link, md5, left[scene][1])
        except (requests.RequestException, OSError) as e:
            return scene, type(e).__name__

    try:
        while len(left) > len(absent) and not stop.is_set():
            before = n
            for name in sorted({o for k, (o, _) in left.items() if k not in absent}):
                try:
                    state, files, sums = delivered(orders[name])  # new links on every pass
                except (requests.RequestException, ValueError):
                    continue
                mine = [k for k, (o, _) in left.items() if o == name]
                if state in ENDED:
                    absent.update(k for k in mine if k not in files)
                mine = [k for k in mine if k in files]
                if limit:
                    mine = mine[:limit - n]
                for k in mine:
                    left[k][1].parent.mkdir(exist_ok=True)
                with ThreadPoolExecutor(DOWNLOADERS) as pool:
                    jobs = [pool.submit(get, k, files[k][1],
                                        sums.get(files[k][0].rsplit('/', 1)[-1])) for k in mine]
                    for job in as_completed(jobs):
                        scene, ok = job.result()
                        if ok is True:
                            del left[scene]
                            n += 1
                        elif not stop.is_set():
                            click.echo(f'{scene}: {ok or "damaged"}, will try again')
                click.echo(f'{time.strftime("%H:%M")} {name}: {n:,} done this run, {len(left):,} left')
                if stop.is_set() or n == limit:
                    stop.set()
                    break
            wait = 5 if n > before else min(wait * 2, 300)
            if len(left) > len(absent):
                stop.wait(wait)
    except InterruptedError:
        pass
    if absent:
        click.echo(f'{len(absent)} not in the finished orders (expired?): {sorted(absent)[:5]}')
    click.echo(f'stopped: {len(left):,} left' if left else 'all done')


@cli.command()
@out_option
@click.option('--images', 'src', type=click.Path(file_okay=False, path_type=Path), required=True,
              help='Folder of DEST/<site>/<scene>_4band.tif, as written by `images`.')
@click.option('--masks', type=click.Path(file_okay=False, path_type=Path), required=True,
              help='Masks go to MASKS/ocm/<site>/<scene>_ocm.tif.')
@click.option('--site', 'sites', multiple=True, help='Default: all.')
@click.option('--device', type=click.Choice(['auto', 'cuda', 'mps', 'cpu']), default='auto',
              show_default=True)
@click.option('--dtype', type=click.Choice(['fp32', 'bf16']), default='fp32', show_default=True,
              help='fp32, as on the Mac (MPS), so the masks are comparable.')
@click.option('--limit', type=int, help='Stop after this many images.')
def mask(outdir, src, masks, sites, device, dtype, limit):
    """Mask downloaded images without deleting them."""
    from cloud_mask_planet import mask_one
    sel, _ = load(outdir)
    if sites:
        sel = sel[sel.site.isin(sites)]
    locks = []  # one per site, so jobs for different sites can run side by side
    for site in sel.site.unique():
        (masks / 'ocm' / site).mkdir(parents=True, exist_ok=True)
        locks.append(open(masks / 'ocm' / site / '.lock', 'w'))
        try:
            fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise click.ClickException(f'already running for {site}')
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    todo = [(r.site, r.scene) for r in sel.itertuples()
            if not is_done(mask_path(masks, r.site, r.scene))]
    have = [(site, scene) for site, scene in todo
            if (src / site / f'{scene}_4band.tif').exists()]
    click.echo(f'{len(todo):,} of {len(sel):,} masks to do, {len(todo) - len(have):,} of them '
               'without an image yet')
    n, failed, t0 = 0, 0, time.time()
    for site, scene in have[:limit]:
        if stop.is_set():
            break
        out = mask_path(masks, site, scene)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            # masking writes many small pieces: work on the node's own disk, then copy over
            with tempfile.TemporaryDirectory(prefix='site_planet_') as tmp:
                made = Path(tmp) / 'ocm' / out.name
                mask_one(src / site / f'{scene}_4band.tif', made, device=device, dtype=dtype)
                new = out.with_name(out.name + '.new')  # a crash leaves no half mask in place
                shutil.copyfile(made, new)
            if not is_done(new):
                raise OSError('mask not readable')
            os.replace(new, out)
        except Exception as e:  # go on; a rerun tries again
            failed += 1
            click.echo(f'{scene}: mask failed: {e!r}')
            continue
        n += 1
        if n % 25 == 0:
            rate = n / (time.time() - t0) * 3600
            click.echo(f'{time.strftime("%H:%M")} {n:,} done this run, {len(have) - n - failed:,} '
                       f'left, {rate:.0f} per hour')
    left = len(todo) - n
    click.echo(f'stopped: {n:,} done this run, {left:,} left, {failed} failed' if left else 'all done')


@cli.command()
@out_option
def pause(outdir):
    """Ask a running `process` to stop."""
    (outdir / 'PAUSE').touch()
    click.echo('it will stop within a minute or two; run `process` to go on')


@cli.command()
@out_option
def status(outdir):
    """Scenes done and orders ready."""
    sel, orders = load(outdir)
    sel['done'] = [mask_path(outdir, r.site, r.scene).exists() for r in sel.itertuples()]
    click.echo(sel.groupby('site', sort=False).done.agg(scenes='size', done='sum').to_string())
    p = outdir / 'unavailable.csv'
    click.echo(f'{len(pd.read_csv(p)) if p.exists() else 0} not delivered')
    states = [api('GET', f'{ORDERS}/{i}')['state'] for i in orders.values()]
    click.echo('orders: ' + ', '.join(f'{states.count(s)} {s}' for s in sorted(set(states))))
    held = list(STAGING.rglob('*.tif*'))
    def size(f):
        try:
            return f.stat().st_size
        except FileNotFoundError:  # finished while being listed
            return 0
    click.echo(f'images on disk: {len(held)} ({sum(map(size, held)) / 1e9:.1f} GB), '
               f'{shutil.disk_usage(outdir).free / 1e9:.0f} GB free')


if __name__ == '__main__':
    cli()
