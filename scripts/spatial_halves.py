#!/usr/bin/env python
"""West/east test of the Planet Mask R-CNN on every training chip, both ways.

The temporal cross-validation tests new dates on the same ground. This is its
counterpart: new ground on the same dates. One model is trained on the west of the
plot and tested on the east (train_west), another the other way round (train_east).

    windows   Testing uses the two standard 512 x 512 px (384 m) windows of a chip,
              the ones the temporal cross-validation is tested on, so the two
              directions together score exactly its windows, dates and labels.
              Each training window is moved away from the dividing line by --buffer
              pixels, so a strip of that width is in neither. The same settings and
              trainer are used; only the window columns differ.
    buffer    128 px (96 m) by default: wider than the largest crown (55 m) plus the
              range of the co-registration shifts (39 m in x), to keep a crown from
              being in the test window on one date and in the training window on
              another. A tag that still touches both is not scored.

    split     write the split file: chips, windows, and labels per window
    check     assert that no pixel and no scored crown is in both training and test,
              and count crowns and event crown-dates in each zone (needs the outlines)
    submit    on gattaca2: queue the unfinished runs as one Slurm array limited to
              --max-gpus tasks; run it again to resume
    train     one direction and seed (what an array task runs), then score
    score     the same, scoring only
    status    which runs are finished
    score-temporal   score a finished temporal cross-validation the same way, keeping
              where each detection is, which the intervals need
    collect   tables of both directions and both pooled, next to the temporal
              cross-validation on the same crown-dates, with intervals from
              resampling blocks of ground and blocks of dates. Needs the outlines and
              classification tables, but no GPU or checkpoints: run it on the Mac.

Settings come from a sourced config (config/spatial_halves_20261012.sh); the chip
set, split file, outlines and classifications are arguments.

    source config/spatial_halves_20261012.sh
    python scripts/spatial_halves.py submit --dry-run
    python scripts/spatial_halves.py submit

then on the Mac:

    F=/Volumes/Earth03/flower
    rsync -a --exclude '*.pth' gattaca2:Documents/tree-flowering/202610_temporal_spatialhalves/ \\
        $F/202610_temporal_spatialhalves/
    python scripts/spatial_halves.py collect --runs $F/202610_temporal_spatialhalves
"""
import functools
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import click

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
# imported before numpy: outside a Slurm job it limits the math threads, which the
# gattaca2 login node needs
import temporal_repeats as tr  # noqa: E402

# direction: (standard window on the training side, on the test side)
DIRECTIONS = {'train_west': ('left', 'right'), 'train_east': ('right', 'left')}
SPLIT = 'config/spatial_halves/split_20261012.csv'
SIZE = 512
BUFFER = 128
JOB = 'spatial_halves'
EPOCHS = '12,20'
# Easting where the drone classifier's own held-out polygons start
# (vicente_202509/geo_folds.csv); its training polygons end at 626,543.9.
DRONE_HOLDOUT_X = 626523.1
AREA_BINS = [36, 100, 200, 400, 1e9]


# ---- the split --------------------------------------------------------------

def windows(h, w, direction, buffer, size=SIZE):
    """((r0, r1, c0, c1) of the training window, the same of the test window)."""
    import train_planet_image_maskrcnn as tp
    own, other = DIRECTIONS[direction]
    split_window = getattr(tp, '_standard_split_window', tp._split_window)
    r0, r1, c0, c1 = split_window(h, w, own, size)
    move = -buffer if own == 'left' else buffer
    c0, c1 = c0 + move, c1 + move
    if buffer < 0 or c0 < 0 or c1 > w:
        raise click.ClickException(f'a buffer of {buffer} px does not fit a chip of {w} px')
    return (r0, r1, c0, c1), split_window(h, w, other, size)


def read_split(path):
    """(chip list, buffer in px) of a split file."""
    import pandas as pd
    t = pd.read_csv(path)
    buffer = t.buffer_px.unique()
    if len(buffer) != 1 or t.chip.duplicated().any():
        raise click.ClickException(f'{path}: expected one row per chip and one buffer')
    return list(t.chip), int(buffer[0])


def use_split(direction, buffer, chips):
    """Make the trainer's default split (train 'left', test 'right') this one. The
    trainer looks both functions up in its module, so nothing else changes."""
    import train_planet_image_maskrcnn as tp
    if not hasattr(tp, '_standard_split_window'):
        tp._standard_split_window = tp._split_window
        tp._standard_list_chips = tp.list_chips

    def split_window(h, w, split, size):
        return windows(h, w, direction, buffer, size)[{'left': 0, 'right': 1}[split]]

    def list_chips(img_dir, chip_names=None):
        return tp._standard_list_chips(img_dir, chips if chip_names is None else chip_names)

    tp._split_window, tp.list_chips = split_window, list_chips
    return tp


# ---- settings ---------------------------------------------------------------

def shared(f):
    for o in (
        click.option('--epochs', default=EPOCHS, show_default=True,
                     help='Epochs whose score maps are kept. 12 is the epoch the temporal '
                          'results use; 20 has its number of gradient steps, since there '
                          'is one training window per chip here and not two.'),
        click.option('--runs', type=click.Path(file_okay=False, path_type=Path), default=None,
                     help='Output root. Default: $SPATIAL_HALVES_RUNS.'),
        click.option('--split', 'split_csv', type=click.Path(dir_okay=False, path_type=Path),
                     default=None, help='Split file, which is also the chip list. Default: '
                                        f'$SPATIAL_HALVES_SPLIT or {SPLIT}.'),
        click.option('--chips', default=None, help='Chip set, which holds the labels. '
                                                   'Default: $TEMPORAL_CHIPS.'),
    ):
        f = o(f)
    return f


seeds_option = click.option('--seeds', default='1', show_default=True, callback=tr.parse_seeds,
                            help='Training seeds; each adds one run in each direction.')
outlines_option = click.option(
    '--outlines', multiple=True, type=click.Path(exists=True, path_type=Path),
    help='Dated crown outlines (repeatable). Default: those of plot_spatial_eval.py.')
class_option = click.option(
    '--classifications', multiple=True, type=click.Path(exists=True, path_type=Path),
    help='Per-crown drone classification tables, phantom then mavic (repeatable). '
         'Default: results/crown_classifications{,_mavic}.nc4.')


def split_path(path):
    path = Path(path or os.environ.get('SPATIAL_HALVES_SPLIT') or SPLIT)
    if not path.exists():
        raise click.ClickException(f'{path} is missing; make it with the split command')
    return path


def resolve(chips, split_csv, runs):
    chips = str(chips or tr.env('TEMPORAL_CHIPS')).rstrip('/')
    return chips, split_path(split_csv), Path(runs or tr.env('SPATIAL_HALVES_RUNS')).absolute()


def settings(chips, split_csv, direction, seed):
    """What a trained run depends on. The chip set goes in by name, since jobs read a
    staged copy."""
    return {'split_sha256': hashlib.sha256(split_csv.read_bytes()).hexdigest(),
            'chips': Path(chips).name, 'direction': direction,
            'epoch_grid': tr.env('SPATIAL_HALVES_EPOCH_GRID'),
            'train_args': f"{tr.env('TEMPORAL_TRAIN_ARGS')} --seed {seed}".split()}


def score_settings(want, epochs):
    return {**want, 'epochs': [int(e) for e in epochs.split(',')]}


def unfinished(chips, split_csv, runs, epochs, seeds):
    """(direction, seed) of every unfinished run, with ('temporal', 0) for scoring the
    finished temporal cross-validation at epoch 12 for the comparison."""
    todo = [] if (runs / 'temporal_e012.npz').exists() else [('temporal', 0)]
    for s in seeds:
        for d in DIRECTIONS:
            want = settings(chips, split_csv, d, s)
            if not tr.is_done(runs / f'{d}_s{s}/scores', score_settings(want, epochs)):
                todo.append((d, s))
    return todo


@click.group()
def cli():
    pass


@cli.command()
@click.argument('out', type=click.Path(dir_okay=False, path_type=Path))
@click.option('--chips', required=True, help='Chip set.')
@click.option('--chip-list', type=click.Path(exists=True, dir_okay=False), default=None,
              help='Use only these chips, one .tif name per line. Default: all.')
@click.option('--buffer', default=BUFFER, show_default=True, help='Pixels of 0.75 m.')
def split(out, chips, chip_list, buffer):
    """Write the split file OUT."""
    import numpy as np
    import pandas as pd
    import rasterio
    from PIL import Image
    import train_planet_image_maskrcnn as tp
    from make_temporal_folds import chip_dates
    names = Path(chip_list).read_text().split() if chip_list else None
    dates = chip_dates(chips).set_index('chip')
    rows = []
    for mask_file, img_file in tp.list_chips(chips, names):
        with rasterio.open(img_file) as src:
            h, w = src.height, src.width
        mask = np.array(Image.open(mask_file)) == 255
        chip = os.path.basename(img_file)
        d = dates.loc[chip.replace('.tif', '')]
        row = dict(chip=chip, planet_date=d.planet_date.strftime('%Y-%m-%d'),
                   drone_dates=';'.join(x.strftime('%Y-%m-%d') for x in d.drone_dates),
                   buffer_px=buffer)
        for name in DIRECTIONS:
            for part, (r0, r1, c0, c1) in zip(('train', 'test'), windows(h, w, name, buffer)):
                row[f'{name}_{part}_cols'] = f'{c0}:{c1}'
                row[f'{name}_{part}_labels'] = len(tp.binary_mask_to_instances(
                    mask[r0:r1, c0:c1].astype(np.uint8), 64))
        rows.append(row)
    t = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    click.echo(f'{out}: {len(t)} chips, buffer {buffer} px ({buffer * 0.75:g} m)')
    click.echo(t.filter(like='labels').sum().to_string())


# ---- gattaca2 ---------------------------------------------------------------

@cli.command()
@click.argument('direction', type=click.Choice(list(DIRECTIONS)))
@click.argument('seed', type=int)
@click.option('--chip-dir', default=None, help='Staged copy of the chip set.')
@click.option('--device', default='cuda', show_default=True, help='Device for scoring.')
@shared
@click.pass_context
def train(ctx, direction, seed, chip_dir, device, chips, split_csv, runs, epochs):
    """Train one model and score it, unless that is done."""
    chips, split_csv, runs = resolve(chips, split_csv, runs)
    names, buffer = read_split(split_csv)
    run, want = runs / f'{direction}_s{seed}', settings(chips, split_csv, direction, seed)
    if tr.is_done(run, want):
        click.echo(f'{run} is trained')
    else:
        # In a process of its own, so that the changed windows cannot reach scoring.
        run.mkdir(parents=True, exist_ok=True)
        if (run / 'metrics.jsonl').exists():
            (run / 'metrics.jsonl').rename(run / f'metrics_interrupted_{int(time.time())}.jsonl')
        (run / 'spatial_split.json').write_text(json.dumps(
            dict(direction=direction, buffer_px=buffer, n_chips=len(names),
                 split=str(split_csv)), indent=1))
        t0 = time.time()
        tr.call([sys.executable, __file__, 'run-trainer', direction, split_csv, '--',
                 chip_dir or chips, run, '--num-epochs', want['epoch_grid'].split(',')[-1],
                 '--save-epochs', want['epoch_grid'], *want['train_args']])
        tr.mark_done(run, want, minutes=round((time.time() - t0) / 60, 1))
    ctx.invoke(score, direction=direction, seed=seed, chip_dir=chip_dir, device=device,
               chips=chips, split_csv=split_csv, runs=runs, epochs=epochs)


@cli.command('run-trainer', hidden=True)
@click.argument('direction', type=click.Choice(list(DIRECTIONS)))
@click.argument('split_csv', type=click.Path(exists=True, path_type=Path))
@click.argument('args', nargs=-1, type=click.UNPROCESSED)
def run_trainer(direction, split_csv, args):
    """train_planet_image_maskrcnn.py ARGS with this split's windows and chips."""
    names, buffer = read_split(split_csv)
    tp = use_split(direction, buffer, names)
    left, right = (tp._split_window(820, 1468, x, SIZE) for x in ('left', 'right'))
    click.echo(f'{direction}: {len(names)} chips, training columns {left[2]}-{left[3]}, '
               f'test columns {right[2]}-{right[3]}')
    assert max(right[2] - left[3], left[2] - right[3]) == buffer
    # the trainer logs this window as 'right'; it is the standard test window
    tp.main.main(args=list(args), standalone_mode=False)


@cli.command()
@click.argument('direction', type=click.Choice(list(DIRECTIONS)))
@click.argument('seed', type=int)
@click.option('--chip-dir', default=None, help='Staged copy of the chip set.')
@click.option('--device', default='cuda', show_default=True)
@shared
def score(direction, seed, chip_dir, device, chips, split_csv, runs, epochs):
    """Score one trained model on the other half, over the epoch grid."""
    chips, split_csv, runs = resolve(chips, split_csv, runs)
    names, _ = read_split(split_csv)
    run, trained = runs / f'{direction}_s{seed}', settings(chips, split_csv, direction, seed)
    want = score_settings(trained, epochs)
    if tr.is_done(run / 'scores', want):
        click.echo(f'{run} is scored')
        return
    if not tr.is_done(run, trained):
        raise click.ClickException(f'{run} is not trained')
    grid = [int(e) for e in trained['epoch_grid'].split(',')]
    if not set(want['epochs']) <= set(grid):
        raise click.ClickException(f'--epochs {epochs} are not all in the epoch grid')
    (run / 'scores').mkdir(exist_ok=True)
    per_epoch = {}
    for e in grid:
        cache, per_epoch[e] = score_windows(run / f'epoch_{e:03d}.pth', chip_dir or chips,
                                            names, (DIRECTIONS[direction][1],), device)
        click.echo(f'epoch {e}: ' + summary_line(per_epoch[e]))
        if e in want['epochs']:
            save_cache(run / f'scores/e{e:03d}.npz', [cache])
    (run / 'scores/metrics.json').write_text(json.dumps(per_epoch, indent=1))
    tr.mark_done(run / 'scores', want)


def summary_line(m):
    return (f"map_50 {m['test_map/map_50']:.4f}  iou {m['test_iou']:.4f}  "
            f"P/R {m['test_event/precision']:.3f}/{m['test_event/recall']:.3f}")


def score_windows(checkpoint, chip_dir, chips, split, device_name):
    """Score a checkpoint on the standard windows `split` of `chips`, as
    plot_temporal_eval.run_inference does, and also keep where each detection and each
    label is. Returns (cache, metrics)."""
    import numpy as np
    import torch
    import eval_temporal_cv as etc
    import train_planet_image_maskrcnn as tp
    device = torch.device(device_name)
    torch.manual_seed(0)
    model, params, predict = etc.load_fold_model(checkpoint, device)
    trained = set(params.get('train_chips') or []) & set(chips)
    if trained:
        raise click.ClickException(f'{checkpoint} was trained on {len(trained)} of these chips')
    ds = tp.PlanetMaskRCNNDataset(
        str(chip_dir), split=split, size=params['size'],
        min_instance_size=params['min_instance_size'], use_ocm_masks=params['use_ocm_masks'],
        channel_kinds=params.get('channel_kinds', ('red', 'green', 'blue')),
        chip_names=chips, stretch=params.get('stretch'))
    acc = etc.Accumulator(device)
    c = {k: [] for k in ('chips', 'windows', 'score', 'gt', 'clear', 'det_scores', 'det_tp',
                         'det_window', 'det_row', 'det_col', 'lab_window', 'lab_row',
                         'lab_col', 'lab_px', 'lab_score')}

    def centers(masks):
        m = masks.float()
        px = m.sum(dim=(1, 2)).clamp(min=1)
        axis = torch.arange(m.shape[-1], device=device, dtype=torch.float32)
        return ((m.sum(dim=2) * axis).sum(1) / px).tolist(), \
            ((m.sum(dim=1) * axis).sum(1) / px).tolist()

    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,
                                         collate_fn=tp.collate_fn)
    with torch.no_grad():
        for i, (imgs, targets) in enumerate(loader):
            file_idx, window = ds.items[i]
            chip = os.path.basename(ds.img_files[file_idx])
            imgs = [x.to(device) for x in imgs]
            pred = predict(model, imgs, targets, device, score_thresh=0.5,
                           use_ocm_masks=True)[0]
            t = targets[0]
            gt = {'masks': t['masks'].to(device).bool(), 'labels': t['labels'].to(device),
                  'boxes': t['boxes'].to(device)}
            clear = t['clear_mask'].to(device).bool()
            score = torch.zeros(imgs[0].shape[-2:], device=device)
            for m, s in zip(pred['masks'], pred['scores']):
                score = torch.where(m & (s > score), s, score)
            gt_any = gt['masks'].any(dim=0) if len(gt['masks']) else torch.zeros_like(clear)
            hit = score > 0
            cls = tp.classify_instances_torch(gt['masks'], pred['masks'], pred['scores'],
                                              iou_thresh=0.5)
            acc.update(chip, pred, gt, {
                'tp': cls['pred_labels'].count('TP'), 'fp': cls['pred_labels'].count('FP'),
                'fn': cls['gt_labels'].count('FN'),
                'inter_px': int((hit & gt_any & clear).sum()),
                'union_px': int(((hit | gt_any) & clear).sum())})
            c['chips'].append(chip)
            c['windows'].append(window)
            c['score'].append(score.cpu().numpy().astype(np.float16))
            c['gt'].append(gt_any.cpu().numpy())
            c['clear'].append(clear.cpu().numpy())
            scores = pred['scores'].cpu().tolist()
            c['det_scores'] += scores
            c['det_tp'] += [x == 'TP' for x in cls['pred_labels']]
            c['det_window'] += [i] * len(scores)
            found = dict(zip(cls['pred_to_gt'], scores))  # label -> score of its match
            n = len(gt['masks'])
            c['lab_window'] += [i] * n
            c['lab_score'] += [found.get(j, 0.0) for j in range(n)]
            c['lab_px'] += gt['masks'].sum(dim=(1, 2)).tolist() if n else []
            for name, masks in (('det', pred['masks']), ('lab', gt['masks'])):
                row, col = centers(masks) if len(masks) else ([], [])
                c[f'{name}_row'] += row
                c[f'{name}_col'] += col
    m = acc.compute()
    types = dict(det_tp=bool, det_window=int, lab_window=int, lab_px=int)
    return {k: np.stack(v) if k in ('score', 'gt', 'clear') else np.array(v, types.get(k))
            for k, v in c.items()}, m


def pool(caches):
    """Several caches as one: window numbers continue from one to the next."""
    import numpy as np
    out, n = {k: [] for k in caches[0]}, 0
    for c in caches:
        for k in c:
            out[k].append(c[k] + n if k.endswith('_window') else c[k])
        n += len(c['chips'])
    return {k: np.concatenate(v) for k, v in out.items()}


def save_cache(path, caches):
    """n_gt_bin is there so that temporal_repeats.score_cut_metrics can read it."""
    import numpy as np
    c = pool(caches)
    np.savez_compressed(path, **c, n_gt_bin=json.dumps({'all': len(c['lab_window'])}))


def load_cache(path):
    import numpy as np
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files if k != 'n_gt_bin'}


@cli.command('score-temporal')
@click.argument('out', type=click.Path(dir_okay=False, path_type=Path))
@click.option('--chips', required=True)
@click.option('--folds', required=True, type=click.Path(exists=True, dir_okay=False))
@click.option('--runs', required=True, type=click.Path(exists=True, path_type=Path),
              help='Folder with fold<K>/epoch_NNN.pth.')
@click.option('--epoch', default=12, show_default=True)
@click.option('--device', default='cuda', show_default=True)
@click.option('--fold', 'only', type=int, multiple=True,
              help='Score only these folds now (repeatable). Folds are kept in '
                   'OUT_fold<K>.npz and pooled into OUT once all are there.')
def score_temporal(out, chips, folds, runs, epoch, device, only):
    """Score each fold's model on its held-out chips, both windows, into OUT."""
    import pandas as pd
    t = pd.read_csv(folds)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = {k: out.with_name(f'{out.stem}_fold{k}.npz') for k in sorted(t.fold.unique())}
    for k, path in parts.items():
        if path.exists() or (only and k not in only):
            continue
        cache, m = score_windows(runs / f'fold{k}/epoch_{epoch:03d}.pth', chips,
                                 sorted(t.chip[t.fold == k]), ('left', 'right'), device)
        click.echo(f'fold {k}: ' + summary_line(m))
        save_cache(path, [cache])
    left = [k for k, path in parts.items() if not path.exists()]
    if left:
        click.echo(f'still to score: folds {left}')
        return
    save_cache(out, [load_cache(path) for path in parts.values()])
    for path in parts.values():
        path.unlink()
    click.echo(f'wrote {out}')


@cli.command()
@seeds_option
@shared
def status(seeds, chips, split_csv, runs, epochs):
    """Show the unfinished runs."""
    chips, split_csv, runs = resolve(chips, split_csv, runs)
    todo = unfinished(chips, split_csv, runs, epochs, seeds)
    n = 2 * len(seeds) + 1
    click.echo(f'{runs}: {n - len(todo)} of {n} tasks finished')
    for d, s in todo:
        if d == 'temporal':
            click.echo('  to do: score the temporal cross-validation')
            continue
        done = tr.is_done(runs / f'{d}_s{s}', settings(chips, split_csv, d, s))
        click.echo(f'  to do: {d} seed {s}' + (' (trained, not scored)' if done else ''))


@cli.command()
@seeds_option
@shared
@click.option('--max-gpus', type=click.IntRange(1, 2), default=2, show_default=True,
              help='Array tasks (one GPU each) at a time. The limit on gattaca2 is 2 per '
                   'user, shared with every other job; use 1 to leave a GPU free.')
@click.option('--after', default=None, help='Slurm job ids, colon-separated: start once these '
                                             'have ended.')
@click.option('--account', default='tree-monitoring', show_default=True)
@click.option('--dry-run', is_flag=True, help='Print the sbatch command only.')
def submit(seeds, chips, split_csv, runs, epochs, max_gpus, after, account, dry_run):
    """Queue the unfinished runs."""
    chips, split_csv, runs = resolve(chips, split_csv, runs)
    tr.env('TEMPORAL_LOCAL')
    todo = unfinished(chips, split_csv, runs, epochs, seeds)
    if not todo:
        click.echo('Nothing to do: every run is trained and scored')
        return
    path = runs / f'tasks_{time.strftime("%Y%m%dT%H%M%S")}.txt'
    # sbatch --export splits on commas, so the epochs go with ':'
    exports = ','.join(['ALL', f'HALVES_CHIPS={chips}', f'HALVES_SPLIT={split_csv}',
                        f'HALVES_RUNS={runs}', f'HALVES_EPOCHS={epochs.replace(",", ":")}',
                        f'HALVES_TASKS={path}'])
    cmd = ['sbatch', '--parsable', '-A', account, f'--job-name={JOB}',
           f'--array=0-{len(todo) - 1}%{max_gpus}', f'--export={exports}',
           *([f'--dependency=afterany:{after}'] if after else []),
           str(SCRIPTS / 'slurm/planet_spatial_halves.sh')]
    click.echo(f'{path}: ' + '; '.join(f'{d} {s}' for d, s in todo))
    click.echo('+ ' + ' '.join(cmd))
    if dry_run:
        return
    queued = subprocess.run(['squeue', '-h', '-u', os.environ['USER'], '-n', JOB, '-o',
                             '%i %j %T'], check=True, capture_output=True, text=True).stdout
    if queued.strip():
        raise click.ClickException(f'already queued or running, not adding:\n{queued}')
    Path('logs').mkdir(exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'{d} {s}\n' for d, s in todo))
    out = subprocess.run(cmd, check=True, capture_output=True, text=True,
                         env=tr.SBATCH_ENV).stdout
    click.echo(f'submitted {out.strip().split(";")[0]}')


# ---- crowns -----------------------------------------------------------------

def coreg_records(chips):
    """The co-registration record of each chip that plot_spatial_eval.crown_table uses,
    with the date of its flight."""
    import pandas as pd
    log = pd.DataFrame(json.loads((Path(chips) / 'coreg_log.json').read_text()))
    log = log[log.coreg_ok].drop_duplicates('scene').set_index('scene')
    return log.assign(day=log.label.str.extract(r'(\d{4}_\d{2}_\d{2})', expand=False))


def use_outlines(outlines, chips, names):
    """Set the outlines and read them once, only for the flights of these chips: all
    dates together take several GB."""
    import plot_spatial_eval as pse
    if outlines:
        pse.DATED_CROWNS = tuple(outlines)
    rec = coreg_records(chips)
    days = sorted(rec.day[[c.replace('.tif', '') for c in names]].unique())

    @functools.lru_cache
    def load_dated_crowns():
        import geopandas as gpd
        import pandas as pd
        where = 'date IN ({})'.format(', '.join(f"'{d}'" for d in days))
        crowns = pd.concat([gpd.read_file(p, where=where, columns=['tag', 'date', 'area', 'latin'])
                            for p in pse.DATED_CROWNS], ignore_index=True)
        crowns['tag'] = pd.to_numeric(crowns.tag, errors='coerce')
        return crowns.drop_duplicates(['tag', 'date', 'area'])

    pse.load_dated_crowns = load_dated_crowns


def crown_extents(chips, names):
    """Bounding box, in chip pixels, of every outline of each chip's flight, moved by
    the chip's co-registration shift as the labels were."""
    import pandas as pd
    import rasterio
    import plot_spatial_eval as pse
    log = coreg_records(chips)
    crowns = pse.load_dated_crowns()
    bounds, by_date = crowns.bounds, crowns.groupby('date').indices
    out = []
    for chip in names:
        rec = log.loc[chip.replace('.tif', '')]
        with rasterio.open(Path(chips) / chip) as src:
            t, h, w = src.transform, src.height, src.width
        i = by_date[rec.day]
        b = bounds.iloc[i]
        out.append(pd.DataFrame(dict(
            chip=chip, date=rec.day, tag=crowns.tag.values[i], latin=crowns.latin.values[i],
            c0=(b.minx.values + rec.x_shift_m - t.c) / t.a,
            c1=(b.maxx.values + rec.x_shift_m - t.c) / t.a,
            r0=(b.maxy.values + rec.y_shift_m - t.f) / t.e,
            r1=(b.miny.values + rec.y_shift_m - t.f) / t.e, h=h, w=w, left=t.c, res=t.a)))
    return pd.concat(out, ignore_index=True)


def touching(ext, box):
    """Tags whose outline's bounding box meets the window `box` on any chip."""
    r0, r1, c0, c1 = box
    return set(ext.tag[(ext.c1 > c0) & (ext.c0 < c1) & (ext.r1 > r0) & (ext.r0 < r1)].dropna())


def split_checks(ext, buffer):
    """Assert the split; {direction: tags in the training window on any chip}."""
    shapes = ext[['h', 'w', 'left', 'res']].drop_duplicates()
    # one grid, so that a window is the same ground on every chip
    assert len(shapes) == 1, f'the chips are on {len(shapes)} grids'
    h, w = shapes.h.iloc[0], shapes.w.iloc[0]
    seen = {}
    for d in DIRECTIONS:
        tr_box, te_box = windows(h, w, d, buffer)
        gap = max(te_box[2] - tr_box[3], tr_box[2] - te_box[3])
        assert gap == buffer, f'{d}: the windows are {gap} px apart, not {buffer}'
        seen[d] = touching(ext, tr_box)
    return seen


@cli.command()
@shared
@outlines_option
@class_option
@click.option('--out', type=click.Path(dir_okay=False, path_type=Path), default=None,
              help='Also write the counts as CSV.')
def check(chips, split_csv, runs, epochs, outlines, classifications, out):
    """Assert the split and count crowns and events in every zone."""
    import numpy as np
    import pandas as pd
    import rasterio
    from PIL import Image
    from rasterio.features import rasterize
    import train_planet_image_maskrcnn as tp
    import plot_spatial_eval as pse
    chips = str(chips or tr.env('TEMPORAL_CHIPS'))
    names, buffer = read_split(split_path(split_csv))
    use_outlines(outlines, chips, names)
    ext = crown_extents(chips, names)
    seen = split_checks(ext, buffer)
    h, w, res = int(ext.h[0]), int(ext.w[0]), ext.res[0]
    size = ext.assign(cw=(ext.c1 - ext.c0) * res)
    shift = size.groupby('tag').c0.agg(lambda v: v.max() - v.min()) * res
    click.echo(f'{len(names)} chips on one grid; buffer {buffer} px = {buffer * res:g} m; '
               f'widest outline {size.cw.max():.1f} m; west edge of an outline moves by '
               f'{shift.quantile(.99):.1f} m (99th percentile over tags)')
    # crown-dates over the whole chip: event, clear, and the zone that holds the crown
    probs = pd.concat([drone_probs(f) for f in class_paths(classifications)])
    probs = probs[~probs.index.duplicated()]
    log, crowns = coreg_records(chips), pse.load_dated_crowns()
    spans, table = [], []
    for chip in names:
        rec, e = log.loc[chip.replace('.tif', '')], ext[ext.chip == chip]
        with rasterio.open(Path(chips) / chip) as src:
            t = src.transform
        mask = np.array(Image.open(Path(chips) / chip.replace('.tif', '.mask.png'))) == 255
        clear = tp._load_clear_mask(str(Path(chips) / chip), mask.shape)
        geoms = crowns.geometry[crowns.date == e.date.iloc[0]].translate(
            rec.x_shift_m, rec.y_shift_m)
        ids = rasterize(((g, i + 1) for i, g in enumerate(geoms)), out_shape=(h, w),
                        transform=t, fill=0, dtype='int32').ravel()
        n = np.bincount(ids, minlength=len(geoms) + 1)[1:]
        frac = [np.bincount(ids, weights=a.ravel(), minlength=len(geoms) + 1)[1:]
                / np.maximum(n, 1) for a in (mask, clear)]
        table.append(e.assign(px=n, gt_frac=frac[0], clear_frac=frac[1]))
        # labels are connected blobs that can join crowns; none may reach over the buffer
        from scipy import ndimage
        blob, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        for s in ndimage.find_objects(blob):
            spans.append((s[1].start, s[1].stop))
    t = pd.concat(table, ignore_index=True)
    t = t[(t.px >= 64) & (t.clear_frac >= 1)].join(probs, on=['tag', 'date'])
    t['kind'] = np.where(t.gt_frac < 0.5, 'none', np.where(
        t.flowering_probability >= t.deciduous_probability, 'flowering', 'leafless'))
    spans = np.array(spans)
    rows = []
    for d in DIRECTIONS:
        trb, teb = windows(h, w, d, buffer)
        inside = {k: (t.c0 >= b[2]) & (t.c1 <= b[3]) & (t.r0 >= b[0]) & (t.r1 <= b[1])
                  for k, b in (('train', trb), ('test', teb))}
        lo, hi = sorted((trb[2], trb[3], teb[2], teb[3]))[1:3]
        in_rows = (t.r0 < trb[1]) & (t.r1 > trb[0])
        inside['buffer (any part)'] = in_rows & (t.c1 > lo) & (t.c0 < hi)
        drop = t.tag.isin(seen[d])
        scored = set(t.tag[inside['test'] & ~drop])
        assert not scored & seen[d], f'{d}: a scored crown is in training'
        inside['test, dropped: tag also in training'] = inside['test'] & drop
        inside['test'] &= ~drop
        both = ((spans[:, 0] < lo) & (spans[:, 1] > hi)).sum()
        click.echo(f'{d}: training columns {trb[2]}-{trb[3]}, test {teb[2]}-{teb[3]}; no pixel '
                   f'in both, no scored crown in training; {both} of {len(spans)} label blobs '
                   'reach across the whole buffer')
        for zone, m in inside.items():
            k = t.kind[m].value_counts()
            rows.append(dict(direction=d, zone=zone, crowns=t.tag[m].nunique(),
                             crown_dates=int(m.sum()), leafless=k.get('leafless', 0),
                             flowering=k.get('flowering', 0)))
    rows = pd.DataFrame(rows)
    click.echo('\nFully clear crown-dates of at least 64 px\n' + rows.to_string(index=False))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(out, index=False)


def class_paths(classifications):
    return list(classifications) or [
        tr.FLOWER / 'results' / f for f in ('crown_classifications.nc4',
                                            'crown_classifications_mavic.nc4')]


def drone_probs(path):
    import pandas as pd
    import xarray as xr
    p = xr.open_dataset(path)[['flowering_probability', 'deciduous_probability']]
    p = p.to_dataframe().reset_index()
    p['date'] = pd.to_datetime(p.date).dt.strftime('%Y_%m_%d')
    return p.set_index(['tag', 'date'])[['flowering_probability', 'deciduous_probability']]


# ---- results ----------------------------------------------------------------

def crown_dates(cache_path, chips, ext, min_clear, classifications, cut=0.5):
    """temporal_repeats.crown_rows of a cache, with each crown's species, area and
    place, and whether it is also detected counting only scores >= cut."""
    import numpy as np
    import plot_spatial_eval as pse
    cr = tr.crown_rows(cache_path, chips, min_clear, class_paths(classifications))
    z = np.load(cache_path, allow_pickle=False)
    z = {k: z[k] for k in ('chips', 'windows', 'score', 'gt', 'clear')}
    s = np.where(z['score'] >= cut, z['score'], 0)
    high = pse.crown_table(z['chips'], z['windows'], s, z['gt'], z['clear'], chip_dir=chips,
                           min_clear=min_clear)
    assert (high.tag.fillna(-1).values == cr.tag.fillna(-1).values).all()
    cr['det_s50'] = high.pred_frac.values >= 0.5
    cr['area_m2'] = cr.px * ext.res.iloc[0] ** 2
    g = ext.groupby('tag')
    place = (g[['c0', 'c1', 'r0', 'r1']].median())
    cr = cr.join(((place.c0 + place.c1) / 2).rename('col'), on='tag')
    cr = cr.join(((place.r0 + place.r1) / 2).rename('row'), on='tag')
    return cr.join(g.latin.first(), on='tag').reset_index(drop=True)


def date_blocks(chips_of, folds_csv):
    """The block of dates (at most 14 days, whole flights) of each chip."""
    import pandas as pd
    return pd.Series(chips_of).map(pd.read_csv(folds_csv).set_index('chip').block).values


class Metrics:
    """The metrics of one set of crown-dates, detections and labels, as a function of
    a weight per resampling unit."""

    def __init__(self, cr, det, lab, unit):
        self.cr, self.det, self.lab = cr, det.sort_values('score', ascending=False), lab
        self.unit = unit

    def __call__(self, weight=None):
        import numpy as np
        from sklearn.metrics import average_precision_score, roc_auc_score
        placed = self.unit in self.det
        w, dw, lw = (np.ones(len(t)) if weight is None or self.unit not in t
                     else weight[t[self.unit].values] for t in (self.cr, self.det, self.lab))

        def mean(v, m):
            return float((v[m] * w[m]).sum() / w[m].sum()) if w[m].sum() else np.nan

        cr, out = self.cr, {}
        for sfx, d in (('', cr.det.values), ('_s50', cr.det_s50.values)):
            for k in ('leafless', 'flowering'):
                out[f'{k}_recall{sfx}'] = mean(d, (cr.kind == k).values)
            out[f'false_alarm_rate{sfx}'] = mean(d, (cr.kind == 'none').values)
            out[f'flagged_precision{sfx}'] = mean(cr.event.values, d)
        use = w > 0
        y = cr.event.values[use]
        if 0 < y.sum() < len(y):
            s = cr.score_mean.values[use]
            out['crown_ap'] = average_precision_score(y, s, sample_weight=w[use])
            out['crown_auroc'] = roc_auc_score(y, s, sample_weight=w[use])
        if weight is not None and not placed:
            return out
        hit, n = self.det.tp.values, lw.sum()
        tp, all_ = np.cumsum(hit * dw), np.cumsum(dw)
        prec = tp / np.maximum(all_, 1e-9)
        if n and len(tp):
            out['detection_ap50'] = float(np.sum(
                np.diff(np.concatenate([[0], tp / n]))
                * np.maximum.accumulate(prec[::-1])[::-1]))
            for sfx, cut in (('', 0), ('_s50', 0.5)):
                i = int((self.det.score.values >= cut).sum()) - 1
                out[f'detection_precision{sfx}'] = prec[i] if i >= 0 else np.nan
                out[f'detection_recall{sfx}'] = tp[i] / n if i >= 0 else 0.0
        return out


def tables(z, cr, block_px, folds_csv):
    """(crown-dates, detections, labels) of a cache, each with its block of ground and
    of dates, and its window."""
    import pandas as pd
    import train_planet_image_maskrcnn as tp
    dates = date_blocks(z['chips'], folds_csv)
    det = pd.DataFrame(dict(score=z['det_scores'], tp=z['det_tp'], i=z['det_window']))
    lab = pd.DataFrame(dict(i=z['lab_window']))
    placed = 'det_row' in z  # older caches do not say where a detection is
    if placed:
        lab['score'], lab['px'] = z['lab_score'], z['lab_px']
        for t, k in ((det, 'det'), (lab, 'lab')):
            t['row'], t['col'] = z[f'{k}_row'], z[f'{k}_col']
    corner = {w: tp._split_window(820, 1468, w, SIZE) for w in ('left', 'right')}
    for t in (det, lab):
        t['chip'], t['window'] = z['chips'][t.i], z['windows'][t.i]
        if placed:
            t['row'] += t.window.map(lambda w: corner[w][0]).astype(float)
            t['col'] += t.window.map(lambda w: corner[w][2]).astype(float)
        t['date_block'] = dates[t.i]
    cr = cr.assign(date_block=date_blocks(cr.chip, folds_csv))
    for t in (cr, det, lab) if placed else (cr,):
        c0 = t.window.map(lambda w: corner[w][2])
        n = -(-SIZE // block_px)
        # windows are cut into squares, so a block never crosses the dividing line
        b = ((t.col - c0) // block_px).clip(0, n - 1), ((t.row - corner['left'][0])
                                                        // block_px).clip(0, n - 1)
        t['ground_block'] = ((t.window == 'right') * n * n + b[0] * n + b[1]).astype(int)
    return cr, det, lab


def intervals(parts, n_boot, seed=0):
    """Rows of value and 95% interval per run, metric and resampling unit, plus the
    difference of the first two runs, resampled together. parts: {run: (cr, det, lab)}
    over the same windows."""
    import numpy as np
    import pandas as pd
    rows, rng = [], np.random.default_rng(seed)
    for unit in ('ground_block', 'date_block'):
        m = {k: Metrics(*p, unit) for k, p in parts.items()}
        ids = np.unique(np.concatenate([t[unit].unique() for p in parts.values() for t in p
                                        if unit in t]))
        draws = {k: [] for k in m}
        for _ in range(n_boot):
            w = np.bincount(rng.choice(ids, len(ids)), minlength=ids.max() + 1).astype(float)
            for k, f in m.items():
                draws[k].append(f(w))
        val = {k: pd.Series(f()) for k, f in m.items()}
        dr = {k: pd.DataFrame(d) for k, d in draws.items()}
        if len(m) > 1:
            a, b = list(m)[:2]
            val[f'{a} - {b}'], dr[f'{a} - {b}'] = val[a] - val[b], dr[a] - dr[b]
        for k in val:
            for name, v in val[k].items():
                d = dr[k][name].dropna() if name in dr[k] else []
                lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
                rows.append(dict(run=k, resampled=unit, units=len(ids), metric=name, value=v,
                                 lo=lo, hi=hi))
    return pd.DataFrame(rows)


def breakdown(cr, by):
    """Recall and false alarms per group."""
    g = cr.groupby(by, observed=True)
    out = {'crown_dates': g.size()}
    for k in ('leafless', 'flowering'):
        e = cr[cr.kind == k].groupby(by, observed=True)
        out[f'{k}_n'], out[f'{k}_crowns'] = e.size(), e.tag.nunique()
        out[f'{k}_recall'], out[f'{k}_recall_s50'] = e.det.mean(), e.det_s50.mean()
    out['false_alarm_rate'] = cr[cr.kind == 'none'].groupby(by, observed=True).det.mean()
    import pandas as pd
    t = pd.DataFrame(out)
    n = [c for c in t if c.endswith(('_n', '_crowns'))]
    t[n] = t[n].fillna(0).astype(int)
    return t


def area_bin(cr):
    import pandas as pd
    return pd.cut(cr.area_m2, AREA_BINS, labels=['36-100', '100-200', '200-400', '>400'])


def show(t):
    """Value (interval) by metric and run."""
    v = [f'{a:.3f} ({b:.3f}, {c:.3f})' for a, b, c in zip(t.value, t.lo, t.hi)]
    return t.assign(v=v).pivot(index='metric', columns=['run'], values='v').reindex(
        index=t.metric.unique(), columns=t.run.unique()).to_string()


@cli.command()
@seeds_option
@shared
@outlines_option
@class_option
@click.option('--temporal', type=click.Path(exists=True, path_type=Path), default=None,
              help='Cache of score-temporal, for the same crown-dates on held-out dates. '
                   'Default: temporal_e012.npz in the runs folder, if it is there.')
@click.option('--folds', type=click.Path(exists=True, dir_okay=False), default=None,
              help='Fold file, for the blocks of dates. Default: that of the temporal run.')
@click.option('--epoch', default=12, show_default=True)
@click.option('--min-clear', default=1.0, show_default=True,
              help='Share of a crown that must be clear for its crown-date to count.')
@click.option('--drone-holdout-x', default=DRONE_HOLDOUT_X, show_default=True,
              help='Easting (m) east of which the drone classifier was not trained.')
@click.option('--block-px', default=128, show_default=True,
              help='Side of a block of ground, in pixels of 0.75 m.')
@click.option('--bootstrap', default=500, show_default=True)
@click.option('--out', type=click.Path(file_okay=False, path_type=Path), default=None,
              help='Default: the runs folder.')
def collect(seeds, chips, split_csv, runs, epochs, outlines, classifications, temporal, folds,
            epoch, min_clear, drone_holdout_x, block_px, bootstrap, out):
    """Tabulate both directions, with intervals, next to the temporal run."""
    import numpy as np
    import pandas as pd
    import plot_temporal_eval as pte
    if runs is None:
        raise click.UsageError('--runs is needed')
    chips, folds, out = str(chips or pte.CHIPS), folds or pte.FOLDS, out or runs
    names, buffer = read_split(split_path(split_csv))
    use_outlines(outlines, chips, names)
    sha = hashlib.sha256(split_path(split_csv).read_bytes()).hexdigest()
    if temporal is None and (runs / 'temporal_e012.npz').exists():
        temporal = runs / 'temporal_e012.npz'
    out.mkdir(parents=True, exist_ok=True)
    ext = crown_extents(chips, names)
    seen = split_checks(ext, buffer)
    all_rows, extra = [], {}
    for s in seeds:
        caches = {}
        for d in DIRECTIONS:
            f = runs / f'{d}_s{s}/scores/done.json'
            if not f.exists():
                raise click.ClickException(f'{f.parent} is not finished')
            have = json.loads(f.read_text())['settings']
            if have['split_sha256'] != sha or have['chips'] != Path(chips).name:
                raise click.ClickException(f'{f.parent} used another split file or chip set')
            caches[d] = load_cache(runs / f'{d}_s{s}/scores/e{epoch:03d}.npz')
        pooled = out / f'pooled_s{s}_e{epoch:03d}.npz'
        save_cache(pooled, list(caches.values()))
        runs_ = {'spatial': crown_dates(pooled, chips, ext, min_clear, classifications)}
        z = {'spatial': load_cache(pooled)}
        if temporal:
            c = load_cache(temporal)
            missing = set(zip(z['spatial']['chips'], z['spatial']['windows'])) \
                - set(zip(c['chips'], c['windows']))
            if missing:
                raise click.ClickException(f'{temporal} lacks {len(missing)} windows')
            z['temporal'] = c
            runs_['temporal'] = crown_dates(temporal, chips, ext, min_clear, classifications)
        parts = {k: tables(z[k], runs_[k], block_px, folds) for k in z}
        keep = {d: {} for d in (*DIRECTIONS, 'both')}
        for k, (cr, det, lab) in parts.items():
            for d, (_, test) in DIRECTIONS.items():
                # a crown with any part in the training window on some chip is not scored
                keep[d][k] = (cr[(cr.window == test) & ~cr.tag.isin(seen[d])],
                              det[det.window == test], lab[lab.window == test])
            keep['both'][k] = tuple(pd.concat([keep[d][k][i] for d in DIRECTIONS])
                                    for i in range(3))
        for d, p in keep.items():
            if temporal:
                key = ['chip', 'window', 'tag', 'px']
                a, b = (p[k][0].sort_values(key)[key + ['kind']].reset_index(drop=True)
                        for k in ('spatial', 'temporal'))
                common = a.merge(b.drop_duplicates(), how='left', indicator=True)
                assert (common._merge == 'both').all(), f'{d}: the crown-dates differ'
                have = set(p['spatial'][1].chip) | set(p['spatial'][0].chip)
                p['temporal'] = tuple(t[t.chip.isin(set(names))] for t in p['temporal'])
                assert len(p['temporal'][0]) == len(a) and have <= set(names)
            t = intervals(p, bootstrap)
            t.insert(0, 'test', {'train_west': 'east', 'train_east': 'west'}.get(d, 'both'))
            t.insert(0, 'seed', s)
            all_rows.append(t)
            cr = p['spatial'][0]
            click.echo(f'\nSeed {s}, epoch {epoch}, tested on {t.test[0]}: {len(cr)} crown-dates '
                       f'of {cr.tag.nunique()} crowns, {(cr.kind == "leafless").sum()} leafless, '
                       f'{(cr.kind == "flowering").sum()} flowering. 95% intervals over '
                       f'{t.units[0]} blocks of ground')
            click.echo(show(t[t.resampled == 'ground_block']))
            for k, (cr, _, _) in p.items():
                x = ext.left.iloc[0] + cr.col * ext.res.iloc[0]
                by = dict(species=cr.latin, area_m2=area_bin(cr), drone_model=np.where(
                    x >= drone_holdout_x, 'not trained there', 'trained there'))
                for name, g in by.items():
                    b = breakdown(cr.assign(group=g), 'group').reset_index()
                    b.insert(0, 'run', k)
                    b.insert(0, 'test', t.test[0])
                    b.insert(0, 'seed', s)
                    extra.setdefault(name, []).append(b)
    t = pd.concat(all_rows)
    t.to_csv(out / f'spatial_halves_e{epoch:03d}.csv', index=False)
    for name, b in extra.items():
        b = pd.concat(b)
        b.to_csv(out / f'spatial_halves_by_{name}_e{epoch:03d}.csv', index=False)
        if name != 'species':
            click.echo(f'\nBy {name}\n' + b.to_string(index=False, float_format='{:.3f}'.format))
    if len(seeds) > 1:
        g = t[t.resampled == 'ground_block'].groupby(['test', 'run', 'metric'], sort=False).value
        click.echo('\nOver seeds\n' + g.agg(['mean', 'std', 'min', 'max']).to_string())
    click.echo(f'\nWrote {out}/spatial_halves*_e{epoch:03d}.csv')


if __name__ == '__main__':
    cli()
