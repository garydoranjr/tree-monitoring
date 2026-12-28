#!/usr/bin/env python
"""Hold out crowns and dates together for the Planet Mask R-CNN.

The temporal cross-validation tests new dates on the same trees, so its score can
include memory of individual crowns. Here each temporal fold is trained twice, on
the west or the east half of the plot only (--train-window left or right: the two
512 x 512 windows of a chip, which share no pixel). Every model then scores both
halves of its held-out dates and both halves of one fold of dates it trained on:

    cell            dates    crowns
    new_seen        new      seen    held-out dates, the half it trained on
    seen_new        seen     new     training dates, the other half
    new_new         new      new     held-out dates, the other half
    seen_seen       seen     seen    training data; a measure of fit, not a test

With both halves as training side, every crown-date falls in every cell, so the
cells compare the same crown-dates, from models with the same number of training
windows. new_seen minus new_new is what having seen the same ground on other dates
is worth. Crowns with any pixel in the training half on any training chip are left
out of all cells.

    submit    on gattaca2: queue the unfinished (half, fold) runs as one Slurm
              array limited to --max-gpus tasks; run it again to resume
    train     one half and fold: train, then score at --epochs
    status    which runs are finished
    check     assert that no test date, and no crown called new, is in training
    collect   the table of cells with intervals, and the persistence baselines on
              the same crown-dates. Needs the crown outlines and classification
              tables, but no GPU and no checkpoints, so run it on the Mac.

Settings come from a sourced config (config/temporal_cv_20261012.sh) unless given
as options, as for temporal_repeats.py.

    source config/temporal_cv_20261012.sh
    python scripts/crown_date_holdout.py submit --dry-run
    python scripts/crown_date_holdout.py submit

then on the Mac:

    F=/Volumes/Earth03/flower
    rsync -a --exclude '*.pth' gattaca2:Documents/tree-flowering/202610_temporal_crownholdout/ \\
        $F/202610_temporal_crownholdout/
    python scripts/crown_date_holdout.py collect --runs $F/202610_temporal_crownholdout
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import click

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import temporal_repeats as tr  # noqa: E402

HALVES = ('left', 'right')  # west, east
OTHER = {'left': 'right', 'right': 'left'}
CELLS = ('new_seen', 'seen_new', 'new_new', 'seen_seen')
JOB = 'crown_holdout'


# ---- settings ---------------------------------------------------------------

def shared(f):
    for o in (
        click.option('--epochs', default='12,25', show_default=True,
                     help='Epochs to save and score. 25 has about the gradient steps of '
                          'epoch 12 of the six-fold run, which trains on twice the windows.'),
        click.option('--runs', type=click.Path(file_okay=False, path_type=Path), default=None,
                     help='Output root. Default: ${TEMPORAL_RUNS}_crownholdout.'),
        click.option('--folds', type=click.Path(exists=True, dir_okay=False, path_type=Path),
                     default=None, help='Fold file. It is also the chip list. Default: '
                                        '$TEMPORAL_FOLDS.'),
        click.option('--chips', default=None, help='Chip set, which holds the labels. '
                                                   'Default: $TEMPORAL_CHIPS.'),
    ):
        f = o(f)
    return f


def resolve(chips, folds, runs):
    chips = str(chips or tr.env('TEMPORAL_CHIPS')).rstrip('/')
    folds = Path(folds or tr.env('TEMPORAL_FOLDS'))
    runs = runs or Path(tr.env('TEMPORAL_RUNS').rstrip('/') + '_crownholdout')
    return chips, folds, runs.absolute()


def parse_epochs(epochs):
    return sorted({int(e) for e in epochs.split(',')})


def settings(chips, folds, epochs, half):
    """What a finished run depends on. The chip set goes in by name, since jobs read
    a staged copy."""
    import hashlib
    return {'folds_sha256': hashlib.sha256(folds.read_bytes()).hexdigest(),
            'chips': Path(chips).name, 'half': half, 'epochs': parse_epochs(epochs),
            'train_args': tr.env('TEMPORAL_TRAIN_ARGS').split()}


def run_dir(runs, half, fold):
    return runs / f'{half}_fold{fold}'


def seen_fold(k, folds):
    """The fold of training dates that model k is also scored on: the next one, so
    that every chip is scored once per training half as a seen date."""
    ids = tr.fold_ids(folds)
    return ids[(ids.index(k) + 1) % len(ids)]


def unfinished(chips, folds, runs, epochs):
    return [(h, k) for h in HALVES for k in tr.fold_ids(folds)
            if not tr.is_done(run_dir(runs, h, k), settings(chips, folds, epochs, h))]


@click.group()
def cli():
    pass


# ---- gattaca2 ---------------------------------------------------------------

@cli.command()
@click.argument('half', type=click.Choice(HALVES))
@click.argument('fold', type=int)
@click.option('--chip-dir', default=None, help='Staged copy of the chip set.')
@click.option('--device', default='cuda', show_default=True, help='Device for scoring.')
@shared
def train(half, fold, chip_dir, device, chips, folds, runs, epochs):
    """Train fold FOLD on the windows of HALF, and score it, unless that is done."""
    import pandas as pd
    import crown_memory as cm
    chips, folds, runs = resolve(chips, folds, runs)
    if fold not in tr.fold_ids(folds):
        raise click.ClickException(f'{folds} has no fold {fold}')
    run, want = run_dir(runs, half, fold), settings(chips, folds, epochs, half)
    if tr.is_done(run, want):
        click.echo(f'{run} is finished, skipping')
        return
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'metrics.jsonl').exists():
        (run / 'metrics.jsonl').rename(run / f'metrics_interrupted_{int(time.time())}.jsonl')
    t0 = time.time()
    grid = want['epochs']
    tr.call([sys.executable, SCRIPTS / 'train_planet_image_maskrcnn.py', chip_dir or chips, run,
             '--folds', folds, '--fold', fold, '--train-window', half,
             '--num-epochs', grid[-1], '--save-epochs', ','.join(map(str, grid)),
             *want['train_args']])
    table = pd.read_csv(folds)
    names = list(table.chip[table.fold.isin([fold, seen_fold(fold, folds)])])
    held = set(table.chip[table.fold == fold])
    for e in grid:
        params = cm.score_windows(run / f'epoch_{e:03d}.pth', chip_dir or chips, names, device,
                                  run / f'scores_e{e:03d}.npz')
        if params['train_split'] != [half] or held & set(params['train_chips']) \
                or not set(names) - held <= set(params['train_chips']):
            raise click.ClickException(f'{run} was not trained as {half} fold {fold}')
    tr.mark_done(run, want, minutes=round((time.time() - t0) / 60, 1))


@cli.command()
@shared
def status(chips, folds, runs, epochs):
    """Show the unfinished runs."""
    chips, folds, runs = resolve(chips, folds, runs)
    todo = unfinished(chips, folds, runs, epochs)
    n = 2 * len(tr.fold_ids(folds))
    click.echo(f'{runs}: {n - len(todo)} of {n} runs finished'
               + ''.join(f'\n  to do: {h} fold {k}' for h, k in todo))


@cli.command()
@shared
@click.option('--max-gpus', type=click.IntRange(1, 2), default=2, show_default=True,
              help='Array tasks (one GPU each) at a time. The limit on gattaca2 is 2 per '
                   'user, shared with every other job; use 1 to leave a GPU free.')
@click.option('--after', default=None, metavar='JOBID[:JOBID]',
              help='Start only when these jobs have ended, e.g. another array of ours.')
@click.option('--account', default='tree-monitoring', show_default=True)
@click.option('--dry-run', is_flag=True, help='Print the sbatch command only.')
def submit(chips, folds, runs, epochs, max_gpus, after, account, dry_run):
    """Queue the unfinished runs."""
    chips, folds, runs = resolve(chips, folds, runs)
    tr.env('TEMPORAL_LOCAL')
    todo = unfinished(chips, folds, runs, epochs)
    if not todo:
        click.echo('Nothing to do: every run is trained and scored')
        return
    path = runs / f'tasks_{time.strftime("%Y%m%dT%H%M%S")}.txt'
    # sbatch --export splits on commas, so the epochs go with ':'
    exports = ','.join(['ALL', f'HOLDOUT_CHIPS={chips}', f'HOLDOUT_FOLDS={folds}',
                        f'HOLDOUT_RUNS={runs}', f'HOLDOUT_EPOCHS={epochs.replace(",", ":")}',
                        f'HOLDOUT_TASKS={path}'])
    cmd = ['sbatch', '--parsable', '-A', account, f'--job-name={JOB}',
           f'--array=0-{len(todo) - 1}%{max_gpus}', f'--export={exports}',
           *([f'--dependency=afterany:{after}'] if after else []),
           str(SCRIPTS / 'slurm/planet_crown_date_holdout.sh')]
    click.echo(f'{path}: ' + '; '.join(f'{h} {k}' for h, k in todo))
    click.echo('+ ' + ' '.join(cmd))
    if dry_run:
        return
    queued = subprocess.run(['squeue', '-h', '-u', os.environ['USER'], '-n', JOB, '-o',
                             '%i %j %T'], check=True, capture_output=True, text=True).stdout
    if queued.strip():
        raise click.ClickException(f'already queued or running, not adding:\n{queued}')
    Path('logs').mkdir(exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'{h} {k}\n' for h, k in todo))
    out = subprocess.run(cmd, check=True, capture_output=True, text=True,
                         env=tr.SBATCH_ENV).stdout
    click.echo(f'submitted {out.strip().split(";")[0]}')


# ---- checks and results -----------------------------------------------------

@cli.command()
@shared
@click.option('--outlines', multiple=True, type=click.Path(exists=True, path_type=Path),
              help='Dated crown outlines (repeatable). Default: those of plot_spatial_eval.py.')
def check(chips, folds, runs, epochs, outlines):
    """Assert that the split holds out both dates and crowns, and count crowns."""
    import pandas as pd
    import crown_memory as cm
    if outlines:
        cm.pse.DATED_CROWNS = outlines
    chips, folds = str(chips or tr.env('TEMPORAL_CHIPS')), Path(folds or tr.env('TEMPORAL_FOLDS'))
    t = pd.read_csv(folds)
    both = check_split(t, chips)
    click.echo(f'{len(t)} chips, {t.fold.nunique()} folds: no held-out date, flight or block is '
               f'in training; the halves share no pixel.\n{len(both["left"])} crowns touch the '
               f'west windows and {len(both["right"])} the east windows; the '
               f'{len(both["left"] & both["right"])} that touch both on some chip are left out.')


def check_split(t, chips):
    """The split's assertions; returns the crowns that touch each half on any chip."""
    import rasterio
    import crown_memory as cm
    import train_planet_image_maskrcnn as tp
    flights = t.drone_dates.astype(str).str.split(';')
    for k in t.fold.unique():
        held, rest = t.fold == k, t.fold != k
        for what, a, b in (('chip', set(t.chip[held]), set(t.chip[rest])),
                           ('Planet date', set(t.planet_date[held]), set(t.planet_date[rest])),
                           ('block', set(t.block[held]), set(t.block[rest])),
                           ('flight', set(flights[held].explode()),
                            set(flights[rest].explode()))):
            assert not a & b, f'fold {k}: held-out {what} in training: {sorted(a & b)[:3]}'
        assert seen_ok(t, k), f'fold {k}: seen dates are not training dates'
    transforms = set()
    for chip in t.chip:
        with rasterio.open(Path(chips) / chip) as src:
            transforms.add((src.transform, src.height, src.width))
            left = tp._split_window(src.height, src.width, 'left', cm.pse.WINDOW)
            right = tp._split_window(src.height, src.width, 'right', cm.pse.WINDOW)
        assert left[3] <= right[2], f'{chip}: the halves overlap'
    # a crown stays in one half on every date only if all chips share a grid
    assert len(transforms) == 1, 'the chips are not all on one grid'
    return cm.halves_touched(chips, t.chip)


def seen_ok(t, k):
    ids = sorted(t.fold.unique())
    return ids[(ids.index(k) + 1) % len(ids)] != k


def load_scores(runs, folds, epoch):
    """{(training half, 'new' or 'seen'): score cache over every chip}, and per cell
    the detections and label counts."""
    import numpy as np
    parts, dets = {}, {c: {'scores': [], 'tp': [], 'n_gt': 0, 'inter': 0, 'union': 0}
                       for c in CELLS}
    for h in HALVES:
        for k in tr.fold_ids(folds):
            z = np.load(run_dir(runs, h, k) / f'scores_e{epoch:03d}.npz', allow_pickle=False)
            held = np.isin(z['chips'], [c for c, f in fold_of(folds).items() if f == k])
            arrays = {n: z[n] for n in ('chips', 'windows', 'score', 'gt', 'clear', 'n_gt')}
            for dates, sel in (('new', held), ('seen', ~held)):
                parts.setdefault((h, dates), []).append({n: a[sel] for n, a in arrays.items()})
                for crowns, w in (('seen', h), ('new', OTHER[h])):
                    win = sel & (arrays['windows'] == w)
                    d = dets[f'{dates}_{crowns}']
                    m = win[z['det_window']] if len(z['det_window']) else np.zeros(0, bool)
                    d['scores'].append(z['det_scores'][m])
                    d['tp'].append(z['det_tp'][m])
                    d['n_gt'] += int(arrays['n_gt'][win].sum())
                    p, g = arrays['score'][win] > 0, arrays['gt'][win]
                    d['inter'] += int((p & g & arrays['clear'][win]).sum())
                    d['union'] += int(((p | g) & arrays['clear'][win]).sum())
    return ({key: {n: np.concatenate([p[n] for p in ps]) for n in ps[0]}
             for key, ps in parts.items()}, dets)


def fold_of(folds):
    import pandas as pd
    return pd.read_csv(folds).set_index('chip').fold.to_dict()


@cli.command()
@shared
@click.option('--epoch', default=None, type=int, help='Collect only this scored epoch.')
@click.option('--outlines', multiple=True, type=click.Path(exists=True, path_type=Path),
              help='Dated crown outlines (repeatable). Default: those of plot_spatial_eval.py.')
@click.option('--classifications', multiple=True, type=click.Path(exists=True, path_type=Path),
              help='Per-crown drone classification tables, phantom then mavic (repeatable). '
                   'Default: results/crown_classifications{,_mavic}.nc4.')
@click.option('--min-clear', default=1.0, show_default=True,
              help='Share of a crown that must be clear for its crown-date to count.')
@click.option('--buffer-m', default=0.0, show_default=True,
              help='Also leave out crowns centered closer than this to the dividing line.')
@click.option('--six-fold-cache', type=click.Path(exists=True, path_type=Path), default=None,
              help='temporal_eval_cache.npz of a run trained on both halves with the same '
                   'folds, scored on the same crown-dates as a reference.')
@click.option('--bootstrap', default=500, show_default=True)
@click.option('--out', type=click.Path(file_okay=False, path_type=Path), default=None,
              help='Default: the runs folder.')
def collect(chips, folds, runs, epochs, epoch, outlines, classifications, min_clear, buffer_m,
            six_fold_cache, bootstrap, out):
    """Tabulate the cells, their differences and the persistence baselines."""
    import numpy as np
    import pandas as pd
    import crown_memory as cm
    import plot_temporal_eval as pte
    if outlines:
        cm.pse.DATED_CROWNS = outlines
    chips, folds, runs = chips or pte.CHIPS, Path(folds or pte.FOLDS), runs or None
    if runs is None:
        raise click.UsageError('--runs is needed')
    classifications = classifications or [
        tr.FLOWER / 'results' / f for f in ('crown_classifications.nc4',
                                            'crown_classifications_mavic.nc4')]
    out = out or runs
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(folds)
    missing = [str(run_dir(runs, h, k)) for h in HALVES for k in tr.fold_ids(folds)
               if not (run_dir(runs, h, k) / 'done.json').exists()]
    if missing:
        raise click.ClickException('not finished: ' + ', '.join(missing))
    touched = check_split(table, chips)
    line = dividing_line(chips, table.chip.iloc[0])
    for e in [epoch] if epoch else parse_epochs(epochs):
        caches, dets = load_scores(runs, folds, e)
        cr = {key: cm.crown_dates(z, chips, table, classifications)
              for key, z in caches.items()}
        cells, base = assemble(cr, touched, min_clear, buffer_m, line)
        if six_fold_cache:
            z = np.load(six_fold_cache, allow_pickle=False)
            use = np.isin(z['chips'], table.chip)
            s = cm.crown_dates({k: z[k][use] for k in ('chips', 'windows', 'score', 'gt',
                                                       'clear')}, chips, table, classifications)
            key = ['chip', 'window', 'tag']
            s = base[key].merge(s[key + ['det', 'score_mean']], on=key, how='left',
                                validate='one_to_one')
            assert s.det.notna().all(), 'the six-fold cache lacks some crown-dates'
            cells['six_fold_new_seen'] = s.astype({'det': bool})
        summary = tabulate(base, cells, bootstrap)
        summary.insert(0, 'epoch', e)
        summary.to_csv(out / f'cells_e{e:03d}.csv', index=False)
        det = pd.DataFrame({c: detection_row(d) for c, d in dets.items()}).T.rename_axis('cell')
        det.to_csv(out / f'cells_detections_e{e:03d}.csv')
        save = base.copy()
        for c, d in cells.items():
            save[f'{c}_det'], save[f'{c}_score'] = d.det.values, d.score_mean.values
        save.to_csv(out / f'cells_crown_dates_e{e:03d}.csv.gz', index=False)
        click.echo(f'\nEpoch {e}: {len(base)} crown-dates of {base.tag.nunique()} crowns, the '
                   f'same in every cell; {(base.kind == "leafless").sum()} leafless, '
                   f'{(base.kind == "flowering").sum()} flowering')
        show = summary.assign(v=[f'{v:.3f} ({a:.3f}, {b:.3f})' for v, a, b in
                                 zip(summary.value, summary.lo, summary.hi)])
        with pd.option_context('display.width', 250, 'display.max_columns', 30):
            click.echo(show.pivot(index='metric', columns='predictor', values='v')
                       .reindex(index=show.metric.unique(), columns=show.predictor.unique()).T
                       .to_string())
            click.echo('\nOutlined events over all windows (IoU >= 0.5)\n'
                       + det.to_string(float_format='{:.3f}'.format))
    click.echo(f'\nWrote {out}/cells_e*.csv, cells_detections_e*.csv and '
               'cells_crown_dates_e*.csv.gz')


def dividing_line(chips, chip):
    """Easting between the west and east windows."""
    import rasterio
    import crown_memory as cm
    import train_planet_image_maskrcnn as tp
    with rasterio.open(Path(chips) / chip) as src:
        col = tp._split_window(src.height, src.width, 'right', cm.pse.WINDOW)[2]
        return (src.transform * (col, 0))[0]


def assemble(cr, touched, min_clear, buffer_m, line):
    """({cell: crown-dates with that cell's detections}, the shared crown-dates with
    their persistence predictors). Rows are the same crown-dates in the same order."""
    import pandas as pd
    import crown_memory as cm
    key = ['chip', 'window', 'tag']
    labels = cr[('left', 'new')]
    clear = labels[labels.clear_frac >= min_clear]
    both = touched['left'] & touched['right']
    base = clear[~clear.tag.isin(both) & ((clear.x - line).abs() >= buffer_m)].reset_index(drop=True)
    for h in HALVES:
        # a crown called new to the model trained on h has no pixel in h on any chip
        assert not set(base.tag[base.window == OTHER[h]]) & touched[h]
    base = base.drop(columns=['det', 'score_mean', 'score_max', 'pred_frac'])
    base = base.join(cm.crown_history(base, clear))
    # "seen" needs the crown to have been labeled on a clear training date
    base = base[base.n_train > 0].reset_index(drop=True)
    own, other = base.window, base.window.map(OTHER)
    base['species_new_seen'] = cm.species_state(base, clear, own, True)
    base['species_new_new'] = cm.species_state(base, clear, other, True)
    base['species_seen_new'] = cm.species_state(base, clear, other, False)
    cells = {}
    for c in CELLS:
        dates, crowns = c.split('_')
        d = pd.concat([cr[(h, dates)][cr[(h, dates)].window == (h if crowns == 'seen'
                                                                else OTHER[h])]
                       for h in HALVES])
        d = base[key + ['event']].merge(d[key + ['event', 'det', 'score_mean']], on=key,
                                        how='left', validate='one_to_one',
                                        suffixes=('', '_cell'))
        assert d.det.notna().all() and (d.event == d.event_cell).all(), \
            f'{c}: crown-dates or labels differ between runs'
        cells[c] = d.astype({'det': bool})
    return cells, base


def tabulate(base, cells, n_boot):
    """Long table: predictor (cell, baseline or difference), metric, value, 95% interval."""
    import pandas as pd
    import crown_memory as cm
    prior = base.own_event
    pred = {c: (d.det, d.score_mean) for c, d in cells.items()}
    own = prior.fillna(False).astype(bool)
    pred['own_crown_persistence'] = (own, own.astype(float))
    for c in ('new_seen', 'new_new', 'seen_new'):
        s = base[f'species_{c}'].fillna(0)
        pred[f'species_persistence_{c}'] = (s >= 0.5, s)
    metrics = {p: cm.Metrics(base.event, base.kind, det, score, base.px, prior)
               for p, (det, score) in pred.items()}
    diffs = [('new_seen', 'new_new'), ('seen_new', 'new_new'),
             ('new_seen', 'own_crown_persistence'), ('new_new', 'species_persistence_new_new'),
             ('seen_new', 'species_persistence_seen_new')]
    if 'six_fold_new_seen' in cells:
        diffs.append(('six_fold_new_seen', 'new_seen'))
    vals = {p: [] for p in [*metrics, *(f'{a} - {b}' for a, b in diffs)]}
    for w in cm.draws(base, n_boot):
        v = {p: pd.Series(m(w)) for p, m in metrics.items()}
        v.update({f'{a} - {b}': v[a] - v[b] for a, b in diffs})
        for p, s in v.items():
            vals[p].append(s)
    rows = []
    for p, ss in vals.items():
        d = pd.DataFrame(ss)
        for m in d:
            v, lo, hi = cm.interval(d[m])
            rows.append(dict(predictor=p, metric=m, value=v, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def detection_row(d):
    import numpy as np
    import plot_temporal_eval as pte
    scores, tp = np.concatenate(d['scores']), np.concatenate(d['tp']).astype(bool)
    if not len(scores) or not d['n_gt']:
        return dict(ap50=np.nan, precision=np.nan, recall=0.0, pixel_iou=0.0,
                    n_outlined=d['n_gt'], n_detections=len(scores))
    return dict(ap50=pte.det_pr(scores, tp, d['n_gt'])[2], precision=tp.mean(),
                recall=tp.sum() / d['n_gt'], pixel_iou=d['inter'] / max(d['union'], 1),
                n_outlined=d['n_gt'], n_detections=len(scores))


if __name__ == '__main__':
    cli()
