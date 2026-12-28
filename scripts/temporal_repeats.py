#!/usr/bin/env python
"""Repeat the Planet temporal cross-validation over random fold assignments.

Each repeat is one seed: a fold file from ``make_temporal_folds.py --seed N``
and training with ``--seed N``. So the spread over repeats covers both which
dates are held out together and the run-to-run variation of training.

    submit    on gattaca2: queue the unfinished folds of every seed as one
              Slurm array limited to --max-gpus tasks, then a scoring array that
              starts when the training array ends. Run it again after a failure
              or timeout: finished folds and scored repeats are skipped.
    train     one fold of one seed (what an array task runs)
    score     one seed: eval_temporal_cv.py over the epoch grid, and the
              per-pixel scores at --epoch that the crown metrics need
    status    which folds and repeats are finished
    collect   one row per repeat, and the mean and spread over repeats. Needs no
              GPU; needs the crown outlines and classification tables, so run it
              where those are (the Mac), on a copy of the runs without the
              checkpoints.

submit, train, score and status read the settings that the other temporal jobs
use, from a sourced config (config/temporal_cv_20261012.sh). $TEMPORAL_CHIPS, and
--chips and --classifications of collect, may contain '{seed}' if each repeat has
its own drone labels. A finished fold
leaves done.json with a hash of its fold file and settings; if these change, the
runner stops rather than mixing old and new runs.

Typical usage (gattaca2, repo root, conda env flower):

    source config/temporal_cv_20261012.sh
    python scripts/temporal_repeats.py submit --seeds 1,2,3 --dry-run
    python scripts/temporal_repeats.py submit --seeds 1,2,3

then on the Mac:

    rsync -a --exclude '*.pth' gattaca2:Documents/tree-flowering/202610_temporal_repeats/ \\
        /Volumes/Earth03/flower/202610_temporal_repeats/
    python scripts/temporal_repeats.py collect \\
        --runs /Volumes/Earth03/flower/202610_temporal_repeats --seeds 1,2,3
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# The gattaca2 login node has a hard 8 GB limit on virtual memory. There,
# OpenBLAS reserves buffers for every core when pandas is imported, hits the
# limit and loops forever. Outside a Slurm job, use one math thread; the
# settings the caller had are put back for the jobs that sbatch starts
# (see SBATCH_ENV), so training keeps its threads.
_THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
SBATCH_ENV = dict(os.environ)
if 'SLURM_JOB_ID' not in os.environ:
    for _var in _THREAD_VARS:
        os.environ.setdefault(_var, '1')

import click

SCRIPTS = Path(__file__).resolve().parent
FOLDS_TEMPLATE = 'config/temporal_repeats/folds_20261012_s{seed}.csv'
FLOWER = Path('/Volumes/Earth03/flower')
JOB_NAMES = ('temporal_rep', 'temporal_rep_score')


def parse_seeds(ctx, param, value):
    try:
        seeds = [int(s) for s in value.split(',') if s.strip()]
    except ValueError:
        raise click.BadParameter('expected comma-separated integers')
    if not seeds or len(set(seeds)) != len(seeds):
        raise click.BadParameter('expected distinct seeds')
    return seeds


seeds_option = click.option('--seeds', required=True, callback=parse_seeds,
                            help='Comma-separated repeat seeds, e.g. 1,2,3.')
folds_option = click.option('--folds-template', default=FOLDS_TEMPLATE, show_default=True,
                            help="Fold file per repeat, with '{seed}'.")
runs_option = click.option('--runs', type=click.Path(file_okay=False, path_type=Path),
                           default=None, help='Output root, one folder s<seed> per '
                           'repeat. Default: ${TEMPORAL_RUNS}_repeats.')
epoch_option = click.option('--epoch', default=12, show_default=True,
                            help='Epoch reported, the same for every repeat.')


def env(name):
    value = os.environ.get(name)
    if not value:
        raise click.ClickException(f'${name} is not set; source a config/temporal_cv_*.sh')
    return value


def runs_root(runs):
    return (runs or Path(env('TEMPORAL_RUNS').rstrip('/') + '_repeats')).absolute()


def fill(path, seed):
    """`path` with '{seed}' replaced. The chip set may differ per repeat: if chip
    labels come from drone models that share the repeat's folds, each repeat has
    its own chips."""
    return str(path).replace('{seed}', str(seed))


def chip_set(seed):
    return fill(env('TEMPORAL_CHIPS'), seed)


def fold_file(template, seed):
    path = Path(fill(template, seed))
    if not path.exists():
        raise click.ClickException(
            f'{path} is missing; make it with make_temporal_folds.py --seed {seed}')
    return path


def fold_ids(path):
    import pandas as pd
    return sorted(int(k) for k in pd.read_csv(path)['fold'].unique())


def settings(seed, folds):
    """What a trained fold depends on. The chip set goes in by name, since jobs
    read a staged copy."""
    return {'folds_sha256': hashlib.sha256(folds.read_bytes()).hexdigest(),
            'chips': Path(chip_set(seed)).name,
            'epoch_grid': env('TEMPORAL_EPOCH_GRID'),
            'train_args': f"{env('TEMPORAL_TRAIN_ARGS')} --seed {seed}".split(),
            'train_script': os.environ.get('TEMPORAL_TRAIN_SCRIPT')
            or 'scripts/train_planet_image_maskrcnn.py'}


def is_done(run, want):
    """True if `run` finished with these settings, False if it did not finish.
    A run finished with other settings is an error, never a silent reuse."""
    marker = run / 'done.json'
    if not marker.exists():
        return False
    have = json.loads(marker.read_text())['settings']
    if have != want:
        diff = [k for k in want if have.get(k) != want[k]]
        raise click.ClickException(
            f'{run} was finished with different settings ({", ".join(diff)}). '
            'Use another --runs folder, or move this one away.')
    return True


def mark_done(run, want, **extra):
    tmp = run / 'done.json.tmp'
    tmp.write_text(json.dumps({'settings': want, **extra}, indent=1))
    tmp.replace(run / 'done.json')


def call(cmd):
    click.echo('+ ' + ' '.join(map(str, cmd)))
    sys.stdout.flush()
    subprocess.run([str(c) for c in cmd], check=True)


@click.group()
def cli():
    pass


@cli.command()
@click.argument('seed', type=int)
@click.argument('fold', type=int)
@click.option('--chip-dir', default=None, help='Staged copy of $TEMPORAL_CHIPS.')
@folds_option
@runs_option
def train(seed, fold, chip_dir, folds_template, runs):
    """Train fold FOLD of repeat SEED, unless it is finished."""
    folds = fold_file(folds_template, seed)
    if fold not in fold_ids(folds):
        raise click.ClickException(f'{folds} has no fold {fold}')
    run = runs_root(runs) / f's{seed}' / f'fold{fold}'
    want = settings(seed, folds)
    if is_done(run, want):
        click.echo(f'{run} is finished, skipping')
        return
    run.mkdir(parents=True, exist_ok=True)
    # The trainer starts over and appends to metrics.jsonl; set a cut-off one aside.
    if (run / 'metrics.jsonl').exists():
        (run / 'metrics.jsonl').rename(run / f'metrics_interrupted_{int(time.time())}.jsonl')
    t0 = time.time()
    call([sys.executable, want['train_script'], chip_dir or chip_set(seed), run,
          '--folds', folds, '--fold', fold,
          '--num-epochs', want['epoch_grid'].split(',')[-1],
          '--save-epochs', want['epoch_grid'], *want['train_args']])
    mark_done(run, want, minutes=round((time.time() - t0) / 60, 1))


def score_settings(seed, folds, epoch):
    return {**settings(seed, folds), 'epoch': epoch}


@cli.command()
@click.argument('seed', type=int)
@click.option('--chip-dir', default=None, help='Staged copy of $TEMPORAL_CHIPS.')
@click.option('--device', default='cuda', show_default=True)
@folds_option
@runs_option
@epoch_option
def score(seed, chip_dir, device, folds_template, runs, epoch):
    """Score every fold of repeat SEED, unless that is finished."""
    folds = fold_file(folds_template, seed)
    root = runs_root(runs) / f's{seed}'
    want = score_settings(seed, folds, epoch)
    if is_done(root, want):
        click.echo(f'{root} is scored, skipping')
        return
    if str(epoch) not in want['epoch_grid'].split(','):
        raise click.ClickException(f'epoch {epoch} is not in $TEMPORAL_EPOCH_GRID')
    todo = [k for k in fold_ids(folds) if not is_done(root / f'fold{k}', settings(seed, folds))]
    if todo:
        raise click.ClickException(f'repeat {seed}: folds {todo} are not trained')
    chips = chip_dir or chip_set(seed)
    call([sys.executable, SCRIPTS / 'eval_temporal_cv.py', '--chip-dir', chips,
          '--folds', folds, '--run-template', f'{root}/fold{{fold}}',
          '--epochs', want['epoch_grid'], '--json-out', root / 'temporal_cv.json',
          '--chip-csv', root / 'temporal_cv_windows.csv'])
    sys.path.insert(0, str(SCRIPTS))
    import plot_temporal_eval as pte
    pte.run_inference(device, root / 'temporal_eval_cache.npz', chip_dir=chips,
                      folds_csv=folds, runs=root, epoch=epoch)
    mark_done(root, want)


def progress(seeds, folds_template, root, epoch):
    """(unfinished (seed, fold) pairs, unscored seeds)"""
    tasks, unscored = [], []
    for s in seeds:
        folds = fold_file(folds_template, s)
        tasks += [(s, k) for k in fold_ids(folds)
                  if not is_done(root / f's{s}' / f'fold{k}', settings(s, folds))]
        if not is_done(root / f's{s}', score_settings(s, folds, epoch)):
            unscored.append(s)
    return tasks, unscored


@cli.command()
@seeds_option
@folds_option
@runs_option
@epoch_option
def status(seeds, folds_template, runs, epoch):
    """Show the unfinished folds and repeats."""
    root = runs_root(runs)
    tasks, unscored = progress(seeds, folds_template, root, epoch)
    click.echo(f'{root}')
    for s in seeds:
        left = [k for t, k in tasks if t == s]
        click.echo(f'  repeat {s}: ' + (f'folds to train {left}' if left else 'all folds trained')
                   + (', not scored' if s in unscored else ', scored'))


@cli.command()
@seeds_option
@folds_option
@runs_option
@epoch_option
@click.option('--max-gpus', type=click.IntRange(1, 2), default=2, show_default=True,
              help='Array tasks (one GPU each) at a time. The limit on gattaca2 is 2 per '
                   'user; use 1 to leave a GPU for something else.')
@click.option('--account', default='tree-monitoring', show_default=True)
@click.option('--dry-run', is_flag=True, help='Print the sbatch commands only.')
def submit(seeds, folds_template, runs, epoch, max_gpus, account, dry_run):
    """Queue the unfinished work of every seed."""
    root = runs_root(runs)
    env('TEMPORAL_LOCAL')
    tasks, unscored = progress(seeds, folds_template, root, epoch)
    if not tasks and not unscored:
        click.echo('Nothing to do: every repeat is trained and scored')
        return
    if not dry_run:
        queued = subprocess.run(
            ['squeue', '-h', '-u', os.environ['USER'], '-n', ','.join(JOB_NAMES), '-o', '%i %j %T'],
            check=True, capture_output=True, text=True).stdout.strip()
        if queued:
            raise click.ClickException(
                f'repeat jobs are already queued or running, not adding to them:\n{queued}')
        Path('logs').mkdir(exist_ok=True)
        root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%dT%H%M%S')
    # Paths with no spaces or commas, since sbatch --export splits on commas.
    exports = f'ALL,REPEATS_RUNS={root},REPEATS_FOLDS={folds_template},REPEATS_EPOCH={epoch}'
    base = ['sbatch', '--parsable', '-A', account]
    script = SCRIPTS / 'slurm/planet_temporal_repeats.sh'

    def send(name, lines, *extra):
        path = root / f'{name}_{stamp}.txt'
        cmd = [*base, *extra, f'--job-name={name}', f'--array=0-{len(lines) - 1}%{max_gpus}',
               f'--export={exports},REPEATS_TASKS={path}', str(script)]
        click.echo(f'{path}: ' + '; '.join(lines))
        click.echo('+ ' + ' '.join(cmd))
        if dry_run:
            return f'<{name} job id>'
        path.write_text('\n'.join(lines) + '\n')
        job = subprocess.run(cmd, check=True, capture_output=True, text=True,
                             env=SBATCH_ENV).stdout
        job = job.strip().split(';')[0]
        click.echo(f'submitted {name}: {job}')
        return job

    dep = []
    if tasks:
        job = send(JOB_NAMES[0], [f'train {s} {k}' for s, k in tasks])
        # afterany: one failed fold must not stop the other repeats from being
        # scored. A repeat with a missing fold fails its own scoring task.
        dep = [f'--dependency=afterany:{job}']
    send(JOB_NAMES[1], [f'score {s}' for s in unscored], *dep)


def crown_rows(cache, chips, min_clear, classifications):
    """Held-out crown-dates of one repeat, typed and flagged as detected as in
    plot_planet_event_observability.crown_table: an event crown-date is
    flowering or leafless by the larger drone probability, and detected when
    predicted masks cover at least half of the crown."""
    import numpy as np
    import pandas as pd
    import xarray as xr
    import plot_spatial_eval as pse
    z = np.load(cache, allow_pickle=False)
    cr = pse.crown_table(z['chips'], z['windows'], z['score'], z['gt'], z['clear'],
                         chip_dir=chips, min_clear=min_clear)
    probs = []
    for f in classifications:
        p = xr.open_dataset(f)[['flowering_probability', 'deciduous_probability']]
        p = p.to_dataframe().reset_index()
        p['date'] = pd.to_datetime(p.date).dt.strftime('%Y_%m_%d')
        probs.append(p)
    probs = pd.concat(probs).drop_duplicates(['tag', 'date']).set_index(['tag', 'date'])
    cr = cr.join(probs, on=['tag', 'date'])
    cr['kind'] = np.where(~cr.event, 'none',
                          np.where(cr.flowering_probability >= cr.deciduous_probability,
                                   'flowering', 'leafless'))
    cr['det'] = cr.pred_frac >= 0.5
    return cr


def detection_metrics(cv, epoch):
    p = cv['per_epoch'][str(epoch)]['pooled']
    best = cv['best_epoch']
    return {'detection_map50': p['test_map/map_50'],
            'detection_precision': p['test_event/precision'],
            'detection_recall': p['test_event/recall'],
            'mask_iou': p['test_iou'],
            'best_epoch': best,
            'best_epoch_map50': cv['per_epoch'][str(best)]['pooled']['test_map/map_50']}


def crown_metrics(cr):
    from sklearn.metrics import average_precision_score, roc_auc_score
    rec = cr.groupby('kind').det.mean()
    return {'leafless_recall': rec.get('leafless', float('nan')),
            'flowering_recall': rec.get('flowering', float('nan')),
            'false_alarm_rate': rec['none'],
            'flagged_precision': cr.event[cr.det].mean(),
            'crown_ap': average_precision_score(cr.event, cr.score_mean),
            'crown_auroc': roc_auc_score(cr.event, cr.score_mean),
            'n_crown_dates': len(cr),
            'n_leafless': int((cr.kind == 'leafless').sum()),
            'n_flowering': int((cr.kind == 'flowering').sum())}


def score_cut_metrics(cache, cut=0.5):
    """Detection precision and recall counting only scores >= cut."""
    import numpy as np
    z = np.load(cache, allow_pickle=False)
    n_gt = sum(json.loads(str(z['n_gt_bin'])).values())
    keep = z['det_scores'] >= cut
    tp = int(z['det_tp'][keep].sum())
    return {'detection_precision_s50': tp / max(int(keep.sum()), 1),
            'detection_recall_s50': tp / n_gt}


@cli.command()
@seeds_option
@click.option('--runs', required=True, type=click.Path(exists=True, file_okay=False,
                                                       path_type=Path))
@epoch_option
@click.option('--chips', default=None,
              help='Chip set the repeats were scored on. Default: the October 2026 chips '
                   'on Earth03.')
@click.option('--min-clear', default=1.0, show_default=True,
              help='Share of a crown that must be clear for its crown-date to count.')
@click.option('--outlines', multiple=True, type=click.Path(exists=True, path_type=Path),
              help='Dated crown outlines (repeatable). Default: those of plot_spatial_eval.py.')
@click.option('--classifications', multiple=True,
              help='Per-crown drone classification tables, phantom then mavic (repeatable). '
                   'Default: results/crown_classifications{,_mavic}.nc4.')
@click.option('--reference', 'references', multiple=True, metavar='LABEL=JSON[,CACHE]',
              help='Another run for comparison, e.g. a second training seed on the same '
                   'folds: its temporal_cv.json and, for crown metrics, its cache. '
                   'Repeatable. Not part of the spread.')
@click.option('--out', type=click.Path(file_okay=False, path_type=Path), default=None,
              help='Default: the --runs folder.')
def collect(seeds, runs, epoch, chips, min_clear, outlines, classifications, references, out):
    """Tabulate the repeats and their spread."""
    import pandas as pd
    sys.path.insert(0, str(SCRIPTS))
    import plot_spatial_eval as pse
    import plot_temporal_eval as pte
    chips = chips or pte.CHIPS
    if outlines:
        pse.DATED_CROWNS = outlines
    classifications = classifications or [
        FLOWER / 'results' / f for f in ('crown_classifications.nc4',
                                         'crown_classifications_mavic.nc4')]
    out = out or runs
    out.mkdir(parents=True, exist_ok=True)

    def row(cv_json, cache, seed=''):
        r = detection_metrics(json.loads(Path(cv_json).read_text()), epoch)
        if cache:
            r.update(score_cut_metrics(cache))
            r.update(crown_metrics(crown_rows(
                cache, fill(chips, seed), min_clear, [fill(f, seed) for f in classifications])))
        return r

    rows, missing = {}, []
    for s in seeds:
        root = runs / f's{s}'
        if not (root / 'done.json').exists():
            missing.append(s)
            continue
        have = json.loads((root / 'done.json').read_text())['settings']
        if have['epoch'] != epoch:
            raise click.ClickException(f'{root} was scored at epoch {have["epoch"]}, not {epoch}')
        rows[s] = row(root / 'temporal_cv.json', root / 'temporal_eval_cache.npz', s)
    if missing:
        click.echo(f'Not scored yet, left out: {missing}', err=True)
    refs = {}
    for r in references:
        label, _, paths = r.partition('=')
        cv_json, _, cache = paths.partition(',')
        refs[label] = row(cv_json, cache)
    if not rows and not refs:
        raise click.ClickException('no repeat is scored yet')
    if refs:
        t = pd.DataFrame(refs).T.rename_axis('run')
        t.to_csv(out / 'repeats_reference.csv')
        click.echo('\nReference runs\n' + t.T.to_string(float_format='{:.4f}'.format))
    if rows:
        t = pd.DataFrame(rows).T.rename_axis('seed')
        t.to_csv(out / 'repeats.csv')
        spread = t.agg(['mean', 'std', 'min', 'max']).T
        spread['range'] = spread['max'] - spread['min']
        spread['n'] = len(t)
        spread.rename_axis('metric').to_csv(out / 'repeats_summary.csv')
        click.echo(f'\nRepeats, epoch {epoch}\n' + t.T.to_string(float_format='{:.4f}'.format))
        click.echo('\nSpread over repeats\n' + spread.to_string(float_format='{:.4f}'.format))
        click.echo(f'\nWrote {out}/repeats.csv and repeats_summary.csv')


if __name__ == '__main__':
    cli()
