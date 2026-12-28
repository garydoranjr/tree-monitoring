#!/usr/bin/env python
"""Assign Planet training chips to blocked temporal cross-validation folds.

The timeline of chips is cut into contiguous blocks spanning at most
--block-days, and the blocks are dealt in time order to --n-folds folds.
Each block goes to the fold with the fewest chips so far, excluding the
fold of the block just before it, so neighboring blocks are never held
out together and every held-out gap has training data on both sides. Chips that share a drone flight (and so share a label)
are kept in the same block. See docs/planet_temporal_generalization.md.

With --seed N the same blocks are dealt to folds at random instead, for
repeated cross-validation. Neighboring blocks still never share a fold, and
the assignment is the first random draw that balances chips, crown instances
and wet-season (May-November) chips over the folds (see random_folds).

--blocks-out also writes the fold table by date block, which is what the drone
classifier and the Planet Mask R-CNN share: a block's fold k means that model k
of either kind was not trained on its dates. So the labels of a chip come from
the drone model of the fold of its flight (heldout_model_for_date). With
--drone-labels, labeled drone dates without a Planet chip get a block too, and
--drone-splits-dir writes one polygon_id,split file per fold, the format that
train_drone_image_segformer.py reads.

    python scripts/make_temporal_folds.py $CHIPS folds_s1.csv --seed 1 \\
        --blocks-out blocks_s1.csv --drone-labels geo_folds.csv \\
        --drone-splits-dir drone_splits_s1
"""
import os
import json
from glob import glob

import click
import numpy as np
import pandas as pd
from PIL import Image

from apply_drone_labels_coreg import get_cls_date, get_planet_date
from train_planet_image_maskrcnn import binary_mask_to_instances, get_split


def chip_dates(imagedir):
    """One row per chip: its Planet date and the drone flight date(s) whose
    labels were applied to it (from the coreg_ok records of coreg_log.json)."""
    chips = sorted(
        os.path.basename(f)[:-len('.mask.png')]
        for f in glob(os.path.join(imagedir, '*.mask.png'))
    )
    with open(os.path.join(imagedir, 'coreg_log.json')) as fh:
        log = json.load(fh)
    drone = {}
    for rec in log:
        if rec.get('coreg_ok'):
            drone.setdefault(rec['scene'], set()).add(
                pd.to_datetime(get_cls_date(rec['label']), format='%Y_%m_%d')
            )
    missing = [c for c in chips if c not in drone]
    if missing:
        raise click.ClickException(
            f'{len(missing)} chip(s) have no coreg_ok record, e.g. {missing[:3]}'
        )
    return pd.DataFrame({
        'chip': chips,
        'planet_date': [
            pd.to_datetime(get_planet_date(c), format='%Y%m%d') for c in chips
        ],
        'drone_dates': [sorted(drone[c]) for c in chips],
    })


def flight_groups(df):
    """Union-find over chips that share a drone flight date."""
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_chip = {}
    for i, dates in enumerate(df['drone_dates']):
        for d in dates:
            if d in first_chip:
                parent[find(i)] = find(first_chip[d])
            else:
                first_chip[d] = i
    return np.array([find(i) for i in range(len(df))])


def assign_blocks(df, block_days):
    """Cut flight groups, in time order, into blocks spanning at most
    `block_days` of Planet dates. A group is never split across blocks."""
    groups = (
        df.groupby('group')['planet_date'].agg(['min', 'max'])
        .sort_values(['min', 'max'])
    )
    block_of = {}
    block, start = -1, None
    for g, row in groups.iterrows():
        if start is None or (row['max'] - start).days >= block_days:
            block += 1
            start = row['min']
        block_of[g] = block
    return df['group'].map(block_of)


def assign_folds(df, n_folds):
    """Deal blocks in time order to the smallest fold (by chips) that the
    previous block did not go to."""
    sizes = df.groupby('block').size()
    load = np.zeros(n_folds, dtype=int)
    fold_of = {}
    prev = None
    for b in sorted(sizes.index):
        load_masked = load.copy()
        if prev is not None:
            load_masked[prev] = np.iinfo(int).max
        k = int(np.argmin(load_masked))
        fold_of[b] = k
        load[k] += sizes[b]
        prev = k
    return df['block'].map(fold_of)


# How far a fold may be from the mean fold in a random assignment. The
# time-order assignment of the October 2026 chips spans 22-25 chips (mean 23.7),
# 1,337-2,229 instances (mean 1,685) and 2-9 wet-season chips (mean 5.3).
BALANCE = {'chips': 0.15, 'instances': 0.25, 'wet_chips': 0.7}
WET_MONTHS = range(5, 12)


def random_folds(df, n_folds, seed, tolerance=1.0, max_draws=20000):
    """Deal whole blocks to folds at random. A draw visits the blocks in random
    order and gives each to the least-filled fold (the larger of its chip and
    instance shares) that neither neighboring block went to. The first draw
    whose folds are all within `tolerance` x BALANCE of the mean is used."""
    t = df.assign(wet=df['planet_date'].dt.month.isin(WET_MONTHS)).groupby('block').agg(
        chips=('chip', 'size'), instances=('n_instances', 'sum'), wet_chips=('wet', 'sum'))
    w = t.to_numpy(float)
    mean = np.maximum(w.sum(axis=0) / n_folds, 1e-9)
    limit = tolerance * np.array([BALANCE[c] for c in t.columns])
    rng = np.random.default_rng(seed)
    n = len(w)
    for draw in range(1, max_draws + 1):
        fold = np.full(n, -1)
        load = np.zeros((n_folds, w.shape[1]))
        for b in rng.permutation(n):
            near = [fold[i] for i in (b - 1, b + 1) if 0 <= i < n]
            free = [k for k in rng.permutation(n_folds) if k not in near]
            k = min(free, key=lambda k: (load[k, :2] / mean[:2]).max())
            fold[b] = k
            load[k] += w[b]
        if (np.abs(load / mean - 1) <= limit).all():
            print(f'seed {seed}: balanced assignment on draw {draw}')
            return df['block'].map(dict(zip(t.index, fold)))
    raise click.ClickException(
        f'no balanced assignment in {max_draws} draws for seed {seed}; '
        f'raise --balance-tolerance (now {tolerance})')


def label_dates(path):
    """Drone label table with polygon_id and date columns. The date is taken
    from a `date` column, or from the YYYY-MM-DD that ends each polygon_id."""
    lab = pd.read_csv(path)
    raw = lab['date'].astype(str).str.replace('_', '-') if 'date' in lab else \
        lab['polygon_id'].str.extract(r'(\d{4}-\d{2}-\d{2})$')[0]
    lab['date'] = pd.to_datetime(raw, format='%Y-%m-%d')
    if lab['date'].isna().any():
        raise click.ClickException(f'{path}: {lab["date"].isna().sum()} rows without a date')
    return lab


def block_table(df, block_days, n_folds, seed=None, labels=None):
    """One row per date block, with its Planet and drone dates and its fold.

    Labeled drone dates with no chip join the nearest chip block if that keeps
    it within `block_days`; the others form blocks of their own (n_chips 0,
    numbered after the chip blocks), given to the fold with the fewest labeled
    polygons that no neighboring block went to. Chip folds never depend on
    them."""
    blocks = {}
    for b, g in df.groupby('block'):
        flights = {d for ds in g['drone_dates'] for d in ds}
        blocks[b] = dict(fold=int(g['fold'].iloc[0]), planet=set(g['planet_date']),
                         drone=flights, n_chips=len(g),
                         n_instances=int(g['n_instances'].sum()))
    n_polygons = ({} if labels is None else labels.groupby('date').size().to_dict())

    def span(b):
        d = blocks[b]['planet'] | blocks[b]['drone']
        return min(d), max(d)

    known = {d for v in blocks.values() for d in v['drone']}
    rest = []
    for d in sorted(set(n_polygons) - known):
        best = None
        for b in blocks:
            lo, hi = span(b)
            away = max((lo - d).days, (d - hi).days, 0)
            if (max(hi, d) - min(lo, d)).days < block_days and (best is None or away < best[0]):
                best = (away, b)
        if best is None:
            rest.append(d)
        else:
            blocks[best[1]]['drone'].add(d)
    chip_starts = [span(b)[0] for b in blocks]
    new, start = [], None
    for d in rest:
        if (start is None or (d - start).days >= block_days
                or any(start < s < d for s in chip_starts)):
            new.append(set())
            start = d
        new[-1].add(d)
    first_new = max(blocks) + 1
    for i, dates in enumerate(new):
        blocks[first_new + i] = dict(fold=None, planet=set(), drone=dates,
                                     n_chips=0, n_instances=0)
    for v in blocks.values():
        v['n_drone_polygons'] = sum(n_polygons.get(d, 0) for d in v['drone'])
    order = sorted(blocks, key=span)
    load = np.zeros(n_folds)
    for v in blocks.values():
        if v['fold'] is not None:
            load[v['fold']] += v['n_drone_polygons']
    todo = [b for b in order if blocks[b]['fold'] is None]
    rng = np.random.default_rng([seed, 1]) if seed is not None else None
    for b in (rng.permutation(todo) if rng is not None else todo):
        i = order.index(b)
        near = [blocks[order[j]]['fold'] for j in (i - 1, i + 1) if 0 <= j < len(order)]
        k = min((k for k in range(n_folds) if k not in near), key=lambda k: load[k])
        blocks[b]['fold'] = k
        load[k] += blocks[b]['n_drone_polygons']

    def join(dates):
        return ';'.join(d.strftime('%Y-%m-%d') for d in sorted(dates))

    out = pd.DataFrame([dict(
        block=b, start=span(b)[0].strftime('%Y-%m-%d'), end=span(b)[1].strftime('%Y-%m-%d'),
        fold=blocks[b]['fold'], seed='' if seed is None else seed,
        n_chips=blocks[b]['n_chips'], n_instances=blocks[b]['n_instances'],
        n_drone_polygons=blocks[b]['n_drone_polygons'],
        planet_dates=join(blocks[b]['planet']), drone_dates=join(blocks[b]['drone']),
    ) for b in order])
    listed = out['drone_dates'].str.split(';').explode()
    if listed.duplicated().any():
        raise click.ClickException('a drone date is in two blocks')
    return out


def heldout_model_for_date(blocks, date, column='drone_dates'):
    """Fold of the model that was not trained on `date` (drone_dates or
    planet_dates), from a --blocks-out table. A KeyError means that the date is
    not in the table, so no model is known to have held it out."""
    day = pd.Timestamp(date).strftime('%Y-%m-%d')
    hit = blocks[blocks[column].fillna('').str.split(';').apply(lambda ds: day in ds)]
    if len(hit) != 1:
        raise KeyError(f'{day} is in {len(hit)} blocks of the {column} column')
    return int(hit['fold'].iloc[0])


def folds_from_blocks(df, blocks):
    """Block and fold of each chip from an existing block table, by the date of
    its drone flight(s). Used when the chips are rebuilt after the drone models
    of that table were trained, so that both keep the same folds."""
    block_of = {d: b for b, ds in zip(blocks['block'], blocks['drone_dates'])
                for d in str(ds).split(';')}
    fold_of = blocks.set_index('block')['fold']
    out = []
    for chip, dates in zip(df['chip'], df['drone_dates']):
        hit = {block_of.get(d.strftime('%Y-%m-%d')) for d in dates}
        if len(hit) != 1 or None in hit:
            raise click.ClickException(
                f'{chip}: its drone date(s) {[str(d.date()) for d in dates]} are in '
                f'block(s) {hit} of the table; every date must be in one known block')
        out.append(hit.pop())
    b = pd.Series(out, index=df.index)
    return b, b.map(fold_of)


def write_drone_splits(blocks, labels, outdir):
    """drone_fold<K>.csv (polygon_id, split) per fold: test is every polygon of
    a date in fold K's blocks, train is the rest."""
    fold = labels['date'].map(lambda d: heldout_model_for_date(blocks, d))
    os.makedirs(outdir, exist_ok=True)
    for k in sorted(blocks['fold'].unique()):
        pd.DataFrame({'polygon_id': labels['polygon_id'],
                      'split': np.where(fold == k, 'test', 'train')}).to_csv(
            os.path.join(outdir, f'drone_fold{k}.csv'), index=False)
    return fold


def days_to_nearest_train(df):
    """For each chip, days to the nearest Planet date of a chip in another
    fold, i.e. to the nearest training chip when its own fold is held out."""
    out = np.empty(len(df), dtype=int)
    dates = df['planet_date'].values
    folds = df['fold'].values
    for i in range(len(df)):
        other = dates[folds != folds[i]]
        out[i] = np.abs((other - dates[i]) / np.timedelta64(1, 'D')).min()
    return out


def count_instances(imagedir, chips, size, min_instance_size):
    counts = []
    for c in chips:
        mask = np.array(Image.open(os.path.join(imagedir, f'{c}.mask.png')))
        mask = (mask == 255).astype(np.uint8)
        n = 0
        for split in ('left', 'right'):
            _, crop = get_split(mask, mask, split, size)
            n += binary_mask_to_instances(crop, min_instance_size).shape[0]
        counts.append(n)
    return counts


@click.command()
@click.argument('imagedir', type=click.Path(exists=True, file_okay=False))
@click.argument('outcsv', type=click.Path(dir_okay=False))
@click.option('--block-days', default=14, show_default=True,
              help='Maximum span of Planet dates within one held-out block.')
@click.option('--n-folds', default=6, show_default=True)
@click.option('--size', default=512, show_default=True,
              help='Window size, only for the instance counts in the summary.')
@click.option('--min-instance-size', default=64, show_default=True,
              help='Only for the instance counts in the summary.')
@click.option('--seed', type=int, default=None,
              help='Deal the blocks to folds at random with this seed '
                   '(default: in time order, not random).')
@click.option('--balance-tolerance', default=1.0, show_default=True,
              help='With --seed: multiplies the allowed imbalance of the folds.')
@click.option('--blocks-out', type=click.Path(dir_okay=False), default=None,
              help='Also write the fold table by date block, shared by the '
                   'drone and Planet models.')
@click.option('--drone-labels', type=click.Path(exists=True, dir_okay=False), default=None,
              help='CSV of drone training labels with a polygon_id column '
                   '(e.g. geo_folds.csv), so that labeled drone dates without '
                   'a Planet chip are in --blocks-out as well.')
@click.option('--drone-splits-dir', type=click.Path(file_okay=False), default=None,
              help='With --drone-labels: write drone_fold<K>.csv '
                   '(polygon_id, split) here for each fold.')
@click.option('--from-blocks', type=click.Path(exists=True, dir_okay=False), default=None,
              help='Take blocks and folds from this --blocks-out table instead '
                   'of assigning them, for chips rebuilt after the drone models '
                   'were trained on its folds.')
def main(imagedir, outcsv, block_days, n_folds, size, min_instance_size, seed,
         balance_tolerance, blocks_out, drone_labels, drone_splits_dir, from_blocks):
    if from_blocks and (seed is not None or blocks_out):
        raise click.UsageError('--from-blocks excludes --seed and --blocks-out')
    if drone_labels and not blocks_out:
        raise click.UsageError('--drone-labels needs --blocks-out')
    if drone_splits_dir and not drone_labels:
        raise click.UsageError('--drone-splits-dir needs --drone-labels')
    df = chip_dates(imagedir)
    df['n_instances'] = count_instances(
        imagedir, df['chip'], size, min_instance_size,
    )
    if from_blocks:
        df['block'], df['fold'] = folds_from_blocks(df, pd.read_csv(from_blocks))
        n_folds = df['fold'].nunique()
    else:
        df['group'] = flight_groups(df)
        df['block'] = assign_blocks(df, block_days)
        df['fold'] = (assign_folds(df, n_folds) if seed is None
                      else random_folds(df, n_folds, seed, balance_tolerance))
    span = df.groupby('block')['planet_date'].agg(['min', 'max'])
    df['block_start'] = df['block'].map(span['min'])
    df['block_end'] = df['block'].map(span['max'])
    df['days_to_nearest_train'] = days_to_nearest_train(df)

    out = df.sort_values('planet_date')[[
        'chip', 'planet_date', 'drone_dates', 'block', 'block_start',
        'block_end', 'fold', 'days_to_nearest_train', 'n_instances',
    ]].copy()
    out['chip'] = out['chip'] + '.tif'
    for col in ('planet_date', 'block_start', 'block_end'):
        out[col] = out[col].dt.strftime('%Y-%m-%d')
    out['drone_dates'] = out['drone_dates'].apply(
        lambda ds: ';'.join(d.strftime('%Y-%m-%d') for d in ds)
    )
    out.to_csv(outcsv, index=False)

    n_flights = len({d for ds in df['drone_dates'] for d in ds})
    print(f'{len(df)} chips, {n_flights} drone flights, '
          f'{df["block"].nunique()} blocks of <= {block_days} days, '
          f'{n_folds} folds -> {outcsv}\n')
    rows = []
    for k, g in df.groupby('fold'):
        d = g['days_to_nearest_train']
        rows.append({
            'fold': k, 'blocks': g['block'].nunique(), 'chips': len(g),
            'instances': g['n_instances'].sum(),
            'wet_chips': int(g['planet_date'].dt.month.isin(WET_MONTHS).sum()),
            'days_median': int(d.median()), 'days_max': d.max(),
            'chips_>30d': int((d > 30).sum()),
        })
    print(pd.DataFrame(rows).to_string(index=False))
    d = df['days_to_nearest_train']
    print(f'\nAll held-out chips: days to nearest training chip '
          f'median {d.median():.0f}, 90th pct {d.quantile(0.9):.0f}, '
          f'max {d.max()}; {(d > 30).sum()} chip(s) beyond 30 days')

    if blocks_out:
        labels = label_dates(drone_labels) if drone_labels else None
        blocks = block_table(df, block_days, n_folds, seed, labels)
        blocks.to_csv(blocks_out, index=False)
        print(f'\n{len(blocks)} blocks ({(blocks.n_chips == 0).sum()} without a '
              f'Planet chip) -> {blocks_out}')
        if drone_splits_dir:
            fold = write_drone_splits(blocks, labels, drone_splits_dir)
            print('Labeled drone polygons held out per fold: '
                  + ', '.join(f'{k}: {n}' for k, n in fold.value_counts().sort_index().items())
                  + f' -> {drone_splits_dir}')


if __name__ == '__main__':
    main()
