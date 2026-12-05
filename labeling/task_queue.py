"""Active-learning label queues.

rebuild() replaces the open tasks with a fresh selection from the deployed
model's predictions. Only flights whose browser COG exists are considered, so
every task can be shown. The event queue is a fixed mix
(docs/active_learning_labeling_design.md, "Active learning"):

  uncertain          probability nearest the decision threshold
  likely_flowering   highest flowering probability (flowering is rare)
  temporal_outlier   probability unlike the mean of the flights either side
  under_labeled      weighted toward species x sensor groups with few labels
  random             uniform, for an unbiased accuracy estimate

The outline queue takes unedited STRI outlines with low score / IoU or a
"bad" / "okay" segmentation label, plus a random share of mavic crown-dates,
whose outlines are inherited from the last phantom flight.

The review queue holds crown-dates that already have a label from a person
and where the model disagrees with it, most-disagreeing first, to find wrong
labels (and confirm real model errors):

  disagree_missed_flowering   labeled flowering, model probability low
  disagree_extra_flowering    labeled not flowering, model probability high
  disagree_leafing            labeled leaf cover unlike the leafless probability

A crown-date leaves the review queue once anyone labels it in the tool.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SHARES = {'uncertain': 0.40, 'likely_flowering': 0.20,
          'temporal_outlier': 0.15, 'under_labeled': 0.15, 'random': 0.10}
LEASE_MINUTES = 15
MAVIC_OUTLINE_SHARE = 0.2
REVIEW_SHARES = {'disagree_missed_flowering': 0.25,
                 'disagree_extra_flowering': 0.25, 'disagree_leafing': 0.5}
REVIEW_MIN_GAP = 0.5   # smallest |label - probability| worth a second look
ORDERED_QUEUES = {'review'}   # served in the order built, not shuffled


def _now():
    return datetime.now(timezone.utc)


def available_dates(cog_dir):
    return sorted(p.stem for p in Path(cog_dir).glob('*.tif'))


def _event_tasks(con, dates, size, threshold, rng):
    model = con.execute(
        "SELECT value FROM meta WHERE key = 'deployed_model'").fetchone()[0]
    pred = pd.read_sql(
        'SELECT p.crown_id, p.date, p.p_flower, p.p_decid, c.latin, m.sensor '
        'FROM predictions p JOIN crowns c USING (crown_id) '
        'JOIN mosaics m USING (date) WHERE p.model = ? '
        'ORDER BY p.crown_id, p.date', con, params=(model,))
    dev = []
    for col in ('p_flower', 'p_decid'):
        g = pred.groupby('crown_id')[col]
        dev.append((pred[col] - (g.shift(1) + g.shift(-1)) / 2).abs())
    pred['outlier'] = pd.concat(dev, axis=1).max(axis=1).fillna(0)

    lab = pd.read_sql(
        'SELECT DISTINCT l.crown_id, l.date, c.latin, m.sensor FROM labels l '
        'JOIN crowns c USING (crown_id) JOIN mosaics m USING (date) '
        'WHERE l.superseded = 0', con)
    done = set(zip(lab['crown_id'], lab['date']))
    n_lab = lab.groupby(['latin', 'sensor']).size()
    pool = pred[pred['date'].isin(dates)]
    pool = pool[[k not in done for k in zip(pool['crown_id'], pool['date'])]]
    pool = pool.reset_index(drop=True)
    if pool.empty:
        return []

    chosen, tasks = set(), []

    def take(order, n, reason):
        got = 0
        for i in order:
            if got >= n:
                break
            if i not in chosen:
                chosen.add(i)
                tasks.append((pool.at[i, 'crown_id'], pool.at[i, 'date'], reason))
                got += 1

    n = {k: int(round(size * v)) for k, v in SHARES.items()}
    half = n['uncertain'] // 2
    take((pool['p_flower'] - threshold).abs().sort_values().index, half,
         'uncertain_flowering')
    take((pool['p_decid'] - threshold).abs().sort_values().index,
         n['uncertain'] - half, 'uncertain_leafing')
    take(pool['p_flower'].sort_values(ascending=False).index,
         n['likely_flowering'], 'likely_flowering')
    take(pool['outlier'].sort_values(ascending=False).index,
         n['temporal_outlier'], 'temporal_outlier')
    groups = pd.MultiIndex.from_frame(pool[['latin', 'sensor']])
    weight = 1.0 / (1.0 + n_lab.reindex(groups).fillna(0).values)
    k = min(len(pool), 3 * n['under_labeled'])
    take(rng.choice(len(pool), size=k, replace=False, p=weight / weight.sum()),
         n['under_labeled'], 'under_labeled')
    take(rng.permutation(len(pool)), n['random'], 'random')
    return tasks


def _outline_tasks(con, dates, size, rng):
    sensors = dict(con.execute('SELECT date, sensor FROM mosaics').fetchall())
    phantom = [d for d in dates if sensors.get(d) == 'phantom']
    mavic = [d for d in dates if sensors.get(d) == 'mavic']
    tasks = []
    n_mavic = int(size * MAVIC_OUTLINE_SHARE) if mavic else 0
    if phantom:
        marks = ','.join('?' * len(phantom))
        out = pd.read_sql(
            f'SELECT o.crown_id, o.date, o.stri_score, o.stri_iou, '
            f'(SELECT MAX(version) FROM outlines e WHERE e.crown_id = o.crown_id'
            f'  AND e.date = o.date) AS latest '
            f'FROM outlines o WHERE o.version = 0 AND o.date IN ({marks})',
            con, params=phantom)
        out = out[out['latest'] == 0]
        seg = pd.read_sql(
            "SELECT crown_id, date, MAX(CASE segmentation WHEN 'bad' THEN 1.0 "
            "WHEN 'okay' THEN 0.5 ELSE 0 END) AS penalty FROM labels "
            'WHERE superseded = 0 GROUP BY crown_id, date', con)
        out = out.merge(seg, on=['crown_id', 'date'], how='left')
        out['penalty'] = out['penalty'].fillna(0)
        out['need'] = ((1 - out['stri_iou'].fillna(1))
                       + (1 - out['stri_score'].fillna(1)) + out['penalty'])
        top = out.sort_values('need', ascending=False).head(size - n_mavic)
        tasks += [(r.crown_id, r.date,
                   'marked_bad' if r.penalty > 0 else 'low_stri_score')
                  for r in top.itertuples()]
    if n_mavic:
        crowns = [r[0] for r in con.execute('SELECT crown_id FROM crowns')]
        edited = set(con.execute(
            'SELECT crown_id, date FROM outlines WHERE version > 0').fetchall())
        seen = set()
        while len(seen) < min(n_mavic, len(crowns) * len(mavic)):
            key = (crowns[rng.integers(len(crowns))],
                   mavic[rng.integers(len(mavic))])
            if key not in edited:
                seen.add(key)
        tasks += [(c, d, 'inherited_outline') for c, d in sorted(seen)]
    return tasks


def _review_tasks(con, dates, size, min_gap=REVIEW_MIN_GAP):
    """Labeled crown-dates ranked by how far the model is from the label.

    The gap is |label - probability| on a 0-1 scale: for flowering the label
    is 1 (yes) or 0 (no), with "maybe" left out; for leafing it is the
    labeled leafless share, 1 - leafing / 100. Returned most-disagreeing
    first, with at most REVIEW_SHARES of the queue from each kind before the
    rest is filled by gap alone.
    """
    model = con.execute(
        "SELECT value FROM meta WHERE key = 'deployed_model'").fetchone()[0]
    df = pd.read_sql(
        'SELECT l.crown_id, l.date, l.is_flowering, l.leafing, '
        'p.p_flower, p.p_decid FROM labels l JOIN predictions p '
        'ON p.crown_id = l.crown_id AND p.date = l.date AND p.model = ? '
        "WHERE l.superseded = 0 AND l.source != 'tool' "
        'AND l.not_visible = 0 AND l.dead = 0', con, params=(model,))
    df = df[df['date'].isin(dates)]
    seen = set(con.execute(
        "SELECT crown_id, date FROM labels WHERE source = 'tool' UNION "
        "SELECT crown_id, date FROM tasks WHERE queue = 'review' "
        "AND status != 'open'").fetchall())
    df = df[[k not in seen for k in zip(df['crown_id'], df['date'])]]
    if df.empty:
        return []
    target = df['is_flowering'].map({'yes': 1.0, 'no': 0.0})
    flower = (target - df['p_flower']).abs()
    kinds = pd.DataFrame({
        'disagree_missed_flowering': flower.where(target == 1),
        'disagree_extra_flowering': flower.where(target == 0),
        'disagree_leafing': ((1 - df['leafing'] / 100) - df['p_decid']).abs(),
    })
    kinds[['crown_id', 'date']] = df[['crown_id', 'date']]
    long = kinds.melt(['crown_id', 'date'], var_name='reason', value_name='gap')
    long = long[long['gap'] >= min_gap].sort_values('gap', ascending=False)
    # One task per crown-date: its largest disagreement.
    long = long.drop_duplicates(['crown_id', 'date'])
    quota = pd.concat([g.head(int(size * REVIEW_SHARES[r]))
                       for r, g in long.groupby('reason')])
    rest = long.drop(quota.index).head(max(0, size - len(quota)))
    top = pd.concat([quota, rest]).sort_values('gap', ascending=False)
    return list(zip(top['crown_id'], top['date'], top['reason']))


def rebuild(con, cog_dir, size=2000, outline_size=1000, review_size=1000,
            threshold=0.5, seed=0):
    """Replace the open tasks; finished and skipped ones stay as history."""
    rng = np.random.default_rng(seed)
    dates = available_dates(cog_dir)
    queues = {'events': _event_tasks(con, dates, size, threshold, rng),
              'outlines': _outline_tasks(con, dates, outline_size, rng),
              'review': _review_tasks(con, dates, review_size)}
    with con:
        con.execute("DELETE FROM tasks WHERE status = 'open'")
        for queue, tasks in queues.items():
            order = (np.arange(len(tasks)) if queue in ORDERED_QUEUES
                     else rng.permutation(len(tasks)))
            con.executemany(
                'INSERT INTO tasks (queue, crown_id, date, reason, priority) '
                'VALUES (?,?,?,?,?)',
                [(queue, *tasks[i], int(p)) for p, i in enumerate(order)])
    return {q: len(t) for q, t in queues.items()} | {'flights': len(dates)}


def lease_next(con, queue, user):
    """Hand the user their current task, or the next unleased one."""
    now = _now()
    stamp = now.isoformat(timespec='seconds')
    with con:
        row = con.execute(
            "SELECT * FROM tasks WHERE queue = ? AND status = 'open' AND "
            '(lease_user = ? OR lease_user IS NULL OR lease_expires < ?) '
            'ORDER BY (lease_user = ? AND lease_expires >= ?) DESC, priority '
            'LIMIT 1', (queue, user, stamp, user, stamp)).fetchone()
        if row is None:
            return None
        expires = (now + timedelta(minutes=LEASE_MINUTES)).isoformat(
            timespec='seconds')
        con.execute('UPDATE tasks SET lease_user = ?, lease_expires = ? '
                    'WHERE id = ?', (user, expires, row['id']))
    return dict(row) | {'lease_user': user, 'lease_expires': expires}


def finish(con, task_id, user, status):
    with con:
        con.execute(
            'UPDATE tasks SET status = ?, done_by = ?, done_at = ?, '
            'lease_user = NULL, lease_expires = NULL WHERE id = ?',
            (status, user, _now().isoformat(timespec='seconds'), task_id))
