#!/usr/bin/env python
"""Turn the build database (portal/data/portal.db, made by
labeling/build_db.py) into what the portal's server reads.

  files   write the labeling reference files under <data-dir>/labeling-data/:
            config.json             flights, plot extent, deployed model
            outlines/<date>.json    per flight: each crown's imported outline,
                                    prediction and number of imported labels
            crown/<id>.json         per crown: predictions, imported labels
                                    and imported outlines on every flight
          Hosted, the directory is synced to the bucket (deploy/deploy.sh data).

  seed    put the state into the store: the first admin, the open queue
          tasks, and (once, with --migrate) labels and outline edits made in
          the old local tool. Re-running replaces the open tasks, which is
          how a rebuilt queue is published; finished tasks, labels and users
          already in the store are left alone.

    python portal/app/export.py files
    python portal/app/export.py seed --admin you@example.org              # local store
    python portal/app/export.py seed --admin you@example.org --table crownphenology
"""
import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from portal.app.auth import TOOLS, clean_email, now_iso  # noqa: E402
from portal.app.labeling import QUEUES, task_item  # noqa: E402
from portal.app.main import LOCAL_DATA_DIR, LOCAL_STORE  # noqa: E402
from portal.app.store import DynamoStore, SqliteStore  # noqa: E402

BUILD_DB = HERE.parent / 'data' / 'portal.db'
LABEL_COLS = ('id', 'date', 'user', 'source', 'is_flowering', 'flowering_intensity',
              'leafing', 'segmentation', 'not_visible', 'dead', 'notes', 'created_at')


def connect(path):
    con = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    return con


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))


def write_files(con, data_dir):
    out = Path(data_dir) / 'labeling-data'
    meta = dict(con.execute("SELECT key, value FROM meta WHERE key != 'secret'").fetchall())
    model = meta['deployed_model']
    have = {p.stem for p in (Path(data_dir) / 'cogs').glob('*.tif')}
    dates = [dict(date=r['date'], sensor=r['sensor'], cog=r['date'] in have)
             for r in con.execute('SELECT * FROM mosaics ORDER BY date')]
    sources = dict(con.execute(
        "SELECT source, COUNT(*) FROM labels WHERE superseded = 0 AND source != 'tool' "
        'GROUP BY source').fetchall())
    dump(out / 'config.json', dict(
        dates=dates, extent=list(con.execute(
            'SELECT MIN(x), MIN(y), MAX(x), MAX(y) FROM crowns').fetchone()),
        model=model, holdoutEasting=float(meta.get('holdout_easting') or 0),
        labelsBySource=sources, exported=now_iso()))

    crowns = {r['crown_id']: dict(r) for r in con.execute('SELECT * FROM crowns')}
    # Imported outlines only (version 0): what people save in the tool lives
    # in the store and is laid over these.
    outlines = defaultdict(list)          # crown -> [(date, coords)], by date
    for r in con.execute('SELECT crown_id, date, source, user, coords FROM outlines '
                         'WHERE version = 0 ORDER BY crown_id, date'):
        outlines[r['crown_id']].append((r['date'], r['source'], r['user'], json.loads(r['coords'])))
    series = defaultdict(list)
    pred = {}
    for r in con.execute('SELECT crown_id, date, p_flower, p_decid FROM predictions '
                         'WHERE model = ? ORDER BY crown_id, date', (model,)):
        series[r['crown_id']].append(dict(date=r['date'], pf=r['p_flower'], pd=r['p_decid']))
        pred[r['crown_id'], r['date']] = (r['p_flower'], r['p_decid'])
    labels = defaultdict(list)
    n_labels = defaultdict(int)
    for r in con.execute(f"SELECT crown_id, {', '.join(LABEL_COLS)} FROM labels "
                         "WHERE superseded = 0 AND source != 'tool' "
                         'ORDER BY crown_id, date, created_at'):
        labels[r['crown_id']].append({k: r[k] for k in LABEL_COLS})
        n_labels[r['crown_id'], r['date']] += 1

    for crown_id, info in crowns.items():
        dump(out / 'crown' / f'{crown_id}.json', dict(
            crown=info, series=series.get(crown_id, []), labels=labels.get(crown_id, []),
            outlines=[dict(date=d, version=0, source=s, user=u, c=c)
                      for d, s, u, c in outlines.get(crown_id, [])]))

    for d in dates:
        date, rows = d['date'], []
        for crown_id, info in crowns.items():
            # The outline in force: the one at the latest flight on or before this.
            own = [o for o in outlines.get(crown_id, []) if o[0] <= date]
            if not own:
                continue
            od, _, _, coords = own[-1]
            pf, pd_ = pred.get((crown_id, date), (None, None))
            rows.append(dict(id=crown_id, tag=info['tag'], latin=info['latin'],
                             holdout=info['holdout'], od=od, v=0, pf=pf, pd=pd_,
                             nl=n_labels.get((crown_id, date), 0), nt=0, c=coords))
        dump(out / 'outlines' / f'{date}.json', rows)
    files = list(out.rglob('*.json'))
    print(f'{len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB in {out}')


def replace_tasks(con, store):
    """Publish the build database's open tasks as the queues."""
    for queue in QUEUES:
        old = store.query(f'TASK#{queue}')
        for item in old:
            store.delete(item['pk'], item['sk'])
        rows = con.execute("SELECT * FROM tasks WHERE queue = ? AND status = 'open' "
                           'ORDER BY priority, id', (queue,)).fetchall()
        store.batch_put([task_item(queue, r['priority'], r['id'], r['crown_id'], r['date'],
                                   r['reason']) for r in rows])
        reasons = defaultdict(int)
        for r in rows:
            reasons[r['reason']] += 1
        for item in store.query('COUNTER', prefix=f'REASON#{queue}#'):
            store.delete('COUNTER', item['sk'])
        for reason, n in reasons.items():
            store.put({'pk': 'COUNTER', 'sk': f'REASON#{queue}#{reason}', 'n': n})
        store.update('COUNTER', f'TASKS#{queue}', set={'open': len(rows)})
        print(f'{queue}: {len(old)} open tasks replaced by {len(rows)}')


def migrate(con, store, email):
    """Labels and outline edits made in the old local tool, credited to
    `email` (the local tool had one user, known by a typed name)."""
    n = 0
    for r in con.execute("SELECT * FROM labels WHERE source = 'tool' AND superseded = 0"):
        crown_id, date, stamp = r['crown_id'], r['date'], r['created_at']
        fresh = store.put({
            'pk': f'LABEL#{crown_id}', 'sk': f'{date}#{stamp}#{email}',
            'gsi1pk': f'DATE#{date}', 'gsi1sk': f'LABEL#{crown_id}#{email}',
            'crown_id': crown_id, 'date': date, 'user': email, 'source': 'tool',
            'is_flowering': r['is_flowering'], 'flowering_intensity': r['flowering_intensity'],
            'leafing': r['leafing'], 'segmentation': r['segmentation'],
            'not_visible': r['not_visible'], 'dead': r['dead'], 'notes': r['notes'],
            'seconds': r['seconds'], 'created_at': stamp}, if_absent=True)
        if fresh:
            n += 1
            store.update('COUNTER', f'USER#{email}', add={'labels': 1})
            store.update('COUNTER', 'SOURCE#tool', add={'n': 1})
    m = 0
    for r in con.execute('SELECT * FROM outlines WHERE version > 0 ORDER BY version'):
        crown_id, date, v = r['crown_id'], r['date'], r['version']
        fresh = store.put({
            'pk': f'OUTLINE#{crown_id}', 'sk': f'{date}#{v:04d}',
            'gsi1pk': 'OUTLINES', 'gsi1sk': f'{date}#{crown_id}#{v:04d}',
            'crown_id': crown_id, 'date': date, 'version': v, 'source': r['source'],
            'user': email, 'coords': json.loads(r['coords']), 'created_at': r['created_at']},
            if_absent=True)
        if fresh:
            m += 1
            store.update('COUNTER', f'USER#{email}', add={'outline_edits': 1})
    done = dict(con.execute("SELECT queue || '/' || status, COUNT(*) FROM tasks "
                            "WHERE status != 'open' GROUP BY 1").fetchall())
    print(f'migrated {n} labels and {m} outline edits to {email} '
          f'(finished tasks in the old tool, not carried over: {done or "none"})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('what', choices=['files', 'seed'])
    ap.add_argument('--db', default=str(BUILD_DB), help='the build database')
    ap.add_argument('--data-dir', default=str(LOCAL_DATA_DIR))
    ap.add_argument('--table', help='seed this DynamoDB table (default: the local store)')
    ap.add_argument('--region', default='us-east-1')
    ap.add_argument('--store', default=str(LOCAL_STORE), help='the local store file')
    ap.add_argument('--admin', help='email of the first admin (seed)')
    ap.add_argument('--migrate', action='store_true',
                    help="also copy the old local tool's labels and outline edits to --admin")
    args = ap.parse_args()
    con = connect(args.db)
    if args.what == 'files':
        write_files(con, args.data_dir)
        return
    store = DynamoStore(args.table, args.region) if args.table else SqliteStore(args.store)
    email = clean_email(args.admin)
    if args.admin and not email:
        ap.error('--admin is not an email address')
    if email and store.put({'pk': 'USER', 'sk': email, 'email': email, 'tools': list(TOOLS),
                            'created_at': now_iso(), 'added_by': 'deploy'}, if_absent=True):
        print(f'added admin {email}')
    replace_tasks(con, store)
    if args.migrate:
        if not email:
            ap.error('--migrate needs --admin')
        migrate(con, store, email)


if __name__ == '__main__':
    main()
