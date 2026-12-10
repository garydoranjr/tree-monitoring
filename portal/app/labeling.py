"""The labeling tool's API, mounted at /api/labeling.

What the tool reads comes from two places:

- reference files written by export.py from the build database: per flight,
  every crown's imported outline, prediction and label count
  (outlines/<date>.json); per crown, its predictions, imported labels and
  imported outlines (crown/<id>.json); and config.json. They change only
  when the model is redeployed or the queues rebuilt.
- the store, which holds what people do in the tool: labels, outline edits,
  queue tasks and leases, and counters. These are laid over the files.

Items in the store (pk / sk):

  LABEL#<crown> / <date>#<created>#<user>     a label made in the tool;
        gsi1 DATE#<date> / LABEL#<crown>#<user> while it is the current one
  OUTLINE#<crown> / <date>#<version>          an outline saved in the tool;
        gsi1 OUTLINES / <date>#<crown>#<version>
  TASK#<queue> / <priority>-<n>               an open task, in serving order
  TASKDONE#<queue> / <priority>-<n>           a finished or skipped task
  LEASE / <user>#<queue>                      the task a user is working on
  COUNTER / ...                               running totals for the stats

Labels and outlines are append-only: a new save adds an item and retires the
user's previous one. Reverting an outline is the one place items are deleted.
"""
import re
import time
from datetime import datetime, timedelta, timezone

from flask import Blueprint, abort, g, jsonify, request

from .i18n import _

FLOWERING = {'yes', 'maybe', 'no'}
SEGMENTATION = {'good', 'okay', 'bad'}
QUEUES = ('events', 'outlines', 'review')
LEASE_MINUTES = 15
DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
ID_RE = re.compile(r'^[A-Za-z0-9{}_-]{1,80}$')
LABEL_FIELDS = ('date', 'user', 'source', 'is_flowering', 'flowering_intensity', 'leafing',
                'segmentation', 'not_visible', 'dead', 'notes', 'created_at')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def task_id(queue, sk):
    return f'{queue}~{sk}'


def task_item(queue, priority, n, crown_id, date, reason):
    """A new open task, as export.py seeds it."""
    sk = f'{priority:08d}-{n}'
    return {'pk': f'TASK#{queue}', 'sk': sk, 'id': task_id(queue, sk), 'queue': queue,
            'crown_id': crown_id, 'date': date, 'reason': reason, 'priority': priority,
            'status': 'open', 'lease_user': '', 'lease_expires': ''}


def make_blueprint(store, files, requires):
    """`files.json(key)` reads a reference file; `requires(tool)` is the
    access decorator of auth.py."""
    bp = Blueprint('labeling', __name__)
    need = requires('labeling')

    def me():
        return g.user['email']

    def check(crown_id, date):
        if not ID_RE.match(str(crown_id or '')) or not DATE_RE.match(str(date or '')):
            abort(400, _('bad crown or date'))

    # ---- read ------------------------------------------------------------

    @bp.get('/config')
    @need
    def config():
        return jsonify(**files.json('config.json'), leaseMinutes=LEASE_MINUTES,
                       canRebuild=False)

    @bp.get('/outlines/<date>')
    @need
    def outlines(date):
        """Every crown's outline in force on a flight, with its prediction
        and label status on that flight."""
        if not DATE_RE.match(date):
            abort(400)
        rows = [dict(r) for r in files.json(f'outlines/{date}.json')]
        by_id = {r['id']: r for r in rows}
        for item in store.query(f'DATE#{date}', prefix='LABEL#', index='gsi1'):
            row = by_id.get(item['crown_id'])
            if row:
                row['nl'] += 1
                row['nt'] += 1
        # The outline in force is the newest version at the latest flight on
        # or before this one, so an edit on an earlier flight carries forward
        # until a later flight has an outline of its own. Edits come back in
        # (date, crown, version) order: the last one seen per crown wins.
        latest = {}
        for item in store.query('OUTLINES', upto=f'{date}~', index='gsi1'):
            latest[item['crown_id']] = item
        for crown_id, item in latest.items():
            row = by_id.get(crown_id)
            if row and item['date'] >= row['od']:
                row.update(od=item['date'], v=item['version'], c=item['coords'])
        return jsonify(rows)

    @bp.get('/crown/<crown_id>')
    @need
    def crown(crown_id):
        """One crown's whole record: predictions, labels and outlines on
        every flight."""
        if not ID_RE.match(crown_id):
            abort(400)
        base = files.json(f'crown/{crown_id}.json', missing=None)
        if base is None:
            abort(404)
        labels = list(base['labels'])
        for item in store.query(f'LABEL#{crown_id}'):
            if not item.get('superseded'):
                labels.append({'id': item['sk']} | {k: item.get(k) for k in LABEL_FIELDS})
        labels.sort(key=lambda r: (r['date'], r['created_at']))
        outs = {o['date']: o for o in base['outlines']}
        for item in store.query(f'OUTLINE#{crown_id}'):      # ascending version
            outs[item['date']] = dict(date=item['date'], version=item['version'],
                                      source=item['source'], user=item['user'],
                                      c=item['coords'])
        return jsonify(crown=base['crown'], series=base['series'], labels=labels,
                       outlines=[outs[d] for d in sorted(outs)])

    # ---- queues ----------------------------------------------------------

    def finish(tid, status):
        """Close an open task once; a second call for it changes nothing."""
        queue, _, sk = str(tid).partition('~')
        if queue not in QUEUES or not sk:
            return
        pk = f'TASK#{queue}'
        if not store.update(pk, sk, set={'status': status, 'done_by': me(), 'done_at': now(),
                                         'lease_user': '', 'lease_expires': ''},
                            when=('status', '=', 'open')):
            return
        task = store.get(pk, sk)
        store.put(task | {'pk': f'TASKDONE#{queue}'})
        store.delete(pk, sk)
        store.update('COUNTER', f'TASKS#{queue}', add={'open': -1, status: 1})
        store.update('COUNTER', f"REASON#{queue}#{task['reason']}", add={'n': -1})

    def close_task(payload):
        if payload.get('task_id'):
            finish(payload['task_id'], 'done')

    @bp.get('/task/next')
    @need
    def next_task():
        """Hand the user the task they already hold, or the next free one."""
        queue = request.args.get('queue', 'events')
        if queue not in QUEUES:
            abort(400)
        pk, user = f'TASK#{queue}', me()
        stamp = now()
        expires = (datetime.now(timezone.utc) + timedelta(minutes=LEASE_MINUTES)
                   ).isoformat(timespec='seconds')
        lease = {'lease_user': user, 'lease_expires': expires}
        held = store.get('LEASE', f'{user}#{queue}')
        if held:
            task = store.get(pk, held['task_sk'])
            if task and task['lease_user'] == user:
                store.update(pk, task['sk'], set=lease, when=('status', '=', 'open'))
                return jsonify(task=task | lease)
        after = None
        while True:
            page = store.query(pk, after=after, limit=25)
            for task in page:
                # An unleased task has lease_expires '', which sorts before
                # any time, so one comparison covers "free" and "lapsed".
                if task['lease_expires'] < stamp and store.update(
                        pk, task['sk'], set=lease, when=('lease_expires', '<', stamp)):
                    store.put({'pk': 'LEASE', 'sk': f'{user}#{queue}', 'task_sk': task['sk']})
                    return jsonify(task=task | lease)
            if len(page) < 25:
                return jsonify(task=None)
            after = page[-1]['sk']

    @bp.post('/task/<tid>/<status>')
    @need
    def end_task(tid, status):
        if status not in ('done', 'skipped'):
            abort(400)
        finish(tid, status)
        return jsonify(ok=True)

    # ---- write -----------------------------------------------------------

    @bp.post('/label')
    @need
    def save_label():
        p = request.json or {}
        check(p.get('crown_id'), p.get('date'))
        fl, seg = p.get('is_flowering'), p.get('segmentation')
        if fl not in FLOWERING and not (p.get('not_visible') or p.get('dead')):
            abort(400, _('is_flowering must be yes, maybe or no'))
        if seg is not None and seg not in SEGMENTATION:
            abort(400, _('bad segmentation value'))
        leafing = p.get('leafing')
        if leafing is not None:
            leafing = float(leafing)
            if not 0 <= leafing <= 100:
                abort(400, _('leafing must be 0-100'))
        intensity = p.get('flowering_intensity')
        seconds = p.get('seconds')
        user, crown_id, date, stamp = me(), p['crown_id'], p['date'], now()
        pk = f'LABEL#{crown_id}'
        first = True
        for old in store.query(pk, prefix=f'{date}#'):
            if old['user'] == user and not old.get('superseded'):
                first = False
                store.update(pk, old['sk'], set={'superseded': 1},
                             remove=('gsi1pk', 'gsi1sk'))
        store.put({
            'pk': pk, 'sk': f'{date}#{stamp}#{user}',
            'gsi1pk': f'DATE#{date}', 'gsi1sk': f'LABEL#{crown_id}#{user}',
            'crown_id': crown_id, 'date': date, 'user': user, 'source': 'tool',
            'is_flowering': fl if fl in FLOWERING else None,
            'flowering_intensity': None if intensity is None else float(intensity),
            'leafing': leafing, 'segmentation': seg,
            'not_visible': int(bool(p.get('not_visible'))), 'dead': int(bool(p.get('dead'))),
            'notes': (p.get('notes') or '')[:2000] or None,
            'seconds': None if seconds is None else float(seconds), 'created_at': stamp})
        if first:
            store.update('COUNTER', f'USER#{user}', add={'labels': 1})
            store.update('COUNTER', f'DAY#{user}#{stamp[:10]}', add={'labels': 1})
            store.update('COUNTER', 'SOURCE#tool', add={'n': 1})
        close_task(p)
        return jsonify(ok=True)

    @bp.post('/outline')
    @need
    def save_outline():
        p = request.json or {}
        check(p.get('crown_id'), p.get('date'))
        try:
            ring = [[round(float(x), 2), round(float(y), 2)] for x, y in p['coords']]
        except (KeyError, TypeError, ValueError):
            abort(400, _('coords must be a list of [x, y]'))
        if not 4 <= len(ring) <= 2000 or ring[0] != ring[-1]:
            abort(400, _('coords must be a closed ring'))
        # 'confirmed' records that someone checked the outline and left it
        # as it was; on a mavic flight it also gives the flight its own copy.
        source = p.get('source', 'edited')
        if source not in ('edited', 'confirmed'):
            abort(400, _('bad source'))
        crown_id, date, pk = p['crown_id'], p['date'], f"OUTLINE#{p['crown_id']}"
        for _ in range(5):
            have = store.query(pk, prefix=f'{date}#')
            # Version 0 is the imported outline; saves in the tool start at 1.
            version = max((o['version'] for o in have), default=0) + 1
            if store.put({
                    'pk': pk, 'sk': f'{date}#{version:04d}',
                    'gsi1pk': 'OUTLINES', 'gsi1sk': f'{date}#{crown_id}#{version:04d}',
                    'crown_id': crown_id, 'date': date, 'version': version,
                    'source': source, 'user': me(), 'coords': ring,
                    'created_at': now()}, if_absent=True):
                break
            time.sleep(0.05)      # someone saved the same version; take the next
        else:
            abort(409, _('could not save the outline; try again'))
        store.update('COUNTER', f'USER#{me()}', add={'outline_edits': 1})
        close_task(p)
        return jsonify(ok=True, version=version)

    @bp.post('/outline/revert')
    @need
    def revert_outline():
        """Remove every version of a crown's outline saved in the tool on
        one flight, back to the imported or inherited outline."""
        p = request.json or {}
        check(p.get('crown_id'), p.get('date'))
        pk = f"OUTLINE#{p['crown_id']}"
        for item in store.query(pk, prefix=f"{p['date']}#"):
            store.delete(pk, item['sk'])
        return jsonify(ok=True)

    # ---- stats -----------------------------------------------------------

    @bp.get('/stats')
    @need
    def stats():
        user = me()
        counters = {c['sk']: c for c in store.query('COUNTER')}
        queues = {q: {k: counters.get(f'TASKS#{q}', {}).get(k, 0)
                      for k in ('open', 'done', 'skipped')} for q in QUEUES}
        reasons = sorted(
            (dict(queue=sk.split('#')[1], reason=sk.split('#')[2], n=c.get('n', 0))
             for sk, c in counters.items() if sk.startswith('REASON#') and c.get('n', 0) > 0),
            key=lambda r: (r['queue'], -r['n']))
        people = sorted(
            (dict(name=u['email'], role='admin' if 'admin' in u['tools'] else 'member',
                  labels=counters.get(f"USER#{u['email']}", {}).get('labels', 0),
                  outline_edits=counters.get(f"USER#{u['email']}", {}).get('outline_edits', 0))
             for u in store.query('USER') if 'labeling' in u['tools']),
            key=lambda r: -r['labels'])
        cfg = files.json('config.json')
        totals = dict(cfg.get('labelsBySource', {}))
        totals['tool'] = counters.get('SOURCE#tool', {}).get('n', 0)
        return jsonify(
            queues=queues, reasons=reasons, users=people, labelsBySource=totals,
            mine=counters.get(f'USER#{user}', {}).get('labels', 0),
            today=counters.get(f'DAY#{user}#{now()[:10]}', {}).get('labels', 0),
            flights=sum(1 for d in cfg['dates'] if d['cog']))

    @bp.post('/queue/rebuild')
    @need
    def rebuild():
        # Choosing tasks reads every prediction; it is done offline
        # (build_db.py, then export.py) and the result uploaded.
        abort(501, _('Queues are rebuilt offline: portal/labeling/build_db.py, '
                     'then portal/app/export.py.'))

    return bp
