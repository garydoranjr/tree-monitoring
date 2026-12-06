"""The labeling tool's API (the stand-in for API Gateway + Lambda).

Mounted by portal/server.py under /api/labeling. Sign-in, the pages and the
imagery are the portal's; this module only reads and writes the labeling
tables (db.py) and hands out queue tasks (task_queue.py).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from flask import Blueprint, abort, current_app, jsonify, request

from . import db, task_queue

FLOWERING = {'yes', 'maybe', 'no'}
SEGMENTATION = {'good', 'okay', 'bad'}


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def make_blueprint(conn, user, role, data_dir):
    """`conn`, `user` and `role` are the portal's request helpers: the open
    database connection, the signed-in name (401 if none) and their role."""
    cog_dir = Path(data_dir) / 'cogs'
    bp = Blueprint('labeling', __name__)

    def meta(key_):
        row = conn().execute('SELECT value FROM meta WHERE key = ?',
                             (key_,)).fetchone()
        return row['value'] if row else None

    # ---- read ------------------------------------------------------------

    @bp.get('/config')
    def config():
        c = conn()
        have = set(task_queue.available_dates(cog_dir))
        dates = [dict(date=r['date'], sensor=r['sensor'], cog=r['date'] in have)
                 for r in c.execute('SELECT * FROM mosaics ORDER BY date')]
        ext = c.execute('SELECT MIN(x), MIN(y), MAX(x), MAX(y) FROM crowns'
                        ).fetchone()
        user()
        return jsonify(dates=dates, extent=list(ext),
                       model=meta('deployed_model'),
                       holdoutEasting=float(meta('holdout_easting') or 0),
                       leaseMinutes=task_queue.LEASE_MINUTES)

    @bp.get('/outlines/<date>')
    def outlines(date):
        """Every crown's outline in force on a flight, with its prediction
        and label status on that flight."""
        user()
        c = conn()
        model = meta('deployed_model')
        rows = c.execute(
            f'SELECT e.*, c.tag, c.latin, c.holdout, p.p_flower, p.p_decid, '
            f'(SELECT COUNT(*) FROM labels l WHERE l.crown_id = e.crown_id '
            f'  AND l.date = :date AND l.superseded = 0) AS n_labels, '
            f'(SELECT COUNT(*) FROM labels l WHERE l.crown_id = e.crown_id '
            f"  AND l.date = :date AND l.superseded = 0 AND l.source = 'tool')"
            f'  AS n_tool '
            f'FROM ({db.EFFECTIVE_OUTLINES}) e JOIN crowns c USING (crown_id) '
            f'LEFT JOIN predictions p ON p.crown_id = e.crown_id '
            f'  AND p.date = :date AND p.model = :model',
            dict(date=date, model=model)).fetchall()
        body = '[' + ','.join(
            '{"id":%s,"tag":%s,"latin":%s,"holdout":%d,"od":"%s","v":%d,'
            '"pf":%s,"pd":%s,"nl":%d,"nt":%d,"c":%s}' % (
                json.dumps(r['crown_id']), json.dumps(r['tag']),
                json.dumps(r['latin']), r['holdout'], r['outline_date'],
                r['version'], json.dumps(r['p_flower']),
                json.dumps(r['p_decid']), r['n_labels'], r['n_tool'],
                r['coords']) for r in rows) + ']'
        return current_app.response_class(body, mimetype='application/json')

    @bp.get('/crown/<crown_id>')
    def crown(crown_id):
        """One crown's whole record: predictions, labels and outlines on
        every flight."""
        user()
        c = conn()
        info = c.execute('SELECT * FROM crowns WHERE crown_id = ?',
                         (crown_id,)).fetchone()
        if info is None:
            abort(404)
        series = [dict(r) for r in c.execute(
            'SELECT date, p_flower AS pf, p_decid AS pd FROM predictions '
            'WHERE crown_id = ? AND model = ? ORDER BY date',
            (crown_id, meta('deployed_model')))]
        labels = [dict(r) for r in c.execute(
            'SELECT id, date, user, source, is_flowering, flowering_intensity,'
            ' leafing, segmentation, not_visible, dead, notes, created_at '
            'FROM labels WHERE crown_id = ? AND superseded = 0 '
            'ORDER BY date, created_at', (crown_id,))]
        outs = c.execute(
            'SELECT date, version, source, user, coords FROM outlines o '
            'WHERE crown_id = ? AND version = (SELECT MAX(version) FROM '
            'outlines WHERE crown_id = o.crown_id AND date = o.date) '
            'ORDER BY date', (crown_id,)).fetchall()
        outs = [dict(date=r['date'], version=r['version'], source=r['source'],
                     user=r['user'], c=json.loads(r['coords'])) for r in outs]
        return jsonify(crown=dict(info), series=series, labels=labels,
                       outlines=outs)

    # ---- write -----------------------------------------------------------

    def close_task(c, payload, name):
        task_id = payload.get('task_id')
        if task_id:
            task_queue.finish(c, int(task_id), name, 'done')

    @bp.post('/label')
    def save_label():
        name = user()
        p = request.json
        fl, seg = p.get('is_flowering'), p.get('segmentation')
        if fl not in FLOWERING and not (p.get('not_visible') or p.get('dead')):
            abort(400, 'is_flowering must be yes, maybe or no')
        if seg is not None and seg not in SEGMENTATION:
            abort(400, 'bad segmentation value')
        leafing = p.get('leafing')
        if leafing is not None and not 0 <= float(leafing) <= 100:
            abort(400, 'leafing must be 0-100')
        c = conn()
        with c:
            c.execute('UPDATE labels SET superseded = 1 WHERE crown_id = ? '
                      "AND date = ? AND user = ? AND source = 'tool'",
                      (p['crown_id'], p['date'], name))
            c.execute(
                'INSERT INTO labels (crown_id, date, user, source, '
                'is_flowering, flowering_intensity, leafing, segmentation, '
                'not_visible, dead, notes, seconds, created_at) '
                "VALUES (?,?,?,'tool',?,?,?,?,?,?,?,?,?)",
                (p['crown_id'], p['date'], name, fl,
                 p.get('flowering_intensity'), leafing, seg,
                 int(bool(p.get('not_visible'))), int(bool(p.get('dead'))),
                 (p.get('notes') or '')[:2000] or None, p.get('seconds'),
                 now()))
        close_task(c, p, name)
        return jsonify(ok=True)

    @bp.post('/outline')
    def save_outline():
        name = user()
        p = request.json
        ring = [[round(float(x), 2), round(float(y), 2)] for x, y in p['coords']]
        if len(ring) < 4 or ring[0] != ring[-1]:
            abort(400, 'coords must be a closed ring')
        # 'confirmed' records that someone checked the outline and left it
        # as it was; on a mavic flight it also gives the flight its own copy.
        source = p.get('source', 'edited')
        if source not in ('edited', 'confirmed'):
            abort(400, 'bad source')
        c = conn()
        with c:
            v = c.execute('SELECT MAX(version) FROM outlines WHERE '
                          'crown_id = ? AND date = ?',
                          (p['crown_id'], p['date'])).fetchone()[0]
            # The first edit on a flight with no outline of its own (a mavic
            # flight) starts at version 1: version 0 is reserved for imports.
            version = 1 if v is None else v + 1
            c.execute(
                'INSERT INTO outlines (crown_id, date, version, source, user,'
                ' coords, created_at) VALUES (?,?,?,?,?,?,?)',
                (p['crown_id'], p['date'], version, source, name,
                 json.dumps(ring, separators=(',', ':')), now()))
        close_task(c, p, name)
        return jsonify(ok=True, version=version)

    @bp.post('/outline/revert')
    def revert_outline():
        """Remove every version of a crown's outline saved in the tool on
        one flight, back to the imported or inherited outline. This is the
        one place the tool deletes rows."""
        user()
        p = request.json
        c = conn()
        with c:
            c.execute('DELETE FROM outlines WHERE crown_id = ? AND date = ? '
                      'AND version > 0', (p['crown_id'], p['date']))
        return jsonify(ok=True)

    # ---- queues ----------------------------------------------------------

    @bp.get('/task/next')
    def next_task():
        queue = request.args.get('queue', 'events')
        task = task_queue.lease_next(conn(), queue, user())
        return jsonify(task=task)

    @bp.post('/task/<int:task_id>/<status>')
    def end_task(task_id, status):
        if status not in ('done', 'skipped'):
            abort(400)
        task_queue.finish(conn(), task_id, user(), status)
        return jsonify(ok=True)

    @bp.get('/stats')
    def stats():
        name = user()
        c = conn()
        queues = {}
        for r in c.execute('SELECT queue, status, COUNT(*) AS n FROM tasks '
                           'GROUP BY queue, status'):
            queues.setdefault(r['queue'], {})[r['status']] = r['n']
        reasons = [dict(r) for r in c.execute(
            "SELECT queue, reason, COUNT(*) AS n FROM tasks WHERE status = "
            "'open' GROUP BY queue, reason ORDER BY queue, n DESC")]
        mine = c.execute(
            "SELECT COUNT(*) FROM labels WHERE user = ? AND source = 'tool' "
            'AND superseded = 0', (name,)).fetchone()[0]
        today = c.execute(
            "SELECT COUNT(*) FROM labels WHERE user = ? AND source = 'tool' "
            'AND superseded = 0 AND created_at >= ?',
            (name, now()[:10])).fetchone()[0]
        users = [dict(r) for r in c.execute(
            "SELECT u.name, u.role, (SELECT COUNT(*) FROM labels l WHERE "
            "l.user = u.name AND l.source = 'tool' AND l.superseded = 0) AS "
            "labels, (SELECT COUNT(*) FROM outlines o WHERE o.user = u.name) "
            'AS outline_edits FROM users u ORDER BY labels DESC')]
        totals = dict(c.execute(
            'SELECT source, COUNT(*) FROM labels WHERE superseded = 0 '
            'GROUP BY source').fetchall())
        return jsonify(queues=queues, reasons=reasons, mine=mine, today=today,
                       users=users, labelsBySource=totals,
                       flights=len(task_queue.available_dates(cog_dir)))

    @bp.post('/queue/rebuild')
    def rebuild():
        if role() != 'admin':
            abort(403)
        return jsonify(task_queue.rebuild(conn(), cog_dir))

    return bp
