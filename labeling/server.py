#!/usr/bin/env python
"""Local version of the crown labeling tool.

One Flask process stands in for the hosted pieces of
docs/active_learning_labeling_design.md so the interface can be developed
before anything is deployed:

  hosted                         here
  -----------------------------  ---------------------------------------
  S3 + CloudFront (site, COGs)   static/ and <data-dir>/cogs, served with
                                 HTTP range requests
  API Gateway + Lambda           the /api routes below
  DynamoDB                       labeling/data/labeling.db (SQLite)
  Cognito + Google log-in        a name typed on the sign-in screen

The browser reads the mosaics straight from the COGs, as it will from S3;
this server never renders imagery.

    python labeling/make_cogs.py     # once: browser copies of the mosaics
    python labeling/build_db.py      # once: crowns, labels, predictions, queues
    python labeling/server.py        # http://127.0.0.1:8060
"""
import json
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
from flask import (Flask, abort, g, jsonify, request, send_from_directory,
                   session)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import db  # noqa: E402
import task_queue  # noqa: E402

FLOWERING = {'yes', 'maybe', 'no'}
SEGMENTATION = {'good', 'okay', 'bad'}


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def make_app(data_dir, db_path):
    cog_dir = Path(data_dir) / 'cogs'
    app = Flask(__name__, static_folder=str(HERE / 'static'), static_url_path='')

    con = db.init(db_path)
    key = con.execute("SELECT value FROM meta WHERE key = 'secret'").fetchone()
    if key is None:
        key = (secrets.token_hex(32),)
        with con:
            con.execute("INSERT INTO meta VALUES ('secret', ?)", key)
    app.secret_key = key[0]
    con.close()

    def conn():
        if 'con' not in g:
            g.con = db.connect(db_path)
        return g.con

    @app.teardown_appcontext
    def close(_exc):
        c = g.pop('con', None)
        if c is not None:
            c.close()

    def user():
        name = session.get('user')
        if not name:
            abort(401)
        return name

    def role():
        row = conn().execute('SELECT role FROM users WHERE name = ?',
                             (user(),)).fetchone()
        return row['role'] if row else 'labeler'

    def meta(key_):
        row = conn().execute('SELECT value FROM meta WHERE key = ?',
                             (key_,)).fetchone()
        return row['value'] if row else None

    @app.get('/')
    def index():
        return app.send_static_file('index.html')

    @app.get('/cogs/<name>')
    def cog(name):
        return send_from_directory(cog_dir, name, conditional=True,
                                   mimetype='image/tiff', max_age=3600)

    # ---- sign-in (stand-in for Google log-in) ---------------------------

    @app.post('/api/login')
    def login():
        name = (request.json.get('name') or '').strip()[:60]
        if not name:
            abort(400, 'name required')
        c = conn()
        with c:
            first = c.execute('SELECT COUNT(*) FROM users').fetchone()[0] == 0
            c.execute('INSERT OR IGNORE INTO users VALUES (?, ?, ?)',
                      (name, 'admin' if first else 'labeler', now()))
        session['user'] = name
        session.permanent = True
        return jsonify(ok=True)

    @app.post('/api/logout')
    def logout():
        session.clear()
        return jsonify(ok=True)

    # ---- read ------------------------------------------------------------

    @app.get('/api/config')
    def config():
        c = conn()
        have = set(task_queue.available_dates(cog_dir))
        dates = [dict(date=r['date'], sensor=r['sensor'], cog=r['date'] in have)
                 for r in c.execute('SELECT * FROM mosaics ORDER BY date')]
        ext = c.execute('SELECT MIN(x), MIN(y), MAX(x), MAX(y) FROM crowns'
                        ).fetchone()
        return jsonify(user=session.get('user'),
                       role=role() if session.get('user') else None,
                       dates=dates, extent=list(ext),
                       model=meta('deployed_model'),
                       holdoutEasting=float(meta('holdout_easting') or 0),
                       leaseMinutes=task_queue.LEASE_MINUTES)

    @app.get('/api/outlines/<date>')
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
        return app.response_class(body, mimetype='application/json')

    @app.get('/api/crown/<crown_id>')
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

    @app.post('/api/label')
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

    @app.post('/api/outline')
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

    @app.post('/api/outline/revert')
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

    @app.get('/api/task/next')
    def next_task():
        queue = request.args.get('queue', 'events')
        task = task_queue.lease_next(conn(), queue, user())
        return jsonify(task=task)

    @app.post('/api/task/<int:task_id>/<status>')
    def end_task(task_id, status):
        if status not in ('done', 'skipped'):
            abort(400)
        task_queue.finish(conn(), task_id, user(), status)
        return jsonify(ok=True)

    @app.get('/api/stats')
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

    @app.post('/api/queue/rebuild')
    def rebuild():
        if role() != 'admin':
            abort(403)
        return jsonify(task_queue.rebuild(conn(), cog_dir))

    return app


@click.command()
@click.option('--data-dir', default=str(db.DATA_DIR), show_default=True,
              help='Directory holding cogs/.')
@click.option('--db', 'db_path', default=str(db.DB_PATH), show_default=True)
@click.option('--port', default=8060, show_default=True)
@click.option('--debug/--no-debug', default=True, show_default=True,
              help='Reload the server when its Python files change.')
def main(data_dir, db_path, port, debug):
    app = make_app(data_dir, db_path)
    app.run(host='127.0.0.1', port=port, debug=debug, threaded=True)


if __name__ == '__main__':
    main()
