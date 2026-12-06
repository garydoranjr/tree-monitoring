#!/usr/bin/env python
"""Local version of the BCI crown portal: a landing page and two apps, the
labeling tool and the results viewer, on shared serving.

One Flask process stands in for the hosted pieces of
docs/active_learning_labeling_design.md so the pages can be developed before
anything is deployed:

  hosted                          here
  ------------------------------  ---------------------------------------
  S3 + CloudFront: the site       static/ (/, /labeling/, /results/, /shared/)
  S3 + CloudFront: imagery, data  <data-dir>/cogs, planet/ and results/,
                                  served with HTTP range requests
  API Gateway + Lambda            /api/labeling (labeling/api.py)
  DynamoDB                        portal/data/portal.db (SQLite)
  Cognito + Google log-in         a name typed on the sign-in screen

Everything the results viewer needs is a static file (results/build.py), so
hosted it is S3 alone; only the labeling tool has an API. Both apps read the
same drone mosaics (/cogs/<date>.tif) straight from the browser; this server
never renders imagery.

    python portal/make_cogs.py              # once: browser copies of the mosaics
    python portal/labeling/build_db.py      # once: crowns, labels, predictions, queues
    python portal/results/build.py          # once: results data and Planet layers
    python portal/server.py                 # http://127.0.0.1:8060
"""
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

import click
from flask import (Flask, abort, g, jsonify, request, send_from_directory,
                   session)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from portal.labeling import api as labeling_api  # noqa: E402
from portal.labeling import db  # noqa: E402

# Files served to signed-in users only: URL prefix -> directory under the
# data dir. Hosted, these are prefixes of one bucket.
DATA_ROUTES = {'cogs': 'cogs', 'planet': 'planet', 'results-data': 'results'}
APPS = ('labeling', 'results')


def make_app(data_dir, db_path):
    data_dir = Path(data_dir)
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

    # ---- pages -----------------------------------------------------------

    @app.get('/')
    def landing():
        return app.send_static_file('index.html')

    def app_page(name):
        return lambda: app.send_static_file(f'{name}/index.html')

    for name in APPS:
        app.add_url_rule(f'/{name}/', f'page_{name}', app_page(name))

    @app.after_request
    def no_stale_pages(resp):
        # The pages are edited while the server runs; never serve a cached one.
        if request.path.endswith(('/', '.html', '.js', '.css')):
            resp.headers['Cache-Control'] = 'no-cache'
        return resp

    # ---- imagery and data files ------------------------------------------

    def data_file(folder):
        def serve(name):
            user()
            return send_from_directory(data_dir / folder, name,
                                       conditional=True, max_age=3600)
        return serve

    for prefix, folder in DATA_ROUTES.items():
        app.add_url_rule(f'/{prefix}/<path:name>', f'data_{prefix}',
                         data_file(folder))

    # ---- sign-in (stand-in for Google log-in) ----------------------------

    @app.post('/api/login')
    def login():
        name = (request.json.get('name') or '').strip()[:60]
        if not name:
            abort(400, 'name required')
        c = conn()
        with c:
            first = c.execute('SELECT COUNT(*) FROM users').fetchone()[0] == 0
            c.execute('INSERT OR IGNORE INTO users VALUES (?, ?, ?)',
                      (name, 'admin' if first else 'labeler',
                       datetime.now(timezone.utc).isoformat(timespec='seconds')))
        session['user'] = name
        session.permanent = True
        return jsonify(ok=True)

    @app.post('/api/logout')
    def logout():
        session.clear()
        return jsonify(ok=True)

    @app.get('/api/me')
    def me():
        name = session.get('user')
        return jsonify(user=name, role=role() if name else None)

    app.register_blueprint(
        labeling_api.make_blueprint(conn, user, role, data_dir),
        url_prefix='/api/labeling')
    return app


@click.command()
@click.option('--data-dir', default=str(db.DATA_DIR), show_default=True,
              help='Directory holding cogs/, planet/ and results/.')
@click.option('--db', 'db_path', default=str(db.DB_PATH), show_default=True)
@click.option('--port', default=8060, show_default=True)
@click.option('--debug/--no-debug', default=True, show_default=True,
              help='Reload the server when its Python files change.')
def main(data_dir, db_path, port, debug):
    app = make_app(data_dir, db_path)
    app.run(host='127.0.0.1', port=port, debug=debug, threaded=True)


if __name__ == '__main__':
    main()
