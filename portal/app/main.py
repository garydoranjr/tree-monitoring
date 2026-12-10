#!/usr/bin/env python
"""The portal's server code: sign-in, the labeling API and the admin API.

The same code runs in two places.

Hosted (PORTAL_MODE=cloud), it is one Lambda function behind CloudFront at
https://crownphenology.org, answering /api/* and /auth/*. The pages, the
imagery and the results data are files in S3 that CloudFront serves itself.
State is in DynamoDB; sign-in is Cognito (portal/deploy/).

Locally, `python portal/app/main.py` is a Flask server on port 8060 that
also serves the pages (portal/static) and the data files, keeps its state in
a SQLite file and takes a typed email as the sign-in:

    python portal/make_cogs.py              # once: browser copies of the mosaics
    python portal/labeling/build_db.py      # once: crowns, labels, predictions, queues
    python portal/results/build.py          # once: results data and Planet layers
    python portal/app/export.py             # once: the labeling reference files
    python portal/app/main.py               # http://127.0.0.1:8060
"""
import gzip
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

HERE = Path(__file__).resolve().parent
if __package__ in (None, ''):           # run as a script
    sys.path.insert(0, str(HERE.parents[1]))
    __package__ = 'portal.app'

from . import admin, auth, labeling  # noqa: E402
from .i18n import _  # noqa: E402
from .store import DynamoStore, SqliteStore  # noqa: E402

LOCAL_DATA_DIR = Path('/Volumes/Earth03/flower/portal')
LOCAL_STORE = HERE.parent / 'data' / 'store.db'
# Files served to signed-in users only: URL prefix -> directory under the
# data dir. Hosted, these are prefixes of the bucket, guarded by CloudFront.
DATA_ROUTES = {'cogs': 'cogs', 'planet': 'planet', 'results-data': 'results'}
PAGES = ('labeling', 'results', 'admin')
FILE_CACHE_SECONDS = 300


class Missing(Exception):
    pass


class Files:
    """The labeling reference files (export.py), cached briefly in memory."""

    def __init__(self, read):
        self.read, self.cache = read, {}

    def json(self, key, **kw):
        hit = self.cache.get(key)
        if hit is None or hit[0] < time.time():
            try:
                value = json.loads(self.read(key))
            except Missing:
                if 'missing' in kw:
                    return kw['missing']
                abort(404, _('{key} has not been exported', key=key))
            if len(self.cache) > 64:
                self.cache.clear()
            hit = self.cache[key] = (time.time() + FILE_CACHE_SECONDS, value)
        return hit[1]


def local_reader(data_dir):
    def read(key):
        path = Path(data_dir) / 'labeling-data' / key
        if not path.is_file():
            raise Missing(key)
        return path.read_bytes()
    return read


def s3_reader(bucket, region):
    import boto3
    s3 = boto3.client('s3', region_name=region)

    def read(key):
        try:
            return s3.get_object(Bucket=bucket, Key=f'labeling-data/{key}')['Body'].read()
        except s3.exceptions.NoSuchKey:
            raise Missing(key)
    return read


def create_app(cfg, store, files, identity, data_dir=None):
    static = HERE.parent / 'static'
    app = Flask(__name__, static_folder=str(static) if data_dir else None, static_url_path='')
    cloud = cfg['mode'] == 'cloud'
    requires = partial(auth.requires, cfg, store)

    @app.before_request
    def guard():
        # Hosted, only CloudFront may call the function: it adds this header.
        if cloud and request.headers.get('x-origin-secret') != cfg['origin_secret']:
            abort(403)
        # A page on another site must not be able to make a signed-in browser
        # change anything: writes have to come from our own pages.
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            origin = request.headers.get('Origin')
            ours = cfg['origin'] if cloud else request.host_url.rstrip('/')
            if origin is not None and origin != ours:
                abort(403, _('cross-site request refused'))
            # A cross-site form cannot send JSON without asking first.
            if request.method == 'POST' and not request.is_json:
                abort(415, _('JSON only'))

    @app.errorhandler(HTTPException)
    def as_json(err):
        return jsonify(error=err.description), err.code

    @app.after_request
    def compress(resp):
        # Hosted, nothing between the function and the browser compresses
        # API answers, and a flight's outlines are about 2 MB of JSON.
        if (cloud and resp.mimetype == 'application/json' and not resp.direct_passthrough
                and 'gzip' in request.headers.get('Accept-Encoding', '')
                and 'Content-Encoding' not in resp.headers):
            body = resp.get_data()
            if len(body) > 2000:
                resp.set_data(gzip.compress(body, compresslevel=5))
                resp.headers['Content-Encoding'] = 'gzip'
                resp.headers['Vary'] = 'Accept-Encoding'
        return resp

    @app.after_request
    def never_cached(resp):
        if request.path.startswith(('/api/', '/auth/')):
            resp.headers['Cache-Control'] = 'no-store'
        elif request.path.endswith(('/', '.html', '.js', '.css')):
            resp.headers['Cache-Control'] = 'no-cache'   # local: pages are being edited
        return resp

    app.register_blueprint(auth.make_blueprint(cfg, store))
    app.register_blueprint(labeling.make_blueprint(store, files, requires),
                           url_prefix='/api/labeling')
    app.register_blueprint(admin.make_blueprint(store, identity, requires),
                           url_prefix='/api/admin')

    if data_dir:    # local only: the pages and the data files
        @app.get('/')
        def landing():
            return app.send_static_file('index.html')

        def page(name):
            return lambda: app.send_static_file(f'{name}/index.html')

        for name in PAGES:
            app.add_url_rule(f'/{name}/', f'page_{name}', page(name))

        def data_file(folder):
            @requires()
            def serve(name):
                user = auth.current_user(cfg, store)
                if not auth.DATA_TOOLS & set(user['tools']):
                    abort(403)
                return send_from_directory(Path(data_dir) / folder, name,
                                           conditional=True, max_age=3600)
            return serve

        for prefix, folder in DATA_ROUTES.items():
            app.add_url_rule(f'/{prefix}/<path:name>', f'data_{prefix}', data_file(folder))
    return app


def cloud_app():
    """The app as the Lambda function runs it; settings from the environment
    and the secrets from SSM Parameter Store."""
    import boto3
    region = os.environ['AWS_REGION']
    prefix = os.environ['PORTAL_SSM_PREFIX']
    names = {f'{prefix}/{k}': k for k in ('session-secret', 'origin-secret', 'cf-private-key')}
    found = boto3.client('ssm', region_name=region).get_parameters(
        Names=list(names), WithDecryption=True)
    secret = {names[p['Name']]: p['Value'] for p in found['Parameters']}
    pool = os.environ['COGNITO_POOL_ID']
    cfg = {
        'mode': 'cloud', 'origin': os.environ['PORTAL_ORIGIN'],
        'session_secret': secret['session-secret'], 'origin_secret': secret['origin-secret'],
        'cf_private_key': secret['cf-private-key'],
        'cf_key_pair_id': os.environ['CF_KEY_PAIR_ID'],
        'cognito_domain': os.environ['COGNITO_DOMAIN'],
        'cognito_client_id': os.environ['COGNITO_CLIENT_ID'],
        'cognito_client_secret': os.environ['COGNITO_CLIENT_SECRET'],
        'cognito_issuer': f'https://cognito-idp.{region}.amazonaws.com/{pool}',
    }
    return create_app(cfg, DynamoStore(os.environ['PORTAL_TABLE'], region),
                      Files(s3_reader(os.environ['PORTAL_BUCKET'], region)),
                      admin.CognitoIdentity(pool, region))


def local_app(data_dir=LOCAL_DATA_DIR, store_path=LOCAL_STORE, port=8060):
    import secrets
    store_path = Path(store_path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(store_path)
    key = store.get('META', 'session-secret')
    if key is None:
        key = {'pk': 'META', 'sk': 'session-secret', 'value': secrets.token_hex(32)}
        store.put(key)
    cfg = {'mode': 'local', 'origin': f'http://127.0.0.1:{port}',
           'session_secret': key['value']}
    return create_app(cfg, store, Files(local_reader(data_dir)), admin.LocalIdentity(),
                      data_dir=data_dir)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-dir', default=str(LOCAL_DATA_DIR),
                    help='directory holding cogs/, planet/, results/ and labeling-data/')
    ap.add_argument('--store', default=str(LOCAL_STORE), help='SQLite file for local state')
    ap.add_argument('--port', type=int, default=8060)
    ap.add_argument('--debug', action='store_true', help='reload when the Python files change')
    args = ap.parse_args()
    app = local_app(args.data_dir, args.store, args.port)
    app.run(host='127.0.0.1', port=args.port, debug=args.debug, threaded=True)


if __name__ == '__main__':
    main()
