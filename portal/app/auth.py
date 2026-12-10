"""Who is signed in and what they may open.

A user is an item in the store (pk 'USER', sk their email) holding the list
of tools an admin has given them: 'results', 'labeling', 'admin'. Nobody can
register themselves; an admin adds each person by email (admin.py).

Signing in proves the email. Hosted, that is Cognito's sign-in page: the
browser is sent there, comes back to /auth/callback with a code, and the
code is exchanged for the user's verified email. Locally it is an email
typed into a box. Either way the result is a signed session cookie holding
the email; the tools are read from the store on every request, so a change
an admin makes applies at once.

Hosted, the imagery and data files are served by CloudFront, not by this
code, and CloudFront lets a browser read them only with signed cookies.
Those are issued here to users who have a tool that needs the files.
"""
import base64
import hashlib
import hmac
import json
import re
import secrets
import time
import urllib.parse
import urllib.request
from functools import wraps

from flask import Blueprint, abort, g, jsonify, make_response, redirect, request

from .i18n import PREFS, _, request_lang

TOOLS = ('results', 'labeling', 'admin')
DATA_TOOLS = {'results', 'labeling'}      # tools that read imagery and data files
SESSION_COOKIE = 'portal_session'
STATE_COOKIE = 'portal_oauth'
SESSION_DAYS = 7
DATA_COOKIE_HOURS = 24
EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')


def now_iso():
    return time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime())


def clean_email(value):
    email = (value or '').strip().lower()
    return email if EMAIL_RE.match(email) and len(email) <= 254 else None


# ---- signed tokens -------------------------------------------------------

def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode()


def _unb64(text):
    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))


def sign(payload, secret):
    body = _b64(json.dumps(payload, separators=(',', ':')).encode())
    mac = hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest()
    return f'{body}.{_b64(mac)}'


def unsign(token, secret):
    """The payload of a token made by sign(), or None if it is forged,
    malformed or past its `exp`."""
    try:
        body, mac = (token or '').split('.')
        want = hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(want, _unb64(mac)):
            return None
        payload = json.loads(_unb64(body))
    except (ValueError, TypeError):
        return None
    return payload if payload.get('exp', 0) > time.time() else None


# ---- CloudFront signed cookies -------------------------------------------

def cloudfront_cookies(origin, key_pair_id, private_key_pem, hours=DATA_COOKIE_HOURS):
    """The three cookies that let a browser read the signed-cookie paths of
    the distribution at `origin` until `hours` from now."""
    import rsa
    policy = json.dumps({'Statement': [{
        'Resource': f'{origin}/*',
        'Condition': {'DateLessThan': {'AWS:EpochTime': int(time.time()) + hours * 3600}},
    }]}, separators=(',', ':')).encode()
    key = rsa.PrivateKey.load_pkcs1(private_key_pem.encode())
    signature = rsa.sign(policy, key, 'SHA-1')

    def enc(data):  # CloudFront's URL-safe base64
        return base64.b64encode(data).decode().translate(str.maketrans('+=/', '-_~'))
    return {'CloudFront-Policy': enc(policy), 'CloudFront-Signature': enc(signature),
            'CloudFront-Key-Pair-Id': key_pair_id}


# ---- the blueprint -------------------------------------------------------

def make_blueprint(cfg, store):
    """cfg: mode ('local' | 'cloud'), origin, session_secret and, hosted,
    cognito_domain / cognito_client_id / cognito_client_secret /
    cognito_issuer, cf_key_pair_id / cf_private_key."""
    bp = Blueprint('auth', __name__)
    cloud = cfg['mode'] == 'cloud'
    secure = cfg['origin'].startswith('https://')

    def set_cookie(resp, name, value, max_age):
        resp.set_cookie(name, value, max_age=max_age, secure=secure, httponly=True,
                        samesite='Lax', path='/')

    def start_session(resp, email):
        exp = int(time.time()) + SESSION_DAYS * 86400
        set_cookie(resp, SESSION_COOKIE, sign({'email': email, 'exp': exp},
                                              cfg['session_secret']), SESSION_DAYS * 86400)

    def data_cookies(resp, user):
        """Give or take away the cookies CloudFront wants for the data files."""
        if not cloud:
            return
        names = ('CloudFront-Policy', 'CloudFront-Signature', 'CloudFront-Key-Pair-Id')
        if user and DATA_TOOLS & set(user['tools']):
            cookies = cloudfront_cookies(cfg['origin'], cfg['cf_key_pair_id'],
                                         cfg['cf_private_key'])
            for name in names:
                set_cookie(resp, name, cookies[name], DATA_COOKIE_HOURS * 3600)
        else:
            for name in names:
                resp.delete_cookie(name, path='/')

    def end_session(resp):
        resp.delete_cookie(SESSION_COOKIE, path='/')
        data_cookies(resp, None)

    @bp.get('/api/me')
    def me():
        user = current_user(cfg, store)
        if user is None:
            return jsonify(user=None, signin='/auth/login' if cloud else 'local')
        resp = jsonify(user=user['email'], tools=user['tools'],
                       role='admin' if 'admin' in user['tools'] else 'member',
                       lang=user.get('lang'))
        start_session(resp, user['email'])   # sliding: each visit renews the week
        data_cookies(resp, user)
        return resp

    @bp.post('/api/prefs')
    def prefs():
        """Save the person's choices on their account: for now the language
        ('auto' follows the browser), so it follows them to other devices."""
        user = current_user(cfg, store)
        if user is None:
            abort(401)
        lang = (request.json or {}).get('lang')
        if lang not in PREFS:
            abort(400, _('lang must be one of auto, en, es'))
        store.update('USER', user['email'], set={'lang': lang})
        return jsonify(ok=True, lang=lang)

    @bp.post('/api/logout')
    def logout():
        resp = jsonify(ok=True, next=(
            f"{cfg['cognito_domain']}/logout?" + urllib.parse.urlencode({
                'client_id': cfg['cognito_client_id'], 'logout_uri': cfg['origin'] + '/'})
            if cloud else '/'))
        end_session(resp)
        return resp

    if not cloud:
        @bp.post('/api/login')
        def local_login():
            """Local development: the typed email is believed. The first
            person to sign in becomes the admin; anyone after that has to
            have been added by an admin, as on the hosted site."""
            email = clean_email((request.json or {}).get('email'))
            if not email:
                abort(400, _('Enter an email address.'))
            if not store.query('USER', limit=1):
                store.put({'pk': 'USER', 'sk': email, 'email': email, 'tools': list(TOOLS),
                           'created_at': now_iso(), 'added_by': 'first sign-in'})
            if store.get('USER', email) is None:
                abort(403, _('That address has not been given access. Ask an admin to add it.'))
            store.update('USER', email, set={'last_login': now_iso()})
            resp = jsonify(ok=True)
            start_session(resp, email)
            return resp
        return bp

    # ---- hosted: Cognito's sign-in page (OAuth 2 authorization code) -----

    callback = cfg['origin'] + '/auth/callback'

    def safe_next(path):
        return path if path and path.startswith('/') and not path.startswith('//') else '/'

    @bp.get('/auth/login')
    def login():
        state = secrets.token_urlsafe(24)
        resp = redirect(f"{cfg['cognito_domain']}/oauth2/authorize?" + urllib.parse.urlencode({
            'response_type': 'code', 'client_id': cfg['cognito_client_id'],
            'redirect_uri': callback, 'scope': 'openid email', 'state': state}))
        set_cookie(resp, STATE_COOKIE, sign(
            {'state': state, 'next': safe_next(request.args.get('next')),
             'exp': int(time.time()) + 900}, cfg['session_secret']), 900)
        return resp

    def message_page(title, text, status):
        title, text = _(title), _(text)     # given in English, shown in the visitor's language
        resp = make_response(
            f'<!DOCTYPE html><html lang="{request_lang()}"><meta charset="utf-8"><title>{_("BCI crowns")}</title>'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<body style="font:15px system-ui;background:#111;color:#efefef;'
            'max-width:460px;margin:15vh auto;padding:0 20px">'
            f'<h2>{title}</h2><p style="color:#9c9c9c">{text}</p>'
            f'<p><a style="color:#338ced" href="/">{_("Back to the site")}</a></p>', status)
        resp.headers['Cache-Control'] = 'no-store'
        return resp

    @bp.get('/auth/callback')
    def auth_callback():
        saved = unsign(request.cookies.get(STATE_COOKIE), cfg['session_secret'])
        if request.args.get('error') or not saved or not hmac.compare_digest(
                saved['state'], request.args.get('state', '')):
            return message_page('Sign-in did not finish',
                                'Please start again from the site.', 400)
        basic = base64.b64encode(
            f"{cfg['cognito_client_id']}:{cfg['cognito_client_secret']}".encode()).decode()
        req = urllib.request.Request(
            f"{cfg['cognito_domain']}/oauth2/token",
            data=urllib.parse.urlencode({
                'grant_type': 'authorization_code', 'code': request.args.get('code', ''),
                'redirect_uri': callback}).encode(),
            headers={'Authorization': f'Basic {basic}',
                     'Content-Type': 'application/x-www-form-urlencoded'})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                tokens = json.load(r)
            # The token came straight from Cognito over TLS in answer to our
            # client secret, so its claims are read without checking the
            # signature again (OpenID Connect Core, 3.1.3.7).
            claims = json.loads(_unb64(tokens['id_token'].split('.')[1]))
        except Exception:
            return message_page('Sign-in did not finish',
                                'The sign-in service did not answer. Please try again.', 502)
        email = clean_email(claims.get('email'))
        ok = (claims.get('iss') == cfg['cognito_issuer']
              and claims.get('aud') == cfg['cognito_client_id']
              and claims.get('token_use') == 'id' and claims.get('exp', 0) > time.time()
              and claims.get('email_verified') in (True, 'true') and email)
        user = store.get('USER', email) if ok else None
        if user is None:
            resp = message_page(
                'No access yet', 'This account has not been given access to the site. '
                'Ask an admin to add your email address.', 403)
            end_session(resp)
            return resp
        store.update('USER', email, set={'last_login': now_iso()})
        resp = redirect(saved['next'])
        resp.delete_cookie(STATE_COOKIE, path='/')
        start_session(resp, email)
        data_cookies(resp, user)
        return resp

    return bp


def current_user(cfg, store):
    """The signed-in user's item, or None. Cached for the request."""
    if 'user' not in g:
        token = unsign(request.cookies.get(SESSION_COOKIE), cfg['session_secret'])
        g.user = store.get('USER', token['email']) if token else None
    return g.user


def requires(cfg, store, tool=None):
    """Decorator: 401 unless signed in, 403 unless the user has `tool`."""
    def wrap(view):
        @wraps(view)
        def inner(*args, **kwargs):
            user = current_user(cfg, store)
            if user is None:
                abort(401)
            if tool and tool not in user['tools']:
                abort(403, _('You do not have access to this tool ({tool}).', tool=tool))
            return view(*args, **kwargs)
        return inner
    return wrap
