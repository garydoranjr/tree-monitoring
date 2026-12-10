"""The admin console's API, mounted at /api/admin: who may sign in, and which
tools each person may open.

Adding a person does two things: it records their email and tools in the
store, and (hosted) it creates their sign-in in Cognito, which emails them a
temporary password. Locally there is no Cognito, so only the first happens.
"""
from flask import Blueprint, abort, g, jsonify, request

from .auth import TOOLS, clean_email, now_iso
from .i18n import _

DEFAULT_TOOLS = ('results',)


class LocalIdentity:
    """Local development: there are no sign-in accounts to manage."""
    def statuses(self):
        return {}

    def invite(self, email, resend=False):
        pass

    def remove(self, email):
        pass


class CognitoIdentity:
    def __init__(self, pool_id, region):
        import boto3
        self.pool, self.client = pool_id, boto3.client('cognito-idp', region_name=region)

    def statuses(self):
        """email -> 'invited' (has not signed in yet) | 'active' | other."""
        out, kw = {}, {'UserPoolId': self.pool, 'Limit': 60}
        while True:
            page = self.client.list_users(**kw)
            for u in page['Users']:
                email = next((a['Value'] for a in u['Attributes'] if a['Name'] == 'email'), None)
                status = {'FORCE_CHANGE_PASSWORD': 'invited', 'CONFIRMED': 'active'}.get(
                    u['UserStatus'], u['UserStatus'].lower())
                if email:
                    out[email.lower()] = status if u.get('Enabled', True) else 'disabled'
            if 'PaginationToken' not in page:
                return out
            kw['PaginationToken'] = page['PaginationToken']

    def invite(self, email, resend=False):
        """Create the sign-in and email the temporary password (or email a
        fresh one to someone who never used theirs)."""
        kw = {'UserPoolId': self.pool, 'Username': email, 'DesiredDeliveryMediums': ['EMAIL']}
        if resend:
            kw['MessageAction'] = 'RESEND'
        else:
            kw['UserAttributes'] = [{'Name': 'email', 'Value': email},
                                    {'Name': 'email_verified', 'Value': 'true'}]
        try:
            self.client.admin_create_user(**kw)
        except self.client.exceptions.UsernameExistsException:
            pass      # the sign-in is already there; only the access was missing
        except self.client.exceptions.UnsupportedUserStateException:
            abort(409, _('This person has already signed in; they can use '
                         '"Forgot your password?" on the sign-in page.'))

    def remove(self, email):
        try:
            self.client.admin_delete_user(UserPoolId=self.pool, Username=email)
        except self.client.exceptions.UserNotFoundException:
            pass


def make_blueprint(store, identity, requires):
    bp = Blueprint('admin', __name__)
    need = requires('admin')

    def tools_from(payload):
        tools = payload.get('tools')
        if not isinstance(tools, list) or any(t not in TOOLS for t in tools):
            abort(400, _('tools must be a list from {tools}', tools=', '.join(TOOLS)))
        return [t for t in TOOLS if t in tools]      # canonical order, no repeats

    def target(email):
        user = store.get('USER', clean_email(email) or '')
        if user is None:
            abort(404, _('no such user'))
        return user

    @bp.get('/users')
    @need
    def users():
        statuses = identity.statuses()
        counters = {c['sk']: c for c in store.query('COUNTER', prefix='USER#')}
        rows = [dict(email=u['email'], tools=u['tools'], created_at=u.get('created_at'),
                     added_by=u.get('added_by'), last_login=u.get('last_login'),
                     status=statuses.get(u['email'], 'active' if u.get('last_login') else 'added'),
                     labels=counters.get(f"USER#{u['email']}", {}).get('labels', 0))
                for u in store.query('USER')]
        return jsonify(users=rows, tools=list(TOOLS), defaultTools=list(DEFAULT_TOOLS),
                       me=g.user['email'])

    @bp.post('/users')
    @need
    def add_user():
        p = request.json or {}
        email = clean_email(p.get('email'))
        if not email:
            abort(400, _('Enter a valid email address.'))
        tools = tools_from(p)
        if store.get('USER', email) is not None:
            abort(409, _('{email} already has access.', email=email))
        identity.invite(email)
        store.put({'pk': 'USER', 'sk': email, 'email': email, 'tools': tools,
                   'created_at': now_iso(), 'added_by': g.user['email']})
        return jsonify(ok=True)

    @bp.post('/users/<email>/tools')
    @need
    def set_tools(email):
        user = target(email)
        tools = tools_from(request.json or {})
        if user['email'] == g.user['email'] and 'admin' not in tools:
            abort(400, _('You cannot remove your own admin access; ask another admin.'))
        store.update('USER', user['email'], set={'tools': tools})
        return jsonify(ok=True, tools=tools)

    @bp.post('/users/<email>/resend')
    @need
    def resend(email):
        identity.invite(target(email)['email'], resend=True)
        return jsonify(ok=True)

    @bp.delete('/users/<email>')
    @need
    def remove_user(email):
        user = target(email)
        if user['email'] == g.user['email']:
            abort(400, _('You cannot remove yourself; ask another admin.'))
        identity.remove(user['email'])
        store.delete('USER', user['email'])      # their labels stay, under their email
        return jsonify(ok=True)

    return bp
