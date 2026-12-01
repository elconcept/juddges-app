"""Exercise real GoTrue password, refresh, logout and PostgREST row ownership.

For disposable CI/local databases only. The two confirmed accounts are created
through GoTrue's admin endpoint and removed in a finally block.
"""
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid


def main():
    auth = os.environ['SMOKE_AUTH_URL'].rstrip('/')
    rest = os.environ['SMOKE_REST_URL'].rstrip('/')
    anon = os.environ['SUPABASE_ANON_KEY']
    service = os.environ['SUPABASE_SERVICE_ROLE_KEY']
    password = uuid.uuid4().hex
    users = []

    def api(url, method='GET', data=None, token=anon, key=anon):
        req = Request(url, method=method, data=json.dumps(data).encode() if data is not None else None,
                      headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token,
                               'apikey': key, 'Prefer': 'return=representation'})
        with urlopen(req, timeout=12) as response:
            raw = response.read()
            return json.loads(raw) if raw else None

    try:
        sessions = []
        chats = []
        for _ in range(2):
            email = f"ci-{uuid.uuid4().hex}@example.com"
            user = api(auth + '/admin/users', 'POST', {'email': email, 'password': password, 'email_confirm': True}, service, service)
            users.append(user['id'])
            session = api(auth + '/token?grant_type=password', 'POST', {'email': email, 'password': password})
            session = api(auth + '/token?grant_type=refresh_token', 'POST', {'refresh_token': session['refresh_token']})
            token = session['access_token']
            assert api(auth + '/user', token=token)['id'] == user['id']
            sessions.append(token)
            rows = api(rest + '/chats', 'POST', {'user_id': user['id'], 'title': 'private CI chat'}, token)
            chats.append(rows[0]['id'])
        for i, token in enumerate(sessions):
            visible = api(rest + '/chats?select=id', token=token)
            assert visible == [{'id': chats[i]}], 'Unexpected chat visibility'
            try:
                api(rest + '/chats', 'POST', {'user_id': users[1-i], 'title': 'invalid owner'}, token)
            except HTTPError as error:
                assert error.code in (401, 403), error.code
            else:
                raise AssertionError('Cross-user insert accepted')
        try:
            assert api(rest + '/chats?select=id') == [], 'Anonymous chat exposure'
        except HTTPError as error:
            assert error.code in (401, 403), error.code
        for token in sessions:
            api(auth + '/logout', 'POST', token=token)
    finally:
        for user_id in users:
            api(auth + '/admin/users/' + user_id, 'DELETE', token=service, key=service)
    print('GoTrue login, refresh, logout and PostgREST two-user + anonymous isolation passed')


if __name__ == '__main__':
    main()
