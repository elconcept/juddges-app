"""Update a named standalone Portainer stack with the CI-verified image digests."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request


def plan(action, stacks, endpoint, stack_id, name, initial, images, compose):
    if endpoint < 1 or not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', name):
        raise ValueError('Missing or invalid Portainer endpoint/stack name')
    at_endpoint = [s for s in stacks if s['EndpointId'] == endpoint and s['Name'] == name]
    body = {'StackFileContent': compose}
    if action == 'update':
        if (len(at_endpoint) != 1 or at_endpoint[0]['Id'] != stack_id or
                at_endpoint[0]['Type'] != 2 or at_endpoint[0].get('GitConfig')):
            raise ValueError('Expected a matching standalone, file-managed stack ID and name')
        env = {x['name']: x['value'] for x in at_endpoint[0]['Env']}
        method, route = 'PUT', f'/api/stacks/{stack_id}?endpointId={endpoint}'
        body.update(Prune=False, PullImage=True)
    elif action == 'create' and stack_id is None and not at_endpoint:
        env = dict(initial)
        method, route = 'POST', f'/api/stacks/create/standalone/string?endpointId={endpoint}'
        body['Name'] = name
    else:
        raise ValueError('Create requires a new stack name and no existing stack ID')
    env.update(images)
    body['Env'] = [{'name': k, 'value': v} for k,v in sorted(env.items())]
    return method, route, body


def check_aliases(containers, network, claimed, own_project):
    """Compare DNS names using the network-scoped Docker summary (no Env)."""
    for container in containers:
        labels = container.get('Labels') or {}
        if own_project and labels.get('com.docker.compose.project') == own_project:
            continue
        endpoint = container['NetworkSettings']['Networks'].get(network)
        if endpoint is None:
            continue
        if 'Aliases' not in endpoint and 'DNSNames' not in endpoint:
            raise ValueError('Docker did not return network alias details')
        names = {name.lstrip('/').lower() for name in container['Names']}
        names.update(name.lower() for key in ('Aliases', 'DNSNames') for name in endpoint.get(key) or [])
        overlap = names & claimed
        if overlap:
            raise ValueError('Tunnel network already uses ' + ', '.join(sorted(overlap)))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main(action, receipts):
    origin = os.environ['PORTAINER_URL'].rstrip('/')
    url = urlsplit(origin)
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('Expected HTTPS Portainer URL')
    headers = {'X-API-Key': os.environ['PORTAINER_API_KEY'], 'Content-Type': 'application/json'}
    if not headers['X-API-Key']:
        raise ValueError('Missing Portainer API key')
    for kind in ('ID','SECRET'):
        val = os.getenv('PORTAINER_CF_ACCESS_CLIENT_' + kind)
        if val:
            headers['CF-Access-Client-' + kind.title()] = val
    client = build_opener(NoRedirect())
    def api(route, method='GET', body=None):
        req = Request(origin + route, method=method, data=json.dumps(body).encode() if body is not None else None, headers=headers)
        try:
            with client.open(req, timeout=600) as res:
                return json.load(res)
        except HTTPError as err:
            raise RuntimeError(f'Portainer {method} failed with HTTP {err.code}') from None

    revision = os.environ['GITHUB_SHA']
    images = json.loads(Path(receipts).read_text())
    expected = {name + '_DIGEST' for name in ['POSTGRES','AUTH','POSTGREST','GATEWAY','BACKEND','MEILISEARCH']}
    if (set(images) != expected or not re.fullmatch(r'[0-9a-f]{40}', revision) or
            not all(re.fullmatch(r'sha256:[0-9a-f]{64}', v) for v in images.values())):
        raise ValueError('Invalid image release receipts')
    images['IMAGE_REVISION'] = revision
    endpoint = int(os.environ['PORTAINER_ENDPOINT_ID'])
    stack_id = int(os.environ['PORTAINER_STACK_ID']) if os.getenv('PORTAINER_STACK_ID') else None
    compose = Path(__file__).with_name('compose.yaml')
    initial = json.loads(os.getenv('PORTAINER_STACK_ENV_JSON') or '{}') if action == 'create' else {}
    stacks = api('/api/stacks')
    if action == 'update' and stack_id:
        # List endpoints may omit Env. Inspect exactly the chosen stack.
        stacks = [api(f'/api/stacks/{stack_id}')] if any(s['Id']==stack_id for s in stacks) else []
    method, route, payload = plan(action, stacks, endpoint, stack_id, os.environ['PORTAINER_STACK_NAME'],
                                  initial, images, compose.read_text())
    stack_env = {item['name']:item['value'] for item in payload['Env']}
    # Keep credentials out of the CLI argv, output and temporary files.
    rendered = subprocess.check_output(
        ['docker', 'compose', '-f', str(compose), 'config', '--format', 'json'],
        env={'PATH': os.environ['PATH'], **stack_env})
    config = json.loads(rendered)
    network = config['networks']['tunnel']['name']
    project = os.environ['PORTAINER_STACK_NAME']
    claimed = set()
    for service_name, service in config['services'].items():
        networks = service['networks']
        if 'tunnel' in networks:
            claimed.update((service_name, f'{project}-{service_name}-1', f'{project}_{service_name}_1'))
            claimed.update((networks['tunnel'] or {}).get('aliases', []))
        # Dual-homed nginx resolves these on its private network. A conflicting
        # neighbor on the shared network could otherwise intercept the request.
        claimed.update(a for a in (networks.get('private') or {}).get('aliases', [])
                       if a.startswith('juddges-private-'))
    docker = f'/api/endpoints/{endpoint}/docker'
    if api(f'{docker}/networks/{quote(network, safe="")}')['Name'] != network:
        raise ValueError('Expected the exact inventoried external network name')
    query = urlencode({'all': '1', 'filters': json.dumps({'network': [network]})})
    check_aliases(api(f'{docker}/containers/json?{query}'), network, claimed,
                  own_project=project if action == 'update' else None)
    result = api(route, method, payload)
    print(f"Portainer accepted standalone stack {int(result['Id'])} in endpoint {endpoint}")


if __name__ == '__main__':
    main(*sys.argv[1:])
