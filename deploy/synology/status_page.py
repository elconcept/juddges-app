"""Render Pages counts from the fork's published Map/census manifests."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.corpus.core import configuration, digest, release_tag


def read_json(url):
    with urlopen(Request(url, headers={'User-Agent': 'juddges-pages'}), timeout=12) as response:
        return response.read()


def on_page_markdown(markdown, page, **kwargs):
    if page.file.src_uri != 'ingest-status.md':
        return markdown
    repo = os.environ.get('GITHUB_REPOSITORY', 'elconcept/juddges-app')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise ValueError('Invalid repository name')
    cfg = configuration()
    base = 'https://github.com/' + repo
    lines = ['| Stage | Published evidence | Documents | Chunks |', '|---|---|---:|---:|']
    for kind, name in [('census', 'census.json'), ('pilot', 'catalog.json'), ('catalog', 'catalog.json')]:
        tag = release_tag(kind, cfg)
        documents = chunks = '—'
        state = 'Awaiting published manifest'
        if os.environ.get('GITHUB_ACTIONS') == 'true':
            try:
                info = json.loads(read_json(f'https://api.github.com/repos/{repo}/releases/tags/{tag}'))
                asset = next(a for a in info['assets'] if a['name'] == name and a['state'] == 'uploaded')
                data = read_json(f'{base}/releases/download/{tag}/{name}')
                if info['draft'] or asset['digest'] != 'sha256:' + hashlib.sha256(data).hexdigest():
                    raise ValueError('unverified asset')
                manifest = json.loads(data)
                if manifest['config_hash'] != digest(cfg):
                    raise ValueError('different corpus configuration')
                counts = manifest['totals'] if kind == 'census' else manifest
                documents, chunks = (f"{int(counts[k]):,}" for k in ('documents','chunks'))
                state = f'[Verified manifest]({base}/releases/tag/{tag})'
            except HTTPError as error:
                if error.code != 404:
                    state = f'Manifest lookup unavailable (HTTP {error.code})'
            except (ValueError, KeyError, StopIteration, URLError, TimeoutError):
                state = 'Manifest unavailable or verification failed'
        else:
            state = 'Live status is checked during the Pages build'
        lines.append(f'| {kind} | {state} | {documents} | {chunks} |')
    return markdown.replace('<!-- corpus-manifests -->', '\n'.join(lines)).replace(
        '<!-- load-runs -->', f'[NAS load and finalization runs]({base}/actions/workflows/bulk-load-synology.yml)')
