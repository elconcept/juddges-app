"""One-task Cloud Run Job using the probe and reference baked into the image.

Only the target service performs inference. This probe imports no ML runtime.
"""
import base64
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

DOCUMENT = 'Sąd administracyjny uchylił decyzję, ponieważ organ nie rozpatrzył wszystkich dowodów przedstawionych przez stronę.'
REFERENCE_PATH = Path(__file__).with_name('fp32_reference.json')
REFERENCE_SHA256 = '524a755b7cf9ad809ec99f986a810a1cb04ebf9fba6b43395f930ebcc3a1a1ab'


def require(value):
    if not value:
        raise ValueError('private query probe contract failed')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def http(url, body=None, headers=None, timeout=70):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    req = urllib.request.Request(url, data=body, headers=headers or {})
    try:
        response = opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read(65537)
        require(len(raw) <= 65536)
        return response.status, raw


def embedding(value, task, cfg, config_hash):
    expected = {'schema_version': 1, 'config_hash': config_hash, 'model': cfg['model'],
                'profile': cfg['profile'], 'task': task, 'dimensions': cfg['dimensions'],
                'truncated': False, 'encoding': 'float32'}
    require(isinstance(value, dict) and set(value) == {*expected, 'token_count', 'embedding'})
    require(all(type(value[k]) is type(v) and value[k] == v for k, v in expected.items()))
    require(type(value['token_count']) is int and 1 <= value['token_count'] <= cfg['max_tokens'])
    vector = value['embedding']
    require(isinstance(vector, list) and len(vector) == cfg['dimensions'])
    require(all(type(v) in (float, int) and math.isfinite(v) for v in vector))
    norm = math.hypot(*vector)
    require(abs(norm - 1) <= 0.00001)
    return {'receipt': {k: v for k, v in value.items() if k != 'embedding'}, 'l2_norm': norm,
            'float32_le_sha256': hashlib.sha256(struct.pack(f'<{len(vector)}f', *vector)).hexdigest()}


def load_reference(cfg):
    with REFERENCE_PATH.open('rb') as reference_file:
        raw = reference_file.read(24000)
    require(len(raw) < 24000)
    require(hashlib.sha256(raw).hexdigest() == REFERENCE_SHA256)
    value = json.loads(raw)
    require(value['schema_version'] == 1)
    require(value['model'] == cfg['model'] and value['model_revision'] == cfg['model_revision'])
    require(value['fp32_model_sha256'] == cfg['model_source_sha256'])
    require(value['query_prefix'] == cfg['query_prefix'] and len(value['queries']) == 3)
    data = base64.b64decode(value['vectors_f32le_base64'], validate=True)
    require(hashlib.sha256(data).hexdigest() == value['vectors_f32le_sha256'])
    require(len(data) == 3 * cfg['dimensions'] * 4)
    values = struct.unpack(f'<{3 * cfg["dimensions"]}f', data)
    vectors = [values[i * cfg['dimensions']:(i + 1) * cfg['dimensions']] for i in range(3)]
    require(all(all(math.isfinite(v) for v in vector) and abs(math.hypot(*vector) - 1) < .00001 for vector in vectors))
    return {'queries': value['queries'], 'vectors': vectors,
            'provenance': {k: v for k, v in value.items() if k != 'vectors_f32le_base64'}}


def run_probe(cfg, config_hash, origin, reference, *, request=http):
    parsed = urllib.parse.urlsplit(origin)
    require(parsed.scheme == 'https' and parsed.hostname and parsed.hostname.endswith('.run.app'))
    require(parsed.netloc == parsed.hostname and not parsed.path and not parsed.query and not parsed.fragment)
    require(bool(re.fullmatch(r'[0-9a-f]{64}', config_hash)))
    metadata = 'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity?'
    status, raw = request(metadata + urllib.parse.urlencode({'audience': origin}),
                          headers={'Metadata-Flavor': 'Google'}, timeout=10)
    require(status == 200 and len(raw) <= 16384)
    token = raw.decode('ascii').strip()
    require(len(token.split('.')) == 3)
    trace_id = uuid.uuid4().hex
    headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
               'X-Cloud-Trace-Context': trace_id + '/1'}
    report = {'kind': 'private-e5-http-probe', 'schema_version': 1, 'config_hash': config_hash,
              'trace_id': trace_id, 'embeddings': [], 'cold_start_proven': False,
              'cold_start_evidence': 'Correlate the first POST with a fresh revision and service startup logs, latency alone is insufficient',
              'fp32_reference': reference['provenance'], 'query_fp32_comparisons': [],
              'numerical_cpu_qualified': False, 'rag_ui_accepted': False}
    queries = reference['queries']
    require(len(queries) == len(reference['vectors']) == 3)
    examples = [('first_authenticated_post', 'query', queries[0]),
                ('public_query_2', 'query', queries[1]), ('public_query_3', 'query', queries[2]),
                ('warm_repeat', 'query', queries[0]), ('document', 'document', DOCUMENT)]
    for index, (label, task, text) in enumerate(examples):
        body = json.dumps({'schema_version': 1, 'config_hash': config_hash,
                           'task': task, 'text': text}, ensure_ascii=False).encode()
        started = time.monotonic()
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        status, raw = request(origin + '/v1/embedding', body=body, headers=headers)
        require(status == 200)
        value = json.loads(raw)
        result = embedding(value, task, cfg, config_hash)
        report['embeddings'].append({'label': label, 'requested_at_utc': timestamp,
                                      'seconds': time.monotonic() - started, 'http_status': status, **result})
        if index < 3:
            vector, expected = value['embedding'], reference['vectors'][index]
            cosine = math.fsum(a * b for a, b in zip(vector, expected)) / (math.hypot(*vector) * math.hypot(*expected))
            report['query_fp32_comparisons'].append({'query_index': index, 'cosine': cosine,
                'max_abs_component_difference': max(abs(a - b) for a, b in zip(vector, expected))})
    report['query_fp32_observation_complete'] = True
    report['repeat_vector_sha_matches'] = report['embeddings'][0]['float32_le_sha256'] == report['embeddings'][3]['float32_le_sha256']
    wrong_hash = ('0' if config_hash[0] != '0' else '1') + config_hash[1:]
    wrong = json.dumps({'schema_version': 1, 'config_hash': wrong_hash, 'task': 'query', 'text': queries[0]}).encode()
    status, raw = request(origin + '/v1/embedding', body=wrong, headers=headers, timeout=10)
    require(status == 409 and json.loads(raw) == {'schema_version': 1, 'error': 'config_mismatch'})
    report['wrong_hash_status'] = status
    status, raw = request(origin + '/health', headers=headers, timeout=10)
    require(status == 200)
    expected = {'schema_version': 1, 'status': 'ready', 'config_hash': config_hash,
                'model': cfg['model'], 'profile': cfg['profile'], 'dimensions': cfg['dimensions']}
    health = json.loads(raw)
    require(isinstance(health, dict) and set(health) == set(expected))
    require(all(type(health[k]) is type(v) and health[k] == v for k, v in expected.items()))
    report['health'] = health
    anonymous = json.dumps({'schema_version': 1, 'config_hash': config_hash, 'task': 'query', 'text': queries[0]}).encode()
    status, raw = request(origin + '/v1/embedding', body=anonymous,
                          headers={'Content-Type': 'application/json'}, timeout=10)
    require(status in (401, 403))
    report['unauthenticated_status'] = status
    report['status'] = 'passed'
    return report


def main():
    try:
        from scripts.corpus.core import configuration, digest
        from scripts.corpus.cpu_e5 import MODEL
        cfg = configuration(MODEL)
        config_hash = digest(cfg)
        require(config_hash == os.environ.get('CORPUS_CONFIG_HASH'))
        reference = load_reference(cfg)
        report = run_probe(cfg, config_hash, os.environ['E5_QUERY_URL'].rstrip('/'), reference)
        report['job_execution'] = os.environ.get('CLOUD_RUN_EXECUTION')
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as error:
        # Never output exception text, URLs, response bodies, headers or a token.
        print(json.dumps({'kind': 'private-e5-http-probe', 'schema_version': 1,
                          'status': 'failed', 'error_type': type(error).__name__}))
        return 1


if __name__ == '__main__':
    sys.exit(main())
