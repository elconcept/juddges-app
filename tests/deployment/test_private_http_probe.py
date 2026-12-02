import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deploy.query_encoder import private_http_probe as probe
from scripts.corpus.core import configuration
from scripts.corpus.cpu_e5 import MODEL

CFG = {'model': 'fixture', 'profile': 'fixture-v1', 'dimensions': 3, 'max_tokens': 8}
HASH = 'c' * 64
ORIGIN = 'https://fixture.europe-central2.run.app'
TOKEN = 'fake.fixture.token'
REFERENCE = {'queries': ['public one', 'public two', 'public three'],
             'vectors': [[1.0, 0.0, 0.0]] * 3, 'provenance': {'source': 'fixture'}}


class ProbeTests(unittest.TestCase):
    def handler(self, calls, *, bad_receipt=False, public=False):
        def request(url, body=None, headers=None, timeout=70):
            calls.append((url, body, dict(headers or {})))
            if url.startswith('http://metadata.google.internal/'):
                self.assertIn('audience=https%3A%2F%2Ffixture.europe-central2.run.app', url)
                self.assertEqual(headers, {'Metadata-Flavor': 'Google'})
                return 200, TOKEN.encode()
            if 'Authorization' not in headers:
                return (200 if public else 403), b'never retained'
            self.assertEqual(headers['Authorization'], 'Bearer ' + TOKEN)
            if body is None:
                value = {'schema_version': 1, 'status': 'ready', 'config_hash': HASH,
                         'model': 'fixture', 'profile': 'fixture-v1', 'dimensions': 3}
            else:
                value = json.loads(body)
                if value['config_hash'] != HASH:
                    return 409, b'{"schema_version":1,"error":"config_mismatch"}'
                value = {'schema_version': 1, 'config_hash': 'd' * 64 if bad_receipt else HASH,
                         'model': 'fixture', 'profile': 'fixture-v1', 'task': value['task'],
                         'dimensions': 3, 'token_count': 4, 'truncated': False,
                         'encoding': 'float32', 'embedding': [1.0, 0.0, 0.0]}
            return 200, json.dumps(value).encode()
        return request

    def test_first_target_call_is_authorized_embedding_and_token_never_enters_report(self):
        calls = []
        result = probe.run_probe(CFG, HASH, ORIGIN, REFERENCE, request=self.handler(calls))
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(calls[1][0], ORIGIN + '/v1/embedding')
        self.assertEqual(calls[-2][0], ORIGIN + '/health')
        self.assertEqual(len(result['embeddings']), 5)
        self.assertTrue(result['query_fp32_observation_complete'])
        self.assertEqual([x['cosine'] for x in result['query_fp32_comparisons']], [1.0] * 3)
        self.assertEqual(result['unauthenticated_status'], 403)
        self.assertNotIn(TOKEN, json.dumps(result))
        self.assertNotIn('never retained', json.dumps(result))
        self.assertFalse(result['cold_start_proven'])

    def test_wrong_service_hash_is_a_failure(self):
        with self.assertRaises(ValueError):
            probe.run_probe(CFG, HASH, ORIGIN, REFERENCE, request=self.handler([], bad_receipt=True))

    def test_anonymous_success_is_a_failure(self):
        with self.assertRaises(ValueError):
            probe.run_probe(CFG, HASH, ORIGIN, REFERENCE, request=self.handler([], public=True))

    def test_non_json_health_http_failure_is_a_contract_error(self):
        success = self.handler([])

        def request(url, body=None, headers=None, timeout=70):
            if url in (ORIGIN + '/health', ORIGIN + '/healthz'):
                return 404, b'<html>Not found</html>'
            return success(url, body, headers, timeout)

        with self.assertRaisesRegex(ValueError, 'private query probe contract failed'):
            probe.run_probe(CFG, HASH, ORIGIN, REFERENCE, request=request)

    def test_reads_baked_reference_from_any_directory_and_rejects_modified_bytes(self):
        cfg = configuration(MODEL)
        with tempfile.TemporaryDirectory() as work, contextlib.chdir(work):
            reference = probe.load_reference(cfg)
            self.assertEqual(len(reference['queries']), 3)
            self.assertEqual([len(vector) for vector in reference['vectors']], [768] * 3)
            self.assertEqual(reference['provenance']['fp32_model_sha256'], cfg['model_source_sha256'])
            modified = Path(work) / 'fp32_reference.json'
            modified.write_bytes(probe.REFERENCE_PATH.read_bytes() + b'\n')
            with patch.object(probe, 'REFERENCE_PATH', modified), self.assertRaises(ValueError):
                probe.load_reference(cfg)


if __name__ == '__main__':
    unittest.main()
