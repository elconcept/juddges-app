"""Emit an isolated Docker smoke-test environment; values here belong only to CI."""
import json
import os
from pathlib import Path
import sys
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from credentials import generate

root, digests = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
root.mkdir(exist_ok=True)
config = {
    **generate(), 'SITE_ORIGIN': 'http://localhost:3026', 'SDK_ORIGIN': 'http://localhost:31318',
    'GCP_PROJECT_ID': 'juddges-ci', 'GCP_LOCATION': 'us-central1',
    'TUNNEL_NETWORK': 'juddges-ci-tunnel', 'IMAGE_REVISION': os.environ['GITHUB_SHA'],
    'PG_SHM_SIZE': '128m', 'PG_SHARED_BUFFERS': '32MB', 'PG_MAINTENANCE_WORK_MEM': '32MB',
    'MEILI_INDEX_MEMORY': '128MiB', 'PG_DATA_PATH': root/'pg', 'MEILI_DATA_PATH': root/'meili',
    'REDIS_DATA_PATH': root/'redis', 'VERTEX_ADC_PATH': root/'adc.json',
}
# RAG builds clients on import. Use a structurally valid, locally generated
# key with a loopback token endpoint, so ADC parses but cannot reach GCP.
private_key = subprocess.check_output(
    ['openssl', 'genpkey', '-algorithm', 'RSA', '-pkeyopt', 'rsa_keygen_bits:2048'],
    stderr=subprocess.DEVNULL, text=True)
config['VERTEX_ADC_PATH'].write_text(json.dumps({
    'type': 'service_account', 'project_id': 'juddges-ci',
    'client_email': 'smoke@juddges-ci.invalid', 'private_key': private_key,
    'token_uri': 'https://127.0.0.1:9/token',
}))
for name in ['PG_DATA_PATH', 'MEILI_DATA_PATH', 'REDIS_DATA_PATH']:
    config[name].mkdir(exist_ok=True)
for name in ['PG','HTTP','REDIS','BACKEND','MEILI','WORKER']:
    config[name + '_CPUS'] = '1.0'
for name in ['PG','MIGRATION','AUTH','POSTGREST','GATEWAY','MEILI','REDIS','BACKEND','WORKER']:
    config[name + '_MEMORY'] = '2g' if name in ('BACKEND','WORKER') else '512m'
config.update(json.loads(digests.read_text()))
with os.fdopen(os.open(root/'.env', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as dest:
    dest.writelines(f'{k}={v}\n' for k,v in config.items())
