"""Initialize a new stack's credentials in an exclusive, mode-0600 env file."""
import argparse
import base64
import hmac
import json
import os
import secrets
import time
from urllib.parse import quote


def db_url(role, password):
    return f"postgresql://{role}:{quote(password, safe='')}@postgres:5432/postgres"


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def generate():
    values = {name: secrets.token_urlsafe(48) for name in (
        "POSTGRES_PASSWORD", "AUTH_DB_PASSWORD", "PGRST_DB_PASSWORD", "RUNTIME_DB_PASSWORD",
        "CORPUS_DATABASE_PASSWORD", "REDIS_AUTH", "MEILI_MASTER_KEY", "BACKEND_API_KEY", "JWT_SECRET",
    )}
    now = int(time.time())
    for role, name in [('anon', 'SUPABASE_ANON_KEY'), ('service_role', 'SUPABASE_SERVICE_ROLE_KEY')]:
        claims = {"role": role, "iss": "supabase", "iat": now, "exp": now + 3650 * 86400}
        payload = b64(b'{"alg":"HS256","typ":"JWT"}') + '.' + b64(json.dumps(claims).encode())
        signature = b64(hmac.digest(values["JWT_SECRET"].encode(), payload.encode(), "sha256"))
        values[name] = payload + '.' + signature
    for prefix, role in [('AUTH', 'supabase_auth_admin'), ('PGRST', 'authenticator'), ('RUNTIME', 'juddges_runtime')]:
        values[prefix + '_DB_URL'] = db_url(role, values[prefix + '_DB_PASSWORD'])
    values["REDIS_URL"] = "redis://:" + quote(values["REDIS_AUTH"], safe="") + "@redis:6379/0"
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    with os.fdopen(os.open(parser.parse_args().output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        for name, value in generate().items():
            out.write(f"{name}={value}\n")
