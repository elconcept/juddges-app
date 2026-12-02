"""Exercise deployed gateway paths, Compose interpolation, and real corpus-profile reads."""

import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from psycopg.rows import dict_row
from test_pg_corpus import apply_profile, conn, database, seed  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "text-multilingual-embedding-002"
GEMINI_MODEL = "gemini-embedding-001"


def test_gateway_preserves_escaped_nsa_source_id(request, tmp_path):
    from app.search_v2 import api
    from app.search_v2.pg_engine import PgVectorEngine, PgVectorSettings

    nginx = os.environ.get("NGINX_BIN") or shutil.which("nginx")
    if not nginx:
        pytest.skip("install nginx or set NGINX_BIN to exercise the real gateway")
    db = request.getfixturevalue("conn")
    apply_profile(db)
    seed(db)
    db.execute("SET LOCAL ROLE juddges_runtime")
    db.row_factory = dict_row
    engine = PgVectorEngine(
        PgVectorSettings("fixture"), connect=lambda *a, **kw: contextlib.nullcontext(db)
    )
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_current_user] = lambda: object()
    app.dependency_overrides[api.get_engine] = lambda: engine
    with socket.socket() as backend, socket.socket() as listener:
        backend.bind(("127.0.0.1", 0))
        listener.bind(("127.0.0.1", 0))
        backend_port = backend.getsockname()[1]
        port = listener.getsockname()[1]
        listener.close()
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [backend]}, daemon=True
        )
        thread.start()
        config = (
            (ROOT / "deploy/synology/nginx.conf")
            .read_text()
            .replace("user nginx;", "error_log stderr;\npid nginx.pid;")
        )
        config = config.replace("listen 8080;", f"listen 127.0.0.1:{port};").replace(
            "juddges-private-backend:8002", f"127.0.0.1:{backend_port}"
        )
        config = config.replace(
            "http {",
            "http {\n  "
            + "\n  ".join(
                f"{kind}_temp_path {kind}_temp;"
                for kind in ("client_body", "proxy", "fastcgi", "uwsgi", "scgi")
            ),
        )
        (tmp_path / "logs").mkdir()
        conf = tmp_path / "nginx.conf"
        conf.write_text(config)
        process = subprocess.Popen(
            [nginx, "-p", str(tmp_path), "-c", str(conf), "-g", "daemon off;"],
            stderr=subprocess.PIPE,
        )
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", trust_env=False
            ) as client:
                for _ in range(200):
                    if process.poll() is not None:
                        pytest.fail(process.stderr.read().decode())
                    try:
                        if server.started and client.get("/healthz").status_code == 200:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(0.025)
                response = client.get(
                    "/backend/search/v2/judgments/%2Fdoc%2F39FBE5DB09?language=pl"
                )
                assert response.status_code == 200, response.text
                assert response.json()["judgment_id"] == "/doc/39FBE5DB09"
                db.execute("RESET ROLE")
                db.execute("UPDATE judgments SET full_text='',embedding=NULL")
                db.execute("SET LOCAL ROLE juddges_runtime")
                metadata_only = client.get(
                    "/backend/search/v2/judgments/%2Fdoc%2F39FBE5DB09"
                )
                assert metadata_only.json()["full_text"] == ""
        finally:
            process.terminate()
            process.communicate(timeout=5)
            server.should_exit = True
            thread.join(timeout=5)


@pytest.mark.parametrize("model", [DEFAULT_MODEL, GEMINI_MODEL])
def test_rendered_model_binds_both_services_to_runtime_profile(
    request, tmp_path, model
):
    from app.search_v2.pg_engine import PgVectorSettings
    from juddges_search.corpus_profile import CorpusProfileError, check_corpus_profile

    compose = (
        [os.environ["COMPOSE_BIN"]]
        if "COMPOSE_BIN" in os.environ
        else ["docker", "compose"]
    )
    if not shutil.which(compose[0]):
        pytest.skip("Docker Compose required for real configuration interpolation")
    digests = tmp_path / "digests.json"
    digests.write_text(
        json.dumps(
            {
                f"{name}_DIGEST": "sha256:" + "a" * 64
                for name in (
                    "AUTH",
                    "BACKEND",
                    "GATEWAY",
                    "MEILISEARCH",
                    "POSTGREST",
                    "POSTGRES",
                )
            }
        )
    )
    env = dict(os.environ, GITHUB_SHA="a" * 40)
    env.pop("EMBEDDING_PROVIDER", None)
    env.pop("EMBEDDING_MODEL", None)
    if model != DEFAULT_MODEL:
        env["EMBEDDING_MODEL"] = model
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "deploy/synology/tests/ci_env.py"),
            str(tmp_path),
            str(digests),
        ],
        env=env,
        check=True,
    )
    rendered = json.loads(
        subprocess.check_output(
            [
                *compose,
                "--env-file",
                str(tmp_path / ".env"),
                "-f",
                str(ROOT / "deploy/synology/compose.yaml"),
                "config",
                "--format",
                "json",
            ],
            env=env,
        )
    )
    db = request.getfixturevalue("conn")
    apply_profile(db)
    seed(db)
    db.execute("UPDATE juddges_corpus.profile SET model=%s", (model,))
    db.row_factory = dict_row
    for service in ("backend", "worker"):
        service_env = rendered["services"][service]["environment"]
        assert service_env["EMBEDDING_PROVIDER"] == "vertex"
        assert service_env["EMBEDDING_MODEL"] == model
        with patch.dict(os.environ, service_env, clear=True):
            settings = PgVectorSettings.from_env()
        assert (
            check_corpus_profile(db, settings.model, settings.config_hash) == "a" * 64
        )
    with pytest.raises(CorpusProfileError, match="differs"):
        check_corpus_profile(
            db, GEMINI_MODEL if model == DEFAULT_MODEL else DEFAULT_MODEL
        )
