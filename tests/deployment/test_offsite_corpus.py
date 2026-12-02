"""Offsite entrypoint boundaries; no database or network is contacted here."""

from contextlib import nullcontext

import httpx
import pytest

from scripts.corpus import finalize as finalize_cli, load
from scripts.corpus.finalize import finalize
from scripts.corpus.load import MeiliClient
from test_corpus_loader import publish


@pytest.fixture
def load_args(tmp_path, monkeypatch):
    _, tag, asset, _ = publish(tmp_path)
    monkeypatch.setattr(load.signal, "signal", lambda *_: None)
    return ["--catalog-tag", tag, "--catalog-sha256", asset["sha256"],
            "--local-store", str(tmp_path / "releases")]


@pytest.fixture
def builder_pg_env(monkeypatch, tmp_path):
    service = tmp_path / "pg_service.conf"
    service.write_text("[other]\nhost=db.example\nhostaddr=192.0.2.10\n"
                       "port=5432\nuser=other_user\ndbname=other_db\n")
    monkeypatch.setenv("PGSERVICEFILE", str(service))
    monkeypatch.setenv("PGSERVICE", "other")
    monkeypatch.setenv("PGHOSTADDR", "192.0.2.20")
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "49152")
    monkeypatch.setenv("PGUSER", "juddges_loader")
    monkeypatch.setenv("PGDATABASE", "builderdb")


@pytest.mark.parametrize("entrypoint", [load.main, finalize_cli.main], ids=["load", "finalize"])
@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_offsite_pg_cli_pins_libpq_target(load_args, builder_pg_env, monkeypatch, entrypoint, host):
    monkeypatch.setenv("PGHOST", host)

    class PostgresReached(Exception):
        pass

    def observe_connect(**kwargs):
        assert kwargs.get("host") == kwargs.get("hostaddr") == host
        assert kwargs["port"] == "49152"
        assert kwargs["user"] == "juddges_loader"
        assert kwargs["dbname"] == "builderdb"
        raise PostgresReached

    monkeypatch.setattr(load.psycopg, "connect", observe_connect)
    with pytest.raises(PostgresReached):
        entrypoint(load_args + ["--offsite-builder"])


@pytest.mark.parametrize(("name", "value"), [
    ("PGHOST", "localhost"), ("PGHOST", "127.0.0.2"), ("PGHOST", "::ffff:127.0.0.1"),
    ("PGPORT", "5432,5433"), ("PGPORT", "65536"), ("PGDATABASE", ""),
    ("PGUSER", "postgres"),
])
def test_offsite_pg_cli_rejects_bad_target_before_libpq(load_args, builder_pg_env, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(load.psycopg, "connect", lambda **_: pytest.fail("unexpected PostgreSQL connection"))
    with pytest.raises(ValueError, match=name):
        load.main(load_args + ["--offsite-builder"])


@pytest.mark.parametrize("offsite", [False, True])
def test_load_cli_selects_meili_transport(load_args, monkeypatch, offsite):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("OFFSITE_MEILI_URL", "http://127.0.0.1:7700")
    monkeypatch.setenv("MEILI_INGEST_URL", "https://ingest.example/ingest/meili/")
    monkeypatch.setenv("MEILI_MASTER_KEY", "local-test-key")
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "test-access-id")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "test-access-secret")
    monkeypatch.setattr(load, "connect_offsite" if offsite else "connect", nullcontext)

    class LoadReached(Exception):
        pass

    def observe_load(_conn, _store, _catalog, *, meili, run_id):
        assert meili.http.headers["Authorization"] == "Bearer local-test-key"
        if offsite:
            assert str(meili.http.base_url) == "http://127.0.0.1:7700/"
            assert "CF-Access-Client-Id" not in meili.http.headers
            assert "CF-Access-Client-Secret" not in meili.http.headers
        else:
            assert str(meili.http.base_url) == "https://ingest.example/ingest/meili/"
            assert meili.http.headers["CF-Access-Client-Id"] == "test-access-id"
            assert meili.http.headers["CF-Access-Client-Secret"] == "test-access-secret"
        raise LoadReached

    monkeypatch.setattr(load, "CorpusLoader", observe_load)
    with pytest.raises(LoadReached):
        load.main(load_args + (["--offsite-builder"] if offsite else []))


def test_offsite_load_cli_rejects_remote_meili(load_args, monkeypatch):
    monkeypatch.setenv("OFFSITE_MEILI_URL", "http://remote.example:7700")
    monkeypatch.setenv("MEILI_MASTER_KEY", "local-test-key")
    monkeypatch.setattr(load, "connect_offsite", nullcontext)
    with pytest.raises(ValueError, match="loopback"):
        load.main(load_args + ["--offsite-builder"])


def test_offsite_load_cli_verify_only_needs_no_meili_or_postgres(load_args, monkeypatch, capsys):
    monkeypatch.delenv("OFFSITE_MEILI_URL", raising=False)
    monkeypatch.delenv("MEILI_MASTER_KEY", raising=False)
    monkeypatch.delenv("PGHOST", raising=False)
    assert load.main(load_args + ["--offsite-builder", "--verify-only"]) == 0
    assert '"parts":1' in capsys.readouterr().out


def test_offsite_meili_ignores_proxy_environment(monkeypatch):
    # An unsupported scheme would stop HTTPX from constructing a proxy transport.
    monkeypatch.setenv("http_proxy", "unsupported://proxy.example:1234")
    monkeypatch.setenv("no_proxy", "")
    client = MeiliClient.for_offsite("http://127.0.0.1:7700", "local-test-key")
    try:
        assert str(client.http.base_url) == "http://127.0.0.1:7700/"
    finally:
        client.close()


def test_loopback_builder_reuses_lexical_guard_without_cloudflare_credentials():
    seen = []

    def handle(request):
        seen.append(request)
        assert request.headers["Authorization"] == "Bearer local-test-key"
        assert "CF-Access-Client-Id" not in request.headers
        assert "CF-Access-Client-Secret" not in request.headers
        if request.url.path == "/indexes/judgments":
            return httpx.Response(200, json={"primaryKey": "id"})
        if request.url.path.endswith("/settings"):
            return httpx.Response(200, json={"embedders": {"unexpected": {"source": "openAi"}}})
        raise AssertionError("must refuse before uploading public documents")

    client = MeiliClient.for_offsite("http://127.0.0.1:7700", "local-test-key",
                                     transport=httpx.MockTransport(handle))
    try:
        with pytest.raises(ValueError, match="lexical"):
            client.upload([{"id": "example", "full_text": "public text"}])
        assert all(request.method == "GET" for request in seen)
    finally:
        client.close()


@pytest.mark.parametrize("url", [
    "http://remote.example:7700/", "http://localhost:7700/", "http://127.0.0.1/",
    "https://127.0.0.1:7700/", "http://127.0.0.1:7700/ingest/meili/",
    "http://user:pass@127.0.0.1:7700/", "http://127.0.0.1:7700/?q=1",
    "http://127.0.0.1:7700/#fragment",
])
def test_offsite_client_refuses_remote_or_ambiguous_endpoint(url):
    with pytest.raises(ValueError, match="loopback"):
        MeiliClient.for_offsite(url, "local-test-key")


@pytest.mark.parametrize("options", [
    {"maintenance_memory_mb": 1024}, {"max_seconds": 3600}, {"parallel_workers": 1},
    {"offsite": "true"}, {"offsite": True, "maintenance_memory_mb": 65537},
    {"offsite": True, "max_seconds": 172801}, {"offsite": True, "parallel_workers": 17},
])
def test_large_builder_limits_require_explicit_offsite_before_database_access(options):
    with pytest.raises(ValueError):
        finalize(None, **options)
