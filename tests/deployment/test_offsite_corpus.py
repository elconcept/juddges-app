"""Offsite entrypoint boundaries; no database or network is contacted here."""

import httpx
import pytest

from scripts.corpus.finalize import finalize
from scripts.corpus.load import MeiliClient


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
