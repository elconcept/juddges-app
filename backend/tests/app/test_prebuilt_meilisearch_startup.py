"""A restored corpus is validated on startup without changing its indexes."""

import copy
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

pytestmark = pytest.mark.unit
HASH = "c" * 64


@pytest.fixture
def prebuilt(monkeypatch):
    monkeypatch.setenv("FULL_CORPUS_BACKEND", "pgvector")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "remote-e5")
    monkeypatch.setenv("CORPUS_CONFIG_HASH", HASH)
    monkeypatch.setenv("E5_QUERY_URL", "https://encoder.example.test")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("SUPABASE_URL", "http://localhost:54321")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-only")
    monkeypatch.setenv("BACKEND_API_KEY", "test-only")
    monkeypatch.setenv("PYTHON_ENV", "development")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for key in ("EMBEDDING_MODEL", "EMBEDDING_MODEL_ID", "EMBEDDING_DIMENSION"):
        monkeypatch.delenv(key, raising=False)

    from juddges_search.corpus_profile import CorpusProfileError

    from app.services import meilisearch_config as config
    from app.services.search import MeiliSearchService

    state = SimpleNamespace(
        requests=[], locked=False, profile_error=None,
        profile={"config_hash": HASH, "current_run_id": "ready-run",
                 "status": "ready", "maintenance_complete": True,
                 "catalog_config_hash": HASH, "configuration_matches": True,
                 "documents": 2},
        responses={
            "/indexes/judgments": {"uid": "judgments", "primaryKey": "id"},
            "/indexes/judgments/settings": {
                "searchableAttributes": ["case_number", "title", "summary", "court_name", "full_text"],
                "filterableAttributes": ["jurisdiction", "court_level", "decision_date", "corpus_config_hash"],
                "sortableAttributes": ["decision_date"], "embedders": {},
            },
            "/indexes/judgments/stats": {"numberOfDocuments": 2, "isIndexing": False},
            "/indexes/judgments/documents": {"results": [], "total": 2},
        },
    )

    @contextmanager
    def corpus_guard():
        if state.profile_error:
            raise CorpusProfileError(state.profile_error)
        assert not state.locked
        state.locked = True
        try:
            yield SimpleNamespace(execute=lambda *_: SimpleNamespace(fetchone=lambda: state.profile))
        finally:
            state.locked = False

    monkeypatch.setattr(config, "corpus_read", corpus_guard, raising=False)

    def handle(request):
        state.requests.append(request)
        assert request.method == "GET", "startup attempted to mutate the restored Meili index"
        assert state.locked, "Meili validation escaped the corpus-read transaction"
        value = state.responses[request.url.path]
        if isinstance(value, int):
            return httpx.Response(value)
        if request.url.path.endswith("/documents"):
            assert request.url.params["filter"] == f'corpus_config_hash = "{HASH}"'
            assert request.url.params["limit"] == "0"
        return httpx.Response(200, json=value)

    service = MeiliSearchService(base_url="http://meili.test", api_key="test-only",
                               admin_key="test-only", index_name="judgments")
    service._http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    state.service, state.config = service, config
    return state


async def test_ready_snapshot_keeps_frozen_settings_and_uses_only_bounded_gets(prebuilt):
    original = copy.deepcopy(prebuilt.responses)
    try:
        assert await prebuilt.config.setup_meilisearch_index(prebuilt.service)
        assert prebuilt.responses == original
        assert {request.url.path for request in prebuilt.requests} == set(original)
        assert not prebuilt.locked
    finally:
        await prebuilt.service.aclose()


@pytest.mark.parametrize("problem", ["missing-index", "embedding-enabled", "missing-marker", "missing-text",
                                     "indexing", "wrong-count", "wrong-hash-count"])
async def test_unusable_restored_index_fails_without_repairing_it(prebuilt, problem):
    from juddges_search.corpus_profile import CorpusProfileError

    settings = prebuilt.responses["/indexes/judgments/settings"]
    if problem == "missing-index":
        prebuilt.responses["/indexes/judgments"] = 404
    elif problem == "embedding-enabled":
        settings["embedders"] = {"old-space": {"source": "userProvided", "dimensions": 1024}}
    elif problem == "missing-marker":
        settings["filterableAttributes"].remove("corpus_config_hash")
    elif problem == "missing-text":
        settings["searchableAttributes"].remove("full_text")
    elif problem == "indexing":
        prebuilt.responses["/indexes/judgments/stats"]["isIndexing"] = True
    elif problem == "wrong-count":
        prebuilt.responses["/indexes/judgments/stats"]["numberOfDocuments"] = 3
    else:
        prebuilt.responses["/indexes/judgments/documents"]["total"] = 1
    try:
        with pytest.raises(CorpusProfileError, match=r"[Mm]eili"):
            await prebuilt.config.setup_meilisearch_index(prebuilt.service)
        assert not prebuilt.locked
    finally:
        await prebuilt.service.aclose()


@pytest.mark.parametrize("problem", ["not-ready", "stale-run", "different-config", "missing-admin"])
async def test_invalid_ready_profile_or_access_fails_before_meili(prebuilt, problem):
    from juddges_search.corpus_profile import CorpusProfileError

    if problem == "not-ready":
        prebuilt.profile_error = "full corpus has not completed loading/indexing"
    elif problem == "stale-run":
        prebuilt.profile["status"] = "loading"
    elif problem == "different-config":
        prebuilt.profile["catalog_config_hash"] = "d" * 64
    else:
        prebuilt.service.admin_key = ""
    try:
        with pytest.raises(CorpusProfileError):
            await prebuilt.config.setup_meilisearch_index(prebuilt.service)
        assert prebuilt.requests == []
        assert not prebuilt.locked
    finally:
        await prebuilt.service.aclose()


async def test_backend_lifespan_and_health_preserve_snapshot_without_waking_encoder(prebuilt, monkeypatch):
    from juddges_search import remote_e5_embeddings

    from app import server
    from app.health.router import health_check, healthz
    from app.services.search import MeiliSearchService

    monkeypatch.setattr(server, "validate_environment_variables", lambda: None)
    monkeypatch.setattr(server, "setup_langchain_cache", lambda: None)
    monkeypatch.setattr(server.route_rollup, "flush_now", lambda: None)
    monkeypatch.setattr(MeiliSearchService, "from_env", classmethod(lambda cls: prebuilt.service))
    topics = AsyncMock(side_effect=AssertionError("full-corpus startup touched topics settings"))
    monkeypatch.setattr(prebuilt.config, "setup_topics_meilisearch_index", topics)
    monkeypatch.setattr(remote_e5_embeddings, "_load_credentials", lambda *_: pytest.fail("startup woke ADC"))
    monkeypatch.setattr(httpx.Client, "send", lambda *_a, **_kw: pytest.fail("startup woke remote HTTP"))
    app = SimpleNamespace(state=SimpleNamespace())
    async with server._app_lifespan(app):
        before = len(prebuilt.requests)
        assert (await health_check()).status == "healthy"
        assert (await healthz()).status == "healthy"
        assert len(prebuilt.requests) == before
    topics.assert_not_awaited()


async def test_full_corpus_startup_error_is_fatal(prebuilt, monkeypatch):
    from juddges_search.corpus_profile import CorpusProfileError

    from app import server
    from app.services.search import MeiliSearchService

    prebuilt.responses["/indexes/judgments/documents"]["total"] = 1
    monkeypatch.setattr(server, "validate_environment_variables", lambda: None)
    monkeypatch.setattr(server, "setup_langchain_cache", lambda: None)
    monkeypatch.setattr(MeiliSearchService, "from_env", classmethod(lambda cls: prebuilt.service))
    try:
        with pytest.raises(CorpusProfileError):
            async with server._app_lifespan(SimpleNamespace(state=SimpleNamespace())):
                pytest.fail("unusable prebuilt corpus reached running state")
    finally:
        await prebuilt.service.aclose()


def test_worker_setup_task_obeys_the_same_get_only_contract(prebuilt, monkeypatch):
    from app.tasks import meilisearch_sync

    monkeypatch.setattr(meilisearch_sync, "_get_service", lambda: prebuilt.service)
    result = meilisearch_sync.setup_meilisearch_index_task.run()
    assert result == {"status": "completed"}
    assert prebuilt.requests and all(request.method == "GET" for request in prebuilt.requests)
    assert not prebuilt.locked
