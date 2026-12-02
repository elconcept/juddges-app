"""Offline HTTP/profile contracts; no model, Google token or live service."""

import copy
import json
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

pytestmark = pytest.mark.unit
MODEL = "intfloat/multilingual-e5-base"
PROFILE = "e5-base-768-onnx-int8-v1"
HASH = "c" * 64
VECTOR = [1.0, *([0.0] * 767)]


@pytest.fixture
def e5(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "remote-e5")
    monkeypatch.setenv("CORPUS_CONFIG_HASH", HASH)
    monkeypatch.setenv("E5_QUERY_URL", "https://encoder.example.test")
    monkeypatch.setenv("E5_QUERY_TIMEOUT_SECONDS", "30")
    for key in (
        "EMBEDDING_MODEL",
        "EMBEDDING_MODEL_ID",
        "EMBEDDING_DIMENSION",
        "FULL_CORPUS_BACKEND",
    ):
        monkeypatch.delenv(key, raising=False)


def receipt(task="query", **changes):
    return {
        "schema_version": 1,
        "config_hash": HASH,
        "model": MODEL,
        "profile": PROFILE,
        "task": task,
        "dimensions": 768,
        "token_count": 4,
        "truncated": False,
        "encoding": "float32",
        "embedding": VECTOR.copy(),
        **changes,
    }


class Credentials:
    def before_request(self, request, method, url, headers):
        headers["authorization"] = "Bearer test-only-token"


def adapter(handler, **kwargs):
    from juddges_search.remote_e5_embeddings import RemoteE5Embeddings

    return RemoteE5Embeddings.from_env(
        client=httpx.Client(
            transport=httpx.MockTransport(handler), follow_redirects=True
        ),
        credential_factory=kwargs.pop(
            "credential_factory", lambda audience: Credentials()
        ),
        **kwargs,
    )


def test_http_is_lazy_and_preserves_raw_text_tasks_and_float32(e5):
    seen, audiences = [], []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        assert request.url == "https://encoder.example.test/v1/embedding"
        assert request.headers["authorization"] == "Bearer test-only-token"
        assert 0 < request.extensions["timeout"]["read"] <= 30
        return httpx.Response(200, json=receipt(body["task"]))

    def credentials(audience):
        audiences.append(audience)
        return Credentials()

    client = adapter(handle, credential_factory=credentials)
    assert audiences == seen == []
    assert client.embed_query("Czy zażółć? " * 1000) == VECTOR
    assert client.embed_documents(["pierwszy", "drugi"]) == [VECTOR, VECTOR]
    assert audiences == ["https://encoder.example.test"]
    assert seen == [
        {"schema_version": 1, "config_hash": HASH, "task": task, "text": text}
        for task, text in [
            ("query", "Czy zażółć? " * 1000),
            ("document", "pierwszy"),
            ("document", "drugi"),
        ]
    ]


def test_float32_components_are_not_renormalized_or_rounded(e5):
    values = [0.6000000238418579, 0.800000011920929, *([0.0] * 766)]
    client = adapter(lambda _: httpx.Response(200, json=receipt(embedding=values)))
    assert client.embed_query("wyrok") == values


@pytest.mark.parametrize(
    "change",
    [
        {"config_hash": "d" * 64},
        {"model": "text-multilingual-embedding-002"},
        {"profile": "other"},
        {"task": "document"},
        {"dimensions": 1024},
        {"schema_version": True},
        {"truncated": True},
        {"encoding": "float16"},
        {"token_count": True},
        {"token_count": 513},
        {"embedding": [1.0] * 767},
        {"embedding": [0.0] * 768},
        {"embedding": [float("nan")] * 768},
        {"embedding": [True, *([0.0] * 767)]},
        {"embedding": [0.5, *([0.0] * 767)]},
    ],
)
def test_response_must_match_entire_receipt_and_unit_vector(e5, change):
    client = adapter(
        lambda _: httpx.Response(200, content=json.dumps(receipt(**change)))
    )
    with pytest.raises(ValueError):
        client.embed_query("wyrok")


@pytest.mark.parametrize("status", [307, 400, 409, 422, 429, 503])
def test_errors_never_redirect_retry_or_leak_upstream_body(e5, status):
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            status,
            headers={"Location": "https://other.example.test"},
            text="private query or token",
        )

    client = adapter(handle)
    with pytest.raises(RuntimeError) as error:
        client.embed_query("private query")
    assert len(requests) == 1
    assert "private" not in str(error.value) and "token" not in str(error.value)


def test_invalid_or_unbounded_input_is_rejected_before_credentials(e5):
    def no_call(*args):
        pytest.fail("invalid input touched credentials or network")

    client = adapter(no_call, credential_factory=no_call)
    for text in (None, "", " \n", "a\x00b", "ą" * 65536):
        with pytest.raises(ValueError):
            client.embed_query(text)
    with pytest.raises(ValueError):
        client.embed_documents(["ok"] * 33)
    with pytest.raises(ValueError):
        client.embed_documents(["valid", ""])
    assert client.embed_documents([]) == []


def test_document_list_uses_one_deadline_for_auth_and_http(e5, monkeypatch):
    from juddges_search import remote_e5_embeddings as remote

    now, seen = [100.0], []
    monkeypatch.setattr(remote.time, "monotonic", lambda: now[0])

    class SlowCredentials:
        def before_request(self, *args):
            now[0] += 20

    def handle(request):
        seen.append(json.loads(request.content)["text"])
        return httpx.Response(200, json=receipt("document"))

    client = adapter(handle, credential_factory=lambda _: SlowCredentials())
    with pytest.raises(remote.RemoteE5Error, match="deadline"):
        client.embed_documents(["first", "second", "third"])
    assert seen == ["first"]


def test_small_stream_chunks_cannot_extend_the_response_deadline(e5, monkeypatch):
    from juddges_search import remote_e5_embeddings as remote

    now = [100.0]
    monkeypatch.setattr(remote.time, "monotonic", lambda: now[0])

    class SlowBody(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(10):
                now[0] += 10
                yield b" "

    client = adapter(lambda _: httpx.Response(200, stream=SlowBody()))
    with pytest.raises(remote.RemoteE5Error, match="deadline"):
        client.embed_query("wyrok")
    assert now[0] == 130.0


@pytest.mark.parametrize("body", [b"not json", b"x" * (64 * 1024 + 1)])
def test_invalid_or_unbounded_response_is_rejected(e5, body):
    client = adapter(lambda _: httpx.Response(200, content=body))
    with pytest.raises((ValueError, RuntimeError)):
        client.embed_query("wyrok")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("CORPUS_CONFIG_HASH", ""),
        ("CORPUS_CONFIG_HASH", "A" * 64),
        ("E5_QUERY_URL", "http://encoder.example.test"),
        ("E5_QUERY_URL", "https://user:password@encoder.example.test"),
        ("E5_QUERY_URL", "https://encoder.example.test/path"),
        ("E5_QUERY_URL", "https://encoder.example.test?key=value"),
        ("E5_QUERY_TIMEOUT_SECONDS", "nan"),
        ("E5_QUERY_TIMEOUT_SECONDS", "121"),
        ("EMBEDDING_DIMENSION", "1024"),
        ("EMBEDDING_MODEL", "BAAI/bge-m3"),
    ],
)
def test_configuration_rejects_wrong_space_or_unbounded_transport(
    e5, monkeypatch, key, value
):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        adapter(lambda _: pytest.fail("construction made HTTP request"))


def test_provider_listing_and_construction_do_not_probe_credentials_or_service(
    e5, monkeypatch
):
    from juddges_search import remote_e5_embeddings as remote

    from app import embedding_providers as providers

    monkeypatch.setattr(
        remote, "_load_credentials", lambda *_: pytest.fail("eager ADC")
    )
    monkeypatch.setattr(
        httpx.Client, "send", lambda *_a, **_kw: pytest.fail("eager HTTP")
    )
    monkeypatch.setattr(providers, "_active_provider", None)
    models = providers.list_available_models()
    provider = providers.get_embedding_provider()
    assert provider.config.dimensions == 768
    assert provider.config.model_name == MODEL
    assert [row["id"] for row in models] == [f"remote-e5/{MODEL}"]


async def test_provider_passes_long_raw_text_without_automatic_character_truncation(
    e5, monkeypatch
):
    from app import embedding_providers as providers

    text = "Czy uzasadnienie? " * 1000
    client = MagicMock()
    client.embed_query.return_value = VECTOR
    monkeypatch.setattr(providers, "remote_e5_client", lambda: client)
    monkeypatch.setattr(providers, "_active_provider", None)
    provider = providers.get_embedding_provider()
    provider.config.max_input_length = 1
    assert await provider.embed_query(text) == VECTOR
    client.embed_query.assert_called_once_with(text)


async def test_cache_identity_includes_full_hash_and_task_and_checks_cached_vector(
    e5, monkeypatch
):
    from app import embedding_cache, embedding_providers
    from app.judgments_pkg import utils

    cache, keys, calls = {}, [], []

    async def get(key, text, dimensions):
        keys.append(key)
        return copy.deepcopy(cache.get((key, text, dimensions)))

    async def put(key, text, dimensions, vector):
        cache[key, text, dimensions] = copy.deepcopy(vector)

    class Client:
        def embed_query(self, text):
            calls.append(("query", text))
            return VECTOR.copy()

        def embed_documents(self, texts):
            calls.append(("document", texts))
            return [VECTOR.copy() for _ in texts]

    monkeypatch.setattr(embedding_providers, "remote_e5_client", lambda: Client())
    monkeypatch.setattr(embedding_providers, "_active_provider", None)
    monkeypatch.setattr(embedding_cache, "get", get)
    monkeypatch.setattr(embedding_cache, "set", put)
    assert await utils.generate_embedding("tekst") == VECTOR
    assert await utils.generate_embedding("tekst") == VECTOR
    assert await utils.generate_embedding("tekst", document=True) == VECTOR
    monkeypatch.setenv("CORPUS_CONFIG_HASH", "d" * 64)
    assert await utils.generate_embedding("tekst") == VECTOR
    assert len(calls) == 3
    assert keys[0] == keys[1] and len(set(keys)) == 3
    assert HASH in keys[0] and ":query" in keys[0] and ":document" in keys[2]
    assert "d" * 64 in keys[3]
    cache[keys[3], "tekst", 768] = [float("nan")] * 768
    assert await utils.generate_embedding("tekst") == VECTOR
    assert len(calls) == 4


def test_e5_hash_is_required_and_checked_before_embedding(e5):
    from juddges_search.corpus_profile import CorpusProfileError, check_corpus_profile

    from app.search_v2.pg_engine import PgVectorEngine, PgVectorSettings

    conn = MagicMock()
    conn.__enter__.return_value = conn
    for expected in (None, "d" * 64):
        conn.execute.return_value.fetchone.side_effect = [
            {"locked": True},
            {"config_hash": HASH, "model": MODEL, "dimensions": 768, "ready": True},
        ]
        with pytest.raises(CorpusProfileError, match="hash"):
            check_corpus_profile(conn, MODEL, expected)
    conn.execute.return_value.fetchone.side_effect = [
        {"locked": True},
        {"config_hash": "d" * 64, "model": MODEL, "dimensions": 768, "ready": True},
    ]
    engine = PgVectorEngine(
        PgVectorSettings("offline", model=MODEL, config_hash=HASH),
        embed_query=lambda _: pytest.fail("hash mismatch reached HTTP"),
        connect=lambda *_a, **_kw: conn,
    )
    with pytest.raises(CorpusProfileError, match="hash"):
        engine.search("wyrok", 2, 1)


async def test_wrong_corpus_blocks_cache_and_http(e5, monkeypatch):
    from juddges_search.corpus_profile import CorpusProfileError

    from app import embedding_cache
    from app.judgments_pkg import utils

    monkeypatch.setenv("FULL_CORPUS_BACKEND", "pgvector")
    monkeypatch.setattr(
        utils,
        "require_ready_corpus",
        MagicMock(side_effect=CorpusProfileError("hash mismatch")),
    )
    monkeypatch.setattr(
        embedding_cache,
        "get",
        AsyncMock(side_effect=AssertionError("cache before guard")),
    )
    with pytest.raises(CorpusProfileError, match="hash"):
        await utils.generate_embedding("wyrok")
    embedding_cache.get.assert_not_awaited()


async def test_meili_cpu_profile_stays_lexical_and_preserves_marker(e5, monkeypatch):
    import runpy

    from app.services import meilisearch_config, meilisearch_embeddings

    monkeypatch.setattr(
        meilisearch_embeddings,
        "embed_texts",
        lambda *_: pytest.fail("Meili invoked encoder"),
    )
    cfg = runpy.run_path(meilisearch_config.__file__)
    assert cfg["MEILISEARCH_INDEX_SETTINGS"]["embedders"] == {}
    assert (
        "corpus_config_hash"
        in cfg["MEILISEARCH_INDEX_SETTINGS"]["filterableAttributes"]
    )
    assert "metadata" in cfg["JUDGMENT_SYNC_COLUMNS"].split(", ")
    doc = cfg["transform_judgment_for_meilisearch"](
        {"id": "case", "metadata": {"corpus_config_hash": HASH, "private": "ignored"}}
    )
    assert doc["corpus_config_hash"] == HASH and "metadata" not in doc
    doc["_vectors"] = {"old": [1]}
    assert "_vectors" not in await meilisearch_embeddings.attach_embedding(
        doc, {"base_case_name": "wyrok"}
    )
    assert await meilisearch_embeddings.attach_embeddings_batch(
        [{"id": 1}], [{"base_case_name": "wyrok"}]
    ) == [{"id": 1}]


@pytest.mark.parametrize("ratio", [0.0, 0.5, 1.0])
async def test_meili_query_is_lexical_for_every_requested_ratio(e5, monkeypatch, ratio):
    from app.services.search import MeiliSearchService

    service = MeiliSearchService(
        base_url="http://meili:7700", api_key="test-only", index_name="judgments"
    )
    monkeypatch.setattr(
        service,
        "_embed_query",
        AsyncMock(side_effect=AssertionError("Meili invoked encoder")),
    )
    post = AsyncMock(return_value={"hits": []})
    monkeypatch.setattr(service, "_search_post", post)
    response = await service.documents_search("wyrok", semantic_ratio=ratio)
    payload = post.await_args.args[0]
    assert response["search_mode"] == "keyword"
    assert "hybrid" not in payload and "vector" not in payload
    service._embed_query.assert_not_awaited()


@pytest.mark.parametrize("alpha", [0.0, 1.0])
async def test_document_search_holds_one_guard_through_embedding_and_rpc(
    e5, monkeypatch, alpha
):
    from juddges_search import corpus_profile

    from app.judgments_pkg import search
    from app.models import SearchChunksRequest
    from app.services import search_cache

    monkeypatch.setenv("FULL_CORPUS_BACKEND", "pgvector")
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/offline")
    active, stages = [], []
    connection = MagicMock()

    @contextmanager
    def connect(*_args, **_kwargs):
        active.append(connection)
        try:
            yield connection
        finally:
            active.pop()

    def execute(query, *_args):
        assert active
        result = MagicMock()
        result.fetchone.return_value = (
            {"locked": True}
            if "advisory" in str(query)
            else {"config_hash": HASH, "model": MODEL, "dimensions": 768, "ready": True}
        )
        return result

    async def prepare(request, query):
        assert active, "corpus lock was released before query preparation/embedding"
        stages.append("prepare")
        return (
            query,
            query,
            None,
            None,
            0,
            None,
            search._build_effective_filters(request),
        )

    async def embed(text):
        assert active, "encoder ran without corpus lock"
        stages.append("embedding")
        return VECTOR.copy()

    def rpc(conn, function, params):
        assert active and conn is connection, (
            "retrieval must reuse the guarded connection"
        )
        assert function == "search_judgments_hybrid"
        assert params["query_embedding"] == (VECTOR if alpha else None)
        stages.append("rpc")
        return []

    async def no_unscoped_cache(*_args, **_kwargs):
        pytest.fail("CPU full corpus used a cache without the corpus hash")

    monkeypatch.setattr(corpus_profile.psycopg, "connect", connect)
    connection.execute.side_effect = execute
    monkeypatch.setattr(corpus_profile, "read_rpc", rpc)
    monkeypatch.setattr(search, "_prepare_search_queries", prepare)
    monkeypatch.setattr(
        search, "_route_effective_alpha", lambda _q, value: ("mixed", value, False)
    )
    monkeypatch.setattr(search, "generate_embedding", embed)
    monkeypatch.setattr(search, "_get_search_client", AsyncMock(return_value=object()))
    monkeypatch.setattr(search, "_rerank_if_enabled", AsyncMock(return_value=([], 0)))
    monkeypatch.setattr(search, "JUDGMENTS_EMBEDDING_DIMENSION", 768)
    for name in (
        "get_cached_embedding",
        "set_cached_embedding",
        "get_cached_results",
        "set_cached_results",
    ):
        monkeypatch.setattr(search_cache, name, no_unscoped_cache)
    monkeypatch.setattr("app.search_telemetry.record_search", lambda **_kwargs: None)
    response = await search.run_document_search(
        SearchChunksRequest(query="wyrok", alpha=alpha, include_count=False)
    )
    assert response.documents == [] and active == []
    assert stages == (["prepare", "embedding", "rpc"] if alpha else ["prepare", "rpc"])


async def test_remote_e5_error_cannot_fall_back_to_lexical_search(e5, monkeypatch):
    from juddges_search.remote_e5_embeddings import RemoteE5Error

    from app.judgments_pkg import search

    monkeypatch.setattr(
        search,
        "generate_embedding",
        AsyncMock(side_effect=RemoteE5Error("unavailable")),
    )
    with pytest.raises(RemoteE5Error, match="unavailable"):
        await search._generate_search_embedding("wyrok", 1)


async def test_structured_rag_does_not_hide_encoder_error_among_lexical_results(
    e5, monkeypatch
):
    from juddges_search import embeddings
    from juddges_search.corpus_profile import CorpusProfileError
    from juddges_search.remote_e5_embeddings import RemoteE5Error
    from juddges_search.retrieval import chunks_search

    client = MagicMock()
    client.embed_query.side_effect = RemoteE5Error("unavailable")
    monkeypatch.setattr(embeddings, "remote_e5_client", lambda: client)

    async def vector(question, *args, **kwargs):
        return embeddings.embed_query(question)

    monkeypatch.setattr(chunks_search, "search_chunks_vector", vector)
    monkeypatch.setattr(
        chunks_search,
        "search_chunks_term",
        AsyncMock(return_value=[MagicMock(chunk_id=0, chunk_text="wyrok")]),
    )
    with pytest.raises(CorpusProfileError, match="E5"):
        await chunks_search.prepare_retriever(
            {
                "question": {
                    "vector_queries": {"q": "wyrok"},
                    "term_queries": {"q": "wyrok"},
                }
            }
        )


def test_fresh_remote_e5_startup_uses_768_without_model_or_network(e5):
    import os
    import subprocess
    import sys

    code = """
import sys
from unittest.mock import patch
with patch('google.auth.default', side_effect=AssertionError('eager ADC')), patch('httpx.Client.send', side_effect=AssertionError('eager HTTP')):
    from app.server import validate_environment_variables
    from app.embedding_providers import get_embedding_provider, list_available_models
    from app.judgments_pkg.utils import JUDGMENTS_EMBEDDING_DIMENSION
    from app.services.meilisearch_config import MEILISEARCH_INDEX_SETTINGS
    validate_environment_variables()
    assert JUDGMENTS_EMBEDDING_DIMENSION == 768
    assert get_embedding_provider().config.dimensions == 768
    assert len(list_available_models()) == 1
    assert MEILISEARCH_INDEX_SETTINGS['embedders'] == {}
    assert 'onnxruntime' not in sys.modules
    assert 'scripts.corpus.cpu_e5' not in sys.modules
"""
    result = subprocess.run(  # noqa: S603 - fixed local Python and offline script
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **os.environ,
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "test-only",
            "SUPABASE_URL": "http://localhost:54321",
            "SUPABASE_SERVICE_ROLE_KEY": "test-only",
            "BACKEND_API_KEY": "test-only",
            "PYTHON_ENV": "development",
        },
    )
    assert result.returncode == 0, result.stderr
