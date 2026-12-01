"""Offline contracts for the Vertex corpus and Gemini RAG profile."""

import json

import httpx
import pytest

pytestmark = pytest.mark.unit
MODEL = "text-multilingual-embedding-002"


@pytest.fixture
def profile(monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "vertex")
    monkeypatch.setenv("EMBEDDING_MODEL", MODEL)
    monkeypatch.setenv("EMBEDDING_DIMENSION", "768")
    monkeypatch.setenv("GCP_PROJECT_ID", "offline-project")
    monkeypatch.setenv("GCP_LOCATION", "europe-west1")
    monkeypatch.setenv("LLM_PROVIDER", "vertex")
    monkeypatch.setenv("LLM_NAME", "gemini-3.1-flash-lite")
    monkeypatch.setenv("LLM_MINI_NAME", "gemini-3.1-flash-lite")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


class TestCredentials:
    def before_request(self, transport, method, url, headers):
        headers["authorization"] = "Bearer local-test"


def vertex_api(handler, max_attempts=3):
    from juddges_search.vertex_embeddings import VertexEmbeddings

    return VertexEmbeddings.from_env(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        credentials=TestCredentials(),
        max_attempts=max_attempts,
    )


def prediction(values=None, truncated=False):
    return {
        "embeddings": {
            "statistics": {"truncated": truncated, "token_count": 2},
            "values": [3, 4, *([0] * 766)] if values is None else values,
        }
    }


def test_vertex_roles_order_batch_size_and_l2(profile):
    received = []

    def handle(request):
        assert request.method == "POST"
        assert request.url.host == "europe-west1-aiplatform.googleapis.com"
        assert (
            request.url.path
            == f"/v1/projects/offline-project/locations/europe-west1/publishers/google/models/{MODEL}:predict"
        )
        assert request.headers["authorization"] == "Bearer local-test"
        body = json.loads(request.content)
        assert body["parameters"] == {
            "autoTruncate": False,
        }
        received.append(body["instances"])
        return httpx.Response(
            200, json={"predictions": [prediction() for _ in body["instances"]]}
        )

    adapter = vertex_api(handle)
    vec = [0.6, 0.8, *([0] * 766)]
    assert adapter.embed_query("zapytanie") == vec
    texts = [str(i) for i in range(6)]
    assert adapter.embed_documents(texts) == [vec] * 6
    assert [len(batch) for batch in received] == [1, 5, 1]
    assert received[0] == [{"task_type": "RETRIEVAL_QUERY", "content": "zapytanie"}]
    assert received[1] + received[2] == [
        {"task_type": "RETRIEVAL_DOCUMENT", "content": t} for t in texts
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [prediction(), prediction()],
        [prediction(truncated=True)],
        [prediction([1, 2])],
        [prediction([0] * 768)],
        [prediction([float("nan")] * 768)],
        [prediction([float("inf")] * 768)],
        [prediction(["1"] * 768)],
        [{}],
    ],
)
def test_invalid_vertex_response_aborts(profile, rows):
    adapter = vertex_api(
        lambda request: httpx.Response(200, content=json.dumps({"predictions": rows}))
    )
    with pytest.raises(ValueError):
        adapter.embed_query("query")


@pytest.mark.parametrize(
    ("statuses", "succeeds", "count"),
    [
        ([429, 503, 200], True, 3),
        ([429] * 4, False, 3),
        ([400, 200], False, 1),
    ],
)
def test_retry_transient_only_with_a_bound(
    profile, statuses, succeeds, count, monkeypatch
):
    waits = []
    monkeypatch.setattr("time.sleep", waits.append)
    requests = []

    def handle(request):
        status = statuses[len(requests)]
        requests.append(request)
        return httpx.Response(
            status, headers={"Retry-After": "2"}, json={"predictions": [prediction()]}
        )

    adapter = vertex_api(handle)
    if succeeds:
        assert len(adapter.embed_query("query")) == 768
    else:
        with pytest.raises(httpx.HTTPStatusError):
            adapter.embed_query("query")
    assert len(requests) == count
    assert len(waits) == count - 1
    assert all(delay >= 2 for delay in waits)


def test_backend_and_package_share_profile(profile, monkeypatch):
    from juddges_search import embeddings

    import app.embedding_providers as backend

    assert backend.get_default_model_id() == f"vertex/{MODEL}"
    provider = backend.get_embedding_provider()
    assert provider.config.dimensions == 768
    assert callable(embeddings.embed_query) and callable(embeddings.embed_documents)
    assert callable(provider.embed_query) and callable(provider.embed_documents)
    monkeypatch.setenv("EMBEDDING_DIMENSION", "1024")
    with pytest.raises(ValueError, match="768"):
        backend.get_default_model_id()


def test_vertex_factories_build_native_clients_without_openai(profile, monkeypatch):
    from google.auth.credentials import AnonymousCredentials
    from juddges_search.llm_provider import get_llm_provider
    from juddges_search.llms import get_default_llm, get_llm
    from langchain_google_genai import ChatGoogleGenerativeAI

    monkeypatch.setattr(
        "google.auth.default", lambda **kw: (AnonymousCredentials(), "offline-project")
    )
    for llm in (
        get_default_llm(True, max_completion_tokens=231),
        get_llm(),
        get_llm_provider(),
    ):
        assert isinstance(llm, ChatGoogleGenerativeAI)
        assert llm.model == "gemini-3.1-flash-lite"
        assert llm.project == "offline-project"
        assert llm.location == "global"
    assert get_default_llm(True, max_completion_tokens=231).max_output_tokens == 231


async def test_vertex_meili_indexes_only_metadata(profile):
    from app.services.meilisearch_embeddings import (
        attach_embedding,
        attach_embeddings_batch,
    )

    row = {"base_case_name": "court"}
    assert await attach_embedding({"id": 1}, row) == {"id": 1}
    assert await attach_embeddings_batch([{"id": 1}], [row]) == [{"id": 1}]


def test_classifier_reads_gemini_text_blocks():
    from juddges_search.chains.chat import _classify_query_type
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    classifier = RunnableLambda(
        lambda _: AIMessage(content=[{"type": "text", "text": "reformulation"}])
    )
    assert _classify_query_type({"question": "Rephrase"}, classifier) == "reformulation"


def test_vertex_startup_without_openai(profile, monkeypatch):
    from app.server import validate_environment_variables

    for key in ("BACKEND_API_KEY", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_URL"):
        monkeypatch.setenv(key, "offline")
    validate_environment_variables()
    monkeypatch.delenv("GCP_PROJECT_ID")
    with pytest.raises(ValueError, match="GCP_PROJECT_ID"):
        validate_environment_variables()


async def test_vertex_health_reads_google_model_metadata(profile, monkeypatch):
    from google.auth.credentials import AnonymousCredentials
    from google.genai.models import AsyncModels
    from google.genai.types import Model

    from app.health import checks

    async def metadata(client, *, model, config):
        assert model == "gemini-3.1-flash-lite"
        return Model(name=model)

    monkeypatch.setattr(AsyncModels, "get", metadata)
    monkeypatch.setattr(
        "google.auth.default", lambda **kw: (AnonymousCredentials(), "offline-project")
    )
    monkeypatch.setattr(checks, "_llm_health_cache", None)
    health = await checks.check_llm()
    assert health.status.value == "healthy"
    assert set(health.metadata["targets"]) == {"vertex"}


def test_fresh_vertex_startup_uses_one_dimension_without_openai(profile, monkeypatch):
    """Exercise import-time chain construction with the deployed provider selected."""
    import os
    import subprocess
    import sys

    for key in ("EMBEDDING_DIMENSION", "OPENAI_API_KEY", "TEI_EMBEDDING_URL"):
        monkeypatch.delenv(key, raising=False)
    code = """
from unittest.mock import patch
from google.auth.credentials import AnonymousCredentials
with patch("google.auth.default", return_value=(AnonymousCredentials(), "offline-project")):
    from app.server import validate_environment_variables
    from app.query_analysis import create_query_analysis_chain
    from app.judgments_pkg.utils import JUDGMENTS_EMBEDDING_DIMENSION
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock
    from app.services.meilisearch_config import MEILISEARCH_INDEX_SETTINGS, setup_meilisearch_index
    from app.tasks import meilisearch_sync as sync
    validate_environment_variables()
    assert JUDGMENTS_EMBEDDING_DIMENSION == 768
    assert not MEILISEARCH_INDEX_SETTINGS["embedders"]
    service = AsyncMock()
    service.admin_configured = True
    service.index_exists.return_value = True
    service.get_settings_embedders.return_value = {}
    service.configure_index.return_value = {"taskUid": 1}
    service.wait_for_task.return_value = {"status": "succeeded"}
    assert asyncio.run(setup_meilisearch_index(service))
    assert "corpus_config_hash" in service.configure_index.await_args.args[0]["filterableAttributes"]
    assert "metadata" in sync.JUDGMENT_SYNC_COLUMNS.split(", ")
    marker = "0123456789abcdef" * 4
    row = {"id": "case", "title": "Updated", "metadata": {"corpus_config_hash": marker, "private": "value"}}
    db = MagicMock()
    db.table.return_value.select.return_value.eq.return_value.execute.return_value = SimpleNamespace(data=[row])
    with patch.object(sync, "_get_service", return_value=service), patch.object(sync, "supabase_client", db):
        assert sync.sync_judgment_to_meilisearch.run("case")["status"] == "upserted"
    db.table.return_value.select.assert_called_once_with(sync.JUDGMENT_SYNC_COLUMNS)
    doc, = service.upsert_documents.await_args.args[0]
    assert doc["title"] == "Updated" and doc["corpus_config_hash"] == marker
    assert "metadata" not in doc and "_vectors" not in doc
    assert create_query_analysis_chain() is not None
"""
    env = {
        **os.environ,
        "SUPABASE_URL": "http://localhost:54321",
        "SUPABASE_SERVICE_ROLE_KEY": "test",
        "BACKEND_API_KEY": "test",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "PYTHON_ENV": "development",
    }
    result = subprocess.run(  # noqa: S603 - fixed local Python and static offline script
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert result.returncode == 0, result.stderr


def test_extraction_requests_accept_deployment_model(profile):
    from app.models import BaseSchemaExtractionRequest, DocumentExtractionRequest

    assert (
        BaseSchemaExtractionRequest(document_ids=["judgment"]).llm_name
        == "gemini-3.1-flash-lite"
    )
    request = DocumentExtractionRequest(
        collection_id="collection",
        prompt_id="prompt",
        extraction_context="context",
        schema_id="schema",
        llm_name="gemini-3.1-flash-lite",
    )
    assert request.llm_name == "gemini-3.1-flash-lite"


def test_gemini_embedding_profile_uses_a_separate_space_and_single_input(
    profile, monkeypatch
):
    from app.embedding_providers import get_default_model_id, get_model_config

    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")
    identifier = get_default_model_id()
    assert identifier == "vertex/gemini-embedding-001"
    assert get_model_config(identifier).model_name == "gemini-embedding-001"
    requests = []

    def handle(request):
        assert request.url.path.endswith(
            "/publishers/google/models/gemini-embedding-001:predict"
        )
        body = json.loads(request.content)
        assert body["parameters"] == {
            "autoTruncate": False,
            "outputDimensionality": 768,
        }
        assert len(body["instances"]) == 1
        requests.append(body["instances"][0]["task_type"])
        return httpx.Response(200, json={"predictions": [prediction()]})

    client = vertex_api(handle)
    assert len(client.embed_documents(["a", "b"])) == 2
    assert client.embed_query("c")[:2] == [0.6, 0.8]
    assert requests == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


def test_incompatible_vertex_embedding_space_fails(profile, monkeypatch):
    from app.embedding_providers import get_default_model_id

    monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-2")
    with pytest.raises(ValueError):
        get_default_model_id()


@pytest.mark.parametrize("tokens", [None, 0, -1, 1.5, 2049, True])
def test_rejects_unverified_vertex_token_count(profile, tokens):
    row = prediction()
    row["embeddings"]["statistics"]["token_count"] = tokens
    client = vertex_api(
        lambda request: httpx.Response(200, json={"predictions": [row]})
    )
    with pytest.raises(ValueError):
        client.embed_query("query")


@pytest.mark.parametrize(
    ("loaded_model", "dims", "ready", "locked"),
    [
        (MODEL, 768, True, True),
        (MODEL, 1024, True, True),
        (MODEL, 768, False, True),
        (MODEL, 768, True, False),
    ],
)
async def test_chat_rejects_other_or_unready_corpus_before_embedding(
    profile, monkeypatch, loaded_model, dims, ready, locked
):
    from unittest.mock import MagicMock

    from juddges_search.retrieval.chunks_search import prepare_retriever

    if ready and locked and dims == 768:
        monkeypatch.setenv("EMBEDDING_MODEL", "gemini-embedding-001")
    connection = MagicMock()
    connection.__enter__.return_value = connection
    cursor = MagicMock()
    cursor.fetchone.side_effect = [
        {"locked": locked},
        {
            "config_hash": "f" * 64,
            "model": loaded_model,
            "ready": ready,
            "dimensions": dims,
        },
    ]
    connection.execute.return_value = cursor
    monkeypatch.setattr("psycopg.connect", lambda *a, **kw: connection)
    monkeypatch.setenv("FULL_CORPUS_BACKEND", "pgvector")
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/fixture")

    def no_paid_request(*args):
        pytest.fail("issued embedding before validating corpus")

    monkeypatch.setattr("juddges_search.embeddings.vertex_client", no_paid_request)
    with pytest.raises(RuntimeError, match="corpus"):
        await prepare_retriever({"question": "wyrok", "max_documents": 2})


async def test_vertex_meili_removes_preexisting_embedder_and_verifies(profile):
    from unittest.mock import AsyncMock

    from app.services.meilisearch_config import setup_meilisearch_index

    svc = AsyncMock()
    svc.admin_configured = True
    svc.index_exists.return_value = True
    svc.configure_index.return_value = {"taskUid": 1}
    svc.wait_for_task.return_value = {"status": "succeeded"}
    svc.get_settings_embedders.side_effect = [
        {"bge-m3": {"source": "userProvided", "dimensions": 1024}},
        {},
    ]
    svc.update_settings_embedders.return_value = {"taskUid": 2}
    assert await setup_meilisearch_index(svc)
    svc.update_settings_embedders.assert_awaited_once_with({"bge-m3": None})
    assert svc.get_settings_embedders.await_count == 2


def test_vertex_generation_options_forwarded_or_rejected(profile, monkeypatch):
    from google.auth.credentials import AnonymousCredentials
    from juddges_search.llm_provider import get_llm_provider
    from juddges_search.llms import get_llm

    monkeypatch.setattr(
        "google.auth.default", lambda **kw: (AnonymousCredentials(), "offline-project")
    )
    assert get_llm_provider(temperature=0.8).temperature == 0.8
    assert get_llm(thinking_level="low").thinking_level == "low"
    with pytest.raises(ValueError, match="unknown_option"):
        get_llm(unknown_option=42)
    with pytest.raises(ValueError, match="extra_body"):
        get_llm(extra_body={"thinking": {"budget_tokens": 0}})


@pytest.mark.parametrize("which", ["document", "chunks", "legacy-celery"])
def test_legacy_ingestion_cannot_rebill_vertex(profile, which):
    from app.ingestion.chunk_judgments import DocumentChunker
    from app.ingestion.embed_documents import EmbeddingGenerator
    from app.tasks.ingestion import JudgmentIngestionPipeline

    with pytest.raises(ValueError, match="scripts/corpus"):
        if which == "legacy-celery":
            JudgmentIngestionPipeline("http://localhost", "test")
        elif which == "chunks":
            DocumentChunker(None)
        else:
            EmbeddingGenerator(None)


async def test_db_extraction_binds_actual_gemini_json_schema(profile, monkeypatch):
    from unittest.mock import AsyncMock

    from google.auth.credentials import AnonymousCredentials
    from google.genai import types
    from juddges_search.info_extraction.extractor import InformationExtractor
    from juddges_search.llms import get_llm

    monkeypatch.setattr(
        "google.auth.default", lambda **kw: (AnonymousCredentials(), "offline-project")
    )
    model = get_llm()
    native = AsyncMock(
        return_value=types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(
                        role="model", parts=[types.Part(text='{"court":"NSA"}')]
                    ),
                    finish_reason="STOP",
                )
            ]
        )
    )
    monkeypatch.setattr(type(model.client.aio.models), "generate_content", native)
    inner = {
        "type": "object",
        "properties": {"court": {"type": "string"}},
        "required": ["court"],
    }
    extractor = InformationExtractor(
        model=model,
        prompt_name="info_extraction",
        schema={
            "name": "from_db",
            "strict": True,
            "description": "court",
            "schema": inner,
        },
    )
    assert await extractor.extract_information_with_structured_output(
        {
            "full_text": "wyrok",
            "extraction_context": "extract",
            "language": "pl",
            "additional_instructions": None,
        }
    ) == {"court": "NSA"}
    assert native.await_args.kwargs["config"].response_json_schema == inner


@pytest.mark.parametrize("retries", [-1, True, False, 1.5, None, "2", []])
def test_gemini_request_rejects_invalid_max_retries(profile, retries):
    from pydantic import ValidationError

    from app.models import DocumentExtractionRequest

    with pytest.raises(ValidationError, match="max_retries"):
        DocumentExtractionRequest(
            collection_id="collection",
            prompt_id="prompt",
            extraction_context="context",
            schema_id="schema",
            llm_kwargs={"max_retries": retries},
        )


@pytest.mark.parametrize("retries, attempts", [(0, 1), (2, 3)])
def test_gemini_retry_count_excludes_initial_attempt(profile, retries, attempts):
    from juddges_search.llms import vertex_generation_options

    assert (
        vertex_generation_options({"max_retries": retries})["max_retries"] == attempts
    )


@pytest.mark.parametrize("bad_marker", ["a" * 63, "A" * 64, 10, None])
def test_vertex_meili_rejects_corrupt_corpus_marker_before_sync(profile, bad_marker):
    from app.services.meilisearch_config import transform_judgment_for_meilisearch

    with pytest.raises(ValueError, match="corpus_config_hash"):
        transform_judgment_for_meilisearch(
            {"id": "case", "metadata": {"corpus_config_hash": bad_marker}}
        )


def test_unmarked_judgments_are_excluded_from_corpus_count(profile):
    from app.services.meilisearch_config import transform_judgment_for_meilisearch

    for metadata in (None, {}, {"other": "value"}):
        doc = transform_judgment_for_meilisearch({"id": "case", "metadata": metadata})
        assert "corpus_config_hash" not in doc


def test_default_meili_profile_preserves_original_settings(monkeypatch):
    import runpy

    from app.services import meilisearch_config

    monkeypatch.setenv("EMBEDDING_PROVIDER", "tei")
    config = runpy.run_path(meilisearch_config.__file__)
    assert "metadata" not in config["JUDGMENT_SYNC_COLUMNS"].split(", ")
    assert (
        "corpus_config_hash"
        not in config["MEILISEARCH_INDEX_SETTINGS"]["filterableAttributes"]
    )
    doc = config["transform_judgment_for_meilisearch"](
        {"id": "case", "metadata": {"corpus_config_hash": "1" * 64}}
    )
    assert "corpus_config_hash" not in doc
