"""Chat RAG and document RPCs against the migrated Synology corpus as juddges_runtime."""

import contextlib

import pytest
from psycopg.rows import dict_row
from test_pg_corpus import apply_profile, conn, database, seed  # noqa: F401 - pytest fixtures


def test_runtime_role_reads_vector_and_lexical_chunks_in_checked_transaction(
    request, monkeypatch
):
    from app.judgments_pkg.search import _build_search_rpc_params
    from juddges_search.corpus_profile import checked_rpc
    from juddges_search.retrieval import supabase_search as search
    from juddges_search.retrieval.chunks_search import prepare_retriever
    from juddges_search.utils import sync_wrapper

    conn = request.getfixturevalue("conn")  # noqa: F811 - pytest-provided transaction
    apply_profile(conn)
    seed(conn)
    conn.execute("SET LOCAL ROLE juddges_runtime")
    conn.row_factory = dict_row
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/test")
    monkeypatch.setenv("FULL_CORPUS_BACKEND", "pgvector")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "vertex")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-multilingual-embedding-002")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "768")
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    monkeypatch.setattr(
        "psycopg.connect", lambda *args, **kw: contextlib.nullcontext(conn)
    )
    vector = [1.0] + [0.0] * 767
    monkeypatch.setattr(search, "embed_texts", lambda _: vector)
    chunks = sync_wrapper(prepare_retriever)(
        {"question": "nieważność", "languages": ["pl"], "max_documents": 2}
    )
    assert chunks[0].chunk_text == "Nieważność decyzji podatkowej"
    assert chunks[0].metadata["case_number"] == "II SA 1/20"
    assert sync_wrapper(search.search_chunks_term)("nieważność")[0].text_score > 0
    assert sync_wrapper(search.search_chunks_vector)("nieważność")[
        0
    ].vector_score == pytest.approx(1)
    assert (
        checked_rpc(
            "search_judgments_by_embedding",
            {
                "query_embedding": vector,
                "match_threshold": 0.2,
                "match_count": 2,
            },
        )[0]["case_number"]
        == "II SA 1/20"
    )
    filters = dict.fromkeys(
        [
            "jurisdictions",
            "court_names",
            "court_levels",
            "case_types",
            "decision_types",
            "outcomes",
            "keywords",
            "legal_topics",
            "cited_legislation",
            "date_from",
            "date_to",
        ]
    )
    params = _build_search_rpc_params(
        vector, "nieważność", "polish", filters, 0.5, 2, 0
    )
    assert (
        checked_rpc("search_judgments_hybrid", params)[0]["case_number"] == "II SA 1/20"
    )
