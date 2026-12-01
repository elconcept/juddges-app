"""Contracts for the NAS full-corpus adapter; only the DB transport is fake."""

from datetime import date
from types import SimpleNamespace

import pytest

from app.search_v2.engine import ChunkFilters

pytestmark = pytest.mark.unit


@pytest.mark.anyio
@pytest.mark.parametrize("detail", [False, True])
async def test_pg_api_uses_returned_uuid_without_a_second_database_lookup(detail):
    from app.search_v2.api import (
        SearchV2Request,
        get_judgment_v2,
        search_v2,
    )
    from app.search_v2.engine import ChunkHit, JudgmentHit

    props = {
        "judgment_id": "/doc/39FBE5DB09",
        "source_id": "/doc/39FBE5DB09",
        "supabase_id": "11111111-1111-5111-8111-111111111111",
        "full_text": "Nieważność decyzji podatkowej",
    }
    chunk = ChunkHit(props["source_id"], 0, props["full_text"], 0.5)
    engine = SimpleNamespace(
        name="pgvector-768",
        search=lambda *_a, **_kw: [(JudgmentHit(chunk.judgment_id, 0.5, chunk), props)],
        get_judgment=lambda _id: props,
    )

    async def unavailable_lookup(_ids):
        raise AssertionError("Known corpus UUID must avoid a redundant PostgREST call")

    if detail:
        result = await get_judgment_v2(
            props["source_id"], object(), engine, unavailable_lookup
        )
    else:
        response = await search_v2(
            SearchV2Request(query="decyzja"), object(), engine, unavailable_lookup
        )
        result = response.results[0]
        assert response.engine == "pgvector-768"
    assert result.supabase_id == props["supabase_id"]


class Connection:
    def __init__(self, rows, *, model="text-multilingual-embedding-002"):
        self.rows = rows
        self.model = model
        self.locked = True
        self.queries = []
        self._result = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, query, params=None):
        self.queries.append((query, params))
        if "pg_try_advisory_xact_lock_shared" in query:
            self._result = [{"locked": self.locked}]
        elif "juddges_corpus.profile" in query:
            self._result = [
                {
                    "config_hash": "a" * 64,
                    "model": self.model,
                    "dimensions": 768,
                    "ready": True,
                }
            ]
        else:
            self._result = self.rows
        return self

    def fetchall(self):
        return self._result

    def fetchone(self):
        return self._result[0] if self._result else None


def engine(rows, *, model="text-multilingual-embedding-002", vector=None):
    from app.search_v2.pg_engine import PgVectorEngine, PgVectorSettings

    conn = Connection(rows, model=model)
    calls = []

    def embed(query):
        calls.append(query)
        return vector if vector is not None else [1.0] + [0.0] * 767

    instance = PgVectorEngine(
        PgVectorSettings("postgresql://local/test"),
        embed_query=embed,
        connect=lambda *_args, **_kwargs: conn,
    )
    return instance, conn, calls


def row():
    return {
        "id": "11111111-1111-5111-8111-111111111111",
        "source_id": "/doc/39FBE5DB09",
        "case_number": "II SA 1/20",
        "court_name": "NSA",
        "decision_date": date(2020, 1, 2),
        "full_text": "Całość uzasadnienia",
        "summary": "Teza",
        "metadata": {"court_type": "administrative_court", "judges": ["A"]},
        "source_dataset": "JuDDGES/juddges-pl",
        "chunk_index": 3,
        "chunk_text": "Nieważność decyzji",
        "score": 0.1,
    }


def test_text_only_search_never_calls_paid_embedder():
    subject, conn, calls = engine([row()])
    results = subject.search("nieważność decyzji", 5, 0)
    assert calls == []
    hit, props = results[0]
    assert (hit.judgment_id, hit.best_chunk.chunk_idx) == ("/doc/39FBE5DB09", 3)
    assert props["supabase_id"] == "11111111-1111-5111-8111-111111111111"
    assert conn.queries[-1][1]["vector"] is None


def test_filter_values_and_query_are_parameters_not_sql_fragments():
    subject, conn, calls = engine([row()])
    subject.search(
        "unieważnienie ' or 1=1 --",
        5,
        0.25,
        filters=ChunkFilters(
            court_type=["admin' OR TRUE --"],
            date_from=date(2020, 1, 1),
            date_to=date(2020, 12, 31),
        ),
    )
    query, parameters = conn.queries[-1]
    assert "admin' OR TRUE --" not in query
    assert parameters["court_types"] == ["admin' OR TRUE --"]
    assert parameters["date_to"] == date(2020, 12, 31)
    assert calls == ["unieważnienie ' or 1=1 --"]
    assert len(parameters["vector"].strip("[]").split(",")) == 768


def test_wrong_model_blocks_search_before_spending_on_query():
    from app.search_v2.pg_engine import CorpusProfileError

    subject, conn, calls = engine([], model="BAAI/bge-m3")
    with pytest.raises(CorpusProfileError, match="model"):
        subject.search("test", 5, 1)
    assert calls == []
    assert not any("FROM public.document_chunks" in sql for sql, _ in conn.queries)


def test_active_bulk_load_blocks_embedding_and_search():
    from app.search_v2.pg_engine import CorpusProfileError

    subject, conn, calls = engine([])
    conn.locked = False
    with pytest.raises(CorpusProfileError, match="loader"):
        subject.search("test", 5, 1)
    assert calls == []


@pytest.mark.parametrize("vector", [[1.0] * 767, [float("nan")] * 768, [0.0] * 768])
def test_invalid_query_embedding_never_reaches_distance_operator(vector):
    from app.search_v2.pg_engine import CorpusProfileError

    subject, conn, _ = engine([], vector=vector)
    with pytest.raises(CorpusProfileError, match="vector"):
        subject.search("test", 5, 1)
    assert not any("FROM public.document_chunks" in sql for sql, _ in conn.queries)


def test_full_text_and_nsa_identifier_are_preserved():
    source = row()
    source["full_text"] = "ąćż\n" * 300_000
    subject, conn, calls = engine([source])
    result = subject.get_judgment("/doc/39FBE5DB09")
    assert result["full_text"] == source["full_text"]
    assert result["judgment_id"] == "/doc/39FBE5DB09"
    assert result["court_type"] == "administrative_court"
    assert conn.queries[-1][1] == ("/doc/39FBE5DB09",)
    assert calls == []


def test_missing_full_text_returns_not_found():
    subject, _, _ = engine([])
    assert subject.get_judgment("/doc/ABSENT") is None
