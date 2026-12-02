"""Full-corpus adapter for the small Synology deployment.

Connections exist only for an active query. Both lexical and vector candidates
come from the same chunk table; RRF is followed by MaxP per judgment. No local
embedding model or duplicate Weaviate service is needed.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import psycopg
from juddges_search.corpus_profile import (
    CorpusProfileError,
    check_corpus_profile,
    corpus_query_profile,
)
from psycopg.rows import dict_row

from app.search_v2.engine import ChunkHit, JudgmentHit

if TYPE_CHECKING:
    from collections.abc import Callable

    from app.search_v2.engine import ChunkFilters


@dataclass(frozen=True)
class PgVectorSettings:
    dsn: str = field(repr=False)
    model: str = "text-multilingual-embedding-002"
    statement_timeout_ms: int = 45000
    config_hash: str | None = None

    @classmethod
    def from_env(cls) -> PgVectorSettings:
        dsn = os.getenv("DATABASE_URL", "").strip()
        if not dsn:
            raise CorpusProfileError("DATABASE_URL is required for full corpus")
        model, config_hash = corpus_query_profile()
        return cls(dsn, model=model, config_hash=config_hash)


SEARCH_SQL = """
WITH vector_candidates AS MATERIALIZED (
    SELECT c.id, c.document_id, c.chunk_index, c.chunk_text,
           c.embedding <=> %(vector)s::halfvec(768) AS distance
    FROM public.document_chunks c
    JOIN public.judgments j ON j.id = c.document_id
    WHERE %(alpha)s > 0 AND c.embedding IS NOT NULL
      AND j.metadata ? 'corpus_config_hash'
      AND (%(court_types)s::text[] IS NULL
           OR j.metadata->>'court_type' = ANY(%(court_types)s::text[]))
      AND (%(date_from)s::date IS NULL OR j.decision_date >= %(date_from)s)
      AND (%(date_to)s::date IS NULL OR j.decision_date <= %(date_to)s)
    ORDER BY c.embedding <=> %(vector)s::halfvec(768)
    LIMIT %(candidates)s
), vector_ranked AS (
    SELECT *, row_number() OVER (ORDER BY distance, id) AS rank
    FROM vector_candidates
), text_candidates AS MATERIALIZED (
    SELECT c.id, c.document_id, c.chunk_index, c.chunk_text,
           ts_rank_cd(to_tsvector('simple', c.chunk_text),
                      websearch_to_tsquery('simple', %(query)s)) AS rank_score
    FROM public.document_chunks c
    JOIN public.judgments j ON j.id = c.document_id
    WHERE %(alpha)s < 1 AND j.metadata ? 'corpus_config_hash'
      AND to_tsvector('simple', c.chunk_text)
          @@ websearch_to_tsquery('simple', %(query)s)
      AND (%(court_types)s::text[] IS NULL
           OR j.metadata->>'court_type' = ANY(%(court_types)s::text[]))
      AND (%(date_from)s::date IS NULL OR j.decision_date >= %(date_from)s)
      AND (%(date_to)s::date IS NULL OR j.decision_date <= %(date_to)s)
    ORDER BY rank_score DESC, c.id
    LIMIT %(candidates)s
), text_ranked AS (
    SELECT *, row_number() OVER (ORDER BY rank_score DESC, id) AS rank
    FROM text_candidates
), contributions AS (
    SELECT id, document_id, chunk_index, chunk_text,
           %(alpha)s::double precision / (60 + rank) AS score FROM vector_ranked
    UNION ALL
    SELECT id, document_id, chunk_index, chunk_text,
           (1 - %(alpha)s::double precision) / (60 + rank) AS score FROM text_ranked
), fused AS (
    SELECT id, document_id, chunk_index, chunk_text, sum(score) AS score
    FROM contributions GROUP BY id, document_id, chunk_index, chunk_text
), best AS (
    SELECT DISTINCT ON (document_id) * FROM fused
    ORDER BY document_id, score DESC, chunk_index
)
SELECT j.id, j.source_id, j.source_dataset, j.source_url, j.case_number,
       j.court_name, j.court_level, j.decision_date, j.title, j.summary,
       j.metadata, b.chunk_index, b.chunk_text, b.score
FROM best b JOIN public.judgments j ON j.id = b.document_id
ORDER BY b.score DESC, j.id LIMIT %(limit)s
"""


def _query_embedding(text: str) -> list[float]:
    # Lazy import keeps the ordinary Weaviate/TEI path independent of Vertex.
    from juddges_search.embeddings import embed_query

    return embed_query(text)


def _properties(row: dict[str, Any]) -> dict[str, Any]:
    meta = row.get("metadata") or {}
    return {
        "judgment_id": row["source_id"],
        "source_id": row["source_id"],
        "supabase_id": str(row["id"]),
        "document_number": row.get("case_number"),
        "court_name": row.get("court_name"),
        "court_type": meta.get("court_type"),
        "date_issued": row.get("decision_date"),
        "thesis": row.get("summary") or meta.get("thesis"),
        "full_text": row.get("full_text"),
        "source": row.get("source_dataset"),
        "source_url": row.get("source_url") or meta.get("source_url"),
        "language": "pl",
        "department_name": meta.get("department_name"),
        "judgment_type": meta.get("judgment_type"),
        "keywords": row.get("keywords") or meta.get("keywords") or [],
        "judges": row.get("judges") or meta.get("judges") or [],
        "presiding_judge": meta.get("presiding_judge"),
        "legal_bases": meta.get("legal_bases") or [],
        "references": meta.get("references") or [],
    }


class PgVectorEngine:
    name = "pgvector-768"

    def __init__(
        self,
        settings: PgVectorSettings,
        *,
        embed_query: Callable[[str], list[float]] = _query_embedding,
        connect: Callable[..., Any] = psycopg.connect,
    ):
        self.settings = settings
        self._embed_query = embed_query
        self._connect = connect

    def _connection(self):
        return self._connect(
            self.settings.dsn,
            row_factory=dict_row,
            connect_timeout=10,
            options=f"-c statement_timeout={self.settings.statement_timeout_ms} "
            "-c jit=off -c hnsw.ef_search=100 -c hnsw.iterative_scan=relaxed_order",
        )

    def _check_profile(self, conn) -> None:
        # Hold the shared transaction lock through embedding and the data read;
        # an exclusive loader cannot change the profile between these steps.
        check_corpus_profile(conn, self.settings.model, self.settings.config_hash)

    def search(
        self, query: str, k: int, alpha: float, *, filters: ChunkFilters | None = None
    ) -> list[tuple[JudgmentHit, dict[str, Any]]]:
        if not query.strip() or not 1 <= k <= 50 or not 0 <= alpha <= 1:
            raise ValueError("invalid search parameters")
        with self._connection() as conn:
            self._check_profile(conn)
            vector = None
            if alpha > 0:
                values = self._embed_query(query)
                if (
                    len(values) != 768
                    or not all(math.isfinite(v) for v in values)
                    or sum(v * v for v in values) == 0
                ):
                    raise CorpusProfileError("invalid query vector")
                vector = "[" + ",".join(str(float(v)) for v in values) + "]"
            rows = conn.execute(
                SEARCH_SQL,
                {
                    "vector": vector,
                    "query": query,
                    "alpha": alpha,
                    "limit": k,
                    "candidates": max(100, k * 12),
                    "court_types": filters.court_type or None if filters else None,
                    "date_from": filters.date_from if filters else None,
                    "date_to": filters.date_to if filters else None,
                },
            ).fetchall()
        results = []
        for row in rows:
            chunk = ChunkHit(
                row["source_id"],
                int(row["chunk_index"]),
                row["chunk_text"],
                float(row["score"]),
            )
            results.append(
                (JudgmentHit(chunk.judgment_id, chunk.score, chunk), _properties(row))
            )
        return results

    def get_judgment(self, judgment_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            self._check_profile(conn)
            rows = conn.execute(
                "SELECT * FROM public.judgments WHERE source_id = %s "
                "AND metadata ? 'corpus_config_hash' LIMIT 2",
                (judgment_id,),
            ).fetchall()
        if len(rows) > 1:
            raise CorpusProfileError("ambiguous corpus source identifier")
        return _properties(rows[0]) if rows else None

    def reset(self) -> None:
        """Queries close their own connections, including after an exception."""

    def close(self) -> None:
        """There is no persistent database connection to shut down."""
