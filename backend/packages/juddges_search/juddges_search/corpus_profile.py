"""Bind paid retrieval and corpus reads to the profile validated by the loader."""

import json
import os
from contextlib import contextmanager

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from .vertex_embeddings import embedding_profile, vertex_model

# Session-level exclusive counterpart in scripts/corpus/load.py.
LOADER_LOCK = 0x4A554444474553


class CorpusProfileError(RuntimeError):
    """The loaded vector space is unavailable or incompatible."""


def full_corpus() -> bool:
    return os.getenv("FULL_CORPUS_BACKEND") == "pgvector"


def check_corpus_profile(conn, expected_model: str) -> str:
    lock = conn.execute("SELECT pg_try_advisory_xact_lock_shared(%s) AS locked", (LOADER_LOCK,)).fetchone()
    if not lock or not lock["locked"]:
        raise CorpusProfileError("full corpus loader is active")
    row = conn.execute(
        "SELECT config_hash, model, dimensions, ready FROM juddges_corpus.profile WHERE singleton"
    ).fetchone()
    if not row or not row["ready"]:
        raise CorpusProfileError("full corpus has not completed loading/indexing")
    if row["model"] != expected_model or row["dimensions"] != 768:
        raise CorpusProfileError("query model/dimension differs from corpus model")
    return row["config_hash"]


@contextmanager
def corpus_read():
    if embedding_profile() != "vertex":
        raise CorpusProfileError("full corpus requires Vertex retrieval embeddings")
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise CorpusProfileError("DATABASE_URL is required for full corpus")
    with psycopg.connect(
        dsn,
        row_factory=dict_row,
        connect_timeout=10,
        options="-c default_transaction_read_only=on -c statement_timeout=45000 -c jit=off",
    ) as conn:
        check_corpus_profile(conn, vertex_model())
        yield conn


def require_ready_corpus() -> None:
    if full_corpus():
        with corpus_read():
            pass


def read_rpc(conn, function: str, params: dict) -> list[dict]:
    """Invoke a read-only retrieval RPC on the same database/transaction as the guard."""
    if function not in {"search_chunks_by_embedding", "search_judgments_hybrid", "search_judgments_by_embedding"}:
        raise ValueError("Unsupported corpus retrieval RPC")
    args, values = [], []
    for key, value in params.items():
        placeholder = sql.SQL("%s")
        if key == "query_embedding":
            value = json.dumps(value, allow_nan=False) if value is not None else None
            placeholder = sql.SQL("%s::vector")
        args.append(sql.SQL("{} => {}").format(sql.Identifier(key), placeholder))
        values.append(value)
    query = sql.SQL("SELECT to_jsonb(r) AS record FROM public.{}({}) r").format(
        sql.Identifier(function), sql.SQL(", ").join(args)
    )
    return [row["record"] for row in conn.execute(query, values).fetchall()]


def checked_rpc(function: str, params: dict) -> list[dict]:
    with corpus_read() as conn:
        return read_rpc(conn, function, params)
