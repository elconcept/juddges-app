"""Shared retrieval embedding clients for TEI and Vertex."""

from __future__ import annotations

import os
from functools import lru_cache

import httpx
from loguru import logger

from .vertex_embeddings import MODEL, close_vertex_client, embedding_profile, vertex_client


class VectorName:
    """Available vector names for semantic search.

    These vector names are used to specify which vector embedding to use for semantic search:
    - BASE: Default vector for general search
    - DEV: Vector for development/testing
    - FAST: Optimized vector for speed over accuracy
    """

    BASE = "base"
    DEV = "dev"
    FAST = "fast"


EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", MODEL if embedding_profile() == "vertex" else "BAAI/bge-m3")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768" if embedding_profile() == "vertex" else "1024"))


def _tei_url() -> str:
    url = (os.getenv("TEI_EMBEDDING_URL") or os.getenv("TRANSFORMERS_INFERENCE_URL") or "").rstrip("/")
    if not url:
        raise RuntimeError(
            "TEI_EMBEDDING_URL (or legacy TRANSFORMERS_INFERENCE_URL) must be "
            "set for juddges_search.embeddings.embed_texts to work"
        )
    return url


def _verify_ssl() -> bool:
    return os.getenv("TEI_VERIFY_SSL", "true").lower() not in ("false", "0", "no")


def _timeout() -> float:
    return float(os.getenv("TEI_TIMEOUT_SECONDS", "10"))


@lru_cache(maxsize=1)
def _client() -> httpx.Client:
    url = _tei_url()
    logger.info(
        f"juddges_search.embeddings: TEI client configured {url} (verify_ssl={_verify_ssl()}, model={EMBEDDING_MODEL})"
    )
    return httpx.Client(base_url=url, timeout=_timeout(), verify=_verify_ssl())


def embed_query(text: str) -> list[float]:
    if embedding_profile() == "vertex":
        return vertex_client().embed_query(text)
    return _embed_tei(text)


def embed_documents(texts: list[str]) -> list[list[float]]:
    if embedding_profile() == "vertex":
        return vertex_client().embed_documents(texts)
    return _embed_tei(texts) if texts else []


def embed_texts(docs: str | list[str]) -> list[float] | list[list[float]]:
    """Compatibility API for single search queries and lists of documents."""
    return embed_query(docs) if isinstance(docs, str) else embed_documents(docs)


def _embed_tei(docs: str | list[str]) -> list[float] | list[list[float]]:
    """Embed text(s) via the shared TEI BGE-M3 server.

    Args:
        docs: single text or list of texts.

    Returns:
        For a single str: a 1024-dim list[float].
        For a list: list[list[float]] in input order.
    """
    client = _client()
    is_single = isinstance(docs, str)
    payload = {"inputs": docs if is_single else list(docs)}
    resp = client.post("/embed", json=payload)
    resp.raise_for_status()
    data = resp.json()
    # TEI returns [[...]] for both single and batch; normalize defensively.
    if data and isinstance(data[0], float):
        data = [data]
    for row in data:
        if len(row) != EMBEDDING_DIMENSION:
            raise ValueError(f"TEI returned dim={len(row)}, expected {EMBEDDING_DIMENSION} (model={EMBEDDING_MODEL})")
    return data[0] if is_single else data


def close_client() -> None:
    """Close and drop the cached sync TEI client (call on shutdown).

    Safe to call when no client was ever created — the lru_cache is simply
    cleared so a later call rebuilds a fresh client.
    """
    close_vertex_client()
    cached = _client.cache_info()
    if cached.currsize:
        try:
            _client().close()
        except Exception as e:  # shutdown best-effort
            logger.warning(f"Error closing juddges_search TEI client: {e}")
    _client.cache_clear()


# Kept for backward compatibility — some call sites want the "model".
# Returns a no-op sentinel; callers should only use embed_texts().
def get_embedding_model():
    """Deprecated shim. Callers should use embed_texts() directly."""
    logger.warning("get_embedding_model() is deprecated; juddges_search now uses a remote TEI server. Returning None.")
