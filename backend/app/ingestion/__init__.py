"""Document ingestion and embedding generation utilities."""


def require_legacy_ingestion() -> None:
    from juddges_search.vertex_embeddings import embedding_profile

    if embedding_profile() == "vertex":
        raise ValueError(
            "Vertex corpus ingestion requires the checked scripts/corpus pipeline"
        )
