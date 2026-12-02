"""Versioned identity, pinned input selection, byte offsets and census counters."""

import hashlib
import json
import uuid
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[2] / "deploy/synology/evidence"
NAMESPACE = uuid.UUID("52b4386f-e4c2-55a6-a135-41686627970e")
COUNTERS = (
    "documents",
    "metadata_only_documents",
    "chunks",
    "text_bytes",
    "text_characters",
    "input_bytes",
    "input_characters",
    "nonspace_characters",
)
MAX_ASSET = 1_500_000_000


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configuration(model="text-multilingual-embedding-002"):
    if model == "intfloat/multilingual-e5-base":
        profile = json.loads(
            (Path(__file__).parent / "profiles/e5-base-768-onnx-int8-v1.json").read_text()
        )
        return dict(configuration(), **profile)
    if model not in ("text-multilingual-embedding-002", "gemini-embedding-001"):
        raise ValueError("unsupported embedding profile")
    return {
        "schema_version": 2,
        "empty_text_policy": "preserve-exact-empty-zero-chunks-v1",
        "provider": "vertex",
        "model": model,
        "dimensions": 768,
        "document_task": "RETRIEVAL_DOCUMENT",
        "query_task": "RETRIEVAL_QUERY",
        "normalization": "L2-f64-then-f16le",
        "chunker": "utf8-boundary-v1",
        "window_bytes": 1800,
        "overlap_bytes": 160,
        "uuid_namespace": str(NAMESPACE),
        "codec": "parquet-zstd-v1",
        "max_documents": 1000,
        "max_input_bytes": 64 * 1024**2,
        "max_chunks": 20000,
        "checkpoint_chunks": 1024,
        "budget_policy": "chars-upper-v1",
        "source_manifest_sha256": sha(EVIDENCE / "source-files.json"),
        "id_audit_sha256": sha(EVIDENCE / "id-audit.json"),
        "revisions": [
            "440826ddcca8e6a8d8999bd4c7711a6f98d270fc",
            "42b5d59239213add763bf24c785ce5f393819347",
        ],
    }


def sources():
    audit = json.loads((EVIDENCE / "id-audit.json").read_text())
    pointers = {}
    for row in audit["raw_only_source_rows"]:
        pointers.setdefault(row["path"], {})[row["row_zero_based"]] = row["source_id"]
    selected = []
    for source in json.loads((EVIDENCE / "source-files.json").read_text()):
        rows = pointers.get(source["path"], {})
        if source["dataset"] == "raw" and not rows:
            continue
        selected.append(
            dict(
                source,
                key=Path(source["path"]).stem,
                selection=rows,
                selected_rows=len(rows) if rows else source["rows"],
            )
        )
    if sum(s["selected_rows"] for s in selected) != audit["distinct_union"]:
        raise ValueError("source manifest and audited union disagree")
    return selected


def wave(items, index):
    if index < 0 or index * 200 >= len(items):
        raise ValueError("wave outside census")
    return items[index * 200 : (index + 1) * 200]


def windows(text, size=1800, overlap=160):
    if not isinstance(text, str) or (text and not text.strip()) or "\x00" in text:
        raise ValueError("empty/invalid PostgreSQL text")
    if size < 4 or not 0 <= overlap <= size - 4:
        raise ValueError("invalid byte window")
    data = text.encode("utf-8")
    start = 0
    while start < len(data):
        end = min(start + size, len(data))
        while end < len(data) and data[end] & 0xC0 == 0x80:
            end -= 1
        yield start, end, data[start:end].decode("utf-8")
        if end == len(data):
            break
        start = max(start + 1, end - overlap)
        while data[start] & 0xC0 == 0x80:
            start += 1


def totals(items):
    return {key: sum(item[key] for item in items) for key in COUNTERS}


def profile_windows(text, cfg):
    if cfg.get("provider") == "vertex":
        yield from windows(text, cfg["window_bytes"], cfg["overlap_bytes"])
    elif cfg.get("provider") == "onnxruntime":
        from .cpu_e5 import token_windows

        yield from token_windows(text, cfg)
    else:
        raise ValueError("unsupported embedding provider for corpus windows")


def asset(tag, path):
    n = path.stat().st_size
    if not 0 < n < MAX_ASSET:
        raise ValueError(f"asset size outside permitted range: {path.name}")
    return {"tag": tag, "name": path.name, "sha256": sha(path), "bytes": n}


def release_tag(kind, cfg, suffix=None):
    return "-".join(filter(None, ("corpus-v1", digest(cfg), kind, suffix)))
