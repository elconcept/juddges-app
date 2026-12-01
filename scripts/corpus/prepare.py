"""Scan each pinned file once, including exact positional selection for the raw supplement."""

import datetime as dt
import json
import re
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .core import (
    COUNTERS,
    NAMESPACE,
    asset,
    canonical,
    digest,
    release_tag,
    sha,
    totals,
    windows,
)

TEXT_COLUMNS = (
    "id",
    "source_id",
    "source_dataset",
    "source_config",
    "source_split",
    "source_revision",
    "source_path",
    "case_number",
    "jurisdiction",
    "court_name",
    "court_level",
    "decision_date",
    "publication_date",
    "title",
    "summary",
    "full_text",
    "metadata",
)
DOC_SCHEMA = pa.schema(
    [(name, pa.string()) for name in TEXT_COLUMNS] + [("source_row", pa.int64())]
)
SPACE = re.compile(r"\s+")


def iso_date(value):
    if value is None or value == "":
        return None
    try:
        return dt.date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        # Exact source value remains in metadata, including non-ISO historical dates.
        return None


def contains_nul(value):
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, dict):
        return any(contains_nul(k) or contains_nul(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_nul(item) for item in value)
    return False


def document(row, source, ordinal):
    raw = source["dataset"] == "raw"
    sid = row.get("_id" if raw else "judgment_id")
    if not isinstance(sid, str) or not sid.strip() or "\x00" in sid:
        raise ValueError("empty/invalid source identifier")
    pointer = source["selection"].get(ordinal)
    if pointer is not None and pointer != sid:
        raise ValueError(f"raw ID mismatch at {ordinal}")
    meta = row.copy()
    text = meta.pop("text" if raw else "full_text")
    if contains_nul(meta):
        raise ValueError("source metadata contains NUL")
    # Arrow timestamps are UTC; preserve the full original timestamp in JSON.
    meta = json.dumps(
        meta,
        default=lambda x: x.isoformat(),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    fields = [source["dataset_id"], source["config"], source["split"], sid]
    return {
        "id": str(uuid.uuid5(NAMESPACE, canonical(fields))),
        "source_id": sid,
        "source_dataset": source["dataset_id"],
        "source_config": source["config"],
        "source_split": source["split"],
        "source_revision": source["revision"],
        "source_path": source["path"],
        "source_row": ordinal,
        "case_number": row.get("signature" if raw else "docket_number") or sid,
        "jurisdiction": "PL",
        "court_name": row.get("court_name"),
        "court_level": row.get("court_type"),
        "decision_date": iso_date(row.get("date" if raw else "judgment_date")),
        "publication_date": iso_date(
            row.get("publicationDate" if raw else "publication_date")
        ),
        "title": row.get("title"),
        "summary": row.get("excerpt"),
        "full_text": text,
        "metadata": meta,
    }


def count(text, cfg):
    result = dict.fromkeys(COUNTERS, 0)
    for start, end, content in windows(text, cfg["window_bytes"], cfg["overlap_bytes"]):
        result["chunks"] += 1
        result["input_characters"] += len(content)
        result["input_bytes"] += end - start
        result["nonspace_characters"] += len(SPACE.sub("", content))
        result["text_bytes"] = end
    result.update(documents=1, metadata_only_documents=int(text == ""), text_characters=len(text))
    return result


def prepare(path, source, cfg, out):
    path, out = Path(path), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if path.stat().st_size != source["size"] or sha(path) != source["lfs_sha256"]:
        raise ValueError(f"source checksum/size mismatch: {source['path']}")
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != source["rows"]:
        raise ValueError("source footer row count mismatch")
    tag = release_tag("prepare", cfg, source["key"])
    config_hash = digest(cfg)
    units, docs, counts, seen = [], [], [], set()
    byte_size = chunks = ordinal = 0

    def flush():
        uid = f"{source['key']}-{len(units):04d}"
        dest = out / f"{uid}.documents.parquet"
        pq.write_table(
            pa.Table.from_pylist(docs, schema=DOC_SCHEMA),
            dest,
            compression="zstd",
            row_group_size=32,
        )
        units.append(
            dict(
                unit_id=uid,
                config_hash=config_hash,
                **totals(counts),
                assets={"documents": asset(tag, dest)},
            )
        )
        docs.clear()
        counts.clear()

    for batch in parquet.iter_batches(batch_size=32):
        first = ordinal
        ordinal += batch.num_rows
        if source["selection"]:
            indices = [i for i in sorted(source["selection"]) if first <= i < ordinal]
            selected = ((i, batch.slice(i - first, 1).to_pylist()[0]) for i in indices)
        else:
            selected = enumerate(batch.to_pylist(), start=first)
        for i, row in selected:
            try:
                doc = document(row, source, i)
                metric = count(doc["full_text"], cfg)
                if doc["source_id"] in seen:
                    raise ValueError("duplicate source identifier")
                seen.add(doc["source_id"])
            except (TypeError, KeyError, ValueError) as ex:
                raise ValueError(f"{source['path']} row {i}: {ex}") from ex
            size = metric["input_bytes"] + len(doc["metadata"].encode())
            if size > cfg["max_input_bytes"] or metric["chunks"] > cfg["max_chunks"]:
                raise ValueError(f"{source['path']} row {i} exceeds unit limit")
            if docs and (
                len(docs) >= cfg["max_documents"]
                or byte_size + size > cfg["max_input_bytes"]
                or chunks + metric["chunks"] > cfg["max_chunks"]
            ):
                flush()
                byte_size = chunks = 0
            docs.append(doc)
            counts.append(metric)
            byte_size += size
            chunks += metric["chunks"]
    if docs:
        flush()
    summary = totals(units)
    if ordinal != source["rows"] or summary["documents"] != source["selected_rows"]:
        raise ValueError("incomplete source selection")
    return {
        "schema_version": 1,
        "config_hash": config_hash,
        "source": source["key"],
        "revision": source["revision"],
        "source_sha256": source["lfs_sha256"],
        "totals": summary,
        "units": units,
    }
