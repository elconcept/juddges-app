"""CPU Map with ordered, durable checkpoints and no paid request ledger."""

import json
import os
import shutil
import time

import pyarrow as pa
import pyarrow.parquet as pq

from .core import COUNTERS, asset, canonical, digest, release_tag, totals
from .mapping import (
    CHUNK_SCHEMA,
    checkpoint_groups,
    checkpoint_identity,
    input_rows,
    throughput,
    validate_checkpoint,
    validate_unit,
)
from .prepare import count
from .release import json_file, read_json, safe, verify


def _validate_cpu_checkpoint(table, group, unit, offset, name):
    stats = validate_checkpoint(table, group, unit, offset, name)
    if (
        stats["requests"] != len(group)
        or stats["retries"] != 0
        or any(n > 512 for n in table.column("token_count").to_pylist())
    ):
        raise ValueError("invalid CPU checkpoint calibration or token count")
    return stats


def _save_checkpoint(handoff, table, tag, name, unit):
    handoff.mkdir(parents=True, exist_ok=True)
    checkpoint = handoff / safe(name)
    temp = handoff / ".writing"
    pq.write_table(table, temp, compression="zstd", row_group_size=256)
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    temp.replace(checkpoint)
    receipt = {
        "version": 1,
        "execution": "cpu-local",
        "input_unit_hash": digest(unit),
        "config_hash": unit["config_hash"],
        "payload": asset(tag, checkpoint),
    }
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(canonical(receipt) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(handoff / "pending.json")
    if hasattr(os, "O_DIRECTORY"):
        descriptor = os.open(handoff, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return checkpoint


def _finish_upload(store, tag, checkpoint, out, handoff):
    store.put(tag, checkpoint)
    (handoff / "pending.json").unlink()
    shutil.move(checkpoint, out / checkpoint.name)


def _restore_checkpoint(store, cfg, unit, source, out, handoff, tag):
    receipt = json.loads((handoff / "pending.json").read_text())
    payload = receipt.get("payload", {})
    name = safe(payload.get("name", ""))
    path = handoff / name
    if receipt != {
        "version": 1,
        "execution": "cpu-local",
        "input_unit_hash": digest(unit),
        "config_hash": digest(cfg),
        "payload": asset(tag, path),
    }:
        raise ValueError("CPU handoff identity or checksum mismatch")
    inventory = dict(store.assets(tag))
    if name in inventory and inventory[name] != payload:
        raise ValueError("CPU handoff conflicts with published checkpoint")
    inventory[name] = payload
    for offset, group, key in checkpoint_groups(
        input_rows(source, cfg), cfg["checkpoint_chunks"], inventory, None
    ):
        if key == name:
            _validate_cpu_checkpoint(pq.read_table(path), group, unit, offset, name)
            _finish_upload(store, tag, path, out, handoff)
            return
    raise ValueError("CPU handoff range outside prepared input")


def partial_receipt(unit, completed=0, *, requires_handoff=False):
    return {
        "status": "partial",
        "unit_id": unit["unit_id"],
        "input_unit_hash": digest(unit),
        "completed_chunks": completed,
        "total_chunks": unit["chunks"],
        "requires_handoff": requires_handoff,
    }


def map_cpu_unit(store, cfg, unit, out, pool, *, handoff, admit_until=None):
    if (
        cfg.get("provider") != "onnxruntime"
        or cfg.get("model") != "intfloat/multilingual-e5-base"
        or unit["config_hash"] != digest(cfg)
    ):
        raise ValueError("incompatible CPU input unit/profile")
    out.mkdir(parents=True, exist_ok=True)
    tag = release_tag("map", cfg, unit["unit_id"])
    store.require_clean(tag)
    documents = unit["assets"]["documents"]
    if not store.sealed(documents["tag"]):
        raise ValueError("prepare release must be immutable")
    verify(store, documents)
    if "manifest.json" in store.assets(tag):
        completed = read_json(store, tag, "manifest.json", out)
        validate_unit(unit, completed)
        if completed.get("config") != cfg:
            raise ValueError("completed CPU profile differs from input")
        verify(store, completed["assets"]["chunks"])
        store.seal(tag)
        return completed

    source = store.get(documents, out)
    started = time.monotonic()
    metrics = [
        count(text, cfg)
        for batch in pq.ParquetFile(source).iter_batches(columns=["full_text"], batch_size=32)
        for text in batch.column(0).to_pylist()
    ]
    if totals(metrics) != {key: unit[key] for key in COUNTERS}:
        raise ValueError("prepared data and CPU census disagree")
    if (handoff / "pending.json").exists():
        _restore_checkpoint(store, cfg, unit, source, out, handoff, tag)
    width = cfg["checkpoint_chunks"]
    inventory = store.assets(tag)
    for offset, group, name in checkpoint_groups(input_rows(source, cfg), width, inventory, None):
        if name in inventory:
            continue
        if admit_until is not None and time.monotonic() >= admit_until:
            return partial_receipt(unit, offset)
        if pool is None:
            raise ValueError("CPU encoder is required for unfinished chunks")
        checkpoint_started = time.monotonic()
        encoded = []
        for response in pool.encode_passages(
            [row["chunk_text"] for row in group], admit_until=admit_until
        ):
            if len(encoded) >= len(group):
                raise ValueError("CPU encoder returned too many vectors")
            encoded.append(response)
        if not encoded:
            return partial_receipt(unit, offset)
        rows = [
            dict(row, embedding=blob, token_count=tokens)
            for row, (blob, tokens) in zip(group, encoded)
        ]
        short = len(rows) < len(group)
        key = f"part-{offset}-{offset + len(rows)}.parquet" if short else name
        stats = {
            "requests": len(rows),
            "retries": 0,
            "seconds": time.monotonic() - checkpoint_started,
        }
        table = pa.Table.from_pylist(rows, schema=CHUNK_SCHEMA).replace_schema_metadata({
            "identity": canonical(checkpoint_identity(unit, offset, key)),
            "calibration": canonical(stats),
        })
        _validate_cpu_checkpoint(table, group[:len(rows)], unit, offset, key)
        checkpoint = _save_checkpoint(handoff, table, tag, key, unit)
        _finish_upload(store, tag, checkpoint, out, handoff)
        if short:
            return partial_receipt(unit, offset + len(rows))

    final_path = out / f"{unit['unit_id']}.chunks.parquet"
    inventory = store.assets(tag)
    requests = tokens = 0
    prediction_seconds = 0.0
    with pq.ParquetWriter(final_path, CHUNK_SCHEMA, compression="zstd") as writer:
        for offset, group, name in checkpoint_groups(input_rows(source, cfg), width, inventory, None):
            if name not in inventory:
                raise ValueError(f"missing CPU checkpoint for final assembly: {name}")
            table = pq.read_table(store.get(inventory[name], out))
            stats = _validate_cpu_checkpoint(table, group, unit, offset, name)
            requests += stats["requests"]
            prediction_seconds += stats["seconds"]
            tokens += sum(table.column("token_count").to_pylist())
            writer.write_table(table.replace_schema_metadata(None), row_group_size=256)
    chunks = store.put(tag, final_path)
    completed = dict(
        unit,
        assets={"documents": documents, "chunks": chunks},
        input_unit_hash=digest(unit),
        config=cfg,
        schema_version=1,
        token_count=tokens,
        calibration=dict(
            throughput(unit["documents"], unit["chunks"], tokens, requests, 0, prediction_seconds),
            execution="cpu-local",
            request_definition="one local batch-1 inference; no external embedding API",
        ),
        elapsed_seconds=round(time.monotonic() - started, 3),
    )
    store.put(tag, json_file(out, "manifest.json", completed))
    store.seal(tag)
    return completed
