"""Resumable bounded Vertex Map. Every outgoing prediction consumes a durable claim."""

import asyncio
import itertools
import json
import math
import os
import re
import shutil
import struct
import time
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

from .budget import allowance
from .core import COUNTERS, asset, canonical, digest, release_tag, sha, totals, windows
from .prepare import count
from .release import json_file, read_json, safe, verify
from .vertex import PredictionPaused, batch_size

CHUNK_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("document_id", pa.string()),
        ("chunk_index", pa.int32()),
        ("chunk_text", pa.string()),
        ("byte_start", pa.int64()),
        ("byte_end", pa.int64()),
        ("language", pa.string()),
        ("token_count", pa.int32()),
        ("embedding", pa.binary(1536)),
    ]
)


def claim_history(store, tag, out):
    claims = {}
    for name in store.assets(tag):
        original = name.removeprefix("reconciled-")
        if not original.startswith("claim-"):
            continue
        if original in claims:
            raise ValueError("conflicting reconciled and original claim")
        claims[original] = name
    sequence = sorted(claims)
    if any(name != f"claim-{i:04d}.json" for i, name in enumerate(sequence)):
        raise ValueError("invalid reservation sequence")
    total = read_json(store, tag, claims[sequence[-1]], out)["total"] if sequence else 0
    if type(total) is not int or total < 0:
        raise ValueError("invalid previous reservation")
    return len(sequence), total


def reserve(store, tag, out, segment, amount, limit, **binding):
    store.require_clean(tag)
    slot, used = claim_history(store, tag, out)
    if not isinstance(used, int) or used < 0 or amount < 1 or used + amount > limit:
        raise ValueError(
            "durable unit budget exhausted; reconcile ambiguous charges before proceeding"
        )
    # All contenders for the next slot use the same filename, even if they
    # request different amounts. GitHub refuses a concurrent duplicate upload.
    name = f"claim-{slot:04d}.json"
    return store.put(
        tag,
        json_file(
            out,
            name,
            {
                "characters": amount,
                "segment": segment,
                "total": used + amount,
                **binding,
            },
        ),
        exclusive=True,
    )


def throughput(documents, chunks, tokens, requests, retries, seconds):
    return {
        "documents_per_second": documents / seconds if seconds else 0,
        "chunks_per_second": chunks / seconds if seconds else 0,
        "rpm": 60 * requests / seconds if seconds else 0,
        "tpm": 60 * tokens / seconds if seconds else 0,
        "requests": requests,
        "retries": retries,
        "prediction_seconds": seconds,
    }


def input_rows(path, cfg):
    from .core import profile_windows

    for batch in pq.ParquetFile(path).iter_batches(
        columns=["id", "full_text"], batch_size=32
    ):
        for row in batch.to_pylist():
            doc_id = uuid.UUID(row["id"])
            for i, (start, end, text) in enumerate(
                profile_windows(row["full_text"], cfg)
            ):
                yield {
                    "id": str(
                        uuid.uuid5(doc_id, f"{cfg['chunker']}:{i}:{start}:{end}")
                    ),
                    "document_id": str(doc_id),
                    "chunk_index": i,
                    "byte_start": start,
                    "byte_end": end,
                    "chunk_text": text,
                    "language": "pl",
                }


def validate_unit(unit, completed):
    expected = dict(
        unit, assets=dict(unit["assets"], chunks=completed["assets"]["chunks"])
    )
    if completed.get("input_unit_hash") != digest(unit) or any(
        completed.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("completed unit differs from immutable census")


def checkpoint_groups(rows, width, inventory, slice_chunks):
    # Positions are absolute within the prepared unit. Any old full checkpoint
    # or previously published subrange can be reused under a different time cap.
    children = {}
    for name in inventory:
        if name.startswith("part-"):
            match = re.fullmatch(r"part-(\d+)-(\d+)\.parquet", name)
            if not match:
                raise ValueError("invalid checkpoint range")
            start, end = map(int, match.groups())
            children.setdefault(start // width, []).append((start, end, name))
    for seq, batch in enumerate(itertools.batched(rows, width)):
        start = seq * width
        end = start + len(batch)
        ranges = sorted(children.pop(seq, []))
        whole = f"checkpoint-{seq:04d}.parquet"
        if whole in inventory:
            if ranges:
                raise ValueError("conflicting whole and partial checkpoints")
            yield start, batch, whole
            continue
        cursor = start
        for left, right, name in [*ranges, (end, end, None)]:
            if not cursor <= left <= right <= end or (name and left == right):
                raise ValueError("overlapping or invalid checkpoint range")
            while cursor < left:
                stop = min(left, cursor + (slice_chunks or width))
                key = (
                    whole
                    if cursor == start and stop == end
                    else f"part-{cursor}-{stop}.parquet"
                )
                yield cursor, batch[cursor - start : stop - start], key
                cursor = stop
            if name:
                yield left, batch[left - start : right - start], name
                cursor = right
    if children:
        raise ValueError("checkpoint beyond input")


def validate_rows(table, group, unit, offset, name):
    if table.schema.remove_metadata() != CHUNK_SCHEMA or table.num_rows != len(group):
        raise ValueError("checkpoint schema or row count mismatch")
    metadata = table.schema.metadata or {}
    identity = json.loads(metadata.get(b"identity", b"null"))
    if identity != checkpoint_identity(unit, offset, name):
        raise ValueError("checkpoint input/config/source identity mismatch")
    for row, expected in zip(table.to_pylist(), group, strict=True):
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError("checkpoint row identity/order mismatch")
        blob, tokens = row["embedding"], row["token_count"]
        if (
            not isinstance(blob, bytes)
            or len(blob) != 1536
            or not 0.998 <= math.hypot(*struct.unpack("<768e", blob)) <= 1.002
            or type(tokens) is not int
            or not 1 <= tokens <= 2048
        ):
            raise ValueError("invalid checkpoint FP16 vector or token count")


def validate_checkpoint(table, group, unit, offset, name):
    validate_rows(table, group, unit, offset, name)
    stats = json.loads(table.schema.metadata[b"calibration"])
    if (
        type(stats["requests"]) is not int
        or stats["requests"] < 1
        or type(stats["retries"]) is not int
        or not 0 <= stats["retries"] < stats["requests"]
        or not math.isfinite(stats["seconds"])
        or stats["seconds"] <= 0
    ):
        raise ValueError("invalid checkpoint calibration")
    return stats


def checkpoint_identity(unit, offset, name):
    return {
        "version": 1,
        "input_unit_hash": digest(unit),
        "config_hash": unit["config_hash"],
        "documents_sha256": unit["assets"]["documents"]["sha256"],
        "offset": offset,
        "name": name,
    }


def save_handoff(directory, table, tag, name, claim, *, resume=None):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / safe(name)
    temp = directory / ".writing"
    pq.write_table(table, temp, compression="zstd", row_group_size=256)
    # Publish the manifest last. A failed upload leaves both files for Actions.
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    temp.replace(checkpoint)
    with temp.open("w") as stream:
        receipt = {"payload": asset(tag, checkpoint), "claim": claim}
        if resume is not None:
            receipt["resume"] = resume
        stream.write(canonical(receipt) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(directory / "pending.json")
    if hasattr(os, "O_DIRECTORY"):
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    return checkpoint


def restore_handoff(store, cfg, unit, path, out, handoff, tag):
    receipt = json.loads((handoff / "pending.json").read_text())
    claim, descriptor = receipt["claim"], receipt["payload"]
    name = safe(descriptor["name"])
    payload = handoff / name
    if (
        descriptor != asset(tag, payload)
        or claim["tag"] != tag
        or not re.fullmatch(r"claim-\d{4}\.json", claim["name"])
    ):
        raise ValueError("handoff payload or claim checksum mismatch")
    verify(store, claim)
    reservation = read_json(store, tag, claim["name"], out)
    if reservation.get("checkpoint") != name or reservation.get(
        "input_unit_hash"
    ) != digest(unit):
        raise ValueError("handoff and server reservation differ")
    inventory = {**store.assets(tag), name: descriptor}
    for offset, group, key in checkpoint_groups(
        input_rows(path, cfg), cfg["checkpoint_chunks"], inventory, None
    ):
        if key == name:
            primary = sum(len(row["chunk_text"]) for row in group)
            if (
                reservation["segment"] != offset
                or reservation["characters"] != primary + (primary + 19) // 20
            ):
                raise ValueError("handoff range or reservation amount mismatch")
            validate_checkpoint(pq.read_table(payload), group, unit, offset, name)
            store.put(tag, payload)
            (handoff / "pending.json").unlink()
            shutil.move(payload, out / name)
            return
    raise ValueError("handoff range outside prepared input")


def resume_group(store, tag, unit, group, offset, name, out, handoff, receipt, batches):
    """Consume one trusted, quiescent snapshot before any more paid requests."""
    claim = receipt["claim"]
    if claim.get("tag") != tag or not re.fullmatch(
        r"claim-[0-9]{4}\.json", claim["name"]
    ):
        raise ValueError("invalid partial checkpoint reservation")
    verify(store, claim)
    reservation = read_json(store, tag, claim["name"], out)
    primary = sum(len(row["chunk_text"]) for row in group)
    if (
        reservation.get("checkpoint") != name
        or reservation.get("segment") != offset
        or reservation.get("input_unit_hash") != digest(unit)
        or reservation.get("characters") != primary + (primary + 19) // 20
    ):
        raise ValueError("partial checkpoint and original reservation differ")
    payload = handoff / "inflight.parquet"
    if receipt["payload"] != asset(tag, payload):
        raise ValueError("partial checkpoint bytes differ from handoff")
    table = pq.read_table(payload)
    progress = json.loads(table.schema.metadata[b"progress"])
    sent, waits, done = (progress[k] for k in ("sent", "not_before", "done"))
    if (
        not all(
            isinstance(a, list) and len(a) == len(batches) for a in (sent, waits, done)
        )
        or any(type(n) is not int or not 0 <= n <= 3 for n in sent)
        or any(
            type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in waits
        )
        or any(
            type(completed) is not bool
            or (completed and not n)
            or (not completed and n == 3)
            for completed, n in zip(done, sent, strict=True)
        )
        or not math.isfinite(progress["seconds"])
        or progress["seconds"] < 0
    ):
        raise ValueError("invalid partial checkpoint request accounting")
    spent_retries = sum(
        max(0, n - 1) * sum(len(row["chunk_text"]) for row in batch)
        for n, batch in zip(sent, batches, strict=True)
    )
    if spent_retries > (primary + 19) // 20:
        raise ValueError("partial checkpoint retry allowance exceeded")
    completed_rows = [
        row
        for batch, completed in zip(batches, done, strict=True)
        if completed
        for row in batch
    ]
    validate_rows(table, completed_rows, unit, offset, name)
    for expected, saved in zip(completed_rows, table.to_pylist(), strict=True):
        expected.update(embedding=saved["embedding"], token_count=saved["token_count"])
    generation = progress["generation"]
    prefix = "continue-" + claim["name"][6:-5] + "-"
    markers = sorted(k for k in store.assets(tag) if k.startswith(prefix))
    if (
        type(generation) is not int
        or generation != len(markers)
        or markers != [f"{prefix}{n:04d}.json" for n in range(1, generation + 1)]
    ):
        raise ValueError("handoff generation already consumed or inconsistent")
    parent = store.assets(tag)[markers[-1]] if markers else claim
    if progress["parent"] != parent:
        raise ValueError("partial checkpoint parent generation mismatch")
    if markers:
        previous = read_json(store, tag, parent["name"], out)
        if previous["claim"] != claim or previous["generation"] != generation:
            raise ValueError("continuation marker belongs to another reservation")
    # The slot is exclusive, including in the event of simultaneous CLI restores.
    # An ambiguous acceptance is never replayed. A hard loss requires reconciliation.
    next_generation = generation + 1
    marker = {
        "claim": claim,
        "previous": parent,
        "generation": next_generation,
        "receipt_sha256": sha(handoff / "pending.json"),
        "payload_sha256": receipt["payload"]["sha256"],
    }
    next_parent = store.put(
        tag,
        json_file(out, f"{prefix}{next_generation:04d}.json", marker),
        exclusive=True,
    )
    (handoff / "pending.json").unlink()
    progress.update(parent=next_parent, generation=next_generation)
    return progress


async def predict_group(predict, batches, progress, extra):
    sent, waits, done = (progress[k] for k in ("sent", "not_before", "done"))
    chars = [sum(len(row["chunk_text"]) for row in batch) for batch in batches]
    remaining = extra - sum(max(0, n - 1) * c for n, c in zip(sent, chars, strict=True))
    if remaining < 0:
        raise ValueError("partial checkpoint retry allowance exceeded")

    async def run_batch(i):
        nonlocal remaining
        initial = sent[i]

        def allow_retry(characters):
            nonlocal remaining
            if characters != chars[i] or characters > remaining:
                raise ValueError("checkpoint retry allowance exhausted")
            remaining -= characters
            sent[i] = max(sent[i], 1) + 1

        texts = [r["chunk_text"] for r in batches[i]]
        try:
            if initial or waits[i]:
                response = await predict(
                    texts, allow_retry, prior_attempts=initial, not_before=waits[i]
                )
            else:
                response = await predict(texts, allow_retry)
        except PredictionPaused as ex:
            # ex.sent includes any ambiguous transport attempts. Resumption must
            # debit every subsequent attempt as a retry, even in a fresh process.
            sent[i], waits[i] = ex.sent, ex.not_before
            return False
        for row, (embedding, tokens) in zip(batches[i], response, strict=True):
            row.update(embedding=embedding, token_count=tokens)
        done[i], sent[i], waits[i] = True, max(1, sent[i]), 0
        return True

    pending = (i for i, completed in enumerate(done) if not completed)
    started = time.monotonic()
    for partition in itertools.batched(pending, 8):
        # Drain every in-flight request before publishing a snapshot. A sibling
        # may finish successfully after another has declined admission.
        results = await asyncio.gather(
            *(run_batch(i) for i in partition), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        if not all(results):
            break
    progress["seconds"] += time.monotonic() - started
    return all(done)


async def map_unit(
    store, cfg, unit, out, predict, *, slice_chunks=None, handoff=None, admit_until=None
):
    if unit["config_hash"] != digest(cfg):
        raise ValueError("incompatible input unit")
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
        verify(store, completed["assets"]["chunks"])
        store.seal(tag)
        return completed
    path = store.get(documents, out)
    start_time = time.monotonic()
    final_path = out / f"{unit['unit_id']}.chunks.parquet"
    # Recount all manifest metrics from the verified Prepare bytes before reserving.
    metrics = [
        count(text, cfg)
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["full_text"], batch_size=32
        )
        for text in batch.column(0).to_pylist()
    ]
    if totals(metrics) != {key: unit[key] for key in COUNTERS}:
        raise ValueError("prepared data and census disagree")
    cap = allowance(unit["input_characters"])
    requests = retries = tokens = 0
    prediction_seconds = 0.0
    rows = input_rows(path, cfg)
    n = batch_size(cfg)
    width = cfg["checkpoint_chunks"]
    generated = 0
    handoff = handoff if handoff is not None else out / "handoff"
    partial = None
    if (handoff / "pending.json").exists():
        receipt = json.loads((handoff / "pending.json").read_text())
        if "resume" in receipt:
            partial = receipt
        else:
            restore_handoff(store, cfg, unit, path, out, handoff, tag)
    inventory = store.assets(tag)
    # An unanswered reservation may already have incurred costs. Never predict
    # again merely because the operator omitted an artifact on a fresh runner.
    claims = sorted(key for key in inventory if re.fullmatch(r"claim-\d{4}\.json", key))
    last_offset = -1
    if claims:
        last = read_json(store, tag, claims[-1], out)
        last_offset = last["segment"] if last.get("checkpoint") else -1
        if (
            partial
            and partial["resume"] not in inventory
            and (
                partial["resume"] != last.get("checkpoint")
                or partial["claim"] != inventory[claims[-1]]
            )
        ):
            raise ValueError("partial handoff differs from outstanding latest claim")
        if (
            last.get("checkpoint")
            and last["checkpoint"] not in inventory
            and not partial
        ):
            raise ValueError(
                "outstanding paid reservation: recover its exact checkpoint handoff"
            )
    # Completed checkpoints already have server-verified SHA-256 descriptors.
    # An intermediate slice needs only their coverage to find its next work.
    ranges = dict(inventory)
    if partial:
        ranges[safe(partial["resume"])] = partial["payload"]
    for offset, group, name in checkpoint_groups(rows, width, ranges, slice_chunks):
        if name in inventory:
            continue
        continuing = partial and name == partial["resume"]
        if offset <= last_offset and not continuing:
            raise ValueError(
                "previously claimed range missing: recover its checkpoint handoff"
            )
        if (admit_until is not None and time.monotonic() >= admit_until) or (
            generated and slice_chunks and generated + len(group) > slice_chunks
        ):
            return {
                "status": "partial",
                "unit_id": unit["unit_id"],
                "input_unit_hash": digest(unit),
                "completed_chunks": offset,
                "total_chunks": unit["chunks"],
                "requires_handoff": bool(continuing),
            }
        generated += len(group)
        primary = sum(len(r["chunk_text"]) for r in group)
        # Reserve the original input and a bounded retry allowance before Vertex.
        extra = (primary + 19) // 20
        batches = list(itertools.batched(group, n))
        if continuing:
            claim = partial["claim"]
            progress = resume_group(
                store, tag, unit, group, offset, name, out, handoff, partial, batches
            )
            partial = None
        else:
            claim = reserve(
                store,
                tag,
                out,
                offset,
                primary + extra,
                cap,
                checkpoint=name,
                input_unit_hash=digest(unit),
            )
            progress = {
                "parent": claim,
                "generation": 0,
                "sent": [0] * len(batches),
                "not_before": [0] * len(batches),
                "done": [False] * len(batches),
                "seconds": 0.0,
            }
        if not await predict_group(predict, batches, progress, extra):
            finished = [
                row
                for batch, done in zip(batches, progress["done"], strict=True)
                if done
                for row in batch
            ]
            table = pa.Table.from_pylist(
                finished, schema=CHUNK_SCHEMA
            ).replace_schema_metadata(
                {
                    "identity": canonical(checkpoint_identity(unit, offset, name)),
                    "progress": canonical(progress),
                }
            )
            save_handoff(handoff, table, tag, "inflight.parquet", claim, resume=name)
            return {
                "status": "partial",
                "unit_id": unit["unit_id"],
                "input_unit_hash": digest(unit),
                "completed_chunks": offset + len(finished),
                "total_chunks": unit["chunks"],
                "requires_handoff": True,
            }
        table = pa.Table.from_pylist(group, schema=CHUNK_SCHEMA)
        stats = {
            "requests": sum(progress["sent"]),
            "retries": sum(n - 1 for n in progress["sent"]),
            "seconds": progress["seconds"],
        }
        table = table.replace_schema_metadata(
            {
                "identity": canonical(checkpoint_identity(unit, offset, name)),
                "calibration": json.dumps(stats),
            }
        )
        checkpoint = save_handoff(handoff, table, tag, name, claim)
        store.put(tag, checkpoint)
        (handoff / "pending.json").unlink()
        (handoff / "inflight.parquet").unlink(missing_ok=True)
        shutil.move(checkpoint, out / name)

    # Recheck every payload, including the last upload, before publishing the
    # assembled unit. A failed verification leaves the original claims intact.
    inventory = store.assets(tag)
    with pq.ParquetWriter(final_path, CHUNK_SCHEMA, compression="zstd") as writer:
        for offset, group, name in checkpoint_groups(
            input_rows(path, cfg), width, inventory, slice_chunks
        ):
            if name not in inventory:
                raise ValueError(f"missing checkpoint for final assembly: {name}")
            table = pq.read_table(store.get(inventory[name], out))
            stats = validate_checkpoint(table, group, unit, offset, name)
            requests += stats["requests"]
            retries += stats["retries"]
            prediction_seconds += stats["seconds"]
            writer.write_table(table.replace_schema_metadata(None), row_group_size=256)
            tokens += sum(table.column("token_count").to_pylist())
    chunks = store.put(tag, final_path)
    completed = dict(
        unit,
        assets={"documents": documents, "chunks": chunks},
        input_unit_hash=digest(unit),
        config=cfg,
        schema_version=1,
        token_count=tokens,
        calibration=throughput(
            unit["documents"],
            unit["chunks"],
            tokens,
            requests,
            retries,
            prediction_seconds,
        ),
        elapsed_seconds=round(time.monotonic() - start_time, 3),
    )
    store.put(tag, json_file(out, "manifest.json", completed))
    store.seal(tag)
    return completed
