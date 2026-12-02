"""One-writer, bounded, resumable binary COPY from immutable corpus Releases.

Run with libpq PG* environment variables; credentials never appear in argv.
Autovacuum changes live only inside the transaction that restores them, so a
disconnect cannot leave disabled autovacuum behind. Index DDL is checkpointed
in the private run ledger and restored by ``scripts.corpus.finalize``.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
import re
import signal
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
import psycopg
import pyarrow.parquet as pq
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .core import (
    COUNTERS,
    MAX_ASSET,
    NAMESPACE,
    canonical,
    configuration,
    digest,
    profile_windows,
    release_tag,
    sha,
    totals,
)
from .mapping import CHUNK_SCHEMA
from .prepare import DOC_SCHEMA, contains_nul, count
from .release import GitHubStore, LocalStore, safe, verify

LOCK_ID = 0x4A554444474553
TABLES = ("judgments", "document_chunks")
SHA256 = re.compile(r"[0-9a-f]{64}")
DOC_COLUMNS = (
    "id",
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
    "source_dataset",
    "source_id",
    "embedding",
)
DOC_TYPES = (
    "uuid",
    "text",
    "text",
    "text",
    "text",
    "date",
    "date",
    "text",
    "text",
    "text",
    "jsonb",
    "text",
    "text",
    "halfvec",
)
CHUNK_COLUMNS = (
    "id",
    "document_id",
    "chunk_index",
    "chunk_text",
    "language",
    "token_count",
    "byte_start",
    "byte_end",
    "embedding",
)
CHUNK_TYPES = (
    "uuid",
    "uuid",
    "int4",
    "text",
    "text",
    "int4",
    "int8",
    "int8",
    "halfvec",
)


class CorpusBusy(RuntimeError):
    """Another reader, loader or detached finalizer holds the corpus lock."""


@dataclass(frozen=True)
class Catalog:
    data: dict
    sha256: str
    tag: str


def _integer(value, minimum=0, maximum=2**63 - 1):
    return type(value) is int and minimum <= value <= maximum


def request_timeout(deadline, maximum=60):
    if deadline is None:
        return maximum
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(
            "request deadline checkpoint reached; resume the same catalog"
        )
    return min(maximum, remaining)


def _config(data):
    cfg = data.get("config", {})
    if not isinstance(cfg, dict) or cfg != configuration(cfg.get("model")):
        raise ValueError(
            "catalog configuration differs from supported deployment profile"
        )
    if data.get("config_hash") != digest(cfg):
        raise ValueError("catalog configuration hash mismatch")
    return cfg


def _validate_catalog(data, tag):
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("unsupported catalog schema")
    cfg = _config(data)
    if tag not in {release_tag("catalog", cfg), release_tag("pilot", cfg)}:
        raise ValueError("catalog tag differs from configuration")
    units = data.get("units")
    if not isinstance(units, list) or not units:
        raise ValueError("catalog has no units")
    seen = set()
    for unit in units:
        if not isinstance(unit, dict) or unit.get("schema_version") != 1:
            raise ValueError("unsupported unit schema")
        _config(unit)
        if unit["config"] != cfg:
            raise ValueError("mixed catalog configuration")
        uid = safe(unit["unit_id"])
        if uid in seen:
            raise ValueError("duplicate catalog unit")
        seen.add(uid)
        if not SHA256.fullmatch(unit.get("input_unit_hash", "")):
            raise ValueError("invalid input manifest checksum")
        if any(not _integer(unit.get(key)) for key in COUNTERS):
            raise ValueError("invalid catalog counts")
        if (
            not 1 <= unit["documents"] <= cfg["max_documents"]
            or not 0 <= unit["chunks"] <= cfg["max_chunks"]
        ):
            raise ValueError("catalog unit exceeds document/chunk limit")
        if (
            unit["metadata_only_documents"] > unit["documents"]
            or (unit["chunks"] == 0)
            != (unit["documents"] == unit["metadata_only_documents"])
            or not 0 <= unit["input_bytes"] <= cfg["max_input_bytes"]
            or (unit["input_bytes"] == 0) != (unit["chunks"] == 0)
            or not _integer(unit.get("token_count"))
            or (unit["token_count"] == 0) != (unit["chunks"] == 0)
        ):
            raise ValueError("catalog unit exceeds byte limit or invalid token count")
        if set(unit.get("assets", {})) != {"documents", "chunks"}:
            raise ValueError("incomplete unit assets")
        for kind, asset in unit["assets"].items():
            if set(asset) != {"tag", "name", "sha256", "bytes"}:
                raise ValueError("invalid asset descriptor")
            safe(asset["tag"])
            safe(asset["name"])
            if not SHA256.fullmatch(asset["sha256"]) or not _integer(
                asset["bytes"], 1, MAX_ASSET - 1
            ):
                raise ValueError("invalid asset checksum/size")
            if kind == "chunks" and asset["tag"] != release_tag("map", cfg, uid):
                raise ValueError("chunk asset belongs to another unit/configuration")
            if kind == "documents" and not asset["tag"].startswith(
                release_tag("prepare", cfg) + "-"
            ):
                raise ValueError("document asset belongs to another configuration")
    if any(not _integer(data.get(key)) for key in COUNTERS) or totals(units) != {
        key: data[key] for key in COUNTERS
    }:
        raise ValueError("catalog totals differ from unit counts")


def read_catalog(store, tag, expected_sha256, out):
    """Require a published immutable release and the operator's exact asset SHA."""
    safe(tag)
    if not isinstance(expected_sha256, str) or not SHA256.fullmatch(expected_sha256):
        raise ValueError("expected catalog SHA-256 is required")
    if not store.sealed(tag):
        raise ValueError("catalog release must be sealed/immutable")
    asset = store.assets(tag).get("catalog.json")
    if not asset or asset["sha256"] != expected_sha256:
        raise ValueError("catalog checksum differs from expected SHA-256")
    path = store.get(asset, Path(out))
    if sha(path) != expected_sha256:
        raise ValueError("downloaded catalog checksum mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    _validate_catalog(data, tag)
    return Catalog(data, expected_sha256, tag)


class MeiliClient:
    """Authenticated direct gateway client; no embedder or paid API is invoked."""

    def __init__(
        self,
        url,
        api_key,
        access_id,
        access_secret,
        *,
        index="judgments",
        transport=None,
        poll_interval=1,
        task_timeout=600,
    ):
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or not parsed.path.endswith("/ingest/meili/")
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError(
                "MEILI_INGEST_URL must be an HTTPS gateway ending /ingest/meili/"
            )
        if not all((api_key, access_id, access_secret)):
            raise ValueError("Meili and Cloudflare Access credentials are required")
        self._open(
            url, api_key,
            {"CF-Access-Client-Id": access_id, "CF-Access-Client-Secret": access_secret},
            index=index, transport=transport, poll_interval=poll_interval,
            task_timeout=task_timeout,
        )

    @classmethod
    def for_offsite(
        cls, url, api_key, *, index="judgments", transport=None,
        poll_interval=1, task_timeout=3600,
    ):
        """Direct loopback access on the disposable external index builder.

        This entrypoint never accepts a remote host or a gateway URL. Publish
        the builder's Meili port on loopback only; its key stays local.
        """
        parsed = urlsplit(url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "::1"}
            or parsed.port is None
            or parsed.path not in {"", "/"}
            or parsed.query or parsed.fragment or parsed.username or parsed.password
        ):
            raise ValueError("offsite Meili must use an explicit HTTP loopback port")
        if not api_key:
            raise ValueError("offsite Meili key is required")
        instance = cls.__new__(cls)
        instance._open(
            url.rstrip("/") + "/", api_key, {}, index=index,
            transport=transport, poll_interval=poll_interval,
            task_timeout=task_timeout, trust_env=False,
        )
        return instance

    def _open(
        self, url, api_key, headers, *, index, transport, poll_interval,
        task_timeout, trust_env=True,
    ):
        self.index = safe(index)
        self.poll_interval = poll_interval
        self.task_timeout = task_timeout
        self.checked = False
        self.http = httpx.Client(
            base_url=url,
            transport=transport,
            timeout=60,
            follow_redirects=False,
            trust_env=trust_env,
            headers={
                "Authorization": "Bearer " + api_key,
                **headers,
            },
        )

    @classmethod
    def from_env(cls):
        return cls(
            os.environ["MEILI_INGEST_URL"],
            os.environ["MEILI_MASTER_KEY"],
            os.environ["CF_ACCESS_CLIENT_ID"],
            os.environ["CF_ACCESS_CLIENT_SECRET"],
            index=os.getenv("MEILI_INDEX_NAME", "judgments"),
        )

    def close(self):
        self.http.close()

    def request(self, method, path, *, deadline=None, **kwargs):
        kwargs["timeout"] = request_timeout(deadline)
        response = self.http.request(method, path, **kwargs)
        if response.status_code >= 300:
            # Never include upstream HTML, request headers or credentials in logs.
            raise RuntimeError(
                f"Meili HTTP {response.status_code} during {method} {path}"
            )
        return response.json()

    def wait(self, receipt, *, deadline=None):
        task = receipt.get("taskUid")
        if not _integer(task):
            raise RuntimeError("Meili response lacks taskUid")
        deadline = min(
            deadline if deadline is not None else math.inf,
            time.monotonic() + self.task_timeout,
        )
        while time.monotonic() < deadline:
            status = self.request("GET", f"tasks/{task}", deadline=deadline)
            if status.get("status") == "succeeded":
                return task
            if status.get("status") in {"failed", "canceled"}:
                raise RuntimeError(
                    f"Meili task {task} {status['status']}; retry the same part"
                )
            if status.get("status") not in {"enqueued", "processing"}:
                raise RuntimeError(f"Meili task {task} has unknown status")
            time.sleep(min(self.poll_interval, max(0, deadline - time.monotonic())))
        raise TimeoutError(f"Meili task {task} timed out; retry the same part")

    def ensure_lexical(self, *, deadline=None):
        if self.checked:
            return
        path = f"indexes/{self.index}"
        response = self.http.get(path, timeout=request_timeout(deadline))
        if response.status_code == 404:
            self.wait(
                self.request(
                    "POST",
                    "indexes",
                    json={"uid": self.index, "primaryKey": "id"},
                    deadline=deadline,
                ),
                deadline=deadline,
            )
            self.wait(
                self.request(
                    "PATCH",
                    path + "/settings",
                    json={
                        "searchableAttributes": [
                            "case_number",
                            "title",
                            "summary",
                            "court_name",
                            "full_text",
                        ],
                        "filterableAttributes": [
                            "jurisdiction",
                            "court_level",
                            "decision_date",
                            "corpus_config_hash",
                        ],
                        "sortableAttributes": ["decision_date"],
                    },
                    deadline=deadline,
                ),
                deadline=deadline,
            )
        elif response.status_code != 200:
            raise RuntimeError(f"Meili HTTP {response.status_code} inspecting index")
        elif response.json().get("primaryKey") != "id":
            raise ValueError("Meili primary key must be document UUID id")
        settings = self.request("GET", path + "/settings", deadline=deadline)
        if settings.get("embedders"):
            raise ValueError(
                "Meili must be lexical only: remove configured embedders before loading"
            )
        filters = settings.get("filterableAttributes", [])
        if "corpus_config_hash" not in filters:
            self.wait(
                self.request(
                    "PATCH",
                    path + "/settings",
                    json={"filterableAttributes": [*filters, "corpus_config_hash"]},
                    deadline=deadline,
                ),
                deadline=deadline,
            )
        self.checked = True

    def upload(self, documents):
        self.ensure_lexical()
        batch, size, tasks = [], 2, []

        def flush():
            if batch:
                body = b"[" + b",".join(batch) + b"]"
                tasks.append(
                    self.wait(
                        self.request(
                            "POST",
                            f"indexes/{self.index}/documents",
                            params={"primaryKey": "id"},
                            content=body,
                            headers={"Content-Type": "application/json"},
                        )
                    )
                )
                batch.clear()

        for doc in documents:
            encoded = canonical(doc).encode("utf-8")
            if len(encoded) > 90_000_000:
                raise ValueError(
                    "single Meili document exceeds safe gateway envelope; never truncate text"
                )
            if batch and (len(batch) >= 100 or size + len(encoded) + 1 > 8 * 1024**2):
                flush()
                size = 2
            batch.append(encoded)
            size += len(encoded) + 1
        flush()
        return tasks

    def verify_count(self, config_hash, expected, *, deadline=None):
        self.ensure_lexical(deadline=deadline)
        result = self.request(
            "GET",
            f"indexes/{self.index}/documents",
            params={"filter": f'corpus_config_hash = "{config_hash}"', "limit": 0},
            deadline=deadline,
        )
        if result.get("total") != expected:
            raise ValueError("Meili corpus document count differs from catalog")


def _rows(path, schema, expected, batch_size):
    parquet = pq.ParquetFile(path)
    if (
        parquet.schema_arrow.remove_metadata() != schema
        or parquet.metadata.num_rows != expected
    ):
        raise ValueError("Parquet schema or footer count differs from manifest")
    count_rows = 0
    for batch in parquet.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            count_rows += 1
            yield row
    if count_rows != expected:
        raise ValueError("Parquet actual row count differs from manifest")


def _documents(path, unit):
    cfg = unit["config"]
    documents, seen, metrics = [], set(), []
    metadata_bytes = 0
    for row in _rows(path, DOC_SCHEMA, unit["documents"], 32):
        for key, value in row.items():
            if key == "source_row":
                if not _integer(value):
                    raise ValueError("invalid source row")
            elif value is not None and (not isinstance(value, str) or "\x00" in value):
                raise ValueError("invalid PostgreSQL text")
        for key in (
            "source_id",
            "source_dataset",
            "source_config",
            "source_split",
            "source_revision",
            "source_path",
            "case_number",
        ):
            if not row[key] or not row[key].strip():
                raise ValueError("missing document source identity")
        identity = [
            row["source_dataset"],
            row["source_config"],
            row["source_split"],
            row["source_id"],
        ]
        expected = uuid.uuid5(NAMESPACE, canonical(identity))
        if uuid.UUID(row["id"]) != expected or row["source_id"] in seen:
            raise ValueError("duplicate or invalid document UUID/source identity")
        if (
            row["jurisdiction"] != "PL"
            or row["source_revision"] not in cfg["revisions"]
        ):
            raise ValueError(
                "document jurisdiction/source revision differs from configuration"
            )
        seen.add(row["source_id"])
        metric = count(row["full_text"], cfg)
        metadata_bytes += len(row["metadata"].encode("utf-8"))
        metrics.append(metric)
        if (
            sum(m["input_bytes"] for m in metrics) + metadata_bytes
            > cfg["max_input_bytes"]
        ):
            raise ValueError("document unit exceeds byte limit")
        meta = json.loads(row["metadata"])
        if not isinstance(meta, dict) or contains_nul(meta):
            raise ValueError(
                "source metadata must be a PostgreSQL-compatible JSON object"
            )
        canonical(meta)  # Also reject NaN/Infinity, which JSONB cannot represent.
        provenance = {
            key: row[key]
            for key in (
                "source_dataset",
                "source_config",
                "source_split",
                "source_revision",
                "source_path",
                "source_row",
            )
        }
        additions = {
            "corpus_config_hash": unit["config_hash"],
            "corpus_provenance": provenance,
        }
        if any(key in meta and meta[key] != value for key, value in additions.items()):
            raise ValueError("source metadata conflicts with reserved corpus keys")
        row["metadata"] = dict(meta, **additions)
        for key in ("decision_date", "publication_date"):
            if (
                row[key] is not None
                and dt.date.fromisoformat(row[key]).isoformat() != row[key]
            ):
                raise ValueError("invalid ISO document date")
        documents.append(row)
    if totals(metrics) != {key: unit[key] for key in COUNTERS}:
        raise ValueError("document counts/UTF-8 census differ from manifest")
    return documents


def _meili_documents(documents):
    for doc in documents:
        yield {**doc, "corpus_config_hash": doc["metadata"]["corpus_config_hash"]}


class CorpusLoader:
    def __init__(self, conn, store, catalog, *, meili=None, run_id=None):
        if (
            not conn.autocommit
            or conn.info.transaction_status != TransactionStatus.IDLE
        ):
            raise ValueError("loader needs an idle autocommit connection")
        _validate_catalog(catalog.data, catalog.tag)
        self.conn, self.store, self.catalog, self.meili = conn, store, catalog, meili
        self.cfg = catalog.data["config"]
        self.config_hash = catalog.data["config_hash"]
        self.run_id = safe(run_id or catalog.sha256)
        self.units = {unit["unit_id"]: unit for unit in catalog.data["units"]}
        self.expected_parts = [
            {
                "unit_id": uid,
                "manifest_sha256": digest(unit),
                "documents": unit["documents"],
                "chunks": unit["chunks"],
            }
            for uid, unit in self.units.items()
        ]
        self.locked = False
        self.managed = False

    def __enter__(self):
        if not self.conn.execute(
            "SELECT pg_try_advisory_lock(%s)", (LOCK_ID,)
        ).fetchone()[0]:
            raise CorpusBusy(
                "another corpus loader/finalizer holds the global advisory lock"
            )
        self.locked = True
        try:
            register_vector(self.conn)
            self.conn.execute("SET lock_timeout='10s'")
            self.conn.execute("SET statement_timeout='10min'")
            self.conn.execute("SET idle_in_transaction_session_timeout='120s'")
            self.conn.execute("SET synchronous_commit=off")
            return self
        except BaseException:
            self.conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_ID,))
            self.locked = False
            raise

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type and self.managed and not self.conn.closed:
                self.conn.rollback()
                # A failed first begin_run rolled back the snapshot itself as
                # well as all DDL. There is then nothing durable to restore.
                exists = self.conn.execute(
                    "SELECT 1 FROM juddges_corpus.profile WHERE singleton AND current_run_id=%s",
                    (self.run_id,),
                ).fetchone()
                if exists:
                    with self.conn.transaction():
                        self.restore_options()
                        self.conn.execute(
                            "UPDATE juddges_corpus.runs SET status='failed',finished_at=NULL WHERE run_id=%s AND status <> 'ready'",
                            (self.run_id,),
                        )
        finally:
            if self.locked and not self.conn.closed:
                self.conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_ID,))
            self.locked = False

    def run(self):
        if not self.locked:
            raise RuntimeError("corpus operations require the global loader lock")
        with self.conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                "SELECT * FROM juddges_corpus.runs WHERE run_id=%s", (self.run_id,)
            ).fetchone()
        if not row:
            raise ValueError("run is missing; begin loading the catalog first")
        if (
            row["catalog_sha256"] != self.catalog.sha256
            or row["catalog"] != self.catalog.data
        ):
            raise ValueError("run catalog checksum/configuration collision")
        owner = self.conn.execute(
            "SELECT current_run_id,config_hash FROM juddges_corpus.profile WHERE singleton"
        ).fetchone()
        if owner != (self.run_id, self.config_hash):
            raise ValueError("requested run is not the current corpus run")
        self.managed = True
        return row

    def current_indexes(self):
        with self.conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT ni.nspname AS schema, ci.relname AS name, t.relname AS table,
                pg_get_indexdef(ci.oid) AS definition, i.indisvalid AS valid
                FROM pg_index i JOIN pg_class ci ON ci.oid=i.indexrelid
                JOIN pg_class t ON t.oid=i.indrelid JOIN pg_namespace nt ON nt.oid=t.relnamespace
                JOIN pg_namespace ni ON ni.oid=ci.relnamespace JOIN pg_am am ON am.oid=ci.relam
                WHERE nt.nspname='public' AND t.relname = ANY(%s)
                  AND am.amname IN ('hnsw','gin') AND NOT i.indisprimary AND NOT i.indisunique
                ORDER BY ni.nspname,ci.relname""",
                (list(TABLES),),
            ).fetchall()

    def table_options(self):
        with self.conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT n.nspname AS schema,c.relname AS table,c.reloptions,
                toast.reloptions AS toast_reloptions FROM pg_class c
                JOIN pg_namespace n ON n.oid=c.relnamespace LEFT JOIN pg_class toast ON toast.oid=c.reltoastrelid
                WHERE n.nspname='public' AND c.relname=ANY(%s) ORDER BY c.relname""",
                (list(TABLES),),
            ).fetchall()

    def restore_options(self):
        saved = self.run()["table_options"]
        for table in saved:
            target = sql.Identifier(table["schema"], table["table"])
            for key, column in (
                ("autovacuum_enabled", "reloptions"),
                ("toast.autovacuum_enabled", "toast_reloptions"),
            ):
                original = dict(
                    value.split("=", 1) for value in table[column] or []
                ).get("autovacuum_enabled")
                option = sql.SQL(key)
                if original is None:
                    self.conn.execute(
                        sql.SQL("ALTER TABLE {} RESET ({})").format(target, option)
                    )
                else:
                    self.conn.execute(
                        sql.SQL("ALTER TABLE {} SET ({}={})").format(
                            target, option, sql.Literal(original)
                        )
                    )

    def begin_run(self):
        if not self.locked:
            raise RuntimeError("begin_run requires the global loader lock")
        with self.conn.transaction():
            for table in TABLES:
                kind = self.conn.execute(
                    "SELECT format_type(atttypid,atttypmod) FROM pg_attribute WHERE attrelid=%s::regclass AND attname='embedding'",
                    ("public." + table,),
                ).fetchone()
                if not kind or kind[0] != "halfvec(768)":
                    raise ValueError(
                        "physical halfvec(768) deployment migration is required"
                    )
            profile = self.conn.execute(
                "SELECT config_hash,config,model,dimensions FROM juddges_corpus.profile WHERE singleton FOR UPDATE"
            ).fetchone()
            expected = (self.config_hash, self.cfg, self.cfg["model"], 768)
            if profile and profile != expected:
                raise ValueError("loaded corpus profile/configuration is incompatible")
            if not profile:
                self.conn.execute(
                    "INSERT INTO juddges_corpus.profile(singleton,config_hash,config,model,dimensions) VALUES(true,%s,%s,%s,768)",
                    (self.config_hash, Jsonb(self.cfg), self.cfg["model"]),
                )
            existing = self.conn.execute(
                "SELECT catalog_sha256,catalog,status FROM juddges_corpus.runs WHERE run_id=%s",
                (self.run_id,),
            ).fetchone()
            if existing and (
                existing[0] != self.catalog.sha256 or existing[1] != self.catalog.data
            ):
                raise ValueError("run catalog checksum/configuration collision")
            if existing:
                self.run()
            if existing and existing[2] == "ready":
                return "ready"
            other = self.conn.execute(
                "SELECT 1 FROM juddges_corpus.runs WHERE run_id <> %s AND status <> 'ready' LIMIT 1",
                (self.run_id,),
            ).fetchone()
            if other:
                raise ValueError(
                    "another incomplete corpus run must be resumed before a new catalog"
                )
            if not existing:
                prior = self.conn.execute(
                    """SELECT r.expected_parts FROM juddges_corpus.profile p JOIN juddges_corpus.runs r
                    ON r.run_id=p.current_run_id WHERE p.singleton"""
                ).fetchone()
                if prior:
                    old = {p["unit_id"]: p for p in prior[0]}
                    new = {p["unit_id"]: p for p in self.expected_parts}
                    if not old.keys() < new.keys() or any(
                        new[k] != v for k, v in old.items()
                    ):
                        raise ValueError(
                            "new catalog must extend the current corpus run"
                        )
                self.conn.execute(
                    "INSERT INTO juddges_corpus.runs(run_id,catalog_sha256,catalog,index_definitions,table_options,expected_parts) VALUES(%s,%s,%s,%s,%s,%s)",
                    (
                        self.run_id,
                        self.catalog.sha256,
                        Jsonb(self.catalog.data),
                        Jsonb(self.current_indexes()),
                        Jsonb(self.table_options()),
                        Jsonb(self.expected_parts),
                    ),
                )
                self.conn.execute(
                    "UPDATE juddges_corpus.profile SET current_run_id=%s WHERE singleton",
                    (self.run_id,),
                )
            run = self.run()
            if run["expected_parts"] and run["expected_parts"] != self.expected_parts:
                raise ValueError(
                    "stored expected part manifest checksums differ from catalog"
                )
            if not run["expected_parts"]:
                self.conn.execute(
                    "UPDATE juddges_corpus.runs SET expected_parts=%s WHERE run_id=%s",
                    (Jsonb(self.expected_parts), self.run_id),
                )
            ledger = self.ledger()
            needs_copy = any(
                uid not in ledger or not ledger[uid][3] for uid in self.units
            )
            saved = {item["name"]: item for item in self.run()["index_definitions"]}
            for index in self.current_indexes() if needs_copy else []:
                if (
                    index["name"] not in saved
                    or index["definition"] != saved[index["name"]]["definition"]
                ):
                    raise ValueError(
                        "index definition changed since begin_run; reconcile before loading"
                    )
                self.conn.execute(
                    sql.SQL("DROP INDEX {}.{}").format(
                        sql.Identifier(index["schema"]), sql.Identifier(index["name"])
                    )
                )
            self.conn.execute(
                "UPDATE juddges_corpus.profile SET ready=false,updated_at=now() WHERE singleton"
            )
            self.conn.execute(
                "UPDATE juddges_corpus.runs SET status='loading',finished_at=NULL,maintenance_complete=CASE WHEN %s THEN false ELSE maintenance_complete END WHERE run_id=%s",
                (needs_copy, self.run_id),
            )
        return "loading"

    def part(self, unit):
        row = self.conn.execute(
            "SELECT manifest_sha256,documents,chunks,pg_loaded,meili_loaded FROM juddges_corpus.parts WHERE config_hash=%s AND unit_id=%s",
            (self.config_hash, unit["unit_id"]),
        ).fetchone()
        if row and row[:3] != (digest(unit), unit["documents"], unit["chunks"]):
            raise ValueError("part manifest checksum/count collision")
        return row

    def load_part(self, unit_id):
        self.run()
        if unit_id not in self.units:
            raise ValueError("part is absent from immutable catalog")
        unit = self.units[unit_id]
        existing = self.part(unit)
        if existing and existing[3:5] == (True, True):
            return "skipped"
        if self.meili is None:
            raise ValueError("Meili client is required to complete a part")
        with tempfile.TemporaryDirectory(prefix="juddges-load-") as directory:
            out = Path(directory)
            self.store.verify_receipt(
                unit["assets"]["chunks"]["tag"], unit, out / "receipt"
            )
            document_asset = unit["assets"]["documents"]
            if not self.store.sealed(document_asset["tag"]):
                raise ValueError("document release must be immutable")
            verify(self.store, document_asset)
            docs_path = self.store.get(document_asset, out / "documents")
            if sha(docs_path) != document_asset["sha256"]:
                raise ValueError("document checksum mismatch")
            documents = _documents(docs_path, unit)
            resumed = bool(existing and existing[3])
            if not resumed:
                chunks_asset = unit["assets"]["chunks"]
                chunks_path = self.store.get(chunks_asset, out / "chunks")
                if sha(chunks_path) != chunks_asset["sha256"]:
                    raise ValueError("chunk checksum mismatch")
                self.copy_part(unit, documents, chunks_path)
            self.meili.upload(_meili_documents(documents))
            with self.conn.transaction():
                self.conn.execute(
                    "UPDATE juddges_corpus.parts SET meili_loaded=true,loaded_at=now() WHERE config_hash=%s AND unit_id=%s AND manifest_sha256=%s AND pg_loaded",
                    (self.config_hash, unit_id, digest(unit)),
                )
        return "meili-resumed" if resumed else "loaded"

    def copy_part(self, unit, documents, chunks_path):
        self.run()
        if self.current_indexes():
            raise ValueError("HNSW/GIN indexes must be dropped before binary COPY")
        with self.conn.transaction():
            for table in TABLES:
                self.conn.execute(
                    sql.SQL(
                        "ALTER TABLE {} SET (autovacuum_enabled=false,toast.autovacuum_enabled=false)"
                    ).format(sql.Identifier("public", table))
                )
            self.conn.execute("""CREATE TEMP TABLE corpus_stage_documents (
                id uuid PRIMARY KEY,case_number text NOT NULL,jurisdiction text,court_name text,court_level text,
                decision_date date,publication_date date,title text,summary text,full_text text NOT NULL,
                metadata jsonb,source_dataset text,source_id text UNIQUE,embedding halfvec(768)) ON COMMIT DROP""")
            self.conn.execute("""CREATE TEMP TABLE corpus_stage_chunks (
                id uuid PRIMARY KEY,document_id uuid,chunk_index int4,chunk_text text,language text,
                token_count int4,byte_start int8,byte_end int8,embedding halfvec(768),
                UNIQUE(document_id,chunk_index)) ON COMMIT DROP""")
            sums = {doc["id"]: np.zeros(768, dtype=np.float64) for doc in documents}

            def expected_rows():
                for doc in documents:
                    for index, (start, end, content) in enumerate(
                        profile_windows(doc["full_text"], self.cfg)
                    ):
                        yield {
                            "id": str(
                                uuid.uuid5(
                                    uuid.UUID(doc["id"]),
                                    f"{self.cfg['chunker']}:{index}:{start}:{end}",
                                )
                            ),
                            "document_id": doc["id"],
                            "chunk_index": index,
                            "byte_start": start,
                            "byte_end": end,
                            "chunk_text": content,
                            "language": "pl",
                        }

            expected = iter(expected_rows())
            token_count = 0
            with self.conn.cursor().copy(
                "COPY pg_temp.corpus_stage_chunks ("
                + ",".join(CHUNK_COLUMNS)
                + ") FROM STDIN WITH (FORMAT BINARY)"
            ) as copy:
                copy.set_types(CHUNK_TYPES)
                for chunk in _rows(chunks_path, CHUNK_SCHEMA, unit["chunks"], 256):
                    wanted = next(expected, None)
                    if wanted is None or any(
                        chunk[key] != value for key, value in wanted.items()
                    ):
                        raise ValueError(
                            "chunk UUID/parent/index/UTF-8 offset/text differs from source"
                        )
                    if not _integer(chunk["token_count"], 1, 2**31 - 1):
                        raise ValueError("invalid chunk token count")
                    blob = chunk["embedding"]
                    if not isinstance(blob, bytes) or len(blob) != 1536:
                        raise ValueError(
                            "embedding must contain 768 little-endian FP16 values"
                        )
                    values = np.frombuffer(blob, dtype="<f2").astype(np.float64)
                    norm = float(np.linalg.norm(values))
                    if not math.isfinite(norm) or abs(norm - 1.0) > 0.002:
                        raise ValueError(
                            "embedding is non-finite, zero or not L2 normalized"
                        )
                    sums[chunk["document_id"]] += values
                    token_count += chunk["token_count"]
                    copy.write_row(
                        (
                            uuid.UUID(chunk["id"]),
                            uuid.UUID(chunk["document_id"]),
                            chunk["chunk_index"],
                            chunk["chunk_text"],
                            chunk["language"],
                            chunk["token_count"],
                            chunk["byte_start"],
                            chunk["byte_end"],
                            HalfVector(values),
                        )
                    )
                if (
                    next(expected, None) is not None
                    or token_count != unit["token_count"]
                ):
                    raise ValueError("chunk/token counts differ from manifest")
            with self.conn.cursor().copy(
                "COPY pg_temp.corpus_stage_documents ("
                + ",".join(DOC_COLUMNS)
                + ") FROM STDIN WITH (FORMAT BINARY)"
            ) as copy:
                copy.set_types(DOC_TYPES)
                for doc in documents:
                    row = {key: doc.get(key) for key in DOC_COLUMNS}
                    row["id"], row["metadata"] = (
                        uuid.UUID(doc["id"]),
                        Jsonb(doc["metadata"]),
                    )
                    for key in ("decision_date", "publication_date"):
                        row[key] = dt.date.fromisoformat(row[key]) if row[key] else None
                    mean = sums[doc["id"]]
                    norm = float(np.linalg.norm(mean))
                    row["embedding"] = HalfVector(mean / norm) if norm else None
                    copy.write_row(tuple(row[key] for key in DOC_COLUMNS))
            uuid_collision = self.conn.execute(
                "SELECT 1 FROM public.judgments j JOIN pg_temp.corpus_stage_documents s ON j.id=s.id LIMIT 1"
            ).fetchone()
            source_collision = self.conn.execute("""SELECT 1 FROM public.judgments j JOIN pg_temp.corpus_stage_documents s
                ON j.source_id=s.source_id WHERE j.metadata ? 'corpus_config_hash' LIMIT 1""").fetchone()
            if uuid_collision or source_collision:
                raise ValueError(
                    "document UUID/source collision outside completed part ledger"
                )
            if self.conn.execute(
                "SELECT 1 FROM public.document_chunks c JOIN pg_temp.corpus_stage_chunks s ON c.id=s.id LIMIT 1"
            ).fetchone():
                raise ValueError("chunk UUID collision outside completed part ledger")
            self.conn.execute(
                "INSERT INTO public.judgments ("
                + ",".join(DOC_COLUMNS)
                + ") SELECT "
                + ",".join(DOC_COLUMNS)
                + " FROM pg_temp.corpus_stage_documents"
            )
            self.conn.execute(
                "INSERT INTO public.document_chunks ("
                + ",".join(CHUNK_COLUMNS)
                + ") SELECT "
                + ",".join(CHUNK_COLUMNS)
                + " FROM pg_temp.corpus_stage_chunks"
            )
            self.conn.execute(
                """INSERT INTO juddges_corpus.parts(config_hash,unit_id,manifest_sha256,documents,chunks,pg_loaded,loaded_at)
                VALUES(%s,%s,%s,%s,%s,true,now()) ON CONFLICT(config_hash,unit_id) DO UPDATE
                SET pg_loaded=true,loaded_at=now()""",
                (
                    self.config_hash,
                    unit["unit_id"],
                    digest(unit),
                    unit["documents"],
                    unit["chunks"],
                ),
            )
            self.restore_options()

    def ledger(self):
        rows = self.conn.execute(
            "SELECT unit_id,manifest_sha256,documents,chunks,pg_loaded,meili_loaded FROM juddges_corpus.parts WHERE config_hash=%s",
            (self.config_hash,),
        ).fetchall()
        ledger = {row[0]: row[1:] for row in rows}
        for uid, unit in self.units.items():
            row = ledger.get(uid)
            if row and row[:3] != (digest(unit), unit["documents"], unit["chunks"]):
                raise ValueError("part manifest checksum/count collision")
        return ledger

    def pending_units(self):
        self.run()
        ledger = self.ledger()
        return [
            uid
            for uid in self.units
            if uid not in ledger or not (ledger[uid][3] and ledger[uid][4])
        ]

    def status(self):
        remaining = len(self.pending_units())
        return {
            "run_id": self.run_id,
            "catalog_sha256": self.catalog.sha256,
            "parts": len(self.units),
            "completed": len(self.units) - remaining,
            "remaining": remaining,
        }


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--catalog-tag", required=True)
    result.add_argument("--catalog-sha256", required=True)
    result.add_argument("--local-store", type=Path)
    result.add_argument("--run-id")
    result.add_argument("--max-seconds", type=int, default=2400)
    result.add_argument("--max-parts", type=int, default=100)
    result.add_argument("--unit", action="append")
    result.add_argument("--verify-only", action="store_true")
    return result


def connect():
    # libpq consumes PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD. Never build or log a DSN.
    if os.getenv("PGHOST") not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("PGHOST must be the loopback cloudflared Access TCP listener")
    if os.getenv("PGUSER") != "juddges_loader":
        raise ValueError("PGUSER must be juddges_loader")
    return psycopg.connect(
        autocommit=True, connect_timeout=15, application_name="juddges-corpus-loader"
    )


def connect_offsite():
    host = os.getenv("PGHOST")
    port = os.getenv("PGPORT", "")
    user = os.getenv("PGUSER")
    database = os.getenv("PGDATABASE", "")
    if host not in {"127.0.0.1", "::1"}:
        raise ValueError("offsite PGHOST must be 127.0.0.1 or ::1")
    if not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
        raise ValueError("offsite PGPORT must be a single port from 1 to 65535")
    if user != "juddges_loader":
        raise ValueError("PGUSER must be juddges_loader")
    if not database.strip():
        raise ValueError("offsite PGDATABASE is required")
    # Explicit routing parameters take precedence over libpq's environment and service defaults.
    return psycopg.connect(
        host=host, hostaddr=host, port=port, user=user, dbname=database,
        autocommit=True, connect_timeout=15, application_name="juddges-corpus-loader",
    )


def _interrupted(_signum, _frame):
    raise InterruptedError("loader interrupted; resume using the same catalog SHA")


def main(argv=None):
    argument_parser = parser()
    argument_parser.add_argument(
        "--offsite-builder", action="store_true",
        help="Use the external builder's loopback Meilisearch endpoint",
    )
    args = argument_parser.parse_args(argv)
    if not 0 <= args.max_seconds <= 2700 or not 1 <= args.max_parts <= 1000:
        raise ValueError("max-seconds must be 0..2700 and max-parts 1..1000")
    signal.signal(signal.SIGTERM, _interrupted)
    store = LocalStore(args.local_store) if args.local_store else GitHubStore()
    with tempfile.TemporaryDirectory(prefix="juddges-catalog-") as directory:
        catalog = read_catalog(
            store, args.catalog_tag, args.catalog_sha256, Path(directory)
        )
    if args.verify_only:
        print(
            canonical(
                {
                    "catalog_sha256": catalog.sha256,
                    "config_hash": catalog.data["config_hash"],
                    "parts": len(catalog.data["units"]),
                }
            )
        )
        return 0
    deadline = time.monotonic() + args.max_seconds
    with (
        (connect_offsite() if args.offsite_builder else connect()) as conn,
        contextlib.closing(
            MeiliClient.for_offsite(os.environ["OFFSITE_MEILI_URL"], os.environ["MEILI_MASTER_KEY"])
            if args.offsite_builder else MeiliClient.from_env()
        ) as meili,
        CorpusLoader(conn, store, catalog, meili=meili, run_id=args.run_id) as loader,
    ):
        loader.begin_run()
        completed = 0
        units = args.unit or loader.pending_units()
        for unit in units:
            if time.monotonic() >= deadline or completed >= args.max_parts:
                break
            remaining = max(1000, int((deadline - time.monotonic()) * 1000))
            conn.execute(
                "SELECT set_config('statement_timeout',%s,false)",
                (str(min(remaining, 600_000)),),
            )
            result = loader.load_part(unit)
            if result != "skipped":
                completed += 1
            print(canonical({"unit_id": unit, "result": result}), flush=True)
        print(canonical(loader.status()))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, psycopg.Error, httpx.HTTPError, OSError) as error:
        print(f"Corpus load failed ({type(error).__name__}): {error}", file=sys.stderr)
        raise SystemExit(1) from None
