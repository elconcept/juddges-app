"""Restore one committed index at a time; expose corpus only after every gate.

Every CREATE INDEX is its own PostgreSQL transaction. A failed/canceled build
rolls back that index, while earlier completed indexes remain resumable. VACUUM
runs in autocommit, outside a transaction block. No paid API is used.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time
from pathlib import Path

import httpx
import psycopg
from psycopg import sql

from .core import canonical, digest
from .load import TABLES, CorpusLoader, MeiliClient, connect, connect_offsite, parser, read_catalog
from .release import GitHubStore, LocalStore


def verify_complete(loader, *, database_counts=True, deadline=None):
    """Exact manifest membership, both delivery receipts, and real row counts."""

    def execute(query, params=None):
        if deadline is not None:
            _remaining(loader.conn, deadline)
        return loader.conn.execute(query, params)

    profile = execute(
        "SELECT config_hash,config,model,dimensions FROM juddges_corpus.profile WHERE singleton"
    ).fetchone()
    if profile != (loader.config_hash, loader.cfg, loader.cfg["model"], 768):
        raise ValueError("corpus profile differs from catalog configuration")
    rows = execute(
        "SELECT unit_id,manifest_sha256,documents,chunks,pg_loaded,meili_loaded FROM juddges_corpus.parts WHERE config_hash=%s",
        (loader.config_hash,),
    ).fetchall()
    by_id = {row[0]: row[1:] for row in rows}
    if set(by_id) != set(loader.units):
        raise ValueError("incomplete catalog: missing or unexpected loaded parts")
    for uid, unit in loader.units.items():
        expected = (digest(unit), unit["documents"], unit["chunks"], True, True)
        if by_id[uid] != expected:
            raise ValueError(
                "incomplete PostgreSQL/Meili receipt or manifest checksum mismatch"
            )
    documents, chunks = loader.catalog.data["documents"], loader.catalog.data["chunks"]
    if database_counts:
        documents, empty = execute(
            "SELECT count(*),count(*) FILTER (WHERE octet_length(full_text)=0 AND embedding IS NULL) FROM public.judgments WHERE metadata->>'corpus_config_hash'=%s",
            (loader.config_hash,),
        ).fetchone()
        if empty != loader.catalog.data["metadata_only_documents"]:
            raise ValueError("actual metadata-only document count differs from catalog")
        chunks = execute(
            "SELECT count(*) FROM public.document_chunks c JOIN public.judgments j ON j.id=c.document_id WHERE j.metadata->>'corpus_config_hash'=%s",
            (loader.config_hash,),
        ).fetchone()[0]
    if (documents, chunks) != (
        loader.catalog.data["documents"],
        loader.catalog.data["chunks"],
    ):
        raise ValueError("actual PostgreSQL document/chunk counts differ from catalog")
    if loader.meili is None:
        raise ValueError("Meili client is required for final corpus count verification")
    loader.meili.verify_count(loader.config_hash, documents, deadline=deadline)


def _remaining(conn, deadline):
    milliseconds = int((deadline - time.monotonic()) * 1000)
    if milliseconds <= 0:
        raise TimeoutError(
            "finalization time checkpoint reached; resume the same catalog"
        )
    conn.execute(
        "SELECT set_config('statement_timeout',%s,false)", (str(milliseconds),)
    )


def restore_indexes(loader, deadline):
    saved = loader.run()["index_definitions"]
    for index in saved:
        _remaining(loader.conn, deadline)
        current = loader.conn.execute(
            """SELECT pg_get_indexdef(c.oid),i.indisvalid
            FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            LEFT JOIN pg_index i ON i.indexrelid=c.oid WHERE n.nspname=%s AND c.relname=%s""",
            (index["schema"], index["name"]),
        ).fetchone()
        if current:
            if current[0] != index["definition"]:
                raise ValueError(
                    "existing index definition differs from saved begin_run snapshot"
                )
            if current[1]:
                continue
            loader.conn.execute(
                sql.SQL("DROP INDEX {}.{}").format(
                    sql.Identifier(index["schema"]), sql.Identifier(index["name"])
                )
            )
        # Definition was captured from pg_catalog by this loader, never read from
        # the downloaded manifest. A durable CREATE is the per-index checkpoint.
        loader.conn.execute(index["definition"])
    actual = {
        (index["schema"], index["name"]): index for index in loader.current_indexes()
    }
    for index in saved:
        restored = actual.get((index["schema"], index["name"]))
        if (
            not restored
            or not restored["valid"]
            or restored["definition"] != index["definition"]
        ):
            raise ValueError("saved corpus index is not restored/valid")


def finalize(
    loader: CorpusLoader,
    *,
    maintenance_memory_mb=256,
    max_seconds=2400,
    restore_only=False,
    deadline=None,
    offsite=False,
    parallel_workers=0,
):
    # Large index construction is an explicit external-builder operation. The
    # older serving-host entrypoint keeps its conservative limits unchanged.
    if type(offsite) is not bool:
        raise ValueError("offsite must be an explicit boolean")
    memory_limit, seconds_limit, workers_limit = (
        (65536, 172800, 16) if offsite else (512, 2700, 0)
    )
    if type(maintenance_memory_mb) is not int or not 16 <= maintenance_memory_mb <= memory_limit:
        raise ValueError(f"maintenance memory must be between 16 and {memory_limit} MiB")
    if type(max_seconds) is not int or not 0 <= max_seconds <= seconds_limit:
        raise ValueError(f"finalization max-seconds must be 0..{seconds_limit}")
    if type(parallel_workers) is not int or not 0 <= parallel_workers <= workers_limit:
        raise ValueError(f"parallel maintenance workers must be 0..{workers_limit}")
    run = loader.run()
    budget_deadline = time.monotonic() + max_seconds
    deadline = (
        min(deadline, budget_deadline) if deadline is not None else budget_deadline
    )
    conn = loader.conn
    try:
        if not restore_only:
            verify_complete(loader, deadline=deadline)
            conn.execute(
                "UPDATE juddges_corpus.runs SET status='finalizing',finished_at=NULL WHERE run_id=%s",
                (loader.run_id,),
            )
        conn.execute(
            "SELECT set_config('maintenance_work_mem',%s,false)",
            (f"{maintenance_memory_mb}MB",),
        )
        conn.execute(
            "SELECT set_config('max_parallel_maintenance_workers',%s,false)",
            (str(parallel_workers),),
        )
        restore_indexes(loader, deadline)
        loader.restore_options()
        if restore_only:
            return "restored"
        if run["status"] != "ready" and not run["maintenance_complete"]:
            for table in TABLES:
                _remaining(conn, deadline)
                conn.execute(
                    sql.SQL("VACUUM ({}) {}").format(
                        sql.SQL("FREEZE, ANALYZE" if offsite else "ANALYZE"),
                        sql.Identifier("public", table)
                    )
                )
        # Flush all previous asynchronous load commits before exposing readiness.
        _remaining(conn, deadline)
        conn.execute("SET synchronous_commit=on")
        with conn.transaction():
            _remaining(conn, deadline)
            conn.execute(
                "UPDATE juddges_corpus.profile SET ready=true,updated_at=now() WHERE singleton AND config_hash=%s",
                (loader.config_hash,),
            )
            _remaining(conn, deadline)
            conn.execute(
                "UPDATE juddges_corpus.runs SET status='ready',maintenance_complete=true,finished_at=now() WHERE run_id=%s",
                (loader.run_id,),
            )
        return "ready"
    except BaseException:
        if not conn.closed:
            conn.rollback()
            with conn.transaction():
                conn.execute(
                    "UPDATE juddges_corpus.runs SET status='failed',finished_at=NULL WHERE run_id=%s",
                    (loader.run_id,),
                )
                conn.execute(
                    "UPDATE juddges_corpus.profile SET ready=false,updated_at=now() WHERE singleton AND config_hash=%s",
                    (loader.config_hash,),
                )
        raise
    finally:
        # COPY only changes these inside a rollback-safe transaction, but this
        # also repairs a paused run created by an older version of the loader.
        if not conn.closed:
            conn.rollback()
            conn.execute("SET statement_timeout='30s'")
            loader.restore_options()


def main(argv=None):
    argument_parser = parser()
    argument_parser.description = __doc__
    argument_parser.add_argument("--maintenance-memory-mb", type=int, default=256)
    argument_parser.add_argument("--restore-only", action="store_true")
    argument_parser.add_argument("--offsite-builder", action="store_true",
                                 help="Allow external-builder resource bounds and freeze the public seed")
    argument_parser.add_argument("--parallel-workers", type=int, default=0)
    args = argument_parser.parse_args(argv)
    store = LocalStore(args.local_store) if args.local_store else GitHubStore()
    with tempfile.TemporaryDirectory(prefix="juddges-catalog-") as directory:
        catalog = read_catalog(
            store, args.catalog_tag, args.catalog_sha256, Path(directory)
        )
    with (
        (connect_offsite() if args.offsite_builder else connect()) as conn,
        contextlib.closing(
            MeiliClient.for_offsite(os.environ["OFFSITE_MEILI_URL"], os.environ["MEILI_MASTER_KEY"])
            if args.offsite_builder else MeiliClient.from_env()
        ) as meili,
        CorpusLoader(conn, store, catalog, meili=meili, run_id=args.run_id) as loader,
    ):
        status = finalize(
            loader,
            maintenance_memory_mb=args.maintenance_memory_mb,
            max_seconds=args.max_seconds,
            restore_only=args.restore_only,
            offsite=args.offsite_builder,
            parallel_workers=args.parallel_workers,
        )
        print(canonical({**loader.status(), "status": status}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, psycopg.Error, httpx.HTTPError, OSError) as error:
        print(
            f"Corpus finalization failed ({type(error).__name__}): {error}",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
