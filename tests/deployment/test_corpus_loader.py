"""Real PG16/pgvector contracts; only the remote Meili HTTP boundary is simulated.

Set JUDDGES_TEST_DATABASE_URL to a disposable loopback server. Each test gets a
fresh database cloned from the complete upstream migration chain plus overlay.
"""

import copy
import importlib
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from scripts.corpus.core import configuration, digest, release_tag, totals
from scripts.corpus.mapping import CHUNK_SCHEMA, input_rows
from scripts.corpus.prepare import DOC_SCHEMA, count, document
from scripts.corpus.release import LocalStore, json_file

ROOT = Path(__file__).resolve().parents[2]


def api(name="load"):
    module = "scripts.corpus." + name
    assert importlib.util.find_spec(module), "missing implementation " + module
    return importlib.import_module(module)


def publish(root, *, units=1, mutate_chunks=None, mutate_document=None, cfg=None):
    cfg = cfg or configuration()
    store = LocalStore(root / "releases")
    completed = []
    for n in range(units):
        unit_id = f"nsa-00045-{n:04d}"
        out = root / unit_id
        out.mkdir(parents=True)
        source = {
            "dataset": "canonical",
            "dataset_id": "JuDDGES/juddges-pl",
            "config": "pl-nsa",
            "split": "train",
            "selection": {},
            "revision": cfg["revisions"][0],
            "path": "pl-nsa/train-00045.parquet",
        }
        row = document(
            {
                "judgment_id": f"/doc/39FBE5DB{n:02d}",
                "docket_number": "II SA 1/20",
                "full_text": "Żółw 😀 i decyzja podatkowa. " * 100,
                "court_type": "administrative_court",
                "judgment_date": "2020-01-02",
                "court_name": "Naczelny Sąd Administracyjny",
                "custom": {"keep": [1, "ż"]},
            },
            source,
            2**40 + n,
        )
        if mutate_document:
            mutate_document(row)
        docs = out / f"{unit_id}.documents.parquet"
        pq.write_table(pa.Table.from_pylist([row], schema=DOC_SCHEMA), docs)
        prepare_tag = release_tag("prepare", cfg, unit_id)
        doc_asset = store.put(prepare_tag, docs)
        store.seal(prepare_tag)
        chunks = list(input_rows(docs, cfg))
        for i, chunk in enumerate(chunks):
            chunk.update(
                token_count=7,
                embedding=struct.pack(
                    "<768e", *([0.6, 0.8] if i == 0 else [0.8, 0.6]), *([0] * 766)
                ),
            )
        if mutate_chunks:
            mutate_chunks(chunks)
        path = out / f"{unit_id}.chunks.parquet"
        pq.write_table(pa.Table.from_pylist(chunks, schema=CHUNK_SCHEMA), path)
        tag = release_tag("map", cfg, unit_id)
        unit = {
            "schema_version": 1,
            "unit_id": unit_id,
            "config": cfg,
            "config_hash": digest(cfg),
            "input_unit_hash": "b" * 64,
            **count(row["full_text"], cfg),
            "token_count": 7 * len(chunks),
            "assets": {"documents": doc_asset, "chunks": store.put(tag, path)},
            "elapsed_seconds": 1.0,
            "calibration": {"requests": len(chunks)},
        }
        store.put(tag, json_file(out, "manifest.json", unit))
        store.seal(tag)
        completed.append(unit)
    catalog = {
        "schema_version": 1,
        "config": cfg,
        "config_hash": digest(cfg),
        "units": completed,
        **totals(completed),
    }
    tag = release_tag("catalog", cfg)
    descriptor = store.put(tag, json_file(root / "catalog", "catalog.json", catalog))
    store.seal(tag)
    return store, tag, descriptor, catalog


def verified(root, **kwargs):
    store, tag, descriptor, raw = publish(root, **kwargs)
    catalog = api().read_catalog(store, tag, descriptor["sha256"], root / "download")
    return store, catalog, raw


class MeiliHTTP:
    """Stateful remote boundary: commits documents only on a succeeded task."""

    def __init__(self, *, fail=False, embedders=None):
        self.documents = {}
        self.tasks = {}
        self.fail = fail
        self.embedders = embedders or {}
        self.filters = ["corpus_config_hash"]
        self.polls = 0

    def handle(self, request):
        assert request.headers["Authorization"] == "Bearer local-test-key"
        assert request.headers["CF-Access-Client-Id"] == "local-access-id"
        assert request.headers["CF-Access-Client-Secret"] == "local-access-secret"
        path = request.url.path.removeprefix("/ingest/meili/")
        if request.method == "GET" and path == "indexes/judgments":
            return httpx.Response(200, json={"uid": "judgments", "primaryKey": "id"})
        if request.method == "GET" and path == "indexes/judgments/settings":
            return httpx.Response(
                200,
                json={
                    "embedders": self.embedders,
                    "filterableAttributes": self.filters,
                },
            )
        if request.method == "POST" and path == "indexes/judgments/documents":
            docs = json.loads(request.content)
            assert all("_vectors" not in doc and "embedding" not in doc for doc in docs)
            assert request.url.params["primaryKey"] == "id"
            task = len(self.tasks) + 1
            self.tasks[task] = {"docs": docs, "failed": self.fail, "polls": 0}
            self.fail = False
            return httpx.Response(202, json={"taskUid": task, "status": "enqueued"})
        if request.method == "GET" and path.startswith("tasks/"):
            task = self.tasks[int(path.split("/")[-1])]
            task["polls"] += 1
            self.polls += 1
            status = (
                "processing"
                if task["polls"] == 1
                else "failed"
                if task["failed"]
                else "succeeded"
            )
            if status == "succeeded":
                for doc in task["docs"]:
                    self.documents[doc["id"]] = doc
            return httpx.Response(
                200,
                json={
                    "uid": int(path.split("/")[-1]),
                    "status": status,
                    "error": {"code": "indexing_error"} if status == "failed" else None,
                },
            )
        if request.method == "GET" and path == "indexes/judgments/documents":
            if "corpus_config_hash" not in self.filters:
                return httpx.Response(400, json={"code": "invalid_document_filter"})
            wanted = request.url.params["filter"].split('"')[1]
            total = sum(
                doc.get("corpus_config_hash") == wanted
                for doc in self.documents.values()
            )
            return httpx.Response(
                200, json={"results": [], "total": total, "offset": 0, "limit": 0}
            )
        raise AssertionError(f"unexpected Meili request {request.method} {path}")

    def client(self):
        return api().MeiliClient(
            "https://gateway.invalid/ingest/meili/",
            "local-test-key",
            "local-access-id",
            "local-access-secret",
            transport=httpx.MockTransport(self.handle),
            poll_interval=0,
            task_timeout=2,
        )


@pytest.fixture(scope="module")
def pg_template():
    dsn = os.getenv("JUDDGES_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("JUDDGES_TEST_DATABASE_URL must point to a disposable local server")
    assert conninfo_to_dict(dsn).get("host") in {"127.0.0.1", "localhost", "::1"}
    psql = shutil.which("psql")
    assert psql, "psql is required for the upstream migration chain"
    template = "juddges_loader_template"
    with psycopg.connect(
        make_conninfo(dsn, dbname="postgres"), autocommit=True
    ) as admin:
        admin.execute(f"DROP DATABASE IF EXISTS {template} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {template}")
        for role in ["juddges_loader", "juddges_runtime"]:
            if not admin.execute(
                "SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)
            ).fetchone():
                admin.execute(
                    psycopg.sql.SQL("CREATE ROLE {} LOGIN").format(
                        psycopg.sql.Identifier(role)
                    )
                )
    url = make_conninfo(dsn, dbname=template)
    for path in [
        ROOT / "backend/tests/db/bootstrap_supabase.sql",
        *sorted((ROOT / "supabase/migrations").glob("*.sql")),
    ]:
        result = subprocess.run(
            [psql, url, "-X", "-v", "ON_ERROR_STOP=1", "-f", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{path.name}: {result.stderr}"
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("SET juddges.deployment_profile='synology-vertex'")
        for overlay in sorted((ROOT / "supabase/migrations").glob("*_synology_*.sql")):
            conn.execute(overlay.read_text())
        conn.execute(
            "ALTER TABLE public.judgments SET (fillfactor=80,autovacuum_vacuum_scale_factor=0.15)"
        )
    yield dsn, template


@pytest.fixture
def pg(pg_template):
    dsn, template = pg_template
    name = "loader_" + uuid.uuid4().hex
    with psycopg.connect(
        make_conninfo(dsn, dbname="postgres"), autocommit=True
    ) as admin:
        admin.execute(f"CREATE DATABASE {name} TEMPLATE {template}")
    url = make_conninfo(dsn, dbname=name, user="juddges_loader")
    with psycopg.connect(url, autocommit=True) as conn:
        yield conn, url
    with psycopg.connect(
        make_conninfo(dsn, dbname="postgres"), autocommit=True
    ) as admin:
        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def options(conn):
    return conn.execute(
        "SELECT relname,reloptions FROM pg_class WHERE oid IN ('public.judgments'::regclass,'public.document_chunks'::regclass) ORDER BY relname"
    ).fetchall()


def indexes(conn):
    return conn.execute(
        "SELECT ci.relname,am.amname,pg_get_indexdef(ci.oid) FROM pg_index i JOIN pg_class ci ON ci.oid=i.indexrelid JOIN pg_am am ON am.oid=ci.relam WHERE i.indrelid IN ('public.judgments'::regclass,'public.document_chunks'::regclass) ORDER BY ci.relname"
    ).fetchall()


def test_catalog_requires_sealed_exact_bytes_and_supported_configuration(tmp_path):
    store, tag, descriptor, raw = publish(tmp_path)
    subject = api()
    with pytest.raises(ValueError, match="checksum|SHA"):
        subject.read_catalog(store, tag, "0" * 64, tmp_path / "bad")
    (store.root / tag / ".sealed").unlink()
    with pytest.raises(ValueError, match="immutable|sealed"):
        subject.read_catalog(store, tag, descriptor["sha256"], tmp_path / "bad")
    cfg = copy.deepcopy(raw["config"])
    cfg["normalization"] = "none"
    store, tag, descriptor, _ = publish(tmp_path / "incompatible", cfg=cfg)
    with pytest.raises(ValueError, match="config|profile"):
        subject.read_catalog(store, tag, descriptor["sha256"], tmp_path / "bad")


def test_binary_copy_roundtrips_half_values_offsets_and_all_metadata(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    remote = MeiliHTTP()
    before = options(conn)
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        assert loader.load_part(raw["units"][0]["unit_id"]) == "loaded"
    row = conn.execute(
        "SELECT source_id,full_text,metadata,embedding FROM judgments"
    ).fetchone()
    assert row[0] == "/doc/39FBE5DB00"
    assert row[1] == "Żółw 😀 i decyzja podatkowa. " * 100
    assert row[2]["custom"] == {"keep": [1, "ż"]}
    assert row[2]["corpus_config_hash"] == raw["config_hash"]
    assert row[2]["corpus_provenance"]["source_row"] == 2**40
    assert row[3].to_list()[:2] == pytest.approx([0.70703125, 0.70703125])
    chunks = conn.execute(
        "SELECT chunk_index,token_count,byte_start,byte_end,embedding FROM document_chunks ORDER BY chunk_index"
    ).fetchall()
    assert chunks[0][:3] == (0, 7, 0)
    assert chunks[-1][3] == len(row[1].encode())
    assert chunks[0][4].to_list() == [0.60009765625, 0.7998046875] + [0] * 766
    assert conn.execute(
        "SELECT pg_loaded,meili_loaded FROM juddges_corpus.parts"
    ).fetchone() == (True, True)
    assert remote.polls >= 2
    assert len(remote.documents) == 1
    assert options(conn) == before


def test_cpu_prepare_map_copy_preserves_token_bounded_text_and_empty_document(
    pg, tmp_path, monkeypatch
):
    """Exercise the shared CPU chunk contract through a real binary COPY."""
    from scripts.corpus import core, cpu_e5, cpu_mapping, prepare

    class CharacterTokenizer:
        def encode(self, text):
            return SimpleNamespace(ids=[0, *[ord(char) + 10 for char in text], 2])

    tokenizer = CharacterTokenizer()
    monkeypatch.setattr(cpu_e5, "load_tokenizer", lambda *args, **kwargs: tokenizer)
    cfg = configuration("intfloat/multilingual-e5-base")
    text = "Żółw 😀 — uzasadnienie wyroku podatkowego. " * 100

    class FixtureEncoder:
        def encode_passages(self, texts, *, admit_until=None):
            for content in texts:
                tokens = len(tokenizer.encode(cfg["document_prefix"] + content).ids)
                assert tokens <= 512
                yield struct.pack("<768e", 1, *([0] * 767)), tokens

    source_path = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"judgment_id": "/doc/CPU-TOKEN-1", "full_text": text, "docket_number": "II SA 1/20"},
        {"judgment_id": "/doc/CPU-EMPTY-2", "full_text": "", "docket_number": "II SA 2/20"},
    ]), source_path)
    source = {
        "dataset": "canonical", "dataset_id": "JuDDGES/juddges-pl",
        "config": "pl-nsa", "split": "train", "key": "nsa-00045",
        "revision": cfg["revisions"][0], "path": "pl-nsa/train-00045.parquet",
        "selection": {}, "rows": 2, "selected_rows": 2,
        "size": source_path.stat().st_size, "lfs_sha256": core.sha(source_path),
    }
    prepared_path = tmp_path / "prepared"
    report = prepare.prepare(source_path, source, cfg, prepared_path)
    (unit,) = report["units"]
    store = LocalStore(tmp_path / "releases")
    docs = unit["assets"]["documents"]
    assert store.put(docs["tag"], prepared_path / docs["name"]) == docs
    store.seal(docs["tag"])
    mapped = cpu_mapping.map_cpu_unit(
        store, cfg, unit, tmp_path / "map", FixtureEncoder(),
        handoff=tmp_path / "handoff",
    )
    raw = {
        "schema_version": 1, "config": cfg, "config_hash": digest(cfg),
        "units": [mapped], **totals([mapped]),
    }
    tag = release_tag("pilot", cfg)
    descriptor = store.put(tag, json_file(tmp_path / "catalog", "catalog.json", raw))
    store.seal(tag)
    catalog = api().read_catalog(store, tag, descriptor["sha256"], tmp_path / "download")

    conn, _ = pg
    remote = MeiliHTTP()
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        assert loader.load_part(unit["unit_id"]) == "loaded"
    rows = conn.execute(
        "SELECT j.source_id,c.chunk_index,c.byte_start,c.byte_end,c.chunk_text,c.token_count,c.embedding "
        "FROM document_chunks c JOIN judgments j ON j.id=c.document_id ORDER BY c.chunk_index"
    ).fetchall()
    assert len(rows) == mapped["chunks"] == report["totals"]["chunks"]
    assert rows[0][2] == 0 and rows[-1][3] == len(text.encode("utf-8"))
    assert rows[0][3] < next(core.windows(text))[1]
    for row in rows:
        assert row[0] == "/doc/CPU-TOKEN-1"
        assert text.encode("utf-8")[row[2]:row[3]].decode("utf-8") == row[4]
        assert row[5] == len(tokenizer.encode(cfg["document_prefix"] + row[4]).ids)
        assert row[6].to_list() == [1] + [0] * 767
    assert conn.execute(
        "SELECT full_text,embedding FROM judgments WHERE source_id='/doc/CPU-EMPTY-2'"
    ).fetchone() == ("", None)
    assert conn.execute("SELECT count(*) FROM judgments").fetchone() == (2,)
    assert len(remote.documents) == 2
    assert raw["metadata_only_documents"] == 1


def test_duplicate_part_skips_copy_and_survives_deleted_local_cache(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    unit = raw["units"][0]
    remote = MeiliHTTP()
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        loader.load_part(unit["unit_id"])
        # A successful ledger must skip all downloads and INSERT/COPY on retry.
        (
            store.root
            / unit["assets"]["chunks"]["tag"]
            / unit["assets"]["chunks"]["name"]
        ).unlink()
        conn.execute(
            "CREATE FUNCTION public.reject_new_chunk() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'unexpected repeated INSERT'; END $$"
        )
        conn.execute(
            "CREATE TRIGGER reject_new_chunk BEFORE INSERT ON document_chunks FOR EACH ROW EXECUTE FUNCTION public.reject_new_chunk()"
        )
        assert loader.load_part(unit["unit_id"]) == "skipped"
    assert conn.execute("SELECT count(*) FROM judgments").fetchone() == (1,)
    assert conn.execute("SELECT count(*) FROM document_chunks").fetchone() == (
        unit["chunks"],
    )


def test_meili_failure_resumes_without_inserting_postgres_rows(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    before = options(conn)
    remote = MeiliHTTP(fail=True)
    with (
        pytest.raises(RuntimeError, match="Meili"),
        api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader,
    ):
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
    assert conn.execute(
        "SELECT pg_loaded,meili_loaded FROM juddges_corpus.parts"
    ).fetchone() == (True, False)
    assert options(conn) == before
    conn.execute(
        "CREATE FUNCTION public.reject_new_chunk() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'unexpected repeated INSERT'; END $$"
    )
    conn.execute(
        "CREATE TRIGGER reject_new_chunk BEFORE INSERT ON document_chunks FOR EACH ROW EXECUTE FUNCTION public.reject_new_chunk()"
    )
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        assert loader.load_part(raw["units"][0]["unit_id"]) == "meili-resumed"
    assert conn.execute(
        "SELECT pg_loaded,meili_loaded FROM juddges_corpus.parts"
    ).fetchone() == (True, True)
    assert len(remote.documents) == 1


@pytest.mark.parametrize(
    "mutation", ["nan", "norm", "offset", "parent", "identity", "token"]
)
def test_invalid_chunk_rolls_back_all_rows_and_restores_autovacuum(
    pg, tmp_path, mutation
):
    def mutate(chunks):
        if mutation == "nan":
            chunks[-1]["embedding"] = struct.pack("<768e", float("nan"), *([0] * 767))
        if mutation == "norm":
            chunks[-1]["embedding"] = struct.pack("<768e", 2, *([0] * 767))
        if mutation == "offset":
            chunks[-1]["byte_start"] += 1
        if mutation == "parent":
            chunks[-1]["document_id"] = str(uuid.uuid4())
        if mutation == "identity":
            chunks[-1]["id"] = str(uuid.uuid4())
        if mutation == "token":
            chunks[-1]["token_count"] = -1

    conn, _ = pg
    store, catalog, raw = verified(tmp_path, mutate_chunks=mutate)
    before = options(conn)
    with (
        pytest.raises(ValueError),
        api().CorpusLoader(conn, store, catalog, meili=MeiliHTTP().client()) as loader,
    ):
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
    assert conn.execute("SELECT count(*) FROM judgments").fetchone() == (0,)
    assert conn.execute("SELECT count(*) FROM document_chunks").fetchone() == (0,)
    assert conn.execute(
        "SELECT count(*) FROM juddges_corpus.parts WHERE pg_loaded"
    ).fetchone() == (0,)
    assert options(conn) == before


def test_asset_checksum_rejection_and_ledger_collision(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    unit = raw["units"][0]
    path = (
        store.root / unit["assets"]["chunks"]["tag"] / unit["assets"]["chunks"]["name"]
    )
    with path.open("ab") as out:
        out.write(b"corrupt")
    with api().CorpusLoader(conn, store, catalog, meili=MeiliHTTP().client()) as loader:
        loader.begin_run()
        with pytest.raises(ValueError, match="conflicting|checksum|digest"):
            loader.load_part(unit["unit_id"])
        conn.execute(
            "INSERT INTO juddges_corpus.parts(config_hash,unit_id,manifest_sha256,documents,chunks) VALUES(%s,%s,%s,1,2)",
            (raw["config_hash"], unit["unit_id"], "f" * 64),
        )
        with pytest.raises(ValueError, match="checksum|manifest|collision"):
            loader.load_part(unit["unit_id"])
    assert conn.execute("SELECT count(*) FROM judgments").fetchone() == (0,)


def test_config_conflict_and_global_advisory_lock_prevent_second_writer(pg, tmp_path):
    conn, url = pg
    store, catalog, _ = verified(tmp_path)
    with api().CorpusLoader(conn, store, catalog) as loader:
        loader.begin_run()
        with (
            psycopg.connect(url, autocommit=True) as other,
            pytest.raises(RuntimeError, match="lock|loader"),
            api().CorpusLoader(other, store, catalog),
        ):
            pass
    other_store, other_catalog, _ = verified(
        tmp_path / "other", cfg=configuration("gemini-embedding-001")
    )
    with (
        pytest.raises(ValueError, match="profile|config"),
        api().CorpusLoader(conn, other_store, other_catalog) as loader,
    ):
        loader.begin_run()


def test_finalize_requires_every_pg_and_meili_part_and_exact_counts(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path, units=2)
    remote = MeiliHTTP()
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
        with pytest.raises(ValueError, match="incomplete|missing"):
            api("finalize").finalize(loader)
        assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
            False,
        )
        loader.load_part(raw["units"][1]["unit_id"])
        conn.execute(
            "UPDATE juddges_corpus.parts SET meili_loaded=false WHERE unit_id=%s",
            (raw["units"][1]["unit_id"],),
        )
        with pytest.raises(ValueError, match="incomplete|Meili"):
            api("finalize").finalize(loader)
        conn.execute("UPDATE juddges_corpus.parts SET meili_loaded=true")
        conn.execute(
            "DELETE FROM document_chunks WHERE id=(SELECT id FROM document_chunks LIMIT 1)"
        )
        with pytest.raises(ValueError, match="count"):
            api("finalize").finalize(loader)


@pytest.mark.parametrize("offsite", [False, True])
def test_finalize_restores_real_index_definitions_options_and_is_resumable(
    pg, tmp_path, offsite
):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    remote = MeiliHTTP()
    original_indexes, original_options = indexes(conn), options(conn)
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        assert all(index[1] not in {"hnsw", "gin"} for index in indexes(conn))
        assert {x for x in original_indexes if x[1] not in {"hnsw", "gin"}} == set(
            indexes(conn)
        )
        loader.load_part(raw["units"][0]["unit_id"])
        # Simulate an interrupted finalization after one committed CREATE INDEX.
        saved = conn.execute(
            "SELECT index_definitions FROM juddges_corpus.runs"
        ).fetchone()[0]
        conn.execute(saved[0]["definition"])
        finalizer_options = dict(maintenance_memory_mb=1024, max_seconds=3600,
                                 offsite=True, parallel_workers=2) if offsite else dict(maintenance_memory_mb=32)
        api("finalize").finalize(loader, **finalizer_options)
        assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
            True,
        )
        assert conn.execute("SELECT status FROM juddges_corpus.runs").fetchone() == (
            "ready",
        )
        assert indexes(conn) == original_indexes
        assert options(conn) == original_options
        assert conn.execute(
            "SELECT count(*) FROM pg_stat_all_tables WHERE relname IN ('judgments','document_chunks') AND last_vacuum IS NOT NULL"
        ).fetchone() == (2,)
        assert api("finalize").finalize(loader, **finalizer_options) == "ready"


def test_meili_refuses_embedding_settings_before_sending_documents(tmp_path):
    subject = api()
    remote = MeiliHTTP(embedders={"paid": {"source": "openAi"}})
    with pytest.raises(ValueError, match="lexical|embedder"):
        remote.client().upload([{"id": str(uuid.uuid4()), "full_text": "tekst"}])
    assert not remote.documents
    with pytest.raises(ValueError, match="ingest/meili"):
        subject.MeiliClient("https://public-worker.invalid/", "key", "id", "secret")


def test_pending_units_include_meili_retry_and_skip_completed_parts(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path, units=2)
    remote = MeiliHTTP()
    first, second = [unit["unit_id"] for unit in raw["units"]]
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        assert loader.pending_units() == [first, second]
        loader.load_part(first)
        remote.fail = True
        with pytest.raises(RuntimeError, match="Meili"):
            loader.load_part(second)
        assert loader.pending_units() == [second]
        assert loader.status()["completed"] == 1


def test_finalize_error_marks_run_failed_and_can_restore_on_retry(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    remote = MeiliHTTP()
    original_options = options(conn)
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
        with pytest.raises(TimeoutError, match="checkpoint"):
            api("finalize").finalize(loader, max_seconds=0)
        assert conn.execute("SELECT status FROM juddges_corpus.runs").fetchone() == (
            "failed",
        )
        assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
            False,
        )
        assert options(conn) == original_options
        assert api("finalize").finalize(loader, maintenance_memory_mb=32) == "ready"


def test_finalize_rejects_meili_count_even_when_ledger_flags_are_true(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    remote = MeiliHTTP()
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
        remote.documents.clear()
        with pytest.raises(ValueError, match="Meili.*count"):
            api("finalize").finalize(loader)
    assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
        False,
    )


def test_verify_only_cli_needs_no_database_meili_or_vertex_credentials(tmp_path):
    import sys

    store, tag, descriptor, _ = publish(tmp_path)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(
            ("PG", "GCP", "GOOGLE", "VERTEX", "MEILI", "CF_ACCESS", "GH_", "GITHUB")
        )
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.corpus.load",
            "--local-store",
            str(store.root),
            "--catalog-tag",
            tag,
            "--catalog-sha256",
            descriptor["sha256"],
            "--verify-only",
        ],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["parts"] == 1


def test_unmarked_curated_record_can_coexist_with_corpus_source_id(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    conn.execute(
        "INSERT INTO judgments(id,case_number,jurisdiction,full_text,source_id) VALUES(%s,'curated','PL','curated excerpt','/doc/39FBE5DB00')",
        (uuid.uuid4(),),
    )
    with api().CorpusLoader(conn, store, catalog, meili=MeiliHTTP().client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
    assert conn.execute("SELECT count(*) FROM judgments").fetchone() == (2,)
    assert conn.execute(
        "SELECT count(*) FROM judgments WHERE metadata ? 'corpus_config_hash'"
    ).fetchone() == (1,)


def test_begin_run_rollback_preserves_original_lock_error_and_old_indexes(pg, tmp_path):
    conn, url = pg
    store, catalog, _ = verified(tmp_path)
    original = indexes(conn)
    with psycopg.connect(url, autocommit=False) as reader:
        reader.execute("SELECT 1 FROM judgments")
        with (
            pytest.raises(psycopg.errors.LockNotAvailable),
            api().CorpusLoader(conn, store, catalog) as loader,
        ):
            conn.execute("SET lock_timeout='50ms'")
            loader.begin_run()
    assert conn.execute("SELECT count(*) FROM juddges_corpus.runs").fetchone() == (0,)
    assert indexes(conn) == original


def test_lost_database_session_cannot_persist_disabled_autovacuum(pg, tmp_path):
    conn, url = pg
    store, catalog, raw = verified(tmp_path)
    original = options(conn)
    conn.execute("""CREATE FUNCTION public.cut_loader_connection() RETURNS trigger
        LANGUAGE plpgsql AS $$ BEGIN PERFORM pg_terminate_backend(pg_backend_pid()); RETURN NEW; END $$""")
    conn.execute("""CREATE TRIGGER cut_loader_connection BEFORE INSERT ON judgments
        FOR EACH ROW EXECUTE FUNCTION public.cut_loader_connection()""")
    with (
        pytest.raises(psycopg.OperationalError),
        api().CorpusLoader(conn, store, catalog, meili=MeiliHTTP().client()) as loader,
    ):
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
    with psycopg.connect(url, autocommit=True) as recovered:
        assert options(recovered) == original
        assert recovered.execute("SELECT count(*) FROM judgments").fetchone() == (0,)
        assert recovered.execute(
            "SELECT count(*) FROM juddges_corpus.parts WHERE pg_loaded"
        ).fetchone() == (0,)
        assert recovered.execute(
            "SELECT ready FROM juddges_corpus.profile"
        ).fetchone() == (False,)


def test_detached_sql_finishes_long_indexes_and_vacuum_without_exposing_ready(
    pg, tmp_path
):
    conn, url = pg
    store, catalog, raw = verified(tmp_path)
    remote = MeiliHTTP()
    conn.execute("""CREATE FUNCTION public.slow_index_text(value text) RETURNS text
        LANGUAGE plpgsql IMMUTABLE AS $$ BEGIN PERFORM pg_sleep(0.2); RETURN value; END $$""")
    conn.execute(
        "CREATE INDEX loader_slow_gin ON judgments USING gin(to_tsvector('simple',slow_index_text(full_text)))"
    )
    original_indexes = indexes(conn)
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
        run_id = loader.run_id
        witness = conn.execute(
            "SELECT to_jsonb(r) FROM juddges_corpus.runs r"
        ).fetchone()[0]
        assert witness.get("expected_parts") == [
            {
                "unit_id": raw["units"][0]["unit_id"],
                "manifest_sha256": digest(raw["units"][0]),
                "documents": 1,
                "chunks": raw["units"][0]["chunks"],
            }
        ]
    script = ROOT / "deploy/synology/sql/corpus-indexes.sql"
    assert script.is_file(), "missing detached psql maintenance helper"
    result = subprocess.run(
        [
            shutil.which("psql"),
            url,
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-v",
            f"run_id={run_id}",
            "-v",
            f"catalog_sha256={catalog.sha256}",
            "-v",
            "maintenance_memory_mb=32",
            "-f",
            str(script),
        ],
        env={**os.environ, "PGOPTIONS": "-c statement_timeout=30"},
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert indexes(conn) == original_indexes
    assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
        False,
    )
    assert conn.execute(
        "SELECT maintenance_complete FROM juddges_corpus.runs"
    ).fetchone() == (True,)
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        # A load retry after maintenance must preserve the expensive indexes.
        loader.begin_run()
        assert indexes(conn) == original_indexes
        assert api("finalize").finalize(loader, maintenance_memory_mb=32) == "ready"


@pytest.mark.parametrize("failure", ["catalog", "meili", "manifest"])
def test_detached_sql_refuses_unverified_ledger_before_creating_indexes(
    pg, tmp_path, failure
):
    conn, url = pg
    store, catalog, raw = verified(tmp_path)
    with api().CorpusLoader(conn, store, catalog, meili=MeiliHTTP().client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
        run_id = loader.run_id
    wanted = catalog.sha256
    if failure == "catalog":
        wanted = "0" * 64
    elif failure == "meili":
        conn.execute("UPDATE juddges_corpus.parts SET meili_loaded=false")
    else:
        conn.execute("UPDATE juddges_corpus.parts SET manifest_sha256=%s", ("0" * 64,))
    script = ROOT / "deploy/synology/sql/corpus-indexes.sql"
    assert script.is_file(), "missing detached psql maintenance helper"
    result = subprocess.run(
        [
            shutil.which("psql"),
            url,
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-v",
            f"run_id={run_id}",
            "-v",
            f"catalog_sha256={wanted}",
            "-v",
            "maintenance_memory_mb=32",
            "-f",
            str(script),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert result.returncode != 0
    assert not any(index[1] in {"hnsw", "gin"} for index in indexes(conn))
    assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
        False,
    )


def test_portainer_launch_is_detached_and_bound_to_verified_postgres_service():
    subject = api("maintenance")
    launched = []

    def handle(request):
        assert request.headers["X-API-Key"] == "test-portainer-key"
        path = request.url.path
        if path == "/api/stacks/12":
            return httpx.Response(
                200, json={"Id": 12, "EndpointId": 7, "Name": "juddges", "Type": 2}
            )
        if path.endswith("/containers/json"):
            return httpx.Response(200, json=[{"Id": "c" * 64}])
        if path.endswith("/containers/" + "c" * 64 + "/json"):
            return httpx.Response(
                200,
                json={
                    "State": {"Running": True},
                    "Config": {
                        "Labels": {
                            "com.docker.compose.project": "juddges",
                            "com.docker.compose.service": "juddges-postgres",
                        },
                        "Image": "ghcr.io/elconcept/juddges-postgres:"
                        + "a" * 40
                        + "@sha256:"
                        + "b" * 64,
                    },
                },
            )
        if path.endswith("/containers/" + "c" * 64 + "/exec"):
            body = json.loads(request.content)
            assert body["User"] == "postgres"
            assert body["Cmd"] == [
                "/bin/bash",
                "/opt/juddges/corpus-indexes.sh",
                "d" * 64,
                "e" * 64,
                "256",
                "postgres",
                "f" * 64,
            ]
            assert (
                "Env" not in body
            )  # use the existing container's secret env, no transfer in argv/body
            return httpx.Response(201, json={"Id": "a" * 64})
        if path.endswith("/exec/" + "a" * 64 + "/start"):
            body = json.loads(request.content)
            assert body == {"Detach": True, "Tty": False}
            launched.append(True)
            return httpx.Response(200, content=b"")
        raise AssertionError(f"unexpected Portainer request {request.method} {path}")

    client = subject.PortainerMaintenance(
        "https://portainer.invalid",
        "test-portainer-key",
        7,
        12,
        "juddges",
        transport=httpx.MockTransport(handle),
    )
    assert client.start("d" * 64, "e" * 64, 256, "postgres", "f" * 64) == "a" * 64
    assert launched == [True]


def test_bounded_poll_returns_while_psql_keeps_building_then_next_run_sets_ready(
    pg, tmp_path, monkeypatch
):
    conn, url = pg
    store, catalog, raw = verified(tmp_path)
    remote = MeiliHTTP()
    conn.execute("""CREATE FUNCTION public.slow_background_text(value text) RETURNS text
        LANGUAGE plpgsql IMMUTABLE AS $$ BEGIN PERFORM pg_sleep(3); RETURN value; END $$""")
    conn.execute(
        "CREATE INDEX loader_background_gin ON judgments USING gin(to_tsvector('simple',slow_background_text(full_text)))"
    )
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
    subject = api("maintenance")
    processes = []

    class LocalContainerBoundary:
        """Only Docker exec is replaced; the detached child runs real psql."""

        def start(self, run_id, catalog_sha, memory, database, sql_sha):
            assert database == conninfo_to_dict(url)["dbname"]
            process = subprocess.Popen(
                [
                    shutil.which("psql"),
                    url,
                    "-X",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-v",
                    f"run_id={run_id}",
                    "-v",
                    f"catalog_sha256={catalog_sha}",
                    "-v",
                    f"maintenance_memory_mb={memory}",
                    "-f",
                    str(ROOT / "deploy/synology/sql/corpus-indexes.sql"),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            processes.append(process)
            return "a" * 64

        def inspect(self, _exec_id):
            code = processes[-1].poll()
            return {"Running": code is None, "ExitCode": code}

        def close(self):
            pass

    monkeypatch.setattr(
        subject, "connect", lambda: psycopg.connect(url, autocommit=True)
    )
    monkeypatch.setattr(subject.MeiliClient, "from_env", remote.client)
    monkeypatch.setattr(
        subject.PortainerMaintenance, "from_env", LocalContainerBoundary
    )
    monkeypatch.setenv("PGDATABASE", conninfo_to_dict(url)["dbname"])
    args = [
        "--local-store",
        str(store.root),
        "--catalog-tag",
        catalog.tag,
        "--catalog-sha256",
        catalog.sha256,
        "--maintenance-memory-mb",
        "32",
    ]
    try:
        assert subject.main([*args, "--max-seconds", "1"]) == 0
        assert len(processes) == 1
        assert processes[0].poll() is None, (
            "the bounded runner must leave detached index work running"
        )
        assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
            False,
        )
        _stdout, stderr = processes[0].communicate(timeout=15)
        assert processes[0].returncode == 0, stderr
        assert conn.execute(
            "SELECT maintenance_complete FROM juddges_corpus.runs"
        ).fetchone() == (True,)
        assert subject.main([*args, "--max-seconds", "5"]) == 0
        assert len(processes) == 1, "a completed build must not be relaunched"
        assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
            True,
        )
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)


def test_literal_nul_escape_in_source_metadata_survives_exactly(pg, tmp_path):
    def mutate(row):
        meta = json.loads(row["metadata"])
        meta["literal_escape"] = {r"\u0000": [r"example \u0000", "ż"]}
        row["metadata"] = json.dumps(meta, ensure_ascii=False)

    conn, _ = pg
    store, catalog, raw = verified(tmp_path, mutate_document=mutate)
    with api().CorpusLoader(conn, store, catalog, meili=MeiliHTTP().client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
    assert conn.execute("SELECT metadata->'literal_escape' FROM judgments").fetchone()[
        0
    ] == {r"\u0000": [r"example \u0000", "ż"]}


@pytest.mark.parametrize("bad", ["nul", "nonfinite"])
def test_invalid_decoded_metadata_is_rejected_before_copy(pg, tmp_path, bad):
    def mutate(row):
        meta = json.loads(row["metadata"])
        meta["invalid"] = ["prefix\x00suffix" if bad == "nul" else float("nan")]
        row["metadata"] = json.dumps(meta)

    conn, _ = pg
    store, catalog, raw = verified(tmp_path, mutate_document=mutate)
    with (
        pytest.raises(ValueError),
        api().CorpusLoader(conn, store, catalog, meili=MeiliHTTP().client()) as loader,
    ):
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
    assert conn.execute("SELECT count(*) FROM judgments").fetchone() == (0,)


def test_app_settings_and_upsert_preserve_finalized_corpus_count(
    pg, tmp_path, monkeypatch
):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "vertex")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-multilingual-embedding-002")
    from app.services.meilisearch_config import (
        JUDGMENT_SYNC_COLUMNS,
        MEILISEARCH_INDEX_SETTINGS,
        transform_judgment_for_meilisearch,
    )
    from psycopg.rows import dict_row

    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    remote = MeiliHTTP()
    client = remote.client()
    with api().CorpusLoader(conn, store, catalog, meili=client) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
        assert api("finalize").finalize(loader, maintenance_memory_mb=32) == "ready"
    # Use the real startup settings and real transform used for normal upserts.
    # The HTTP boundary stores/replaces the document exactly as Meili would.
    remote.filters = list(MEILISEARCH_INDEX_SETTINGS["filterableAttributes"])
    with conn.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute(
            psycopg.sql.SQL("SELECT {} FROM judgments").format(
                psycopg.sql.SQL(",").join(
                    psycopg.sql.Identifier(name.strip())
                    for name in JUDGMENT_SYNC_COLUMNS.split(",")
                )
            )
        ).fetchone()
    client.upload([transform_judgment_for_meilisearch(row)])
    client.verify_count(raw["config_hash"], 1)


def test_final_count_scan_respects_remaining_deadline(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(tmp_path)
    with api().CorpusLoader(conn, store, catalog, meili=MeiliHTTP().client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
        conn.execute("""CREATE FUNCTION public.slow_corpus_gate() RETURNS boolean LANGUAGE plpgsql
            VOLATILE AS $$ BEGIN PERFORM pg_sleep(2); RETURN true; END $$""")
        policies = conn.execute(
            "SELECT polname FROM pg_policy WHERE polrelid='judgments'::regclass"
        ).fetchall()
        for (name,) in policies:
            conn.execute(
                psycopg.sql.SQL("DROP POLICY {} ON judgments").format(
                    psycopg.sql.Identifier(name)
                )
            )
        conn.execute(
            "CREATE POLICY slow_corpus_count ON judgments FOR SELECT TO juddges_loader USING(slow_corpus_gate())"
        )
        conn.execute("ALTER TABLE judgments FORCE ROW LEVEL SECURITY")
        with pytest.raises(psycopg.errors.QueryCanceled, match="statement timeout"):
            api("finalize").finalize(loader, max_seconds=1)
        assert conn.execute("SELECT ready FROM juddges_corpus.profile").fetchone() == (
            False,
        )


def test_meili_count_uses_the_same_remaining_deadline():
    import time

    observed = []

    def handle(request):
        observed.append(request.extensions["timeout"]["read"])
        return httpx.Response(
            200, json={"results": [], "total": 0, "offset": 0, "limit": 0}
        )

    client = api().MeiliClient(
        "https://gateway.invalid/ingest/meili/",
        "key",
        "id",
        "secret",
        transport=httpx.MockTransport(handle),
    )
    client.checked = True
    client.verify_count("a" * 64, 0, deadline=time.monotonic() + 0.2)
    assert len(observed) == 1 and 0 < observed[0] <= 0.2
    with pytest.raises(TimeoutError, match="checkpoint|deadline"):
        client.verify_count("a" * 64, 0, deadline=time.monotonic() - 1)
    assert len(observed) == 1


def test_metadata_only_document_survives_copy_meili_and_finalization(pg, tmp_path):
    conn, _ = pg
    store, catalog, raw = verified(
        tmp_path, mutate_document=lambda doc: doc.update(full_text="")
    )
    remote = MeiliHTTP()
    with api().CorpusLoader(conn, store, catalog, meili=remote.client()) as loader:
        loader.begin_run()
        loader.load_part(raw["units"][0]["unit_id"])
        assert api("finalize").finalize(loader) == "ready"
        assert conn.execute(
            "SELECT source_id, full_text, embedding, metadata->'custom' FROM judgments"
        ).fetchone() == (
            "/doc/39FBE5DB00",
            "",
            None,
            {"keep": [1, "ż"]},
        )
        assert conn.execute("SELECT count(*) FROM document_chunks").fetchone() == (0,)
        assert next(iter(remote.documents.values()))["full_text"] == ""
        conn.execute("UPDATE judgments SET full_text='substituted'")
        with pytest.raises(ValueError, match="count"):
            api("finalize").finalize(loader)


def test_superseded_pilot_cannot_mutate_current_full_run(pg, tmp_path):
    conn, url = pg
    store, full, raw = verified(tmp_path, units=2)
    units = raw["units"][:1]
    data = dict(raw, units=units, **totals(units))
    tag = release_tag("pilot", raw["config"])
    descriptor = store.put(tag, json_file(tmp_path / "pilot", "catalog.json", data))
    store.seal(tag)
    pilot = api().read_catalog(
        store, tag, descriptor["sha256"], tmp_path / "pilot-read"
    )
    remote = MeiliHTTP()

    def open_run(catalog):
        return api().CorpusLoader(conn, store, catalog, meili=remote.client())

    def snapshot():
        return (
            conn.execute("SELECT * FROM juddges_corpus.profile").fetchall(),
            conn.execute(
                "SELECT * FROM juddges_corpus.runs ORDER BY run_id"
            ).fetchall(),
            indexes(conn),
            options(conn),
        )

    def reject_stale():
        before = snapshot()
        for method in (
            lambda stale: api("finalize").finalize(stale),
            lambda stale: api("finalize").finalize(stale, restore_only=True),
            lambda stale: stale.load_part(units[0]["unit_id"]),
            lambda stale: stale.begin_run(),
        ):
            with pytest.raises(ValueError, match="current"), open_run(pilot) as stale:
                method(stale)
            assert snapshot() == before
        result = subprocess.run(
            [
                shutil.which("psql"),
                url,
                "-X",
                "-v",
                "ON_ERROR_STOP=1",
                "-v",
                f"run_id={pilot.sha256}",
                "-v",
                f"catalog_sha256={pilot.sha256}",
                "-v",
                "maintenance_memory_mb=32",
                "-f",
                str(ROOT / "deploy/synology/sql/corpus-indexes.sql"),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode and "current" in result.stderr
        assert snapshot() == before

    with open_run(pilot) as loader:
        loader.begin_run()
        loader.load_part(units[0]["unit_id"])
        assert api("finalize").finalize(loader) == "ready"
    with open_run(full) as loader:
        assert loader.begin_run() == "loading"
    reject_stale()
    with open_run(full) as loader:
        assert loader.begin_run() == "loading"
        loader.load_part(raw["units"][1]["unit_id"])
    reject_stale()
    with open_run(full) as loader:
        assert loader.begin_run() == "loading"
        assert api("finalize").finalize(loader) == "ready"
    reject_stale()
