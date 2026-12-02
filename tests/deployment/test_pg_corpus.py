"""Real PostgreSQL contracts. Requires a dedicated local, throwaway server."""

import contextlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = ROOT / "supabase/migrations/20261130000001_synology_halfvec768.sql"
VECTOR = "[1," + ",".join(["0"] * 767) + "]"


@pytest.fixture(scope="module")
def database():
    dsn = os.getenv("JUDDGES_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("JUDDGES_TEST_DATABASE_URL must point to a disposable local server")
    options = conninfo_to_dict(dsn)
    assert options.get("host") in {"127.0.0.1", "localhost", "::1"}
    psql = shutil.which("psql")
    assert psql, "psql is required to apply upstream migrations with meta-commands"
    name = "juddges_synology_contract"
    with psycopg.connect(
        make_conninfo(dsn, dbname="postgres"), autocommit=True
    ) as admin:
        admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {name}")
        for role in ["juddges_loader", "juddges_runtime"]:
            if not admin.execute(
                "SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)
            ).fetchone():
                admin.execute(
                    psycopg.sql.SQL("CREATE ROLE {} LOGIN").format(
                        psycopg.sql.Identifier(role)
                    )
                )
    url = make_conninfo(dsn, dbname=name)
    paths = [ROOT / "backend/tests/db/bootstrap_supabase.sql"]
    paths += sorted((ROOT / "supabase/migrations").glob("*.sql"))
    for path in paths:
        result = subprocess.run(
            [psql, url, "-X", "-v", "ON_ERROR_STOP=1", "-f", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"{path.name}: {result.stderr}"
    yield url


@pytest.fixture
def conn(database):
    with psycopg.connect(database, autocommit=True) as connection:
        connection.execute("BEGIN")
        try:
            yield connection
        finally:
            connection.execute("ROLLBACK")


def apply_profile(conn):
    conn.execute("SET LOCAL juddges.deployment_profile = 'synology-vertex'")
    if OVERLAY.exists():
        conn.execute(OVERLAY.read_text())


def type_of(conn, table, column):
    return conn.execute(
        "SELECT format_type(a.atttypid,a.atttypmod) FROM pg_attribute a WHERE a.attrelid=%s::regclass AND a.attname=%s",
        (table, column),
    ).fetchone()[0]


def seed(conn):
    conn.execute(
        "INSERT INTO juddges_corpus.profile(singleton,config_hash,config,model,dimensions,ready) VALUES(true,%s,'{}',%s,768,true)",
        ("a" * 64, "text-multilingual-embedding-002"),
    )
    doc = UUID("11111111-1111-5111-8111-111111111111")
    conn.execute(
        "INSERT INTO judgments(id,case_number,jurisdiction,full_text,source_id,decision_date,metadata,embedding) VALUES(%s,'II SA 1/20','PL','Nieważność decyzji podatkowej','/doc/39FBE5DB09','2020-01-02',%s,%s::halfvec)",
        (
            doc,
            json.dumps(
                {"court_type": "administrative_court", "corpus_config_hash": "a" * 64}
            ),
            VECTOR,
        ),
    )
    conn.execute(
        "INSERT INTO document_chunks(id,document_id,chunk_index,chunk_text,language,embedding) VALUES('22222222-2222-5222-8222-222222222222',%s,0,'Nieważność decyzji podatkowej','pl',%s::halfvec)",
        (doc, VECTOR),
    )


def test_default_chain_stays_1024_without_profile_opt_in(conn):
    assert type_of(conn, "judgments", "embedding") == "vector(1024)"


def test_profile_physically_stores_all_vectors_as_halfvec768(conn):
    apply_profile(conn)
    for table, column in [
        ("judgments", "embedding"),
        ("document_chunks", "embedding"),
        ("reasoning_lines", "avg_embedding"),
        ("reasoning_lines", "legal_question_embedding"),
    ]:
        assert type_of(conn, table, column) == "halfvec(768)"


def test_lexical_chunk_query_uses_gin_index(conn):
    apply_profile(conn)
    seed(conn)
    conn.execute("SET LOCAL enable_seqscan=off")
    plan = conn.execute(
        "EXPLAIN (FORMAT JSON) SELECT id FROM document_chunks "
        "WHERE to_tsvector('simple', chunk_text) "
        "@@ websearch_to_tsquery('simple', %s)",
        ("nieważność",),
    ).fetchone()[0]
    assert "idx_document_chunks_text_search" in json.dumps(plan)


def test_profile_refuses_to_silently_cut_existing_vectors(conn):
    original = "[1," + ",".join(["0"] * 1023) + "]"
    conn.execute(
        "INSERT INTO judgments(case_number,jurisdiction,full_text,embedding) VALUES('old','PL','treść',%s::vector)",
        (original,),
    )
    with pytest.raises(psycopg.Error, match="existing embeddings"):
        apply_profile(conn)


def test_profile_waits_for_writer_before_checking_old_vectors(database):
    """An uncommitted old vector must become visible before the guard scans."""
    original = "[1," + ",".join(["0"] * 1023) + "]"
    doc_id = UUID("33333333-3333-5333-8333-333333333333")
    with (
        psycopg.connect(database) as writer,
        psycopg.connect(database, autocommit=True) as migrator,
        psycopg.connect(database, autocommit=True) as observer,
    ):
        writer.execute(
            "INSERT INTO judgments(id,case_number,jurisdiction,full_text,embedding) "
            "VALUES(%s,'concurrent-old','PL','treść',%s::vector)",
            (doc_id, original),
        )

        def migrate():
            migrator.execute("BEGIN")
            try:
                apply_profile(migrator)
            except psycopg.Error as error:
                return str(error)
            finally:
                migrator.execute("ROLLBACK")
            return None

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(migrate)
                try:
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        waiting = observer.execute(
                            "SELECT wait_event_type FROM pg_stat_activity WHERE pid=%s",
                            (migrator.info.backend_pid,),
                        ).fetchone()
                        if waiting and waiting[0] == "Lock":
                            break
                        assert not pending.done(), (
                            "migration did not wait for the writer"
                        )
                        time.sleep(0.01)
                    else:
                        pytest.fail(
                            "migration never reached the conflicting table lock"
                        )
                finally:
                    # Release either implementation's lock, including on assertion failure.
                    writer.commit()
                result = pending.result(timeout=5)
            assert result and "existing embeddings" in result
            assert observer.execute(
                "SELECT embedding IS NOT NULL, vector_dims(embedding) "
                "FROM judgments WHERE id=%s",
                (doc_id,),
            ).fetchone() == (True, 1024)
        finally:
            writer.execute("DELETE FROM judgments WHERE id=%s", (doc_id,))
            writer.commit()


def test_rpc_and_hnsw_use_the_768_storage(conn):
    apply_profile(conn)
    seed(conn)
    row = conn.execute(
        "SELECT chunk_text FROM search_chunks_by_embedding(%s::vector,0.1,10,'pl','PL',false)",
        (VECTOR,),
    ).fetchone()
    assert row == ("Nieważność decyzji podatkowej",)
    assert conn.execute(
        "SELECT case_number FROM search_judgments_by_embedding(%s::vector,0.1,10,'PL')",
        (VECTOR,),
    ).fetchone() == ("II SA 1/20",)
    conn.execute("SET LOCAL enable_seqscan=off")
    plan = conn.execute(
        "EXPLAIN (FORMAT JSON) SELECT id FROM document_chunks ORDER BY embedding <=> %s::halfvec(768) LIMIT 1",
        (VECTOR,),
    ).fetchone()[0]
    assert "idx_document_chunks_embedding_halfvec" in json.dumps(plan)


def test_full_corpus_engine_executes_hybrid_sql_with_real_filters(conn, database):
    from app.search_v2.engine import ChunkFilters
    from app.search_v2.pg_engine import PgVectorEngine, PgVectorSettings
    from psycopg.rows import dict_row

    apply_profile(conn)
    seed(conn)
    conn.row_factory = dict_row
    subject = PgVectorEngine(
        PgVectorSettings(database),
        embed_query=lambda _: [1.0] + [0.0] * 767,
        connect=lambda *_a, **_kw: contextlib.nullcontext(conn),
    )
    results = subject.search(
        "nieważność", 10, 0.5, filters=ChunkFilters(court_type=["administrative_court"])
    )
    assert results[0][0].judgment_id == "/doc/39FBE5DB09"
    assert (
        subject.search(
            "nieważność", 10, 0.5, filters=ChunkFilters(court_type=["ordinary_court"])
        )
        == []
    )
    assert (
        subject.get_judgment("/doc/39FBE5DB09")["full_text"]
        == "Nieważność decyzji podatkowej"
    )


def test_runtime_role_can_read_profile_and_corpus_under_rls(conn, database):
    from app.search_v2.pg_engine import PgVectorEngine, PgVectorSettings
    from psycopg.rows import dict_row

    apply_profile(conn)
    seed(conn)
    conn.execute("SET LOCAL ROLE juddges_runtime")
    conn.row_factory = dict_row
    subject = PgVectorEngine(
        PgVectorSettings(database),
        connect=lambda *_a, **_kw: contextlib.nullcontext(conn),
    )
    assert subject.search("nieważność", 10, 0)[0][0].judgment_id == "/doc/39FBE5DB09"


def test_runtime_can_validate_prebuilt_meili_with_only_current_run_metadata(database, monkeypatch):
    """Authenticate as runtime and execute the real startup JOIN under its grants."""
    import asyncio

    import httpx

    for key, value in {
        "FULL_CORPUS_BACKEND": "pgvector", "EMBEDDING_PROVIDER": "vertex",
        "EMBEDDING_MODEL": "text-multilingual-embedding-002", "EMBEDDING_DIMENSION": "768",
        "LLM_PROVIDER": "openai", "OPENAI_API_KEY": "test-only",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    from app.services.meilisearch_config import setup_meilisearch_index
    from app.services.search import MeiliSearchService

    options = conninfo_to_dict(database)
    name = "juddges_startup_" + uuid4().hex[:12]
    password = "runtime-contract-" + uuid4().hex
    with psycopg.connect(make_conninfo(database, dbname="postgres"), autocommit=True) as cluster:
        previous = cluster.execute("SELECT rolpassword FROM pg_authid WHERE rolname='juddges_runtime'").fetchone()[0]
        created = False
        try:
            cluster.execute(psycopg.sql.SQL("ALTER ROLE juddges_runtime PASSWORD {}").format(psycopg.sql.Literal(password)))
            cluster.execute(psycopg.sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                psycopg.sql.Identifier(name), psycopg.sql.Identifier(options["dbname"])))
            created = True
            admin_dsn = make_conninfo(database, dbname=name)
            runtime_dsn = make_conninfo(admin_dsn, user="juddges_runtime", password=password)
            with psycopg.connect(admin_dsn) as admin:
                apply_profile(admin)
                admin.execute((ROOT / "supabase/migrations/20261130000002_synology_current_corpus_run.sql").read_text())
                seed(admin)
                admin.execute(
                    "INSERT INTO juddges_corpus.runs(run_id,catalog_sha256,catalog,status,maintenance_complete) "
                    "VALUES('startup-run',%s,%s::jsonb,'ready',true)",
                    ("b" * 64, json.dumps({"config_hash": "a" * 64, "config": {}, "documents": 1})),
                )
                admin.execute("UPDATE juddges_corpus.profile SET current_run_id='startup-run'")
            with psycopg.connect(runtime_dsn, autocommit=True) as runtime_conn:
                assert runtime_conn.execute("SELECT session_user,current_user").fetchone() == ("juddges_runtime", "juddges_runtime")
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    runtime_conn.execute("SELECT run_id FROM juddges_corpus.runs")
            # Preserve the surrounding test transaction while executing every
            # real SQL statement from the idempotent runtime grant script.
            grant_sql = "\n".join(line for line in (ROOT / "deploy/synology/sql/runtime-grants.sql").read_text().splitlines()
                                  if not line.startswith("\\") and line.strip() not in {"BEGIN;", "COMMIT;"})
            with psycopg.connect(admin_dsn) as admin:
                admin.execute(grant_sql)
                admin.execute(grant_sql)
            monkeypatch.setenv("DATABASE_URL", runtime_dsn)
            requests = []

            def handle(request):
                requests.append(request)
                assert request.method == "GET"
                suffix = request.url.path.removeprefix("/indexes/judgments")
                if suffix == "/documents":
                    assert request.url.params["filter"] == f'corpus_config_hash = "{"a" * 64}"'
                    assert request.url.params["limit"] == "0"
                return httpx.Response(200, json={
                    "": {"uid": "judgments", "primaryKey": "id"},
                    "/settings": {"embedders": {}, "searchableAttributes": ["full_text"], "filterableAttributes": ["corpus_config_hash"]},
                    "/stats": {"numberOfDocuments": 1, "isIndexing": False},
                    "/documents": {"results": [], "total": 1},
                }[suffix])

            async def validate():
                service = MeiliSearchService(base_url="http://meili.test", api_key="test-only", admin_key="test-only", index_name="judgments")
                service._http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
                try:
                    assert await setup_meilisearch_index(service)
                finally:
                    await service.aclose()

            asyncio.run(validate())
            assert len(requests) == 4
            with psycopg.connect(runtime_dsn, autocommit=True) as runtime_conn:
                for column in ("run_id", "catalog", "status", "maintenance_complete"):
                    assert runtime_conn.execute("SELECT has_column_privilege('juddges_corpus.runs',%s,'SELECT')", (column,)).fetchone()[0]
                assert not runtime_conn.execute("SELECT has_table_privilege('juddges_corpus.runs','SELECT')").fetchone()[0]
                for statement in ("SELECT index_definitions FROM juddges_corpus.runs", "SELECT * FROM juddges_corpus.runs",
                                  "UPDATE juddges_corpus.runs SET status='failed'", "DELETE FROM juddges_corpus.runs"):
                    with pytest.raises(psycopg.errors.InsufficientPrivilege):
                        runtime_conn.execute(statement)
        finally:
            if created:
                cluster.execute(psycopg.sql.SQL("DROP DATABASE {} WITH (FORCE)").format(psycopg.sql.Identifier(name)))
            cluster.execute(psycopg.sql.SQL("ALTER ROLE juddges_runtime PASSWORD {}").format(psycopg.sql.Literal(previous)))


def test_runtime_can_call_existing_rag_rpcs_and_loader_can_restore_indexes(conn):
    apply_profile(conn)
    seed(conn)
    conn.execute("SET LOCAL ROLE juddges_runtime")
    for function in (
        "search_chunks_by_embedding",
        "search_judgments_by_embedding",
        "search_judgments_hybrid",
    ):
        assert (
            conn.execute(
                psycopg.sql.SQL("SELECT count(*) FROM public.{}(%s::vector)").format(
                    psycopg.sql.Identifier(function)
                ),
                (VECTOR,),
            ).fetchone()[0]
            == 1
        )
    conn.execute("RESET ROLE")
    conn.execute("SET LOCAL ROLE juddges_loader")
    conn.execute("DROP INDEX public.idx_document_chunks_text_search")
    conn.execute(
        "CREATE INDEX idx_document_chunks_text_search ON public.document_chunks "
        "USING gin(to_tsvector('simple', chunk_text))"
    )
