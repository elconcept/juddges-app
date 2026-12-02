-- EXTERNAL DISPOSABLE BUILDER ONLY. Run as postgres with psql -X -Atq.
-- OFFSITE_FRESH_BUILDER_ID is the UUID recorded at fresh initdb, never a reused
-- production cluster. Current empty rows cannot prove absence of private WAL.
-- Stop every writer first. Capture stdout only when psql exits successfully,
-- then stop PostgreSQL cleanly before pack. Do not execute this against a NAS.
\set ON_ERROR_STOP on
\getenv builder_id OFFSITE_FRESH_BUILDER_ID
BEGIN;
SELECT set_config('offsite.builder_id', :'builder_id', true) AS ignored \gset

DO $audit$
DECLARE
    relation record;
    has_rows boolean;
    profile juddges_corpus.profile%ROWTYPE;
    run juddges_corpus.runs%ROWTYPE;
    documents bigint;
    chunks bigint;
    foreign_documents bigint;
    allowed text[] := ARRAY[
        'public.judgments', 'public.document_chunks',
        'juddges_corpus.profile', 'juddges_corpus.runs', 'juddges_corpus.parts',
        'juddges_deploy.migrations', 'auth.schema_migrations',
        'public.extraction_schemas', 'public.schema_versions',
        'public.dashboard_precomputed_stats', 'public.doc_type_stats'
    ];
BEGIN
    PERFORM current_setting('offsite.builder_id')::uuid;
    IF current_user <> 'postgres' OR current_database() <> 'postgres'
       OR current_setting('server_version_num')::integer / 10000 <> 16 THEN
        RAISE EXCEPTION 'expected disposable PostgreSQL 16 postgres database/role';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_stat_activity WHERE backend_type='client backend' AND pid<>pg_backend_pid()) THEN
        RAISE EXCEPTION 'stop all other database clients before public seed sealing';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_database WHERE datname NOT IN ('postgres','template0','template1'))
       OR EXISTS (SELECT 1 FROM pg_tablespace WHERE pg_tablespace_location(oid)<>'')
       OR EXISTS (SELECT 1 FROM pg_foreign_server)
       OR EXISTS (SELECT 1 FROM pg_subscription)
       OR EXISTS (SELECT 1 FROM pg_largeobject_metadata) THEN
        RAISE EXCEPTION 'unexpected databases, tablespaces, external connections or large objects';
    END IF;
    IF current_setting('archive_mode') <> 'off' OR current_setting('primary_conninfo') <> ''
       OR current_setting('restore_command') <> '' THEN
        RAISE EXCEPTION 'archiving and recovery connections must be disabled';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_database WHERE datname='postgres'
               AND datcollversion IS DISTINCT FROM pg_database_collation_actual_version(oid)) THEN
        RAISE EXCEPTION 'database collation version mismatch';
    END IF;
    IF (SELECT extversion FROM pg_extension WHERE extname='vector') IS DISTINCT FROM '0.8.2'
       OR EXISTS (SELECT 1 FROM pg_index WHERE NOT indisvalid OR NOT indisready) THEN
        RAISE EXCEPTION 'pgvector version or physical index readiness mismatch';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname !~ '^pg_' AND rolname NOT IN
        ('postgres','anon','authenticated','service_role','authenticator',
         'supabase_auth_admin','juddges_runtime','juddges_loader')) THEN
        RAISE EXCEPTION 'unexpected role in public builder';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_authid WHERE rolpassword IS NOT NULL AND rolname NOT IN
        ('postgres','authenticator','supabase_auth_admin','juddges_runtime','juddges_loader')) THEN
        RAISE EXCEPTION 'unexpected credentialed role in public builder';
    END IF;

    SELECT * INTO STRICT profile FROM juddges_corpus.profile WHERE singleton;
    SELECT * INTO STRICT run FROM juddges_corpus.runs WHERE run_id=profile.current_run_id;
    IF NOT profile.ready OR run.status<>'ready' OR NOT run.maintenance_complete
       OR run.catalog->>'config_hash' IS DISTINCT FROM profile.config_hash
       OR run.catalog->'config' IS DISTINCT FROM profile.config OR profile.dimensions<>768 THEN
        RAISE EXCEPTION 'current corpus run is not finalized and ready';
    END IF;
    SELECT count(*), count(*) FILTER (WHERE metadata->>'corpus_config_hash' IS DISTINCT FROM profile.config_hash)
      INTO documents, foreign_documents FROM public.judgments;
    SELECT count(*) INTO chunks FROM public.document_chunks;
    IF foreign_documents<>0 OR documents<>(run.catalog->>'documents')::bigint
       OR chunks<>(run.catalog->>'chunks')::bigint
       OR EXISTS (SELECT 1 FROM juddges_corpus.parts
                  WHERE config_hash<>profile.config_hash OR NOT pg_loaded OR NOT meili_loaded)
       OR (SELECT COALESCE(sum(p.documents),0) FROM juddges_corpus.parts p)<>documents
       OR (SELECT COALESCE(sum(p.chunks),0) FROM juddges_corpus.parts p)<>chunks THEN
        RAISE EXCEPTION 'public corpus counts/markers/receipts disagree';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM juddges_deploy.migrations)
       OR EXISTS (SELECT 1 FROM juddges_deploy.migrations WHERE name !~ '^[0-9]{14}_[a-zA-Z0-9_-]+\.sql$' OR sha !~ '^[0-9a-f]{64}$') THEN
        RAISE EXCEPTION 'missing or malformed migration ledger';
    END IF;

    -- Only the two immutable public base schemas and their first versions may
    -- be present. All user-created schemas/versions/fields must be absent.
    IF EXISTS (SELECT 1 FROM public.extraction_schemas
        WHERE id NOT IN ('3b6f1c2e-5a4d-4e8b-9c1a-0b5e7d2f4a01','3b6f1c2e-5a4d-4e8b-9c1a-0b5e7d2f4a02') OR user_id IS NOT NULL)
       OR EXISTS (SELECT 1 FROM public.schema_versions
        WHERE schema_id NOT IN ('3b6f1c2e-5a4d-4e8b-9c1a-0b5e7d2f4a01','3b6f1c2e-5a4d-4e8b-9c1a-0b5e7d2f4a02')
           OR version_number<>1 OR user_id IS NOT NULL OR session_id IS NOT NULL) THEN
        RAISE EXCEPTION 'non-public schema editor state exists';
    END IF;
    FOR relation IN
        SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
         WHERE c.relkind IN ('r','p','m') AND n.nspname !~ '^pg_' AND n.nspname<>'information_schema'
         ORDER BY n.nspname,c.relname
    LOOP
        IF (relation.nspname||'.'||relation.relname)=ANY(allowed) THEN CONTINUE; END IF;
        EXECUTE format('SELECT EXISTS(SELECT 1 FROM %I.%I LIMIT 1)', relation.nspname, relation.relname) INTO has_rows;
        IF has_rows THEN
            RAISE EXCEPTION 'non-public relation is not empty: %.%', relation.nspname, relation.relname;
        END IF;
    END LOOP;
END
$audit$;

-- These are disposable builder credentials only. A production cluster must
-- never reach this script: old pages/WAL can retain deleted private values.
ALTER ROLE postgres LOGIN PASSWORD NULL;
ALTER ROLE authenticator NOLOGIN PASSWORD NULL;
ALTER ROLE supabase_auth_admin NOLOGIN PASSWORD NULL;
ALTER ROLE juddges_runtime NOLOGIN PASSWORD NULL;
ALTER ROLE juddges_loader NOLOGIN PASSWORD NULL;
DO $sealed$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_authid WHERE rolpassword IS NOT NULL) THEN
        RAISE EXCEPTION 'credential verifier remains in public builder';
    END IF;
END
$sealed$;

SELECT jsonb_build_object(
    'format','juddges-public-seed-audit-v1',
    'fresh_builder_id',current_setting('offsite.builder_id'),
    'system_identifier',(SELECT system_identifier::text FROM pg_control_system()),
    'postgres_major',16, 'pgvector_version','0.8.2',
    'sealed',true, 'private_relations_empty',true,
    'current_run_id',p.current_run_id, 'config',p.config, 'config_hash',p.config_hash,
    'catalog',r.catalog, 'catalog_sha256',r.catalog_sha256,
    'documents',(r.catalog->>'documents')::bigint, 'chunks',(r.catalog->>'chunks')::bigint,
    'database_locale',(SELECT jsonb_build_object('collate',datcollate,'ctype',datctype,
        'provider',datlocprovider,'version',datcollversion) FROM pg_database WHERE datname=current_database()),
    'migrations',(SELECT jsonb_agg(jsonb_build_object('name',name,'sha',sha) ORDER BY name) FROM juddges_deploy.migrations)
) AS audit_receipt FROM juddges_corpus.profile p JOIN juddges_corpus.runs r ON r.run_id=p.current_run_id
WHERE p.singleton \gset
COMMIT;
\echo :audit_receipt
