-- Executed only by /opt/juddges/corpus-indexes.sh in the existing PG container.
-- psql autocommit is intentional: each CREATE and each VACUUM is a checkpoint.
-- This process can outlive Actions. It never sets corpus readiness to true.
\set ON_ERROR_STOP on
\set VERBOSITY terse
SET application_name = 'juddges-corpus-maintenance';
SET statement_timeout = 0;
SET idle_in_transaction_session_timeout = '120s';
SET lock_timeout = '30s';
SET synchronous_commit = on;
SET max_parallel_maintenance_workers = 0;
SET search_path = public, pg_catalog;
SELECT set_config('juddges.corpus_run_id', :'run_id', false),
       set_config('juddges.catalog_sha256', :'catalog_sha256', false),
       set_config('juddges.maintenance_memory_mb', :'maintenance_memory_mb', false);
SELECT pg_try_advisory_lock(20922899968247123) AS acquired \gset
\if :acquired
\else
  \echo 'A corpus loader or maintenance process already holds the advisory lock.'
  \quit 0
\endif

DO $gate$
DECLARE
    run juddges_corpus.runs%ROWTYPE;
    profile juddges_corpus.profile%ROWTYPE;
    expected record;
    index_item jsonb;
    existing_oid oid;
    actual_documents bigint;
    actual_empty bigint;
    actual_chunks bigint;
    memory_mb integer := current_setting('juddges.maintenance_memory_mb')::integer;
BEGIN
    IF current_user <> 'juddges_loader' OR memory_mb NOT BETWEEN 16 AND 512 THEN
        RAISE EXCEPTION 'maintenance requires juddges_loader and 16..512 MiB';
    END IF;
    SELECT * INTO run FROM juddges_corpus.runs
        WHERE run_id=current_setting('juddges.corpus_run_id');
    IF NOT FOUND OR run.catalog_sha256 IS DISTINCT FROM current_setting('juddges.catalog_sha256') THEN
        RAISE EXCEPTION 'missing run or exact catalog checksum mismatch';
    END IF;
    SELECT * INTO profile FROM juddges_corpus.profile WHERE singleton;
    IF NOT FOUND OR profile.current_run_id IS DISTINCT FROM run.run_id THEN
        RAISE EXCEPTION 'requested run is not the current corpus run';
    END IF;
    IF profile.config_hash IS DISTINCT FROM run.catalog->>'config_hash'
       OR profile.config IS DISTINCT FROM run.catalog->'config'
       OR profile.model IS DISTINCT FROM run.catalog->'config'->>'model'
       OR profile.dimensions <> 768
       OR (run.catalog->'config'->>'dimensions')::integer <> 768 THEN
        RAISE EXCEPTION 'loaded corpus configuration differs from catalog';
    END IF;
    -- expected_parts is written by Python from core.digest(unit), while saving
    -- the exact verified catalog. jsonb::text is NOT that canonical JSON codec.
    IF jsonb_typeof(run.expected_parts) IS DISTINCT FROM 'array'
       OR jsonb_array_length(run.expected_parts)=0
       OR jsonb_array_length(run.expected_parts) <> jsonb_array_length(run.catalog->'units') THEN
        RAISE EXCEPTION 'missing exact expected-part checksum witness';
    END IF;
    IF (SELECT count(DISTINCT value->>'unit_id') FROM jsonb_array_elements(run.expected_parts))
       <> jsonb_array_length(run.expected_parts) THEN
        RAISE EXCEPTION 'duplicate expected corpus unit';
    END IF;
    FOR expected IN SELECT * FROM jsonb_to_recordset(run.expected_parts)
        AS p(unit_id text,manifest_sha256 text,documents bigint,chunks bigint)
    LOOP
        IF expected.manifest_sha256 !~ '^[0-9a-f]{64}$' OR NOT EXISTS (
            SELECT 1 FROM jsonb_array_elements(run.catalog->'units') unit
            WHERE unit->>'unit_id'=expected.unit_id
              AND (unit->>'documents')::bigint=expected.documents
              AND (unit->>'chunks')::bigint=expected.chunks
              AND unit->>'config_hash'=profile.config_hash
              AND unit->'config'=profile.config
        ) OR NOT EXISTS (
            SELECT 1 FROM juddges_corpus.parts part
            WHERE part.config_hash=profile.config_hash AND part.unit_id=expected.unit_id
              AND part.manifest_sha256=expected.manifest_sha256
              AND part.documents=expected.documents AND part.chunks=expected.chunks
              AND part.pg_loaded AND part.meili_loaded
        ) THEN
            RAISE EXCEPTION 'incomplete PostgreSQL/Meili part or manifest checksum mismatch';
        END IF;
    END LOOP;
    IF (SELECT count(*) FROM juddges_corpus.parts WHERE config_hash=profile.config_hash)
       <> jsonb_array_length(run.expected_parts) THEN
        RAISE EXCEPTION 'unexpected corpus parts outside catalog';
    END IF;
    SELECT count(*),count(*) FILTER (WHERE octet_length(full_text)=0 AND embedding IS NULL)
        INTO actual_documents,actual_empty FROM public.judgments
        WHERE metadata->>'corpus_config_hash'=profile.config_hash;
    SELECT count(*) INTO actual_chunks FROM public.document_chunks c
        JOIN public.judgments j ON j.id=c.document_id
        WHERE j.metadata->>'corpus_config_hash'=profile.config_hash;
    IF actual_empty IS DISTINCT FROM (run.catalog->>'metadata_only_documents')::bigint
       OR actual_documents <> (run.catalog->>'documents')::bigint
       OR actual_chunks <> (run.catalog->>'chunks')::bigint
       OR actual_documents <> (SELECT sum((value->>'documents')::bigint) FROM jsonb_array_elements(run.expected_parts))
       OR actual_chunks <> (SELECT sum((value->>'chunks')::bigint) FROM jsonb_array_elements(run.expected_parts)) THEN
        RAISE EXCEPTION 'actual PostgreSQL counts differ from complete catalog';
    END IF;
    IF jsonb_array_length(run.table_options) <> 2 OR EXISTS (
        SELECT 1 FROM jsonb_array_elements(run.table_options) item
        WHERE item->>'schema' <> 'public' OR item->>'table' NOT IN ('judgments','document_chunks')
    ) THEN
        RAISE EXCEPTION 'invalid saved corpus table options';
    END IF;
    FOR index_item IN SELECT value FROM jsonb_array_elements(run.index_definitions)
    LOOP
        IF index_item->>'schema' <> 'public'
           OR index_item->>'table' NOT IN ('judgments','document_chunks') THEN
            RAISE EXCEPTION 'saved index is outside the corpus';
        END IF;
        existing_oid := to_regclass(format('%I.%I',index_item->>'schema',index_item->>'name'));
        IF existing_oid IS NOT NULL AND pg_get_indexdef(existing_oid) IS DISTINCT FROM index_item->>'definition' THEN
            RAISE EXCEPTION 'existing index differs from begin_run snapshot';
        END IF;
    END LOOP;
    UPDATE juddges_corpus.profile SET ready=false,updated_at=now() WHERE singleton;
    UPDATE juddges_corpus.runs SET status='finalizing',maintenance_complete=false,finished_at=NULL
        WHERE run_id=run.run_id;
END
$gate$;

SELECT set_config('maintenance_work_mem', :'maintenance_memory_mb' || 'MB', false);

-- Restore only the two autovacuum options touched by COPY. Other reloptions
-- (fillfactor, scale factors, etc.) were never changed by the loader.
WITH tables AS (
    SELECT value AS item FROM juddges_corpus.runs,
        LATERAL jsonb_array_elements(table_options)
    WHERE run_id=current_setting('juddges.corpus_run_id')
), options AS (
    SELECT item, option_name, (
        SELECT split_part(value,'=',2) FROM jsonb_array_elements_text(COALESCE(NULLIF(item->source_field,'null'::jsonb),'[]'::jsonb))
        WHERE split_part(value,'=',1)='autovacuum_enabled'
    ) AS original
    FROM tables CROSS JOIN (VALUES ('autovacuum_enabled','reloptions'),
        ('toast.autovacuum_enabled','toast_reloptions')) AS fields(option_name,source_field)
)
SELECT CASE WHEN original IS NULL
    THEN format('ALTER TABLE %I.%I RESET (%s)',item->>'schema',item->>'table',option_name)
    ELSE format('ALTER TABLE %I.%I SET (%s=%L)',item->>'schema',item->>'table',option_name,original)
    END FROM options
\gexec

WITH saved AS (
    SELECT value AS item FROM juddges_corpus.runs,
        LATERAL jsonb_array_elements(index_definitions)
    WHERE run_id=current_setting('juddges.corpus_run_id')
), inspected AS (
    SELECT item,to_regclass(format('%I.%I',item->>'schema',item->>'name')) AS existing_oid FROM saved
)
SELECT CASE WHEN existing_oid IS NULL THEN item->>'definition'
    ELSE format('DROP INDEX %I.%I; %s',item->>'schema',item->>'name',item->>'definition') END
    FROM inspected
    WHERE existing_oid IS NULL OR NOT (SELECT indisvalid FROM pg_index WHERE indexrelid=existing_oid)
    ORDER BY item->>'schema',item->>'name'
\gexec

-- These may also take longer than an Actions job. Keep them in the detached
-- container process, outside transaction blocks, before the durable marker.
VACUUM (ANALYZE) public.judgments;
VACUUM (ANALYZE) public.document_chunks;
DO $complete$
DECLARE item jsonb; index_oid oid;
BEGIN
    FOR item IN SELECT value FROM juddges_corpus.runs,
        LATERAL jsonb_array_elements(index_definitions)
        WHERE run_id=current_setting('juddges.corpus_run_id')
    LOOP
        index_oid := to_regclass(format('%I.%I',item->>'schema',item->>'name'));
        IF index_oid IS NULL OR pg_get_indexdef(index_oid) IS DISTINCT FROM item->>'definition'
           OR NOT (SELECT indisvalid FROM pg_index WHERE indexrelid=index_oid) THEN
            RAISE EXCEPTION 'required corpus index is missing or invalid';
        END IF;
    END LOOP;
    UPDATE juddges_corpus.runs SET maintenance_complete=true
        WHERE run_id=current_setting('juddges.corpus_run_id');
END
$complete$;
SELECT pg_advisory_unlock(20922899968247123);
