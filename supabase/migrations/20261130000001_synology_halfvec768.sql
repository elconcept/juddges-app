-- Optional deployment profile: the upstream BGE/1024 install is unchanged
-- unless its migrator explicitly sets juddges.deployment_profile=synology-vertex.
-- This is a fresh vector-space migration. Existing non-null embeddings are
-- rejected, never truncated or reinterpreted as another model's coordinates.
DO $migration$
DECLARE
    item record;
    populated boolean;
    definition text;
BEGIN
    IF current_setting('juddges.deployment_profile', true) IS DISTINCT FROM 'synology-vertex' THEN
        RETURN;
    END IF;

    -- Exclude writers before inspecting old vectors. A previously uncommitted
    -- vector must become visible to the guard, never be nulled by conversion.
    LOCK TABLE public.judgments, public.document_chunks, public.reasoning_lines
        IN ACCESS EXCLUSIVE MODE;

    FOR item IN
        SELECT * FROM (VALUES ('judgments','embedding'),
            ('document_chunks','embedding'),
            ('reasoning_lines','legal_question_embedding'),
            ('reasoning_lines','avg_embedding')) AS fields(tbl,col)
    LOOP
        IF (SELECT format_type(atttypid,atttypmod) FROM pg_attribute
            WHERE attrelid=format('public.%I',item.tbl)::regclass AND attname=item.col)
             = 'halfvec(768)' THEN
            CONTINUE;
        END IF;
        EXECUTE format('SELECT EXISTS(SELECT 1 FROM public.%I WHERE %I IS NOT NULL LIMIT 1)', item.tbl,item.col) INTO populated;
        IF populated THEN
            RAISE EXCEPTION 'existing embeddings in %.% require explicit re-embedding', item.tbl,item.col USING ERRCODE='55000';
        END IF;
    END LOOP;

    FOR item IN
        SELECT ni.nspname, ci.relname
        FROM pg_index i JOIN pg_class ci ON ci.oid=i.indexrelid
        JOIN pg_class t ON t.oid=i.indrelid
        JOIN pg_namespace nt ON nt.oid=t.relnamespace
        JOIN pg_namespace ni ON ni.oid=ci.relnamespace
        JOIN pg_am am ON am.oid=ci.relam
        WHERE nt.nspname='public' AND t.relname IN ('judgments','document_chunks','reasoning_lines') AND am.amname='hnsw'
    LOOP
        EXECUTE format('DROP INDEX %I.%I',item.nspname,item.relname);
    END LOOP;

    FOR item IN
        SELECT * FROM (VALUES ('judgments','embedding'),
            ('document_chunks','embedding'),
            ('reasoning_lines','legal_question_embedding'),
            ('reasoning_lines','avg_embedding')) AS fields(tbl,col)
    LOOP
        IF (SELECT format_type(atttypid,atttypmod) FROM pg_attribute
            WHERE attrelid=format('public.%I',item.tbl)::regclass AND attname=item.col)
             <> 'halfvec(768)' THEN
            EXECUTE format('ALTER TABLE public.%I ALTER COLUMN %I TYPE halfvec(768) USING NULL::halfvec(768)',item.tbl,item.col);
        END IF;
    END LOOP;

    -- Reuse the already-applied audited bodies, retaining signatures, argument
    -- names and EXECUTE ACLs. In particular PostgREST still accepts vector JSON.
    FOR item IN
        SELECT p.oid, p.proname FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
        WHERE n.nspname='public' AND p.proname IN
            ('search_chunks_by_embedding','search_judgments_hybrid',
             'search_judgments_by_embedding','update_judgment_embedding')
    LOOP
        definition := pg_get_functiondef(item.oid);
        definition := replace(definition,'halfvec(1024)','halfvec(768)');
        definition := replace(definition,'vector(1024)','halfvec(768)');
        definition := replace(definition,'c.embedding::halfvec(768)','c.embedding');
        definition := regexp_replace(definition,'<=> query_embedding([^:]|$)',
            '<=> query_embedding::halfvec(768)\1','g');
        EXECUTE definition;
    END LOOP;

    CREATE INDEX idx_document_chunks_embedding_halfvec ON public.document_chunks
        USING hnsw (embedding halfvec_cosine_ops) WITH (m=16,ef_construction=64);
    CREATE INDEX idx_judgments_embedding ON public.judgments
        USING hnsw (embedding halfvec_cosine_ops) WITH (m=16,ef_construction=64);
    CREATE INDEX idx_rl_legal_question_embedding ON public.reasoning_lines
        USING hnsw (legal_question_embedding halfvec_cosine_ops) WITH (m=16,ef_construction=64);

    ALTER TABLE public.document_chunks ADD COLUMN IF NOT EXISTS byte_start bigint;
    ALTER TABLE public.document_chunks ADD COLUMN IF NOT EXISTS byte_end bigint;
    CREATE UNIQUE INDEX IF NOT EXISTS idx_judgments_corpus_source
        ON public.judgments(source_id) WHERE metadata ? 'corpus_config_hash';

    CREATE SCHEMA IF NOT EXISTS juddges_corpus;
    REVOKE ALL ON SCHEMA juddges_corpus FROM PUBLIC, anon, authenticated;
    CREATE TABLE IF NOT EXISTS juddges_corpus.profile (
        singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton),
        config_hash text NOT NULL CHECK(length(config_hash)=64),
        config jsonb NOT NULL,
        model text NOT NULL,
        dimensions integer NOT NULL CHECK(dimensions=768),
        ready boolean NOT NULL DEFAULT false,
        updated_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE TABLE IF NOT EXISTS juddges_corpus.runs (
        run_id text PRIMARY KEY,
        catalog_sha256 text NOT NULL,
        catalog jsonb NOT NULL,
        status text NOT NULL DEFAULT 'loading'
            CHECK(status IN ('loading','finalizing','ready','failed')),
        index_definitions jsonb NOT NULL DEFAULT '[]',
        table_options jsonb NOT NULL DEFAULT '[]',
        expected_parts jsonb NOT NULL DEFAULT '[]',
        maintenance_complete boolean NOT NULL DEFAULT false,
        started_at timestamptz NOT NULL DEFAULT now(),
        finished_at timestamptz
    );
    ALTER TABLE juddges_corpus.runs ADD COLUMN IF NOT EXISTS expected_parts jsonb NOT NULL DEFAULT '[]';
    ALTER TABLE juddges_corpus.runs ADD COLUMN IF NOT EXISTS maintenance_complete boolean NOT NULL DEFAULT false;
    CREATE TABLE IF NOT EXISTS juddges_corpus.parts (
        config_hash text NOT NULL,
        unit_id text NOT NULL,
        manifest_sha256 text NOT NULL,
        documents bigint NOT NULL CHECK(documents>=0),
        chunks bigint NOT NULL CHECK(chunks>=0),
        pg_loaded boolean NOT NULL DEFAULT false,
        meili_loaded boolean NOT NULL DEFAULT false,
        loaded_at timestamptz,
        PRIMARY KEY(config_hash,unit_id)
    );
    REVOKE ALL ON ALL TABLES IN SCHEMA juddges_corpus FROM PUBLIC,anon,authenticated;
    IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname='juddges_loader') THEN
        ALTER SCHEMA juddges_corpus OWNER TO juddges_loader;
        ALTER TABLE public.judgments OWNER TO juddges_loader;
        ALTER TABLE public.document_chunks OWNER TO juddges_loader;
        ALTER TABLE juddges_corpus.profile OWNER TO juddges_loader;
        ALTER TABLE juddges_corpus.runs OWNER TO juddges_loader;
        ALTER TABLE juddges_corpus.parts OWNER TO juddges_loader;
        -- The table owner must recreate saved indexes after the bulk COPY.
        GRANT USAGE, CREATE ON SCHEMA public TO juddges_loader;
    END IF;
    IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname='juddges_runtime') THEN
        GRANT USAGE ON SCHEMA public,juddges_corpus TO juddges_runtime;
        GRANT SELECT ON public.judgments,public.document_chunks,juddges_corpus.profile TO juddges_runtime;
        FOR item IN
            SELECT p.oid::regprocedure AS signature
            FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
            WHERE n.nspname='public' AND p.proname IN
                ('search_chunks_by_embedding','search_judgments_hybrid',
                 'search_judgments_by_embedding')
        LOOP
            EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO juddges_runtime',item.signature);
        END LOOP;
        DROP POLICY IF EXISTS juddges_runtime_read_corpus ON public.judgments;
        CREATE POLICY juddges_runtime_read_corpus ON public.judgments FOR SELECT TO juddges_runtime USING(true);
        DROP POLICY IF EXISTS juddges_runtime_read_chunks ON public.document_chunks;
        CREATE POLICY juddges_runtime_read_chunks ON public.document_chunks FOR SELECT TO juddges_runtime USING(true);
    END IF;
END
$migration$;
