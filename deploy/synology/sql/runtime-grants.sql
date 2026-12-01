\set ON_ERROR_STOP on
BEGIN;
DO $$ BEGIN
 IF (SELECT format_type(atttypid, atttypmod) FROM pg_attribute
     WHERE attrelid='public.document_chunks'::regclass AND attname='embedding')
     IS DISTINCT FROM 'halfvec(768)' THEN
    RAISE EXCEPTION 'Synology halfvec(768) migration missing';
 END IF;
END $$;
-- The upstream private-state migration enables RLS on the six runtime tables.
-- Ownership lets the library manage only its own tables and version upgrades.
ALTER SCHEMA juddges_private OWNER TO juddges_runtime;
ALTER TABLE juddges_private.checkpoint_migrations OWNER TO juddges_runtime;
ALTER TABLE juddges_private.checkpoints OWNER TO juddges_runtime;
ALTER TABLE juddges_private.checkpoint_blobs OWNER TO juddges_runtime;
ALTER TABLE juddges_private.checkpoint_writes OWNER TO juddges_runtime;
ALTER TABLE juddges_private.full_llm_cache OWNER TO juddges_runtime;
ALTER TABLE juddges_private.full_md5_llm_cache OWNER TO juddges_runtime;
COMMIT;
