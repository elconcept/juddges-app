-- Keep the identity of the sole run allowed to mutate shared corpus state.
DO $migration$
BEGIN
    IF current_setting('juddges.deployment_profile', true) IS DISTINCT FROM 'synology-vertex' THEN
        RETURN;
    END IF;
    PERFORM pg_advisory_xact_lock(20922899968247123);
    ALTER TABLE juddges_corpus.profile ADD COLUMN current_run_id text
        REFERENCES juddges_corpus.runs(run_id);
    -- Legacy begin_run admitted new catalogs only after the previous run was ready.
    -- Bind the last admission; never infer ownership from the old run's current status.
    IF EXISTS (
        SELECT 1 FROM juddges_corpus.runs r JOIN juddges_corpus.profile p
        ON r.catalog->>'config_hash'=p.config_hash
        WHERE r.started_at = (SELECT max(r2.started_at) FROM juddges_corpus.runs r2
                              WHERE r2.catalog->>'config_hash'=p.config_hash)
        GROUP BY p.config_hash HAVING count(*) > 1
    ) THEN
        RAISE EXCEPTION 'ambiguous legacy corpus owner: reconcile tied run start times before migration';
    END IF;
    UPDATE juddges_corpus.profile p SET current_run_id=(
        SELECT run_id FROM juddges_corpus.runs r
        WHERE r.catalog->>'config_hash'=p.config_hash ORDER BY started_at DESC LIMIT 1
    );
END
$migration$;
