-- ISOLATED LOCAL-SOCKET RESTORED PUBLIC CLUSTER ONLY; psql -X -q.
-- Never execute this against an existing application cluster.
\set ON_ERROR_STOP on
\getenv pg_pw POSTGRES_PASSWORD
\getenv auth_pw AUTH_DB_PASSWORD
\getenv rest_pw PGRST_DB_PASSWORD
\getenv app_pw RUNTIME_DB_PASSWORD
\getenv load_pw CORPUS_DATABASE_PASSWORD
\getenv expected_config OFFSITE_CONFIG_HASH
\getenv expected_catalog OFFSITE_CATALOG_SHA256
\getenv expected_ledger OFFSITE_LEDGER_JSON
BEGIN;
SELECT set_config('offsite.config_hash', :'expected_config', true) AS ignored \gset
SELECT set_config('offsite.catalog_sha256', :'expected_catalog', true) AS ignored \gset
SELECT set_config('offsite.ledger', :'expected_ledger', true) AS ignored \gset
DO $check$
DECLARE
    profile juddges_corpus.profile%ROWTYPE;
    run juddges_corpus.runs%ROWTYPE;
    ledger jsonb;
BEGIN
    IF current_user<>'postgres' OR current_database()<>'postgres' THEN
        RAISE EXCEPTION 'unexpected bootstrap database or role';
    END IF;
    SELECT * INTO STRICT profile FROM juddges_corpus.profile WHERE singleton;
    SELECT * INTO STRICT run FROM juddges_corpus.runs WHERE run_id=profile.current_run_id;
    SELECT jsonb_agg(jsonb_build_object('name',name,'sha',sha) ORDER BY name) INTO ledger FROM juddges_deploy.migrations;
    IF NOT profile.ready OR run.status<>'ready' OR NOT run.maintenance_complete
       OR profile.config_hash<>current_setting('offsite.config_hash')
       OR run.catalog_sha256<>current_setting('offsite.catalog_sha256')
       OR ledger IS DISTINCT FROM current_setting('offsite.ledger')::jsonb THEN
        RAISE EXCEPTION 'restored corpus identity or migration ledger mismatch';
    END IF;
    IF EXISTS (SELECT 1 FROM pg_authid WHERE rolpassword IS NOT NULL)
       OR EXISTS (SELECT 1 FROM pg_roles WHERE rolcanlogin AND rolname<>'postgres')
       OR (SELECT count(*) FROM pg_roles WHERE rolname IN
          ('postgres','authenticator','supabase_auth_admin','juddges_runtime','juddges_loader'))<>5 THEN
        RAISE EXCEPTION 'restored cluster was not sealed or was already bootstrapped';
    END IF;
END
$check$;
ALTER ROLE postgres LOGIN PASSWORD :'pg_pw';
ALTER ROLE supabase_auth_admin LOGIN PASSWORD :'auth_pw';
ALTER ROLE authenticator LOGIN PASSWORD :'rest_pw';
ALTER ROLE juddges_runtime LOGIN PASSWORD :'app_pw';
ALTER ROLE juddges_loader LOGIN PASSWORD :'load_pw';
COMMIT;
