-- This file runs once, only in a fresh official PostgreSQL data directory.
\set ON_ERROR_STOP on
\getenv auth_pw AUTH_DB_PASSWORD
\getenv rest_pw PGRST_DB_PASSWORD
\getenv app_pw RUNTIME_DB_PASSWORD
\getenv load_pw CORPUS_DATABASE_PASSWORD
BEGIN;
CREATE ROLE anon NOLOGIN;
CREATE ROLE authenticated NOLOGIN;
CREATE ROLE service_role NOLOGIN BYPASSRLS;
CREATE ROLE authenticator LOGIN NOINHERIT PASSWORD :'rest_pw';
GRANT anon, authenticated, service_role TO authenticator;
CREATE ROLE supabase_auth_admin LOGIN NOINHERIT PASSWORD :'auth_pw';
CREATE ROLE juddges_runtime LOGIN NOINHERIT PASSWORD :'app_pw';
CREATE ROLE juddges_loader LOGIN NOINHERIT PASSWORD :'load_pw';
CREATE SCHEMA auth AUTHORIZATION supabase_auth_admin;
ALTER ROLE supabase_auth_admin SET search_path = auth, public;
CREATE SCHEMA juddges_deploy AUTHORIZATION postgres;
REVOKE ALL ON SCHEMA juddges_deploy FROM PUBLIC;
CREATE TABLE juddges_deploy.migrations(name text PRIMARY KEY, sha text NOT NULL, applied_at timestamptz DEFAULT now());
CREATE SCHEMA juddges_corpus AUTHORIZATION juddges_loader;
REVOKE ALL ON SCHEMA juddges_corpus FROM PUBLIC;
GRANT USAGE ON SCHEMA public, auth TO anon, authenticated, service_role;
CREATE EXTENSION vector;
CREATE EXTENSION pg_trgm;
CREATE EXTENSION unaccent;
CREATE PUBLICATION supabase_realtime;
ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public GRANT ALL ON TABLES TO anon, authenticated, service_role;
ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public GRANT ALL ON SEQUENCES TO anon, authenticated, service_role;
ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public GRANT EXECUTE ON FUNCTIONS TO anon, authenticated, service_role;
COMMIT;
