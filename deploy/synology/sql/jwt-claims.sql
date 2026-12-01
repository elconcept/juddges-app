-- GoTrue creates the legacy helpers during its own migrations. PostgREST 13
-- puts the JWT in one JSON setting. Apply after GoTrue has finished.
CREATE OR REPLACE FUNCTION auth.uid() RETURNS uuid LANGUAGE sql STABLE AS $$
 SELECT (nullif(current_setting('request.jwt.claims', true), '')::jsonb ->> 'sub')::uuid
$$;
CREATE OR REPLACE FUNCTION auth.role() RETURNS text LANGUAGE sql STABLE AS $$
 SELECT nullif(current_setting('request.jwt.claims', true), '')::jsonb ->> 'role'
$$;
