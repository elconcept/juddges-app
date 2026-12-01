FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db AS sql
COPY deploy/synology/render_migrations.py /render.py
COPY supabase/migrations /migrations
RUN test -f /migrations/20261130000001_synology_halfvec768.sql && python /render.py /migrations > /migrate.sql
FROM pgvector/pgvector:0.8.2-pg16-bookworm@sha256:00ba258a66dac104fd5171074a0084462a64a1369d8513f3d0a634e2f24d15bc
COPY deploy/synology/sql/00-bootstrap.sql /docker-entrypoint-initdb.d/
COPY --from=sql /migrate.sql /opt/juddges/migrate.sql
COPY deploy/synology/sql/jwt-claims.sql deploy/synology/sql/runtime-grants.sql /opt/juddges/
COPY deploy/synology/sql/corpus-indexes.sql /opt/juddges/corpus-indexes.sql
COPY --chmod=0755 scripts/corpus/corpus-indexes.sh /opt/juddges/corpus-indexes.sh
