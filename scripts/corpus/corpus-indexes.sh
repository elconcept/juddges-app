#!/bin/bash
# Launched detached by the existing Portainer Docker proxy, as user postgres.
# All arguments are non-secret identifiers; libpq reads the inherited secret.
set -euo pipefail
[[ $# == 5 ]]
run_id=$1
catalog_sha256=$2
maintenance_memory_mb=$3
database=$4
sql_sha256=$5
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]
[[ "$catalog_sha256" =~ ^[0-9a-f]{64}$ && "$sql_sha256" =~ ^[0-9a-f]{64}$ ]]
[[ "$maintenance_memory_mb" =~ ^[0-9]+$ ]]
(( maintenance_memory_mb >= 16 && maintenance_memory_mb <= 512 ))
[[ "$database" =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ ]]
printf '%s  %s\n' "$sql_sha256" /opt/juddges/corpus-indexes.sql | sha256sum --check --status
export PGHOST=127.0.0.1 PGPORT=5432 PGUSER=juddges_loader PGDATABASE="$database"
export PGPASSWORD="${CORPUS_DATABASE_PASSWORD:?CORPUS_DATABASE_PASSWORD is required}"
export PGAPPNAME=juddges-corpus-maintenance
unset POSTGRES_PASSWORD AUTH_DB_PASSWORD PGRST_DB_PASSWORD RUNTIME_DB_PASSWORD
umask 077
mkdir -p "${PGDATA:?}/corpus-maintenance"
exec >> "$PGDATA/corpus-maintenance/$run_id.log" 2>&1
exec psql -X --no-password -v ON_ERROR_STOP=1 \
  -v "run_id=$run_id" -v "catalog_sha256=$catalog_sha256" \
  -v "maintenance_memory_mb=$maintenance_memory_mb" \
  -f /opt/juddges/corpus-indexes.sql
