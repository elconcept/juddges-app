# JuDDGES on Synology

## Free hosted compute, minimal NAS work

The current deployment target is a homelab using free hosted compute and
promotional cloud resources. Build images, prepare and embed the corpus, load
the initial PostgreSQL/Meili datasets and build their indexes outside the NAS.
The intended first install restores a ready public-corpus snapshot sequentially
into new empty paths. Query embeddings also run remotely. The existing direct
COPY/finalize instructions below describe the older implementation; they are
not the selected initial full-corpus deployment route.

The snapshot route is being implemented and must pass a restore test before
installation. Use a cleanly stopped complete PostgreSQL cluster and a native
Meili snapshot with identical image versions; a SQL dump or Meili dump would
rebuild indexes on the NAS. Never put production users, sessions, credentials
or an existing private database into public corpus assets.

## Prepare the NAS

Reuse the verified Portainer endpoint, writable volume and existing cloudflared network. Keep their identifiers in private operator configuration. Check capacity only as a boundary protecting existing services; free RAM/CPU is not a target allocation. The stack requires Docker Compose with service-health and successful-completion dependencies. PostgreSQL, GoTrue, PostgREST, nginx, Meilisearch, FastAPI, Celery solo and Redis are the eight running services. A ninth container applies migrations and exits; after snapshot restore it must honor the restored migration ledger.

For the selected snapshot route, create a **new parent directory** for a seed
version and a separate Redis leaf. Do not pre-create the restore destination or
its PostgreSQL/Meili children: the restore tool refuses every existing target.
Set the disk floor from the measured manifest plus staging and operating reserve;
temporary corpus construction and index-build space belongs on the builder.

```bash
python3 preflight.py --disk-bytes "$REQUIRED_DISK_BYTES" --ram-bytes "$REQUIRED_RAM_BYTES" \
  "$SEED_PARENT_PATH" "$REDIS_DATA_PATH"
```

Preflight accepts an inventoried ext filesystem and sets and verifies NoCoW on
Btrfs. New descendants inherit the Btrfs `C` attribute. The offsite restore then
creates a nonexistent child such as `$SEED_PARENT_PATH/generation-001`; after
its isolated activation succeeds, set `PG_DATA_PATH` to its `postgres` child
and `MEILI_DATA_PATH` to its `meili` child. See the exact manifest verification,
restore and activation steps in [the offsite plan](../OFFSITE_SNAPSHOT_PLAN.md).
Both restored services must remain stopped until the Compose deployment.

The restore owns permissions for the exact image UIDs; do not apply a blanket
ownership change to PostgreSQL. Point the ADC mount at a real read-only
credential file readable by container UID 1000. Remote E5 currently requires a
service-account ADC file for its ID token; the legacy Vertex client supports
its existing ADC methods. Validate the selected images and any DSM-specific
seccomp behavior during the small serving smoke, without rebuilding indexes.

## Configure and deploy

Generate once with `python3 credentials.py /secure/location/.env.secrets`. The file contains independent random application/DB passwords, correctly encoded DSNs and matching HS256 anonymous/service-role JWTs. Supply measured resource variables, origins, paths and secrets using [.env.example](.env.example). Keep the generated values for redeployments. Configure SMTP delivery for confirmation, invitations and recovery, and the Google OAuth client with the SDK callback `$SDK_ORIGIN/auth/v1/callback`. Optional service integrations use their own credentials.

Deploy the activated ready-data generation through the existing authenticated
Portainer management connection, using its intended endpoint, a new unique
stack name and the private environment above. Use the exact digests from the
successful public image build. Verify image pull access on that endpoint;
authenticated CI pull alone does not establish public GHCR visibility. The
management connection must be able to check occupied network aliases and bind
the stack name/ID/endpoint before creation or update. Keep its credentials in
that connection.

Initial COPY, Meili synchronization, HNSW/GIN construction and VACUUM belong
to the external builder described in [the offsite plan](../OFFSITE_SNAPSHOT_PLAN.md).
NAS deployment uses the verified, activated snapshot paths. The older
`bulk-load-finalize` workflow is a separate compatibility path, outside this
ready-data deployment procedure.

Set the embedding environment to the exact accepted catalog. For the CPU E5
route, both backend and worker need `EMBEDDING_PROVIDER=remote-e5`,
`EMBEDDING_MODEL=intfloat/multilingual-e5-base`, the full `CORPUS_CONFIG_HASH`,
and the private query service's HTTPS origin in `E5_QUERY_URL`. The mounted ADC
service account needs permission to invoke that service. Query inference runs
there; the NAS image contains no E5 weights or ONNX runtime. Corpus reads check
the full hash before the remote request and hold their shared lock through
retrieval. Meili remains lexical and does not request embeddings.
Full-corpus startup performs only metadata GET requests to validate the
existing Meili index against PostgreSQL's finalized current catalog. It stops
on a mismatch, preserving the prepared index settings. Repair takes place on
the external builder before another ready-data generation is restored.

The legacy default is Vertex `text-multilingual-embedding-002`; explicitly
select that provider/model only for a matching Vertex catalog. The two vector
spaces cannot be interchanged. The E5 graph and actual remote CPU must pass
qualification before a full CPU run or production query traffic.

Run the public image build and disposable stack smoke before deployment. It
exercises GoTrue signup through its admin API, real password and refresh grants,
logout, anonymous isolation and two-user PostgREST writes. Record the created
Portainer stack ID; subsequent updates must preserve the private environment
and match that ID, name, endpoint and stack type. Validate the actual serving
stack separately after Portainer accepts it.

The init script creates only the schema, roles and extensions needed by real GoTrue. After GoTrue migrates `auth.users`, psql installs JSON JWT claim helpers, takes a session advisory lock, requires the Synology GUC and applies the ordered migration chain. Each file and checksum commit together. The loader login owns its corpus objects. Runtime can read the corpus and maintain its private checkpoint/cache tables. PostgreSQL listens exclusively on Docker networks. Celery uses one solo process and local Redis. Configure the DSM Task Scheduler to enqueue the monthly partition roll on day 25 using the deployed worker container:

```bash
worker=$(docker ps -q --filter "label=com.docker.compose.project=$PORTAINER_STACK_NAME" --filter label=com.docker.compose.service=worker)
test "$(echo "$worker" | wc -w)" -eq 1 && docker exec "$worker" celery -A app.workers.celery_app call maintenance.roll_app_events_partitions --queue maintenance
```

Configure consent-aware digest jobs when a Resend sender is available, following the upstream daily/weekly schedules in `backend/app/workers.py`. Keep full Meili reindex/Beat disabled during bulk load.

## Cloudflare, Vercel and Pages

1. Add a **new HTTP hostname** to the existing tunnel, targeting `http://juddges-nas-http:8080`, and protect it with Access. The ready-data route needs application HTTP ingress; PostgreSQL is reached by the backend on Docker's private network. Use the actual external Docker network in `TUNNEL_NETWORK`. The gateway resolves its private upstreams by the `juddges-private-*` aliases. Portainer checks occupied aliases before applying the stack. Give the Worker HTTP Service Auth and apply the approved Google identity rule to the appropriate human-facing hostname. Preserve every existing tunnel route.
2. Deploy `deploy/edge/wrangler.jsonc` to the selected Workers account. Set `SITE_ORIGIN` and `TUNNEL_ORIGIN` to exact HTTPS origins without trailing slashes. Bind `BACKEND_API_KEY`, `SUPABASE_ANON_KEY`, `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` using Worker secrets. Add the approved SDK hostname as the Worker's custom domain. Keep the SDK hostname distinct from the tunnel hostname. Provider callbacks and email verification land on the SDK URL. The Worker forwards the authenticated Next BFF key, SDK JWTs and SSE response streams.
3. Connect the fork to Vercel, production branch pointing at the reviewed deploy commit, project root **frontend**, framework **Next.js**, Node **22.x**. Enable **Include source files outside of the Root Directory in the Build Step** for release notes. Set `NEXT_PUBLIC_SUPABASE_URL=$SDK_ORIGIN`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`, `API_BASE_URL=$SDK_ORIGIN/backend`, `NEXT_PUBLIC_API_BASE_URL=$SDK_ORIGIN/backend`, `NEXT_PUBLIC_SITE_URL=$SITE_ORIGIN` and the server-only `BACKEND_API_KEY`. For per-visitor anonymous quotas, verify on the deployed Vercel ingress that it overwrites client-supplied `X-Forwarded-For` and the leftmost value is the actual visitor address, including requests traversing any custom proxy. Only after verifying that property, set the Vercel server environment variable `TRUSTED_PROXY=true` and redeploy. The BFF then derives `X-RateLimit-Client-IP`; the Worker forwards it to the backend only with the matching BFF key. Leave the setting unset when the ingress header is unverified. Set the applicable contact-mail and Sentry settings if enabled. Verify login, email callback/recovery, SSR cookie refresh, signed-in corpus search, RAG/SSE and `/changelog` on the deployed app.
4. Set repository **Pages → Build and deployment → GitHub Actions**. Dispatch the existing **Deploy docs** workflow on the same reviewed commit. The **Polish corpus ingest** page checks the current profile’s census/pilot/catalog against public release SHA-256 digests at build time. Re-run the docs build after publishing or finalizing a batch. No secondary Pages deployment is needed.
