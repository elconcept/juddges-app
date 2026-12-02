# Offsite snapshot implementation plan

> **For agentic workers:** use `superpowers:executing-plans` or `superpowers:subagent-driven-development` task by task; use focused tests and `verification-before-completion`. Publication and infrastructure execution are separate from implementing these tools.

**Goal:** Build the PostgreSQL and Meilisearch indexes once on an external builder, then install their complete ready state on a new NAS deployment with sequential transfer, verification, decompression and a short credential bootstrap.

**Architecture:** Transfer the entire cleanly stopped PostgreSQL cluster and a native Meilisearch snapshot. A checksummed manifest binds their corpus/catalog identity, image digests, migration ledger and sizes. Restore into a newly created destination; bootstrap credentials and import the native snapshot with isolated one-shot containers using the same images.

**Tech stack:** Small Python standard-library tools, PostgreSQL 16/pgvector 0.8.2, Meilisearch 1.49.0, Docker CLI, exact linux/amd64 Bookworm image digests from the accepted build receipt.

**Spec:** The deployment requirement is a first-install public corpus seed. Preserve all physical indexes and the existing migration ledger; no COPY, CREATE INDEX, corpus finalizer, Meili dump import or full VACUUM on the NAS. This plan complements `deploy/CPU_IMPLEMENTATION_PLAN.md`; an E5 seed requires its exact independent corpus profile and matching remote query encoder.

## Global constraints

- The builder starts from fresh disposable storage and never receives production PGDATA, accounts, chats, secrets, ADC or historical WAL. Removing rows/passwords later does not remove their history from physical files.
- Only public corpus data, corpus receipts, migration metadata and explicitly audited public migration seed rows may be nonempty. Unknown nonempty relations stop sealing. No ordinary application services or users write into the builder.
- Archive all PGDATA, including `pg_wal`, `pg_xact`, catalogs and physical indexes, after `pg_controldata` reports `shut down`. Reject `postmaster.pid`, recovery/backup state and all filesystem links; external tablespaces/WAL are unsupported.
- Preserve the same PostgreSQL/Meili image digests and amd64 architecture. A matching tag, major version or distro name alone is insufficient. Preserve the migration ledger; do not rerun index-building migration bodies manually.
- Input manifests and every part require SHA256 verification. Stream archives; never concatenate a second full PostgreSQL archive on the NAS.
- Destination must not exist, including as an empty directory or symlink. No overwrite, automatic deletion, Compose edits or path switching. Interrupted extraction remains explicitly incomplete and requires a different new destination.
- Native Meili import is sequential and uses the frozen settings; no settings PATCH or reindex operation runs during restore. All bootstrap containers have no external network or published ports.
- No production credentials enter the public bundle. Role passwords are NULL in the seed; app roles are NOLOGIN. PostgreSQL retains local postgres LOGIN so isolated bootstrap works. Fresh target passwords are supplied locally and never printed or placed in command arguments.

## Review focus

Archive traversal/links and nonempty destinations; mismatched parts or image digests; an incomplete or running PG cluster; false public-data claims and stale audits; interrupted state/space exhaustion without damaging existing data. Focused tests cover these inputs using actual temporary files and archive streams.

## 1. External builder contract

Use the already verified image digests for a fresh isolated builder. Create auth schema with disposable configuration, apply the immutable migrator once, stop auth, then load only the pinned public corpus. Complete PostgreSQL HNSW/GIN, full counts and VACUUM externally. Complete Meili tasks and final settings externally. The PG ready/current-run/catalog identity and Meili corpus marker/count must agree.

Run the loader and finalizer with `--offsite-builder` on the external host. Set `PGHOST` to `127.0.0.1` or `::1`, and set `PGPORT`, `PGDATABASE`, `PGUSER=juddges_loader` and `PGPASSWORD` for the builder's PostgreSQL. Set `OFFSITE_MEILI_URL` to a literal loopback URL with an explicit port, such as `http://127.0.0.1:7700`, and set the disposable `MEILI_MASTER_KEY` in the local environment. For E5, install `scripts/corpus/requirements-cpu-load.txt` and stage the SHA-verified tokenizer in `CORPUS_CPU_MODEL_DIR`. Point the GitHub store at the repository publishing the catalog with `GITHUB_REPOSITORY`, `GITHUB_SHA` and `GH_TOKEN`.

```bash
python -m scripts.corpus.load --offsite-builder \
  --catalog-tag "$CATALOG_TAG" --catalog-sha256 "$CATALOG_SHA256"
python -m scripts.corpus.finalize --offsite-builder \
  --catalog-tag "$CATALOG_TAG" --catalog-sha256 "$CATALOG_SHA256" \
  --maintenance-memory-mb "$OFFSITE_MAINTENANCE_MEMORY_MB" \
  --parallel-workers "$OFFSITE_PARALLEL_WORKERS" \
  --max-seconds "$OFFSITE_FINALIZE_MAX_SECONDS"
```

Use the immutable `catalog.json` asset SHA-256. Repeat the load with the same tag and SHA until `remaining` is zero. Set the three finalizer variables for the builder within the supported bounds of 16–65,536 MiB maintenance memory, 0–16 parallel workers and 0–172,800 seconds per invocation. Give the run a positive time budget. Each index's `CREATE INDEX` must fit in the remaining time. A timed-out build restarts that index on retry and retains indexes already committed. The finalizer rebuilds HNSW/GIN, checks both stores and runs `VACUUM (FREEZE, ANALYZE)` on the builder. Record the fresh-cluster provenance and require `ready` before sealing the seed.

A public seed needs a recorded fresh-initdb provenance and a reviewed audit. The tools can validate current relational state, role state, hashes and cluster identity; they cannot prove that arbitrary filesystem pages never held private information. Therefore copying an existing cluster into the builder is forbidden even if every current private table is empty. A caller-provided audit is a trusted builder receipt, not a cryptographic proof of historical absence.

## 2. Owned files and interfaces

| File | Responsibility |
| --- | --- |
| `deploy/offsite/seed.py` | `pack`, `verify`, `download`, `restore`; strict metadata/part validation; bounded stream splitting/joining; safe regular-file/directory extraction; no-overwrite state and space checks. |
| `deploy/offsite/runtime.py` | Exact-image offline `pg_controldata` check; isolated local-socket credential bootstrap; native Meili snapshot import into fresh data; no corpus indexing or live application mutation. |
| `deploy/offsite/meili_snapshot.py` | Loopback-only snapshot request/poll; verify version, settings, corpus marker/count and idle task state; produce a receipt without key material. |
| `deploy/offsite/seal_public_seed.sql` | Explicit public-data audit and credential sealing on the external disposable builder; report corpus/ledger/cluster identity without verifier values. |
| `deploy/offsite/bootstrap_restored.sql` | Re-enable only the expected roles with fresh passwords; preserve schema/ledger; run only inside the isolated restored cluster. |
| `deploy/offsite/pilot.py` | Disposable hosted-runner integration pilot with explicitly synthetic public text/vectors, exact tested images and a new isolated Compose project. No real corpus, release publication or NAS/GCP access. |
| `deploy/offsite/tests/` | Focused filesystem/archive/manifest/state and command-boundary tests; no NAS/GCP access. |

All entrypoints use local paths or public HTTPS artifacts. They do not publish releases, create infrastructure, operate Portainer, change Compose or start an agent on the NAS.

## 3. Bundle and state contract

The versioned manifest binds source revision, exact corpus config and catalog hashes, PostgreSQL system identifier/major/checksum state, image references, migration-ledger checksum, public-seed audit and Meili snapshot receipt. Each stream has ordered part names, byte counts and SHA256 values plus a whole-stream SHA256. The PostgreSQL stream is a gzip-compressed tar of the complete cluster; the Meili stream is the unmodified native snapshot. Default part size is 1,400,000,000 bytes, below the existing corpus artifact limit of 1,500,000,000 bytes.

Public metadata includes measured unpacked bytes and ownership. Before extraction require currently free space for extracted PG, imported Meili, the staged native snapshot and an explicit operating reserve (10 GiB by default). Verified parts already on that filesystem have already reduced its free space and are not counted twice. Before the download, include the parts too. Do not infer the final size from vector dimensions alone. Baseline chunk counts from another embedding profile are not E5 counts.

Restore states are `extracting`, `restored`, `bootstrapping`, `ready`, or `failed`, stored outside PGDATA. `restored` means byte verification/extraction succeeded; it does not mean database startup or credentials were validated. `ready` requires actual isolated runtime steps and means these two new volumes are activated and stopped. The normal application smoke test and separately authorized Compose cutover still follow. A failed operation never removes another path or pretends to be ready.

## 4. Implementation tasks

### Task A — safe complete-cluster bundle and restore

- [x] Write focused tests that fail before implementation: full PG/WAL round trip, ordering/whole-stream checksum, wrong manifest hash, corrupt/missing/truncated/duplicate parts, traversal, links/special files, symlink ancestors, existing target, declared-size overflow, insufficient space, interrupted state and digest mismatch.
- [x] Implement `seed.py` with explicit validation before destination creation, streaming IO, exclusive file creation and state receipts. `pack` checks actual stopped-cluster control data through the exact image; an audit without matching cluster/catalog identity fails.
- [x] Verify with `python -m unittest discover -s deploy/offsite/tests -v`. This proves transport/safety behavior, not a database restore.

### Task B — external seal and native Meili capture

- [x] Implement the SQL audit/seal and loopback snapshot helper. Keep an explicit allowlist for nonempty public migration seed relations; refuse unknown rows instead of broadening the allowlist automatically. Require a completed current corpus run and matching catalog; only PostgreSQL itself produces the audit receipt.
- [x] Test malformed task states, mismatched config/count, non-loopback URLs, failed snapshot, missing file and receipt/hash mismatch. HTTP tests use a controlled local fixture; no real service is called.
- [ ] Execute the SQL audit against a real fresh builder in the external pilot. No fixture result is a production seed audit or proof that the SQL has already run successfully.

### Task C — short isolated activation

- [x] Implement bootstrap with a new target's existing local credentials, passed through environment/stdin without echo. Start PostgreSQL on a local socket only, rotate the five expected passwords in one transaction, stop cleanly, and verify control state again.
- [x] Implement Meili `--import-snapshot` with the exact image and a new master key, no external network and no settings changes. Wait for readiness, stop cleanly, and record success only after both phases complete.
- [x] Test secret redaction, wrong metadata/state/digest, command failure, a competing completed activation and no-ready-on-failure. Command construction/state handling use a simulated Docker boundary.
- [ ] Execute SQL role checks and both actual isolated containers in the external pilot; verify that no index work is queued or triggered on restore.

### Task D — actual hosted integration with a synthetic fixture

- [x] Add `pilot.py`, using the existing disposable `ci_env.py`, exact build image manifest/overrides and a unique Compose project/network. Start only PostgreSQL, auth/migrator and Meili, with random loopback ports; never reuse the application smoke database that contains test users.
- [x] Reuse the deterministic `tests/deployment/test_corpus_loader.py::publish` fixture with visibly synthetic public text and fixed test vectors, LocalStore only. Exercise the real loopback loader and offsite finalizer. No model request or real corpus download occurs.
- [x] Implement the sequence that stops every writer and the initial PostgreSQL service, then seals through an isolated local-socket process with no healthcheck/client race. Capture native Meili, cleanly stop, pack, restore to a second new directory and activate with a second newly generated credential set.
- [x] Implement catalog/index/ledger checks and two known synthetic public queries after activation. Require preserved physical index relation OIDs/filenodes and ledger, no private users, then stop and clean up only this pilot's containers/network. Write a sanitized result report outside private working data.
- [ ] Run this helper on the hosted workflow after the image build and stack smoke succeed. Local command/fixture checks cannot substitute for its real SQL/container result.

## 5. Acceptance before publishing a real seed

One representative offsite pilot must prove fresh public provenance, SQL audit/seal, native snapshot capture, clean shutdown, pack, and actual restore into a second empty directory using the same images. Validate migration ledger and index validity through catalog reads, then a few known public queries. Measure logical/physical sizes, cold startup, time and memory. Do not run full corpus finalization on NAS as a validation shortcut.

Freeze accepted image/catalog/config digests and publish immutable parts plus manifest through the existing release process. The NAS then downloads one part at a time, verifies it, streams extraction into a new destination, performs the isolated bootstrap/import and stops. Existing Compose paths are changed only by the separately authorized deployment after that acceptance.

A later replacement after users have private state is a different migration: never apply this first-install tool over their cluster. Keep private state in its existing installation until a separately designed migration preserves it.

## 6. Operator sequence

Run the following only after the external builder has completed its corpus work. Paths are examples of new local storage, not a command to use an existing installation. Python 3.8+ and a local Docker CLI are required. The exact images must already be present locally; every helper uses `--pull=never`. The tested image references are recorded in `deploy/synology/evidence/hosted-stack-2026-12-01.json`; that receipt covers the earlier application stack and **does not claim anonymous GHCR access or an offsite restore**. Use the accepted image receipt for the actual pilot generation.

### External seal and package

At builder initialization, record a UUID as `OFFSITE_FRESH_BUILDER_ID`, the exact source commit as `OFFSITE_SOURCE_REVISION`, and the two image digest references as `OFFSITE_PG_IMAGE` / `OFFSITE_MEILI_IMAGE`. Keep all disposable credentials outside PGDATA, the native Meili database and the output bundle. Normal application traffic must never reach this builder.

After the finalizer and independent public corpus validation succeed, stop auth, loader and all other PostgreSQL clients. Leave the isolated database available only for this seal. The SQL scans public corpus counts externally, verifies a ready current run and its receipts, rejects nonempty private/unknown relations, and seals role verifiers. It allows only the reviewed corpus tables, ledger/receipts, auth migration versions, the two public base schema seeds and public dashboard aggregate tables. Any additional nonempty table requires review; do not broaden the allowlist automatically.

```bash
umask 077
docker exec --user postgres --env OFFSITE_FRESH_BUILDER_ID -i "$OFFSITE_PG_CONTAINER" \
  psql -X -Atq -U postgres -d postgres \
  < deploy/offsite/seal_public_seed.sql > /builder-receipts/pg-audit.pending.json
# Only after the preceding command exits successfully:
mv /builder-receipts/pg-audit.pending.json /builder-receipts/pg-audit.json
docker stop --time 120 "$OFFSITE_PG_CONTAINER"
```

Capture the native Meili snapshot while the separate local Meili builder is still running, with every writer stopped. Its `--snapshot-dir` must point to a dedicated empty snapshot directory. The private key file contains only the disposable builder master key, mode 0600. The expected settings hash is SHA256 of canonical JSON (UTF-8, sorted keys, compact separators), frozen in the external validation receipt. The helper checks the engine version, exactly one `judgments` index, lexical settings, corpus marker/count and idle successful tasks before and after the snapshot task.

```bash
python deploy/offsite/meili_snapshot.py \
  --base-url http://127.0.0.1:7700 \
  --key-file /builder-private/meili-key \
  --data-dir /builder/meili/data.ms \
  --snapshot-path /builder-snapshots/data.ms.snapshot \
  --receipt-path /builder-receipts/meili-snapshot.json \
  --config-hash "$OFFSITE_CONFIG_HASH" --documents "$OFFSITE_DOCUMENTS" \
  --settings-sha256 "$OFFSITE_SETTINGS_SHA256"
docker stop --time 120 "$OFFSITE_MEILI_CONTAINER"

python deploy/offsite/seed.py pack \
  --pgdata /builder/postgres \
  --snapshot /builder-snapshots/data.ms.snapshot \
  --audit /builder-receipts/pg-audit.json \
  --meili-receipt /builder-receipts/meili-snapshot.json \
  --output /builder-output/new-public-bundle \
  --pg-image "$OFFSITE_PG_IMAGE" --meili-image "$OFFSITE_MEILI_IMAGE" \
  --source-revision "$OFFSITE_SOURCE_REVISION" \
  --fresh-builder-id "$OFFSITE_FRESH_BUILDER_ID"
```

`pack` prints the manifest SHA256. Record that hash in the accepted release receipt, independently of the files to be downloaded. Packaging leaves any failed output in place without a successful manifest; choose a fresh output directory for another attempt. The manifest contains only public receipts; neither local environment files nor key files belong in the release.

### New target parent, transfer and restore

The target generation directory must not exist. Reuse the existing `deploy/synology/preflight.py` **on a new parent directory**, not on the destination passed to `seed.py restore`. It checks the supported filesystem, measured space/RAM floors and, on Btrfs, sets and verifies `chattr +C` before any database bytes are written. Newly created descendants inherit that NoCoW attribute. `seed.py` creates new files directly and does not restore source xattrs or reflinks; it does not itself configure NoCoW.

Use the pilot's measured space/RAM floors. If the download cache is on the same filesystem, the pre-download disk floor includes all compressed parts, unpacked PG, native Meili staging plus imported data and reserve. The restore command checks its remaining requirement again. On Btrfs confirm `lsattr -d` shows `C` on the prepared parent before transfer. Do not set NoCoW only after extraction.

```bash
python deploy/synology/preflight.py \
  --disk-bytes "$OFFSITE_REQUIRED_FREE_BYTES" \
  --ram-bytes "$OFFSITE_REQUIRED_RAM_BYTES" \
  /data/juddges/new-seed-parent

python deploy/offsite/seed.py download \
  --manifest /downloads/manifest.json --manifest-sha256 "$OFFSITE_MANIFEST_SHA256" \
  --base-url "$OFFSITE_PUBLIC_RELEASE_URL" --directory /downloads/parts

python deploy/offsite/seed.py restore \
  --manifest /downloads/manifest.json --manifest-sha256 "$OFFSITE_MANIFEST_SHA256" \
  --bundle /downloads/parts --destination /data/juddges/new-seed-parent/generation-001 \
  --pg-image "$OFFSITE_PG_IMAGE" --meili-image "$OFFSITE_MEILI_IMAGE"
```

The manifest itself must be obtained from the accepted public release and checked against its independently recorded hash. Downloads are sequential and reuse fully verified existing parts. A mismatching existing part or leftover `.partial` is never overwritten automatically. After an interrupted download, inspect/remove only the known incomplete download before resuming; previously verified parts remain reusable. Extraction cannot resume into an incomplete destination: preserve it for inspection and choose another new destination.

Restore normally needs local root privileges to preserve the exact PostgreSQL UID/GID and Meili UID/GID 1000:1000. This is a one-shot local command, not an additional resident agent. It produces `postgres/`, empty `meili/`, `staging/data.ms.snapshot`, the original manifest and `restore-state.json` under the new destination. The source PostgreSQL archive is streamed from its ordered parts; no second concatenated archive is written.

### Short local credential activation

Generate a **new installation's** credential file using the existing generator; keep it private and outside the public bundle. Do not reuse a production environment file or publish the activated volumes: they now contain local password verifiers.

```bash
python deploy/synology/credentials.py /private/new-install.env
python deploy/offsite/runtime.py \
  --destination /data/juddges/new-seed-parent/generation-001 \
  --manifest-sha256 "$OFFSITE_MANIFEST_SHA256" \
  --credentials /private/new-install.env \
  --pg-image "$OFFSITE_PG_IMAGE" --meili-image "$OFFSITE_MEILI_IMAGE"
```

PostgreSQL starts first with one CPU, a 256 MiB limit, a temporary local peer-auth socket, disabled autovacuum and no TCP listener. The helper checks corpus/ledger identity and sealed roles, then sets exactly five fresh role passwords in one transaction. It stops PostgreSQL and checks actual clean control state before Meili begins. No migrations, full row count, index build or VACUUM runs here.

Meili then imports the native snapshot with one CPU and a 1 GiB limit, no network/ports and the new local master key. The helper performs metadata-only version/settings/count/task checks, stops it, and removes only its own random one-shot container. It never uses dump import, settings PATCH or an ignore-existing-database flag. The default import deadline is six hours, configurable with `--import-timeout`; this permits linear decompression of a large snapshot and is not an allowance for index creation. The pilot must verify these limits against the actual data volume. No password is passed in process arguments or printed by the helpers.

After `ready`, the future Compose data paths are `<destination>/postgres` and `<destination>/meili`. A separate deployment step supplies the same new credentials and exact images, verifies the application stack and changes those paths. The helpers do not perform that cutover. Retain the immutable public bundle as the first-install recovery input; an activated or subsequently used volume is private and is never republished.

### Hosted synthetic integration command

This command belongs in a new disposable GitHub-hosted job after both the build and stack smoke succeed. Its checkout must match `--source-revision` and the `source_sha` in the downloaded `tested-images/image-manifest.json`. Authenticate the job to GHCR using its existing `GITHUB_TOKEN` and pull only the exact PostgreSQL, auth and Meili references from that manifest before running the helper. The helper does not log in or obtain credentials from a provider.

Install Python 3.12 with `scripts/corpus/requirements-cpu-load.txt` and `pytest`. `openssl` and the Docker Compose plugin are also required; a host PostgreSQL client is unnecessary because the exact image supplies `psql` and `pg_controldata`. Use an explicit virtualenv Python path with sudo so the same installed dependencies remain available:

```bash
sudo env GITHUB_ACTIONS=true RUNNER_ENVIRONMENT=github-hosted \
  "$OFFSITE_PYTHON" deploy/offsite/pilot.py \
  --work "$RUNNER_TEMP/offsite-pilot" \
  --image-manifest tested-images/image-manifest.json \
  --image-overrides tested-images/image-overrides.json \
  --source-revision "$APP_SHA" \
  --report "$RUNNER_TEMP/offsite-pilot-report.json"
```

`OFFSITE_PYTHON` is the absolute selected Python executable, for example a prepared virtualenv's `bin/python`. Both `--work` and `--report` must be new paths; the working directory is outside the checkout. The report is deliberately readable by the artifact uploader after sudo. Upload **only** `offsite-pilot-report.json`, including on a failed job. Never upload the working directory, its environment files, ADC fixture, bundle or activated volumes. The helper keeps these on the ephemeral runner for diagnosis and removes only its own uniquely named containers/network.

The pilot's two documents contain visible `SYNTHETIC OFFSITE FIXTURE` labels and deterministic test vectors. They use the existing 768-dimensional loader contract; this does not evaluate E5 inference, embedding quality, throughput or the full public corpus. A success report must record the preserved migration ledger, physical HNSW/GIN index OIDs and filenodes, known PG vector and Meili lexical query results, actual bundle hashes and `ready` state. The tiny pilot uses 1 MiB part splitting and a 256 MiB restore reserve to exercise transport without publishing assets. Full-size disk/RAM and Btrfs acceptance remain separate.

## 7. Local verification and remaining acceptance

The transport/runtime suite has 40 passing focused tests: 20 complete archive/manifest/path cases, three sequential download cases, seven real loopback HTTP fixture cases and ten activation/command-boundary cases. They include failure states and the case where another activation completes while a second one is preparing. File content and directory entries are synchronized before successful state receipts are recorded. Independent review identified a catalog asset checksum mismatch; a regression using the real `release.json_file` reproduced it, and the fix preserves that file's terminating LF while leaving structural configuration hashes unchanged.

Four additional pilot-focused tests cover exact image agreement, random loopback exposure, diagnostic redaction and the actual LocalStore fixture publisher/catalog reader. The full command below passed **44/44 with no skips** locally. The fixture test needs the documented loader dependencies; run the full suite in that environment to avoid skipping it. Independent review of the pilot found no additional concrete P0–P2 issues. None of these local tests claims that Docker or SQL execution already passed.

```bash
uv run --project backend --locked \
  --with-requirements scripts/corpus/requirements-cpu-load.txt \
  python -m unittest discover -s deploy/offsite/tests -v
```

This executor has no Docker daemon or PostgreSQL binaries. Consequently the SQL audit/seal, SQL bootstrap, exact-image `pg_controldata`, actual native Meili import and Btrfs inheritance have **not** been executed here. The smallest next execution is one fresh, tiny public corpus on the external builder: perform the full seal → snapshot → pack → second-new-directory restore → activate sequence using the accepted image digests, then inspect preserved ledger/index validity and a few known public queries. A fabricated filesystem fixture is not a substitute for that pilot.

## 8. Primary references

- Complete PostgreSQL filesystem backups require a stopped whole cluster: https://www.postgresql.org/docs/16/backup-file.html
- PostgreSQL collation compatibility: https://www.postgresql.org/docs/16/sql-altercollation.html
- Meilisearch snapshots preserve indexed state and require the same engine version: https://www.meilisearch.com/docs/resources/self_hosting/data_backup/snapshots
- Native snapshot creation/task receipt: https://www.meilisearch.com/docs/reference/api/backups/create-snapshot
- Btrfs inherited `C` attribute: https://btrfs.readthedocs.io/en/latest/ch-file-attributes.html
- New-file and subdirectory inheritance in `chattr`: https://man7.org/linux/man-pages/man1/chattr.1.html

## Execution record

Plan saved before implementation. Local focused tests passed; the independent review is recorded with the integration handoff. No infrastructure, live NAS/GCP operation, corpus build, credential retrieval from an account, commit or publication is part of this local work. Actual container integration and a real sealed public seed remain acceptance requirements until measured.
