# JuDDGES — incremental deployment changelog

## 2026-12-02 — Polish chat stream and citation grounding fixes

- The pilot browser rendered valid Polish text, but Chromium's response-body
  capture misdecoded the stream without an explicit charset. The chat
  endpoint now declares UTF-8 for SSE and forwards the same body bytes.
- The pilot answer followed a format that required a legal-basis section.
  Its cited decision did not supply the statutes or the fee classification
  asserted in that section. The shared legal prompt now gives source
  fidelity precedence over required sections and minimum length. For factual
  questions about a specific decision, it directs chat to answer with the
  requested supported facts and cite each claim.
- The real Polish UI/RAG rerun and citation review are pending.

## 2026-12-02 — private query HTTP probe passed

- [Query image run 46807029657](https://github.com/elconcept/juddges-compute/actions/runs/46807029657)
  passed the packaged-reference check and actual isolated HTTP smoke on
  two CPUs and 4 GiB. Retained its original native artifact ZIP and the
  exact image manifest digest in
  [the image receipt](deploy/synology/evidence/query-image-2026-12-02-health.json).
- The deployed private encoder then passed five authenticated embedding
  requests with finite normalized 768-dimensional vectors, an identical
  repeated vector, HTTP 409 for a wrong configuration hash, full readiness
  at `/health`, and HTTP 403 for an unauthenticated request. Service readback
  binds these observations to the tested image. The temporary token-minting
  permission was removed and its empty policy verified.
- [The sanitized HTTP receipt](deploy/synology/evidence/private-query-http-2026-12-02.json)
  records one request correlated with a new instance and startup logs:
  10.391 seconds at the client and 10.050 seconds in the service. Subsequent
  client query calls took 0.187–0.203 seconds. Three query comparisons with
  the pinned FP32 reference produced cosine values of 0.97757–0.98875.
  These observations leave numerical CPU qualification and Polish UI/RAG
  acceptance pending; they do not enable full corpus Map.

## 2026-12-02 — remote query encoder health path

- The authenticated Cloud Run probe received five JSON embedding responses
  with HTTP 200 and a JSON hash-mismatch response with HTTP 409. The external
  `/healthz` request returned HTTP 404 with a non-JSON body. Cloud Run
  recommends avoiding external paths ending in `z` because some are reserved.
  [Cloud Run reserved URL paths](https://docs.cloud.google.com/run/docs/known-issues#reserved-url-paths)
- The encoder now serves readiness at `/health`, with `/healthz` retained
  for existing local probes. The private probe checks HTTP status before
  decoding health JSON and still requires the full readiness identity and
  unauthenticated access rejection. The deployed rerun is recorded above.

## 2026-12-02 — hosted synthetic offsite restore verified

- [Hosted run 46802730757](https://github.com/elconcept/juddges-compute/actions/runs/46802730757)
  passed 99 deployment tests and 15 subtests, six linux/amd64 image builds,
  the full stack smoke, and the isolated offsite pilot. The synthetic
  two-document restore reached `ready` after PostgreSQL bootstrap and native
  Meili import and shutdown. A subsequent reopen confirmed the expected
  Meili lexical hit and both PostgreSQL vector results. The migration ledger
  and the OIDs and filenodes of all 46 valid HNSW/GIN indexes were preserved.
- Retained the original tested-images and sanitized pilot artifact ZIPs with
  their GitHub-native SHA-256 digests. Both receipts refer to the tested app
  `f82b4d22041cf0ff05c80088fcd2929ad0c7a0bb` and compute workflow
  `44ef01f8ad2bf6132bb78e3b61e8a0106fda03b3`. The real E5 corpus, Polish
  UI/RAG acceptance, anonymous GHCR pulls, NAS deployment and Btrfs behavior
  remain separate gates.

## 2026-12-02 — Meili signal forwarding during offsite activation

- Hosted run 46800553787 passed 99 PostgreSQL/deployment cases, all six image
  builds and the full stack. The synthetic pilot physically packed and
  restored the prepared data, then failed during activation after 61 seconds.
  The earlier builder stop took 122 seconds, matching the stop deadlines.
- Match the pinned Meili image's upstream init behavior: Compose now starts
  Meili with an init process, and both standalone native-import/query
  containers use Docker's init. This forwards SIGTERM to the raw Meili binary
  instead of leaving it as PID 1 until forced termination. Exit-code,
  pending-task and fresh-destination checks remain enforced. Activation
  failures name only a fixed substage and suppress inner output/credentials.
  Root verified all 49 offsite tests and independent review found no issues;
  the actual stopped/reopened/query sequence remains the hosted gate.
- Retain query-image run 46800553935 and its native receipt ZIP. The real
  baked probe/reference check passed without site packages or inference
  imports, followed by isolated HTTP smoke and anonymous digest pull.
  Private Cloud Run invocation and Polish UI/RAG acceptance remain unverified.

## 2026-12-02 — fresh PG ownership and packaged private HTTP probe

- Hosted run 46798096790 passed 95 real PostgreSQL/deployment cases and the
  complete six-image stack smoke. The synthetic offsite run loaded and sealed
  PostgreSQL and created the native Meili snapshot, then correctly rejected
  mixed ownership during packing. Retained the exact tested-image receipt.
- Initialize the one fresh empty PG mount with both numeric IDs from its
  pinned local image before startup. The upstream entrypoint changes only
  the owner, leaving a root-created mount's group unchanged. The packer and
  activation ownership guards remain intact. Root verified all 48 offsite
  tests; independent review accepted the correction. Hosted restore is pending.
- Package the reviewed private HTTP probe and checksummed public FP32 vectors
  inside the query image. Its module entry point avoids the observed GCP MCP
  preflight argument-splitting bug. It uses its own metadata identity, emits
  sanitized observations and loads no local inference runtime. Root verified
  14 API/probe tests and the independent review passed. The image build and
  actual private invocation remain separate gates.

## 2026-12-02 — explicit external loading and isolated snapshot pilot fix

- Hosted run 46795515973 passed all 79 PostgreSQL/deployment integration cases,
  60 corpus tests, 13 deployment unit tests, six edge tests and the remote E5
  startup checks. All six Bookworm images and the complete disposable stack
  smoke passed. Preserved the native tested-image receipt ZIP and SHA-256.
- Added `scripts.corpus.load --offsite-builder` alongside the existing
  finalizer entry point. Direct Meili requests ignore ambient HTTP proxies.
  Both external CLIs pin a validated literal loopback PostgreSQL host and
  hostaddr, port, database and loader role so environment/service defaults
  cannot redirect the load. The runbook supplies explicit builder maintenance
  resources and explains the deadline for each individual index build.
- The first actual synthetic snapshot pilot stopped at port discovery: Docker
  did not publish ports for its exclusively internal networks. The pilot now
  uses scoped host loopback TCP relays to its own private bridge, retaining
  network isolation and closing listeners/connections on every exit. Local
  real-socket tests cover streaming and failure cleanup.
- Root verified 37 focused loader cases (33 real-SQL cases skipped locally)
  and all 47 offsite tests. Independent review accepted the CLI boundaries.
  The corrected physical snapshot/restore still requires the hosted rerun;
  no full corpus or NAS deployment is claimed.

## 2026-12-02 — hosted query image and Compose contract correction

- Published and exercised the actual E5 query image in hosted run 46794222277.
  The isolated Bookworm container used two CPUs and 4 GiB with no external
  network. Three authored Polish queries and one document returned valid
  768-component receipts; a wrong configuration hash returned HTTP 409.
  The server peak RSS was 851,824,640 bytes and no cgroup OOM was observed.
- Verified an anonymous pull of the exact temporary registry manifest, then
  published the same manifest to GHCR. Retained the original small receipt ZIP
  with its native Actions SHA-256 and source/workflow revisions. GHCR anonymous
  access, Cloud Run latency and Polish UI/RAG acceptance remain separate checks.
- Corrected the Compose-to-runtime test harness to pass each service's complete
  rendered environment, including its Vertex provider. Hosted run 46794222265
  passed 77 integration cases but exposed two fixtures that copied only the
  model and therefore incorrectly inherited the process's default provider.
  Production profile validation is unchanged; the corrected hosted rerun and
  physical PostgreSQL/Meili snapshot pilot are still pending.

## 2026-12-01 — resumable free CPU corpus implementation

- Added the separate E5/ONNX profile, token-safe UTF-8 windows and the same
  dispatcher in Prepare, Map and binary Load. Existing Vertex configuration
  hashes remain unchanged; E5 does not reuse the Vertex census or vectors.
- Added a persistent batch-1 encoder per four-CPU runner (with an optional
  two-process topology), ordered durable
  checkpoints, stable buckets, 20 public jobs per full wave and recovery before
  the six-hour limit. Full Map still requires actual UI/RAG and matching remote
  query-profile evidence; CPU never enters the Vertex spending/ADC path.
- Verified 60 corpus tests and independent reviews of the encoder and mapper.
  A small actual-model adapter check matched the frozen benchmark bitwise for
  eight documents and three queries; four-CPU mapper FP16 output matched the
  two-CPU query encoder. The actual hosted AVX2 pilot rejected the VNNI graph.
  The portable U8U8 candidate reproduced exactly on a separate hosted Xeon and
  reached 11.385 chunks/s with 0.97845 mean matched-document cosine; that host
  had VNNI. Follow-up run 46583116356 measured the same graph on an AVX2-only
  allocation: 2.709 chunks/s and 0.97527 mean document cosine. Cross-CPU U8U8
  document outputs are not bitwise identical; retain the real retrieval gate.
  The new PostgreSQL CPU roundtrip remains a
  separate hosted check.
- Actual hosted tests passed 49 PostgreSQL/RAG/COPY cases, 37 earlier corpus
  cases and 13 deployment cases. All six Bookworm images and the complete
  disposable stack smoke passed on run 46580259104. Fixed two
  observed CI harness issues: the disposable SQL role password, and early
  `grep -q` pipe closure during the successful Celery ping output.
- Actual Release probe uploaded and downloaded exact bytes; native immutability
  is disabled in the new compute repository and must be enabled before census.
  No full corpus publication or production deployment is claimed.
- Selected external PostgreSQL/Meili loading and index construction followed
  by sequential ready-data restore; NAS capacity is only a protective limit.
  Implemented the matching query service and lightweight HTTP adapter: 10 API
  tests, 52 backend cases and focused legacy regressions passed. The full
  configuration hash and reader lock guard query inference/retrieval, while
  Meili remains lexical. Compose forwards the selected remote profile.
  The query service emits one safe startup hardware receipt from its encoder
  thread; health requests perform no inference or remote calls.
- Added a loopback-only external Meili loader and explicit offsite finalization
  bounds with VACUUM FREEZE; 16 boundary tests passed. Physical restore and
  the new real PostgreSQL cases still need their separate hosted runs.
- Added complete PostgreSQL/native-Meili snapshot transport and isolated
  activation with fresh credentials, exact image/config/catalog binding and
  refusal to overwrite an existing destination. All 44 local offsite tests
  passed. The prepared hosted pilot checks actual physical index preservation
  and synthetic queries; its Docker/SQL execution is still pending.
- Fixed a startup path that would overwrite the restored Meili settings and
  potentially reindex the corpus on NAS. Full-corpus startup now validates the
  existing lexical index with GET requests under the current corpus reader
  lock, requires its finalized catalog/count, and stops on a mismatch. Fifteen
  focused tests and 229 combined startup/embedding regressions passed. Runtime
  gets read access to only four required run-metadata columns; the actual SQL
  privilege test is included in the pending hosted contracts.

## 2026-12-01 — prioritize free external CPU and minimal NAS work

- Reaffirmed external builds, corpus preparation and document/query inference as the primary route. Added an external index-build/ready-data restore investigation so the NAS can avoid the initial COPY/Meili/HNSW/GIN workload as well.
- Created the public application fork and a separate public compute repository. Publication uses the connected Git API; the public source snapshot excludes private account and live infrastructure inventory, including old operator notes. The original task brief remains available privately.
- Added a pinned E5/ONNX CPU pilot, exact tokenizer checks, separate 2/4 CPU measurements, checksummed input reuse and a matched INT8/FP32 comparison. The initial workflow uses one public runner and at most 512 sample chunks; full mapping will use a separate resumable profile.
- Measured the public NSA sample locally: batch-1 throughput 5.36571 chunks/s on 2 CPUs and 7.05185 on 4 CPUs. These are development-runtime measurements, not Actions results. Exact tokenizer checks found 840 oversized old windows among 40,882; rebuilding them without truncation produced 40,923 windows.
- Recorded numerical quantization differences honestly: the matched 32-passage batch-8 comparison gave mean cosine 0.972319 and minimum 0.948806, with top-10 overlap 80%/90%/80% for three illustrative queries. This is not a labeled retrieval-quality evaluation.
- No new NAS service, import, local model or paid embedding request was started. Hosted-runner execution and full CPU-profile census remain separate verification steps.

## 2026-11-30 — resume deployment access checks

- Recovered the exact saved branch at `4566638`, verified all 135 package files and the Git bundle, and reran the standalone census verifier successfully. Application code and its previously recorded test evidence are unchanged.
- Completed read-only deployment access checks without resource mutation or paid requests. Private account and infrastructure inventory is omitted from this public changelog.
- Kept the credit gate closed: the exposed gcloud billing surface returned no credit balance, expiry or SKU eligibility, and the Cloud Billing browser fallback returned HTTP 403 after one reload. Project creation dates and active billing are not treated as funding evidence.
- Requested the observed Admin Tools reconnection. NAS/Cloudflare inventory remains unavailable; the requested GitHub fork still returns 404 and local gh is unauthenticated. Recorded sanitized access evidence and updated the deployment checklist.

## 2026-11-30 — complete and independently audit the free corpus census

- Accounted for all 60 selected pinned source files and 2,691,850 distinct judgments, including eight raw-only records and 20 exact-empty original bodies. The production chunking profile yields 27,242,694 chunks in 2,719 units.
- Recorded measured per-source and per-unit counters, Parquet hashes and sizes, profile provenance and complete Meili document-size checks. Preserved evidence distinguishes 15 actual v2 source runs from 45 verified equivalent v1-derived receipts; a paired full-source control and independent window-count checks support that equivalence.
- Added a standalone standard-library verifier; both the root verification and independent receipt audit passed. Measurement copies were discarded and no Release assets were published. The report cannot authorize paid Map.
- Calculated $953.23 online at the counted non-whitespace input and a conservative $1,334.14 per-unit spending bound. The existing Vertex profile exceeds the stated credits, even without overlap. Documented BigQuery's built-in EmbeddingGemma 2 as a cheaper candidate requiring separate token, credit, quality and latency validation.
- Updated the deployment plan and verification report to the completed census, final scoped test results and actual authentication blockers. No NAS/cloud deployment, paid inference, full-suite pass or remote artifact retention is claimed.

## 2026-11-30 — resume an ordinary scheduled Map pause

- Closed the final re-review's reproduced deadline gap: stop new paid sends 120 seconds before the scheduled cutoff, drain already-dispatched requests under a 70-second wall limit, and persist completed rows plus exact attempt accounting.
- Resume a partial group under its original spending claim and a one-use, hash-bound continuation marker. Old handoff generations cannot replay work; ambiguous sent attempts consume the original retry allowance.
- Verified all 37 corpus tests, including the actual Predictor with controlled HTTP: two fresh-worker pauses then completion sent each of 64 inputs once; response loss followed by expired authorization preserved 60 successes and retried only the four missing inputs.
- Root inspected the focused correction and its passing regression evidence. Ruff, actionlint and diff checks passed; the frozen census algorithms are unchanged. Hard runner loss before a durable snapshot and real external artifact retention remain explicit limits.

## 2026-11-30 — close final cross-component review findings

- Preserved escaped NSA identifiers through nginx and the actual detail handler, including an exact empty original body. A real proxy-to-PostgreSQL test covers this path.
- Added authoritative current-run ownership and exact catalog binding to shared loader/finalizer state, including detached SQL. Stale pilot operations cannot change a newer full run before, during or after loading.
- Versioned the corpus profile to preserve textless judgments as metadata-only documents with zero chunks and no prediction. Exact metadata-only counts are checked through preparation, mapping and database finalization.
- Added rate-aware checkpoint publication and verified recovery of computed bytes with their original spending witness. A Map cutoff at 40 minutes leaves time in the 50-minute job for an attempted 30-day Actions artifact; only a successful upload is reported as retained.
- Bound loading to the documented GitHub environment and made the deployed embedding model selectable for both supported profiles.
- Verified 49 integration tests on PostgreSQL 16.16 / pgvector 0.8.2 / nginx 1.28.0, 34 corpus tests, 46 search API tests and 13 infrastructure tests. Live Actions artifact storage, inference and infrastructure deployment remain unverified.

## 2026-11-30 — guard migration against concurrent old-vector writes

- Independent review identified a writer race between the old-vector check and type conversion. The migration now locks all three affected tables before inspecting any column.
- A real two-connection test reproduced the prior missed rejection, then verified refusal after the pending writer commits and preservation of its 1024-dimensional vector. The combined migration/RAG/loader suite now passes all 44 tests.

## 2026-11-30 — resumable binary loading and detached index maintenance

- Added checksum-verified immutable Release loading through binary COPY, per-unit transactional ledgers, lexical Meili synchronization and an exclusive corpus writer lock. Autovacuum changes roll back or restore within each unit transaction.
- Added digest-bound detached psql maintenance inside the existing PostgreSQL container. Indexes and VACUUM survive the Actions polling deadline, and exact PostgreSQL/Meili/catalog checks precede the final ready marker.
- Preserved literal escaped metadata while rejecting actual NUL/nonfinite JSON, and bounded every final count/request by the remaining caller deadline.
- Independent review accepted the loader fixes. Verified 34 loader tests and the combined 43-test real PostgreSQL migration/RAG/loader suite. The detached Portainer boundary is represented by a local test transport; no real NAS or tunnel has been exercised.

## 2026-11-30 — isolate shared-network names and harden edge behavior

- The Worker uses an explicit origin no-store policy and preserves the visitor rate-limit identity only for an authenticated Vercel BFF request.
- External-network service names and aliases are unique; Portainer checks occupied aliases before touching the intended stack. Fresh-directory preparation cleans up only unchanged empty leaves created by that invocation, preserving concurrent writes and conditional Btrfs handling.
- Image publication now depends on the reusable real-PostgreSQL corpus contract workflow and verifies both packaged detached-maintenance helpers against the source revision.
- Verified 6 Worker and 13 infrastructure tests, Compose aliases/dependencies, actionlint and shell syntax. DSM, Docker images and the actual tunnel still require the restored infrastructure connection.

## 2026-11-30 — preserve corpus membership during ordinary app sync

- Vertex startup retains the corpus receipt as a Meili filter, and ordinary Celery upserts carry the validated receipt from PostgreSQL metadata. Unmarked judgments stay outside full-corpus counts.
- Invalid Gemini retry values now fail HTTP request validation before provider execution.
- Verified 112 targeted tests and a real Meilisearch 1.49.0 startup/upsert sequence preserving the exact filtered document count. No inference or external mutation occurred.

## 2026-11-30 — physical 768 corpus storage and full PostgreSQL search

- Added an opt-in migration for all four physical halfvec(768) columns, compatible read RPCs, least-privilege runtime/loader roles and the private resumable-load ledger. Existing old-model vectors are rejected, never shortened.
- Added the PostgreSQL full-corpus v2 engine with hybrid chunk retrieval, source IDs containing slashes, complete text, court/date filters and direct application UUIDs. Profile readiness and a shared lock are checked before paid embedding and held through retrieval.
- Verified 57 focused API/engine tests and 8 real PostgreSQL contracts, including HNSW/GIN query plans, RLS/RPC access and index recreation. Local pgvector is 0.8.1; the pinned 0.8.2 container remains an external Actions gate.

## 2026-11-30 — linear checkpoint assembly

- Removed repeated downloads of completed checkpoint payloads during partial Map jobs. Intermediate runs use durable inventory; the completed unit verifies and assembles each payload once.
- A ten-slice regression reduced payload reads from 45 to 10 while preserving every vector, row order, count, final checksum and original spending claim. All 28 corpus tests passed.

## 2026-11-30 — review fixes for consistent retrieval and extraction

- Guarded RAG and all three retrieval RPCs with the loaded model/dimension/readiness contract and a shared database lock held through paid embedding and retrieval; incompatible result caches are bypassed in this profile.
- Corrected native Gemini schema envelopes and generation options, reconciled existing Meili vector settings to lexical mode, and blocked obsolete truncating/batch-retrying ingestion jobs under Vertex.
- Used document-task embeddings for stored reasoning candidates and preserved legal citation metadata through reciprocal-rank fusion.
- Verified 324 combined targeted backend/search tests, real restricted-role RAG and all three RPCs on PostgreSQL, and TEI removal plus a vectorless upsert on Meilisearch 1.49.0. Live paid generation remains pending deployment credentials.

## 2026-11-30 — review fixes for corpus spending and recovery

- Closed paid Map through a copyable local ledger and propagated reducer failures through Actions pipelines.
- Bound the original allocation and tariff, reconciled completed catalogs against refreshed credit evidence, and rechecked authorization immediately before every prediction attempt.
- Made measured pilot throughput enforce smaller resumable work slices within the same unit and spending history; incomplete uploads now have a serialized, checksum-aware recovery path retaining ambiguous charges.
- Preserved literal escaped metadata while still rejecting actual NUL characters. All 27 focused corpus tests, actionlint and scoped Ruff checks passed; catalog and Parquet schemas remain compatible with the loader.

## 2026-11-30 — minimal NAS stack and external frontend

- Added eight Bookworm/amd64 services with measured-value resource settings, one-shot checksum migrations, existing-tunnel aliases and no NAS image builds or published host ports.
- Added a Cloudflare gateway preserving user JWTs and streaming SSE, with exact-origin CORS, private Access credentials and redirect/identity checks. The separately authenticated Meili ingest path accepts bounded full documents.
- Added digest-pinned GHCR builds, disposable real-auth smoke before targeted Portainer deployment, fresh-directory Btrfs NoCoW preparation, Vercel SSR configuration and a Pages ingest status view.
- Verified 16 Worker/deployment tests, Compose and Actions syntax. The real PostgreSQL 16.16 / GoTrue / PostgREST test applied 88 migrations and verified two-user chat isolation, refresh and logout.
- Production Next.js build passed. Browser route-contract execution remains blocked by unavailable Chromium (download HTTP 403); full Docker, DSM, tunnel and externally hosted services are not yet verified.

## 2026-11-30 — native Vertex and Gemini runtime

- Added document/query task-aware Vertex embeddings with explicit 768-dimensional model profiles, ADC, bounded retries, no silent truncation and finite unit-vector validation.
- Connected native Gemini to chat, retrieval, query analysis and extraction; Vertex startup and health no longer require an OpenAI key or a local TEI model.
- Made Meilisearch lexical in the deployment profile and removed an unused paid embedding from document listing. Existing upstream TEI behavior remains selectable.
- Verified the locked dependency graph and 452 impacted offline tests; integration rerun passed 116 provider/search tests. Live IAM, model availability and Polish RAG against a loaded corpus await deployment access and the budget gate.

## 2026-11-30 — corpus preparation and bounded Vertex mapping

- Added source-once Parquet preparation, UTF-8 byte chunking, complete census and immutable Release manifests for the measured union of 2,691,850 judgments.
- Added a manual census/pilot/wave/catalog workflow, durable spending reservations, model-specific Vertex request limits and checkpoint recovery before any paid request.
- Preserved complete text, source IDs, provenance and metadata in bounded Parquet units; normalized 768-dimensional output is encoded as FP16 for the binary loader.
- Verified 15 offline tests. Prepared the complete 4,392-row final NSA source and all eight raw-only records, checking six original file SHA-256 values; no paid API requests or remote publication.
- Full census, credit eligibility, paid pilot, loaded-UI smoke and full mapping remain gated on actual deployment credentials and the verified budget.

## 2026-11-30 — reconnaissance and plan

- Pinned upstream to `018a6cd3d28b8110ac486a2ed421163e43bd9572`; created isolated branch `deploy/synology-vertex`.
- Recorded actual Next 16/Supabase SSR and full-corpus Weaviate dependencies, canonical HF revision and 55 source files.
- Saved `DEPLOYMENT_PLAN.md` and the user's complete specification before implementation.
- Admin Tools returned UNAUTHORIZED; reconnection requested. No infrastructure or paid API mutations performed.
- Identified budget/credit eligibility gates and source-once Parquet preparation requirement.
