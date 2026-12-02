# Remote E5 query encoder — implementation plan

**Goal:** Query the CPU E5 corpus with the same encoder outside the NAS. The
NAS keeps an HTTP client and exact corpus-profile checks, with no ML runtime,
weights or tokenizer installed.

**Architecture:** A small private Cloud Run service calls the shared
`scripts.corpus.cpu_e5.E5Encoder.embed_one`. Minimum instances zero, one maximum
instance initially, one concurrent request and one Uvicorn process. Actual
deployment follows a tested image and real hardware qualification. The existing
Vertex and TEI paths remain distinct embedding spaces.

**Authorization:** This is the next necessary implementation step under the
user's existing free-tier/homelab deployment instruction. No additional design
approval is needed. Root alone commits and publishes reviewed snapshots.

## Invariants

- Identity is `digest(configuration('intfloat/multilingual-e5-base'))`, including
  inherited corpus settings and evidence hashes. Do not hash the profile JSON
  alone or maintain a second set of model constants.
- Shared graph/tokenizer SHA, runtime versions, task prefixes, batch 1, masked
  float64 mean, float64 L2 and float32 output must match the CPU mapper.
- No encoder request from backend startup, health/status polling, provider
  listing or client construction. Service health only reads local readiness.
- Hold the existing shared corpus lock from before embedding through retrieval.
  Wrong model, hash, dimensions or readiness fails before HTTP or generation.
- Include full hash and query/document task in embedding cache identity.
- Keep Meili lexical and preserve its corpus marker. No hidden TEI call,
  truncation, normalization change, FP32 graph or Vertex fallback.
- Keep all account identifiers, credentials, actual service URL and infrastructure
  inventory in private operator configuration, outside this public plan.

## HTTP contract

`POST /v1/embedding` accepts exactly one raw text:

```json
{"schema_version":1,"config_hash":"<full hash>","task":"query","text":"Czy..."}
```

Return schema version, exact hash, model/profile, task, dimensions 768,
`token_count`, `truncated:false`, `encoding:'float32'` and exactly 768 finite
unit-vector components. Serialize the shared encoder's FP32 output directly;
do not apply another normalization. Prefixing happens only in `embed_one`.
Support `query` and `document` as single requests; client document lists are
sent sequentially, with bounded total work. Reject extra request fields/batches,
unknown task, invalid text, oversized HTTP body and token overflow. Hash
mismatch is 409, token overflow is 422, unavailable/unqualified service is 503.

The client uses a configured HTTPS origin, verified TLS, no redirects and a
bounded request deadline. Google service-account ID tokens are obtained lazily
through the existing explicit ADC credential path; audience is the service
origin, not the route. No token, key or query text appears in logs/errors.

## Task A — shared encoder service

Owner: encoder worker. Files only:

- `deploy/query_encoder/server.py` (new)
- `deploy/query_encoder/Dockerfile` (new)
- `deploy/query_encoder/requirements.txt` (new)
- `deploy/query_encoder/README.md` (new)
- `tests/deployment/test_query_encoder_api.py` (new)

Use an app factory with an injectable encoder, so focused tests need no model
or network. In production load the canonical configuration and verify the
expected hash; load one encoder at startup from baked, SHA-checked assets. The
image includes the shared corpus modules/profile and source-files/id-audit JSON
at their expected relative paths, but not the full application or PyArrow.
Use a pinned Python 3.12 Bookworm amd64 base and exact lightweight dependency
versions. Match the encoder's ORT 1.23.2/tokenizers 0.22.1/NumPy 2.3.5 pins.

- [x] Tests: wrong hash invokes no encoder; task/prefix delegation; invalid
      inputs/output dimensions/nonfinite vector; no silent truncation; ordinary
      health calls perform no inference; one request at a time.
- [x] Implement wrapper and minimal image, without cloud/resource mutations.
- [x] Test wrapper with fake encoder and report the exact verified scope:
      ten API tests passed, including one real-startup-only hardware receipt.
      Actual image startup remains a hosted check below.

No hidden model downloads at container startup. Query-service CPU qualification
is a subsequent real test, not a result of these mocks. Any required change to
`cpu_e5.py` is reported to root before editing that now-shared module.

## Task B — NAS HTTP adapter and full profile binding

Owner: mapper worker. Files:

- New `backend/packages/juddges_search/juddges_search/remote_e5_embeddings.py`.
- Shared `vertex_embeddings.py` selector, `embeddings.py`, `corpus_profile.py`.
- App `embedding_providers.py`, `judgments_pkg/utils.py`, `judgments_pkg/search.py`,
  `search_v2/pg_engine.py`. The active legacy full-corpus search path also needs
  one shared-lock context covering embedding and its subsequent RPC.
- App `services/meilisearch_embeddings.py`, `services/meilisearch_config.py`.
- App health/server only where an explicit provider branch requires it.
- New focused backend tests and existing `tests/deployment/test_rag_corpus.py`
  / `test_pg_corpus.py` where the real PostgreSQL guard needs coverage.

Runtime provider name `remote-e5` selects HTTP transport; canonical corpus
provider remains `onnxruntime`. Default dimensions/model for that transport are
768 / `intfloat/multilingual-e5-base`. Require `CORPUS_CONFIG_HASH`,
`E5_QUERY_URL` and a bounded timeout. No eager credential lookup or remote probe.

Extend `check_corpus_profile(conn, expected_model, expected_config_hash=None)`;
for E5 the hash is required and compared. Extend `corpus_read()` and PostgreSQL
search settings accordingly. Preserve all existing lock and Vertex semantics.
The provider wrapper must not inherit automatic character truncation. Validate
the entire returned vector/receipt before returning or caching it.

- [x] Focused HTTP tests with mock credentials/transport: strict hash/task/model,
      body validation, no redirect, bounded errors and no fallback.
- [x] Hash/task-separated cache; no network during provider/health initialization.
- [x] Existing shared reader lock and profile mismatch rejection before HTTP;
      lexical-only search makes zero encoder calls.
- [x] Meili remains lexical and carries the current corpus marker.
- [x] Focused regression tests for existing Vertex/TEI/dimension/Meili paths:
      52 remote-profile cases and 283 combined regression cases passed locally.
- [ ] Execute the new PostgreSQL guard cases on the established disposable
      hosted CI service; local collection is not execution evidence.

Do not edit corpus mapper/encoder files, root's loader test, image workflows or
the other worker's service files. Report any cross-owner change needed.

## Root integration and actual deployment

- [x] Review both parts; update Compose's explicit CPU configuration and docs.
      Full-corpus startup validates the prepared Meili index without changing
      settings or waking the query encoder; 15 focused startup tests passed.
- [ ] Publish a sanitized exact source snapshot and build one encoder image on
      public Actions. Check that the final container starts without a download.
- [ ] Verify image distribution: public GHCR requires an actual anonymous pull.
      If unavailable, a public anonymous temporary registry plus an Artifact
      Registry remote import is a documented alternative. Keep durable image
      bytes and SHA in Releases. Never include private data or secrets.
- [ ] Deploy one private service with min 0 using the existing authenticated
      management channel and a task-specific runtime identity. No credentials
      from that channel are copied into another tool or Actions.
- [ ] Qualify actual Cloud Run CPU with matched batch-1 INT8/FP32 fixtures;
      Cloud Run guarantees AVX2, not VNNI. Keep quality acceptance explicit.
- [ ] Test a deliberate authenticated cold request, cached request, lexical-only
      request and routine health polling. Record only safe result metadata.
- [ ] Complete real Polish retrieval/UI/RAG pilot before full CPU Map; do not
      manufacture a passing receipt from implementation or mocked tests.

Full initial database COPY, Meili/HNSW/GIN indexing and VACUUM run on external
compute. Snapshot restore and actual data serving are the NAS tasks.

## Primary references checked 2026-12-01

- [Cloud Run runtime contract](https://docs.cloud.google.com/run/docs/container-contract)
- [Cloud Run image deployment/import](https://docs.cloud.google.com/run/docs/deploying)
- [Service authentication](https://docs.cloud.google.com/run/docs/authenticating/service-to-service)
- [Artifact Registry remote repositories](https://docs.cloud.google.com/artifact-registry/docs/repositories/remote-repo)
- [GitHub package visibility](https://docs.github.com/en/packages/learn-github-packages/configuring-a-packages-access-control-and-visibility)
