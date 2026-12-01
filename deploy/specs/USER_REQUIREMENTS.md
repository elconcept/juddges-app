# JuDDGES deployment requirements — public technical edition

This is the public technical specification. The original operator brief and
live account/infrastructure inventory are retained outside the public source
history. This edition preserves the engineering requirements while omitting
personal account, billing and home-service details.

## Priorities

1. A hobby/research deployment with the full Polish JuDDGES corpus.
2. Maximize the use of free external compute and storage. Accept cold starts
   and higher latency to minimize NAS CPU, RAM and random disk I/O.
3. Prepare the implementation plan before execution and record actual results.
4. Keep credentials outside source, logs, browser bundles and public artifacts.

## Runtime

- Retain the application's Next.js server features on external hosting when
  static export would require a substantial rewrite; publish static docs and
  ingestion status separately.
- Build Linux amd64 images externally. Use Debian 12 Bookworm for the target
  legacy-kernel runtime and verify actual compatibility.
- Reuse the existing private tunnel/network through operator-supplied settings.
  Preserve unrelated services and use distinct service aliases.
- Run only application dependencies proven necessary by the code. Avoid the
  full optional Supabase suite, local model inference and scheduled mass ingest.
- Use small explicit CPU/memory limits. Available host capacity is a safety
  boundary, not a target allocation.
- Apply NoCoW only to new, empty Btrfs data directories before first write.
- Keep user authentication, UUID ownership, RLS and SSE behavior intact.

## Corpus and embeddings

- Include the full union of the pinned `JuDDGES/juddges-pl` and required
  raw-only records from `JuDDGES/pl-court-raw-enriched`; retain original IDs,
  full text, metadata and source provenance.
- Store normalized 768-dimensional vectors physically as `halfvec(768)`.
- Use the same versioned model/tokenizer/pooling/normalization profile for
  documents and queries. Queries are embedded outside the NAS.
- Reject silent truncation, nonfinite vectors and incomplete result sets.
- Evaluate CPU/ONNX on public GitHub Actions as an alternative to paid
  embeddings. Promotional cloud resources may support bounded experiments;
  account details and private funding instructions remain operator settings.

## External compute and durable artifacts

- Download each pinned source once per preparation run; use exact checksums,
  deterministic Unicode-safe chunks and bounded Parquet units.
- Run at most 20 standard hosted compute jobs concurrently, with resumable
  checkpoints before each job's six-hour limit. Multiple waves are expected.
- Store immutable checksummed outputs as public Release assets smaller than
  1.5 GB per asset. Skip completed matching units on retry.
- Keep calculation separate from loading. Prefer building heavy PostgreSQL
  and Meilisearch indexes on an external disposable worker, then restoring
  clean ready-made corpus data sequentially for the initial installation.
- The fallback loader uses at most one worker by default and at most two,
  binary COPY, bounded Meili batches, transaction/checksum receipts and a final
  complete-count/index verification. Avoid incremental HNSW maintenance during
  bulk ingestion.

## Verification

- Test a small complete path before declaring the full corpus ready.
- Check original IDs (including slashes), full text, Polish retrieval and RAG
  citations; preserve resumability after interruptions.
- Distinguish code checks, local measurements, hosted-runner observations and
  actual deployment. Do not claim unrun tests or a partial corpus as complete.
