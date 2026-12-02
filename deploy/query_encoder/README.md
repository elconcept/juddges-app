# Remote E5 query encoder

This small private service runs the shared corpus encoder outside the NAS.
The NAS needs only the HTTP client. The image contains the shared `core.py`,
`cpu_e5.py`, canonical profiles and the two evidence JSON files needed to compute
the complete configuration hash. It does not contain the backend application,
PyArrow, Transformers or Torch.

The canonical identity is `digest(configuration(MODEL))`, with `MODEL` imported
from the shared encoder module. No model SHA, tokenizer SHA, revision, prefix or
configuration hash is maintained separately here. A changed canonical profile
requires a rebuilt image and the matching client/corpus configuration.

## HTTP contract

`POST /v1/embedding`, `Content-Type: application/json`, accepts exactly these
four fields and one raw text:

```json
{
  "schema_version": 1,
  "config_hash": "<complete canonical configuration SHA256>",
  "task": "query",
  "text": "Czy wyrok jest prawomocny?"
}
```

`task` is `query` or `document`. Prefixes are added only by
`E5Encoder.embed_one()`. The wrapper never slices text, batches requests,
changes normalization or falls back to another model. Document windows made
only of whitespace remain valid source windows; empty texts, blank queries,
NUL and invalid Unicode are rejected.

The response contains `schema_version`, `config_hash`, `model`, `profile`,
`task`, `dimensions`, `token_count`, `truncated: false`, `encoding: "float32"`
and `embedding`, a list of the shared encoder's 768 finite normalized FP32
components. Serialization converts these components to JSON numbers without
another normalization or FP16 conversion. The model's exact token limit includes
the task prefix and special tokens.

| Status | Meaning |
|---|---|
| `200` | Valid embedding, or ready `/health` |
| `400` | Malformed UTF-8/JSON, duplicate JSON key or non-finite JSON constant |
| `408` | Request body did not arrive within five seconds |
| `409` | Request hash differs from the complete canonical hash |
| `413` | HTTP body exceeds 64 KiB, including streamed/chunked bodies |
| `415` | Content is not uncompressed JSON |
| `422` | Wrong schema/task/text, extra fields/batch, or exact token overflow |
| `503` | Encoder unavailable, invalid encoder output, or inference already busy |

Errors contain fixed codes. They do not echo query text, headers, credentials
or raw exception messages. Access logging is disabled. Authentication belongs
to the private hosting boundary: deploy with Cloud Run IAM authentication and
give only the intended caller permission to invoke it.

One Uvicorn process uses one dedicated inference thread and one loaded encoder.
The shared encoder sets affinity and runtime limits in that thread before ML
imports. A second simultaneous embedding request receives `503`; no inference
queue grows behind it. If an HTTP request is cancelled while native inference
continues, its slot stays occupied until the native call finishes.

`GET /health` reads local startup readiness and identity. It makes no encoder
call or external request. Readiness means that the configured full hash matches
and the shared encoder has verified its local assets/runtime and loaded its
session. **It does not certify numerical quality on the actual CPU.** The
real deployment pilot must qualify the selected graph and hardware before user
traffic or full corpus Map. There is no synthetic hardware-approval boolean.

Use `/health` for Cloud Run startup probes and authenticated HTTP checks.
The legacy `/healthz` route is available inside the container. Cloud Run
recommends avoiding external paths ending in `z` because some are reserved.
[Cloud Run reserved URL paths](https://docs.cloud.google.com/run/docs/known-issues#reserved-url-paths)

## Image and startup

The Dockerfile pins the official Python 3.12 slim Bookworm Linux amd64 manifest.
Python dependencies, including the shared encoder's runtime versions, are pinned
in `requirements.txt`. Model and tokenizer assets are downloaded and SHA-checked
at image build time through the shared helper, then made readable by the
unprivileged runtime user. Container startup does not download assets.

Build from the repository root:

```bash
docker build --platform linux/amd64 -f deploy/query_encoder/Dockerfile -t juddges-query-encoder .
```

The image's build log prints `baked_config_hash`. Obtain the same value from
the matching source tree without loading a tokenizer or model:

```bash
python -c 'from scripts.corpus.core import configuration, digest; from scripts.corpus.cpu_e5 import MODEL; print(digest(configuration(MODEL)))'
```

Required runtime environment:

| Variable | Contract |
|---|---|
| `CORPUS_CONFIG_HASH` | Required complete canonical hash; absence or mismatch leaves readiness false |
| `PORT` | Listening port; default `8080`, bound to `0.0.0.0` |
| `CORPUS_CPU_MODEL_DIR` | Image default `/opt/e5-model`; contains verified baked assets |

For a local container check, set `CORPUS_CONFIG_HASH` to the verified value and
bind the published port only to localhost:

```bash
docker run --rm --cpus=2 -p 127.0.0.1:8080:8080 \
  -e CORPUS_CONFIG_HASH juddges-query-encoder
curl --fail http://127.0.0.1:8080/health
```

Cloud deployment, IAM, image publication and real hardware qualification are
separate integration steps. The intended initial hosting settings are private
access, minimum instances zero, maximum instances one, two vCPU and concurrency
one; the image itself does not create or alter any cloud resource.

## Private HTTP probe job

Run the probe as a separate one-task Cloud Run Job using the image digest.
Use the job's own service account with permission to invoke the private
encoder. Set the command to `python` and its arguments to `-m` and
`deploy.query_encoder.private_http_probe`. Set `E5_QUERY_URL` to the encoder's
default HTTPS `run.app` origin and `CORPUS_CONFIG_HASH` to the full canonical
hash. The probe module and reference live under `/app/deploy/query_encoder/`
in the image. Cloud Run injects the execution name automatically.

The probe verifies the packaged public FP32 reference's file and vector
checksums and model provenance before obtaining an audience-bound ID token
from its job metadata identity. It makes the first authenticated embedding
request before polling health, checks a repeat request and the private service
contract, and prints a sanitized measurement report. Correlate that report
with the actual revision's startup logs before claiming a cold observation.

## Focused offline tests

The app factory accepts an injected encoder. These tests use ASGI transport,
fake vectors and a bounded blocking fixture; they need no weights, credentials,
model inference or network. A small isolated environment is sufficient:

```bash
python -m pip install starlette==1.10.0 httpx==0.28.1
python -m unittest tests.deployment.test_query_encoder_api tests.deployment.test_private_http_probe -v
```

They cover full hash binding, startup failure, strict single-text requests,
prefix/task delegation, byte and token limits, malformed/nonfinite results,
unchanged FP32 components, zero-inference health and one native call at a time,
including HTTP cancellation. They do not qualify a real model or CPU, build the
container or prove deployment authentication.

## Primary implementation references

- [Starlette lifespan](https://starlette.dev/lifespan/) and
  [streamed requests](https://starlette.dev/requests/).
- [Starlette package metadata](https://pypi.org/pypi/starlette/1.10.0/json) and
  [Uvicorn package metadata](https://pypi.org/pypi/uvicorn/0.55.0/json).
- [Official Python Bookworm image metadata](https://hub.docker.com/v2/repositories/library/python/tags/3.12-slim-bookworm).
- [Cloud Run container contract](https://docs.cloud.google.com/run/docs/container-contract)
  and [service authentication](https://docs.cloud.google.com/run/docs/authenticating/service-to-service).
