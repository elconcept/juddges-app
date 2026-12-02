"""Private HTTP boundary around the corpus' shared, fixed batch-1 E5 encoder."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
import importlib.metadata
import json
import logging
import math
from numbers import Real
import os
from pathlib import Path
import platform

from starlette.applications import Starlette
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse
from starlette.routing import Route

from scripts.corpus.core import configuration, digest
from scripts.corpus.cpu_e5 import E5Encoder, MODEL

MAX_BODY_BYTES = 64 * 1024
BODY_TIMEOUT_SECONDS = 5
logger = logging.getLogger("query_encoder")


def _startup_receipt(cfg, config_hash):
    """Collect only public runtime facts inside the encoder's pinned thread."""
    affinity = sorted(os.sched_getaffinity(0))
    processors = {}
    for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
        row = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
        row = {key.strip(): value.strip() for key, value in row.items()}
        if row.get("processor", "").isdecimal():
            processors[int(row["processor"])] = row
    selected = [processors[cpu] for cpu in affinity]
    flags = [set(cpu["flags"].split()) for cpu in selected]
    return {"severity": "INFO", "event": "e5_encoder_started", "config_hash": config_hash,
            "model": cfg["model"], "profile": cfg["profile"], "model_sha256": cfg["model_sha256"],
            "runtime": {"python": platform.python_version(), "packages": {
                name: importlib.metadata.version(name) for name in ("onnxruntime", "numpy", "tokenizers")}},
            "hardware": {"affinity": affinity,
                         "cpu_models": sorted({cpu["model name"] for cpu in selected}),
                         "flags": sorted(set.intersection(*flags))}}


def _error(code, status):
    # Never echo a text, credential, exception string, or incoming header.
    return JSONResponse({"schema_version": 1, "error": code}, status_code=status,
                        headers={"Cache-Control": "no-store"})


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(_):
    raise ValueError("non-finite JSON constant")


async def _body(request):
    if (request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json"
            or request.headers.get("content-encoding", "identity").lower() != "identity"):
        return None, _error("json_required", 415)
    try:
        length = request.headers.get("content-length")
        if length is not None:
            if not length.isascii() or not length.isdecimal():
                return None, _error("invalid_body", 400)
            if int(length) > MAX_BODY_BYTES:
                return None, _error("body_too_large", 413)
        raw = bytearray()
        async with asyncio.timeout(BODY_TIMEOUT_SECONDS):
            async for chunk in request.stream():
                if len(raw) + len(chunk) > MAX_BODY_BYTES:
                    return None, _error("body_too_large", 413)
                raw.extend(chunk)
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_constant), None
    except TimeoutError:
        return None, _error("body_timeout", 408)
    except (ValueError, RecursionError, ClientDisconnect):
        return None, _error("invalid_json", 400)


def _valid_request(value):
    if (not isinstance(value, dict) or set(value) != {"schema_version", "config_hash", "task", "text"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or not isinstance(value["config_hash"], str)
            or value["task"] not in ("query", "document")
            or not isinstance(value["text"], str) or not value["text"] or "\x00" in value["text"]
            or (value["task"] == "query" and not value["text"].strip())):
        return False
    try:
        value["text"].encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _output(result, cfg):
    vector, tokens = result
    if type(tokens) is not int or not 1 <= tokens <= cfg["max_tokens"] or len(vector) != cfg["dimensions"]:
        raise ValueError("invalid encoder result")
    if any(not isinstance(value, Real) or isinstance(value, bool) for value in vector):
        raise ValueError("invalid encoder components")
    # Python floats preserve each shared encoder float32 component exactly.
    # This conversion does not renormalize, quantize or round the vector.
    values = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in values) or abs(math.hypot(*values) - 1) > .0001:
        raise ValueError("invalid encoder vector")
    return values, tokens


def create_app(*, encoder=None, expected_config_hash=None, model_dir=None):
    """Build the app without inference; inject an encoder for offline tests.

    Readiness covers canonical identity and local encoder startup. It does not
    certify numerical quality on a CPU; that requires the real deployment pilot.
    """
    cfg = configuration(MODEL)
    config_hash = digest(cfg)
    expected = os.environ.get("CORPUS_CONFIG_HASH") if expected_config_hash is None else expected_config_hash

    @asynccontextmanager
    async def lifespan(app):
        app.state.ready = False
        app.state.encoder = None
        app.state.inference = None
        # A dedicated single thread loads and calls the encoder. Its affinity
        # and runtime thread limits are set by E5Encoder before ML imports.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="e5")
        app.state.executor = executor
        try:
            if expected != config_hash:
                logger.error("encoder_profile_mismatch")
            else:
                try:
                    app.state.encoder = encoder if encoder is not None else await asyncio.get_running_loop().run_in_executor(
                        executor, partial(E5Encoder, cfg, model_dir)
                    )
                    if encoder is None:
                        receipt = await asyncio.get_running_loop().run_in_executor(
                            executor, partial(_startup_receipt, cfg, config_hash)
                        )
                        # Explicit JSON stdout survives Uvicorn's logger configuration.
                        # Injected fixtures never emit a real-runtime startup receipt.
                        print(json.dumps(receipt, sort_keys=True, allow_nan=False), flush=True)
                    app.state.ready = True
                except Exception:
                    logger.error("encoder_startup_failed")
            yield
        finally:
            app.state.ready = False
            executor.shutdown(wait=True, cancel_futures=True)
            app.state.encoder = None

    async def health(request):
        ready = request.app.state.ready
        return JSONResponse({"schema_version": 1, "status": "ready" if ready else "not_ready",
                             "config_hash": config_hash, "model": cfg["model"],
                             "profile": cfg["profile"], "dimensions": cfg["dimensions"]},
                            status_code=200 if ready else 503, headers={"Cache-Control": "no-store"})

    async def embedding(request):
        value, error = await _body(request)
        if error is not None:
            return error
        if not _valid_request(value):
            return _error("invalid_request", 422)
        if value["config_hash"] != config_hash:
            return _error("config_mismatch", 409)
        state = request.app.state
        if not state.ready:
            return _error("encoder_unavailable", 503)
        if state.inference is not None and not state.inference.done():
            return _error("encoder_busy", 503)
        # Track the native future, not just the HTTP coroutine. Cancelling an
        # HTTP request cannot cancel an already-running ORT call or free a slot.
        future = state.executor.submit(partial(state.encoder.embed_one, value["text"], task=value["task"]))
        state.inference = future
        try:
            result = await asyncio.wrap_future(future)
            vector, tokens = _output(result, cfg)
            return JSONResponse({"schema_version": 1, "config_hash": config_hash,
                                 "model": cfg["model"], "profile": cfg["profile"], "task": value["task"],
                                 "dimensions": cfg["dimensions"], "token_count": tokens,
                                 "truncated": False, "encoding": "float32", "embedding": vector},
                                headers={"Cache-Control": "no-store"})
        except ValueError as ex:
            if str(ex).startswith("CPU input exceeds token limit;"):
                return _error("token_limit_exceeded", 422)
            return _error("encoder_unavailable", 503)
        except Exception:
            return _error("encoder_unavailable", 503)
        finally:
            if future.done() and state.inference is future:
                state.inference = None

    app = Starlette(routes=[Route("/health", health, methods=["GET"]),
                           Route("/healthz", health, methods=["GET"]),
                           Route("/v1/embedding", embedding, methods=["POST"])], lifespan=lifespan)
    app.state.ready = False
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("deploy.query_encoder.server:create_app", factory=True,
                host="0.0.0.0", port=int(os.environ.get("PORT", "8080")),
                workers=1, access_log=False, proxy_headers=False, server_header=False,
                timeout_keep_alive=5, timeout_graceful_shutdown=30)
