"""Strict asynchronous Vertex predict transport with ADC refresh and a shared quota pacer."""

import asyncio
import datetime as dt
import email.utils
import math
import random
import re
import struct
import time

import httpx


def batch_size(cfg):
    return 1 if cfg["model"] == "gemini-embedding-001" else 5


def payload(texts, cfg):
    if not 1 <= len(texts) <= batch_size(cfg):
        raise ValueError("unexpected number of texts in model request")
    params = {"autoTruncate": False}
    if cfg["model"] == "gemini-embedding-001":
        params["outputDimensionality"] = cfg["dimensions"]
    return {
        "instances": [
            {"content": text, "task_type": cfg["document_task"]} for text in texts
        ],
        "parameters": params,
    }


def decode(body, expected):
    predictions = body.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != expected:
        raise ValueError("incorrect Vertex response cardinality")
    vectors = []
    for row in predictions:
        emb = row.get("embeddings", {})
        stats = emb.get("statistics", {})
        tokens = stats.get("token_count")
        if (
            stats.get("truncated") is not False
            or type(tokens) not in (float, int)
            or not 0 < tokens <= 2048
            or int(tokens) != tokens
        ):
            raise ValueError("truncated or unverified Vertex response")
        values = emb.get("values")
        if (
            not isinstance(values, list)
            or len(values) != 768
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
        ):
            raise ValueError("invalid vector components/dimension")
        norm = math.hypot(*values)
        if not norm or not math.isfinite(norm):
            raise ValueError("invalid vector norm")
        vectors.append((struct.pack("<768e", *(x / norm for x in values)), int(tokens)))
    return vectors


def adc():
    import google.auth
    from google.auth.transport.requests import Request

    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    refresh = Request()

    def token():
        if not credentials.valid:
            credentials.refresh(refresh)
        return credentials.token

    return token


def retry_time(value):
    if not value:
        return 0
    try:
        return max(0.0, float(value))
    except ValueError:
        when = email.utils.parsedate_to_datetime(value)
        return max(0.0, (when - dt.datetime.now(dt.UTC)).total_seconds())


REQUEST_SECONDS = 70
# Leave time for an admitted HTTP request to finish and for a local fsync before TERM.
DRAIN_SECONDS = REQUEST_SECONDS + 50


class PredictionPaused(ValueError):
    """No request is in flight. Previously sent attempts remain chargeable."""

    def __init__(self, reason, sent, not_before=0.0):
        super().__init__(reason)
        self.sent = sent
        self.not_before = not_before


class Predictor:
    def __init__(
        self,
        cfg,
        project,
        location,
        rpm,
        tpm,
        client,
        token,
        *,
        authorize=None,
        admit_until=None,
    ):
        if (
            not all(re.fullmatch("[a-z0-9-]+", x) for x in (project, location))
            or min(rpm, tpm) <= 0
        ):
            raise ValueError("invalid verified project, location or quota")
        prefix = "" if location == "global" else f"{location}-"
        self.url = (
            f"https://{prefix}aiplatform.googleapis.com/v1/projects/{project}/locations/{location}"
            f"/publishers/google/models/{cfg['model']}:predict"
        )
        self.cfg, self.client, self.token = cfg, client, token
        self.authorize = authorize
        self.admit_until = admit_until
        self.rpm, self.tpm = rpm, tpm
        self.lock = asyncio.Lock()
        self.next_request = 0.0
        self.requests = self.tokens = self.retries = 0

    async def wait_before_send(self, delay, sent, not_before=0.0):
        if (
            self.admit_until is not None
            and time.monotonic() + delay >= self.admit_until
        ):
            raise PredictionPaused("Map admission deadline", sent, not_before)
        if delay > 0:
            await asyncio.sleep(delay)

    async def predict(self, texts, allow_retry, *, prior_attempts=0, not_before=0.0):
        data = payload(texts, self.cfg)
        characters = sum(map(len, texts))
        # 2048 is the supported maximum per input; a UTF-8 byte bound is tighter
        # for short inputs. Pace every retry as a new request.
        upper_tokens = sum(min(2048, len(t.encode()) + 8) for t in texts)
        for attempt in range(prior_attempts, 3):
            await self.wait_before_send(
                max(0.0, not_before - time.time()), attempt, not_before
            )
            async with self.lock:
                await self.wait_before_send(
                    max(0.0, self.next_request - time.monotonic()), attempt
                )
                adc_wait = (
                    30
                    if self.admit_until is None
                    else min(30, self.admit_until - time.monotonic())
                )
                try:
                    async with asyncio.timeout(max(0, adc_wait)):
                        token = await asyncio.to_thread(self.token)
                except TimeoutError as ex:
                    raise PredictionPaused(
                        "ADC did not finish before admission", attempt
                    ) from ex
                await self.wait_before_send(0, attempt)
                if self.authorize is not None:
                    try:
                        self.authorize()
                    except ValueError as ex:
                        raise PredictionPaused(str(ex), attempt) from ex
                if attempt:
                    allow_retry(characters)
                    self.retries += 1
                self.next_request = time.monotonic() + max(
                    60 / self.rpm, 60 * upper_tokens / self.tpm
                )
                self.requests += 1
            wait = 0.0
            try:
                async with asyncio.timeout(REQUEST_SECONDS):
                    response = await self.client.post(
                        self.url,
                        json=data,
                        headers={"Authorization": f"Bearer {token}"},
                    )
                if response.status_code == 200:
                    body = response.json()
                    if (
                        body.get("model")
                        and body["model"].split("/")[-1] != self.cfg["model"]
                    ):
                        raise ValueError("Vertex response model mismatch")
                    result = decode(body, len(texts))
                    self.tokens += sum(n for _, n in result)
                    return result
                if response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(
                        f"Vertex predict failed with HTTP {response.status_code}"
                    )
                wait = retry_time(response.headers.get("Retry-After"))
            except (httpx.TransportError, TimeoutError):
                pass
            if attempt < 2:
                not_before = time.time() + max(wait, random.uniform(0.0, 2**attempt))
        raise RuntimeError("Vertex retry limit reached")
