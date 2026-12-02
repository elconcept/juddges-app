"""Lightweight HTTP transport for the independently built E5 corpus profile.

The operator supplies the full canonical corpus hash. This client never imports
the corpus tokenizer/encoder and never discovers credentials or probes a service
until a caller explicitly requests an embedding.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx

MODEL = "intfloat/multilingual-e5-base"
PROFILE = "e5-base-768-onnx-int8-v1"
DIMENSION = 768
MAX_BODY = 64 * 1024
MAX_DOCUMENTS = 32
MAX_DOCUMENT_BYTES = 256 * 1024


class RemoteE5Error(RuntimeError):
    """A bounded, sanitized failure: no upstream body, text or credentials."""


def remote_e5_model() -> str:
    if os.getenv("EMBEDDING_MODEL", MODEL) != MODEL:
        raise ValueError("remote-e5 requires intfloat/multilingual-e5-base")
    if os.getenv("EMBEDDING_DIMENSION", "768") != "768":
        raise ValueError("remote-e5 corpus requires 768 dimensions")
    if os.getenv("EMBEDDING_MODEL_ID") not in (None, "", f"remote-e5/{MODEL}"):
        raise ValueError("EMBEDDING_MODEL_ID conflicts with the E5 corpus")
    return MODEL


def remote_e5_hash() -> str:
    value = os.getenv("CORPUS_CONFIG_HASH", "")
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("remote-e5 requires the full lowercase CORPUS_CONFIG_HASH")
    return value


@dataclass(frozen=True)
class RemoteE5Settings:
    origin: str
    config_hash: str
    timeout: float

    @classmethod
    def from_env(cls):
        if os.getenv("EMBEDDING_PROVIDER") != "remote-e5":
            raise ValueError("Select EMBEDDING_PROVIDER=remote-e5")
        remote_e5_model()
        config_hash = remote_e5_hash()
        origin = os.getenv("E5_QUERY_URL", "").rstrip("/")
        try:
            parsed = urlsplit(origin)
            valid = (
                parsed.scheme == "https"
                and parsed.hostname
                and parsed.username is None
                and parsed.password is None
                and not parsed.path
                and not parsed.query
                and not parsed.fragment
                and parsed.port in (None, 443)
                and not any(character.isspace() for character in origin)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("E5_QUERY_URL must be an HTTPS origin without credentials or path")
        try:
            timeout = float(os.getenv("E5_QUERY_TIMEOUT_SECONDS", "30"))
        except ValueError:
            raise ValueError("E5_QUERY_TIMEOUT_SECONDS must be between 1 and 120") from None
        if not math.isfinite(timeout) or not 1 <= timeout <= 120:
            raise ValueError("E5_QUERY_TIMEOUT_SECONDS must be between 1 and 120")
        return cls(origin, config_hash, timeout)


def validate_vector(values) -> list[float]:
    try:
        valid = (
            isinstance(values, list)
            and len(values) == DIMENSION
            and all(type(value) in (int, float) and math.isfinite(value) for value in values)
            and abs(math.hypot(*values) - 1) <= 0.00001
        )
    except (TypeError, OverflowError):
        valid = False
    if not valid:
        raise ValueError("Invalid E5 float32 unit vector")
    # Keep the encoder's FP32 components; no second normalization or rounding.
    return values


def _receipt(data, config_hash, task):
    expected = {
        "schema_version": 1,
        "config_hash": config_hash,
        "model": MODEL,
        "profile": PROFILE,
        "task": task,
        "dimensions": DIMENSION,
        "truncated": False,
        "encoding": "float32",
    }
    if not isinstance(data, dict) or set(data) != {*expected, "token_count", "embedding"}:
        raise ValueError("Incomplete E5 embedding receipt")
    if any(type(data[key]) is not type(value) or data[key] != value for key, value in expected.items()):
        raise ValueError("E5 receipt differs from the requested corpus profile/task")
    if type(data["token_count"]) is not int or not 0 < data["token_count"] <= 512:
        raise ValueError("Invalid E5 token count")
    return validate_vector(data["embedding"])


def _load_credentials(audience):
    # Explicit ADC file only: no metadata-server, browser or default-account probe.
    from google.oauth2.service_account import IDTokenCredentials

    path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not path:
        raise RemoteE5Error("E5 service-account ADC file is required")
    return IDTokenCredentials.from_service_account_file(path, target_audience=audience)


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise RemoteE5Error("E5 embedding deadline exceeded")
    return seconds


class RemoteE5Embeddings:
    """Thread-safe, batch-1 HTTP client with one deadline for each public call."""

    def __init__(self, settings, *, client=None, credential_factory=None):
        self.settings = settings
        self.config_hash = settings.config_hash
        self.model = MODEL
        self.client = client
        self._credential_factory = credential_factory or _load_credentials
        self._credentials = None
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, *, client=None, credential_factory=None):
        return cls(RemoteE5Settings.from_env(), client=client, credential_factory=credential_factory)

    def _body(self, text, task):
        if not isinstance(text, str):
            raise ValueError("E5 input must be nonempty text without NUL")
        if len(text) > MAX_BODY:
            raise ValueError("E5 request body exceeds 64 KiB; text is never truncated")
        if not text.strip() or "\x00" in text:
            raise ValueError("E5 input must be nonempty text without NUL")
        try:
            body = json.dumps(
                {"schema_version": 1, "config_hash": self.config_hash, "task": task, "text": text},
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except UnicodeError:
            raise ValueError("E5 input must be valid UTF-8") from None
        if len(body) > MAX_BODY:
            raise ValueError("E5 request body exceeds 64 KiB; text is never truncated")
        return body

    def _request(self, url, method, body, headers, deadline):
        # All stages share an admission deadline, including lazy token refresh.
        # Divide the remaining budget among pool/connect/write/read phases. Check
        # again while streaming so a response cannot extend the read indefinitely.
        phase_timeout = _remaining(deadline) / 4
        with self.client.stream(
            method,
            url,
            content=body,
            headers=headers,
            timeout=httpx.Timeout(phase_timeout),
            follow_redirects=False,
        ) as response:
            blocks, size = [], 0
            for block in response.iter_bytes():
                _remaining(deadline)
                size += len(block)
                if size > MAX_BODY:
                    raise RemoteE5Error("E5 response exceeds the permitted size")
                blocks.append(block)
            _remaining(deadline)
            return SimpleNamespace(status=response.status_code, data=b"".join(blocks), headers=response.headers)

    def _predict(self, body, task, deadline):
        headers = {"Content-Type": "application/json"}
        if not self._lock.acquire(timeout=_remaining(deadline)):
            raise RemoteE5Error("E5 embedding deadline exceeded")
        try:
            if self.client is None:
                self.client = httpx.Client(verify=True, follow_redirects=False, trust_env=False)
            if self._credentials is None:
                self._credentials = self._credential_factory(self.settings.origin)

            def auth_request(url, method="GET", body=None, headers=None, **_kwargs):
                return self._request(url, method, body, headers or {}, deadline)

            self._credentials.before_request(auth_request, "POST", self.settings.origin, headers)
        except Exception:
            raise RemoteE5Error("E5 authentication unavailable") from None
        finally:
            self._lock.release()
        try:
            response = self._request(self.settings.origin + "/v1/embedding", "POST", body, headers, deadline)
        except httpx.HTTPError:
            raise RemoteE5Error("E5 service request failed") from None
        if response.status != 200:
            raise RemoteE5Error(f"E5 service rejected the request (HTTP {response.status})")
        try:
            data = json.loads(response.data)
        except (ValueError, UnicodeError):
            raise ValueError("Invalid E5 JSON response") from None
        return _receipt(data, self.config_hash, task)

    def embed_query(self, text: str) -> list[float]:
        body = self._body(text, "query")
        return self._predict(body, "query", time.monotonic() + self.settings.timeout)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or len(texts) > MAX_DOCUMENTS:
            raise ValueError("E5 document request accepts at most 32 texts")
        bodies = [self._body(text, "document") for text in texts]
        if sum(map(len, bodies)) > MAX_DOCUMENT_BYTES:
            raise ValueError("E5 document request exceeds 256 KiB")
        deadline = time.monotonic() + self.settings.timeout
        return [self._predict(body, "document", deadline) for body in bodies]

    def close(self):
        if self.client is not None:
            self.client.close()


_clients = {}
_client_lock = threading.Lock()


def remote_e5_client() -> RemoteE5Embeddings:
    settings = RemoteE5Settings.from_env()
    with _client_lock:
        if settings not in _clients:
            _clients[settings] = RemoteE5Embeddings(settings)
        return _clients[settings]


def close_remote_e5_clients():
    with _client_lock:
        for client in _clients.values():
            client.close()
        _clients.clear()
