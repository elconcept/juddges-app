"""Vertex REST embeddings for the 768-dimensional multilingual corpus."""

from __future__ import annotations

import math
import os
import random
import re
import threading
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from itertools import batched

import google.auth
import httpx
from google.auth.credentials import Credentials
from google.auth.transport.requests import Request

MODEL = "text-multilingual-embedding-002"
GEMINI_MODEL = "gemini-embedding-001"
DIMENSION = 768
CLOUD_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def vertex_project() -> str:
    project = os.getenv("GCP_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT") or ""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", project):
        raise ValueError("Set GCP_PROJECT_ID to a Google Cloud project ID")
    return project


def vertex_location(variable: str, default: str = "") -> str:
    location = os.getenv(variable) or default
    if not re.fullmatch(r"[a-z][a-z0-9-]*", location):
        raise ValueError(f"Set {variable} to a Vertex AI location")
    return location


def vertex_model() -> str:
    model = os.getenv("EMBEDDING_MODEL", MODEL)
    if model not in (MODEL, GEMINI_MODEL):
        raise ValueError("Unsupported Vertex embedding model")
    if os.getenv("EMBEDDING_DIMENSION", "768") != "768":
        raise ValueError("Vertex corpus requires 768 dimensions")
    if os.getenv("EMBEDDING_MODEL_ID") not in (None, "", f"vertex/{model}"):
        raise ValueError("EMBEDDING_MODEL_ID conflicts with the Vertex corpus")
    return model


def embedding_profile() -> str:
    provider = os.getenv("EMBEDDING_PROVIDER", "tei")
    if provider not in ("vertex", "tei", "remote-e5"):
        raise ValueError("EMBEDDING_PROVIDER must be vertex, tei or remote-e5")
    if provider == "vertex":
        vertex_model()
    elif provider == "remote-e5":
        from .remote_e5_embeddings import remote_e5_model

        remote_e5_model()
    return provider


def _vector(prediction: dict) -> list[float]:
    try:
        embedding = prediction["embeddings"]
        values = embedding["values"]
        truncated = embedding["statistics"]["truncated"]
        tokens = embedding["statistics"]["token_count"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete Vertex prediction") from exc
    if truncated is not False:
        raise ValueError("Vertex prediction was truncated")
    if type(tokens) not in (float, int) or not 0 < tokens <= 2048 or int(tokens) != tokens:
        raise ValueError("Unverified Vertex token count")
    if not isinstance(values, list) or len(values) != DIMENSION:
        raise ValueError(f"Expected {DIMENSION} Vertex dimensions")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise ValueError("Invalid Vertex vector values")
    length = math.hypot(*values)
    if not length or not math.isfinite(length):
        raise ValueError("Invalid Vertex vector norm")
    return [v / length for v in values]


def _retry_after(response: httpx.Response) -> float:
    value = response.headers.get("Retry-After")
    if not value:
        return 0
    try:
        return max(0, float(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 0


class VertexEmbeddings:
    """Thread-safe sync client. Async consumers offload the blocking HTTP/ADC work."""

    def __init__(self, model: str, url: str, client: httpx.Client, credentials: Credentials, max_attempts: int):
        if not 1 <= max_attempts <= 5:
            raise ValueError("max_attempts must be 1 to 5")
        self.model = model
        self.url = url
        self.client = client
        self.credentials = credentials
        self.max_attempts = max_attempts
        self._refresh = Request()
        self._lock = threading.Lock()

    @classmethod
    def from_env(
        cls, *, max_attempts: int = 3, client: httpx.Client | None = None, credentials: Credentials | None = None
    ):
        if embedding_profile() != "vertex":
            raise ValueError("Select EMBEDDING_PROVIDER=vertex")
        model = vertex_model()
        project = vertex_project()
        location = vertex_location("GCP_LOCATION")
        host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
        url = f"https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:predict"
        if credentials is None:
            credentials, _ = google.auth.default(scopes=[CLOUD_SCOPE])
        return cls(model, url, client or httpx.Client(timeout=30), credentials, max_attempts)

    def _predict(self, texts: tuple[str, ...], role: str) -> list[list[float]]:
        parameters = {"autoTruncate": False}
        if self.model == GEMINI_MODEL:
            parameters["outputDimensionality"] = DIMENSION
        body = {
            "instances": [{"content": text, "task_type": role} for text in texts],
            "parameters": parameters,
        }
        for attempt in range(self.max_attempts):
            headers = {}
            # before_request refreshes expiring ADC credentials and applies quota-project headers.
            with self._lock:
                self.credentials.before_request(self._refresh, "POST", self.url, headers)
            delay = random.uniform(0, 2**attempt)
            try:
                response = self.client.post(self.url, json=body, headers=headers)
            except httpx.TransportError:
                if attempt + 1 == self.max_attempts:
                    raise
            else:
                if response.status_code not in RETRY_STATUS or attempt + 1 == self.max_attempts:
                    response.raise_for_status()
                    data = response.json()
                    predictions = data.get("predictions") if isinstance(data, dict) else None
                    if not isinstance(predictions, list) or len(predictions) != len(texts):
                        raise ValueError("Unexpected Vertex prediction count")
                    return [_vector(prediction) for prediction in predictions]
                delay = max(delay, _retry_after(response))
                if delay > 60:
                    # Never retry earlier than the server allows or hold a worker indefinitely.
                    response.raise_for_status()
            time.sleep(delay)
        raise AssertionError("unreachable")

    def embed_query(self, text: str) -> list[float]:
        return self._predict((text,), "RETRIEVAL_QUERY")[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        batch_size = 1 if self.model == GEMINI_MODEL else 5
        return [vector for batch in batched(texts, batch_size) for vector in self._predict(batch, "RETRIEVAL_DOCUMENT")]

    def close(self) -> None:
        self.client.close()
        self._refresh.session.close()


_clients: dict[tuple[str, str, str], VertexEmbeddings] = {}
_client_lock = threading.Lock()


def vertex_client() -> VertexEmbeddings:
    key = (vertex_project(), vertex_location("GCP_LOCATION"), vertex_model())
    with _client_lock:
        if key not in _clients:
            _clients[key] = VertexEmbeddings.from_env()
        return _clients[key]


def close_vertex_client() -> None:
    with _client_lock:
        for client in _clients.values():
            client.close()
        _clients.clear()
