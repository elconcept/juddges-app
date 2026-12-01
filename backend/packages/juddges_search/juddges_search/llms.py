"""Central LLM factory for juddges_search chains.

Every chain (chat, query enhancement, schema generation, …) should get its
ChatOpenAI instance through this module so that timeouts, retries, and
reasoning-mode defaults are applied uniformly.

Defaults (override via kwargs):
- request_timeout = 30s — longer than median reasoning-mode latency (~3s)
  with headroom for p99; prevents a hung OpenAI call from pinning a worker
  for the full 120s gunicorn budget.
- max_retries = 2 — retry transient 429/5xx with SDK's built-in backoff.
- reasoning_effort = "minimal" for the GPT-5 family, "low" for newer models
  (GPT-6.x rejects "minimal"). These are reasoning models by default;
  without a low effort, hidden reasoning tokens consume the entire
  max_completion_tokens budget and structured output fails with
  "length limit reached". Low effort is correct for classification,
  routing, rewrites; chains that need deep thinking can override.
- max_completion_tokens = 4000 — enough headroom for reasoning + real
  output. Deprecated `max_tokens` is NOT forwarded (GPT-5 rejects it).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import google.auth
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from .vertex_embeddings import CLOUD_SCOPE, vertex_location, vertex_project

# Backward-compat aliases (imports in other files). All point at GPT-5 now;
# names kept to avoid churning every import site in one go.
GPT_3 = "gpt-5-nano"
GPT_4 = "gpt-5"
GPT_4o = "gpt-5"
GPT_4o_mini = "gpt-5-mini"
GPT_5_nano = "gpt-5-nano"
GPT_5_mini = "gpt-5-mini"
GPT_5 = "gpt-5"
# Mid tier of the GPT-6.2 line (above Luna/Terra, below Astra). Default for the
# main model: chat answers and extraction. The mini model stays on GPT-5 mini.
GPT_6_2_SOL = "gpt-6.2-sol"

GEMINI_FLASH_LITE = "gemini-3.1-flash-lite"


def llm_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "openai")
    if provider not in ("openai", "vertex"):
        raise ValueError("LLM_PROVIDER must be openai or vertex")
    return provider


LLM_NAME = os.getenv("LLM_NAME") or (GEMINI_FLASH_LITE if llm_provider() == "vertex" else GPT_6_2_SOL)
LLM_MINI_NAME = os.getenv("LLM_MINI_NAME") or (GEMINI_FLASH_LITE if llm_provider() == "vertex" else GPT_5_mini)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", default=None)

# Operational defaults. Override via env vars for one-off tuning without
# editing code. Keep them conservative — a slow LLM shouldn't take down
# workers for 2 minutes.
DEFAULT_REQUEST_TIMEOUT = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "30"))
DEFAULT_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
DEFAULT_MAX_COMPLETION_TOKENS = int(os.getenv("LLM_MAX_COMPLETION_TOKENS", "4000"))
DEFAULT_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT") or None

# Only the original GPT-5 family accepts reasoning_effort="minimal".
_MINIMAL_EFFORT_MODELS = (GPT_5, GPT_5_mini, GPT_5_nano)


def default_reasoning_effort(model: str) -> str:
    """Lowest reasoning effort the model accepts, unless LLM_REASONING_EFFORT is set."""
    if DEFAULT_REASONING_EFFORT:
        return DEFAULT_REASONING_EFFORT
    base = model.rsplit("-20", 1)[0]  # strip a dated snapshot suffix
    return "minimal" if base in _MINIMAL_EFFORT_MODELS else "low"


def _apply_defaults(kwargs: dict[str, Any], model: str) -> dict[str, Any]:
    """Merge hardened defaults into caller kwargs (caller wins on conflict)."""
    kwargs.setdefault("request_timeout", DEFAULT_REQUEST_TIMEOUT)
    kwargs.setdefault("max_retries", DEFAULT_MAX_RETRIES)
    kwargs.setdefault("max_completion_tokens", DEFAULT_MAX_COMPLETION_TOKENS)
    kwargs.setdefault("reasoning_effort", default_reasoning_effort(model))
    # Reasoning models reject `temperature` and deprecated `max_tokens`; drop silently
    # so legacy call sites keep working without a rewrite.
    kwargs.pop("temperature", None)
    kwargs.pop("max_tokens", None)
    return kwargs


@lru_cache(maxsize=32)
def _cached_chat_openai(frozen_kwargs: tuple[tuple[str, Any], ...]) -> ChatOpenAI:
    """Construct (and memoise) a ChatOpenAI keyed on its resolved kwargs.

    A ChatOpenAI carries an httpx connection pool; building a fresh one per
    request (e.g. the per-query classifier LLM in the chat chain) re-pays TLS
    handshake + pool warmup every time. Caching on the fully-resolved kwargs
    means identical configs share one warm client while distinct configs still
    get their own. ``frozen_kwargs`` is a sorted tuple of items so the cache
    key is order-independent and hashable.
    """
    return ChatOpenAI(**dict(frozen_kwargs))


def _freeze_kwargs(kwargs: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Build a hashable, order-stable cache key from resolved kwargs.

    Falls back to building uncached when any value is unhashable (e.g. a
    caller passes a list/dict override) so behaviour is never broken.
    """
    return tuple(sorted(kwargs.items()))


@lru_cache(maxsize=32)
def _build_vertex(name: str, project: str, location: str, options: tuple[tuple[str, Any], ...]):
    credentials, _ = google.auth.default(scopes=[CLOUD_SCOPE])
    return ChatGoogleGenerativeAI(
        model=name,
        vertexai=True,
        project=project,
        location=location,
        credentials=credentials,
        **dict(options),
    )


def vertex_generation_options(kwargs: dict[str, Any]) -> dict[str, Any]:
    options = dict(kwargs)
    if options.get("base_url") is None:
        options.pop("base_url", None)
    for alias, native in (("max_completion_tokens", "max_output_tokens"), ("request_timeout", "timeout")):
        if alias in options:
            if native in options:
                raise ValueError(f"Specify only one of {alias} or {native}")
            options[native] = options.pop(alias)
    allowed = {
        "max_output_tokens",
        "timeout",
        "max_retries",
        "temperature",
        "top_p",
        "top_k",
        "thinking_level",
        "include_thoughts",
    }
    unsupported = set(options) - allowed
    if unsupported:
        raise ValueError(f"Unsupported Gemini generation settings: {', '.join(sorted(unsupported))}")
    retries = options.get("max_retries", DEFAULT_MAX_RETRIES)
    if type(retries) is not int or retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    if any(isinstance(v, (dict, list, set)) for v in options.values()):
        raise ValueError("Gemini generation settings must be scalar")
    options.setdefault("max_output_tokens", DEFAULT_MAX_COMPLETION_TOKENS)
    options.setdefault("timeout", DEFAULT_REQUEST_TIMEOUT)
    # Google counts total attempts; the API accepts retries after the first.
    options["max_retries"] = 1 + retries
    return options


def _vertex_llm(name: str | None, mini: bool, kwargs: dict[str, Any]) -> ChatGoogleGenerativeAI:
    # Existing UI jobs store GPT tier names. Route them to the deployment's
    # selected Gemini tiers, including jobs persisted before deployment.
    if name in (GPT_5_nano, GPT_5_mini):
        mini = True
    default = os.getenv("LLM_MINI_NAME" if mini else "LLM_NAME") or GEMINI_FLASH_LITE
    model = name if name and name.startswith("gemini-") else default
    if not model.startswith("gemini-"):
        raise ValueError("Set LLM_NAME and LLM_MINI_NAME to Gemini models for Vertex")
    return _build_vertex(
        model,
        vertex_project(),
        vertex_location("VERTEX_CHAT_LOCATION", "global"),
        _freeze_kwargs(vertex_generation_options(kwargs)),
    )


def get_default_llm(use_mini_model: bool = False, **kwargs: Any) -> BaseChatModel:
    if llm_provider() == "vertex":
        return _vertex_llm(None, use_mini_model, kwargs)
    llm_name = LLM_MINI_NAME if use_mini_model else LLM_NAME
    resolved = {"model": llm_name, "base_url": LLM_BASE_URL, **_apply_defaults(kwargs, llm_name)}
    try:
        return _cached_chat_openai(_freeze_kwargs(resolved))
    except TypeError:
        # Unhashable override value — construct without caching.
        return ChatOpenAI(**resolved)


def get_llm(name: str | None = None, **kwargs: Any) -> BaseChatModel:
    if llm_provider() == "vertex":
        return _vertex_llm(name, False, kwargs)
    if name is None:
        name = LLM_NAME
    resolved = {"model": name, **_apply_defaults(kwargs, name)}
    try:
        return _cached_chat_openai(_freeze_kwargs(resolved))
    except TypeError:
        # Unhashable override value — construct without caching.
        return ChatOpenAI(**resolved)
