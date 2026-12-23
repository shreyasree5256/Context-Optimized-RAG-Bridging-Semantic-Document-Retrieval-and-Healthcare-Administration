"""Centralised LLM provider manager (Gemini primary, Groq fallback).

* Chat clients are cached per (provider, model, key fingerprint, timeout, retries,
  factory) so a request no longer builds a new client for every call.
* Every client gets an explicit timeout (LLM_TIMEOUT, seconds) and a small, bounded
  retry budget (LLM_MAX_RETRIES).
* When both GEMINI_API_KEY and GROQ_API_KEY are configured, a Gemini call that fails
  with a rate limit, timeout, 5xx / unavailable service, unavailable model or a
  rejected key is retried once on Groq. After such a failure the primary is skipped
  for LLM_FAILOVER_COOLDOWN seconds so a rate-limited provider is not hammered.
* Structured log lines record purpose, provider, model, latency and outcome. API keys,
  prompts and patient text are never logged; errors are logged by type and status only.

Environment variables (all optional):
  LLM_PRIMARY            gemini | groq            (default gemini)
  LLM_FALLBACK           1/0 enable fallback      (default 1)
  LLM_TIMEOUT            request timeout seconds  (default 30)
  LLM_MAX_RETRIES        extra attempts per provider (default 1, max 5)
  LLM_FAILOVER_COOLDOWN  seconds to prefer the fallback after a primary failure (default 30)
  GEMINI_MODEL / GROQ_MODEL  model names (defaults below)
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.prompt_values import StringPromptValue
from langchain_core.runnables import RunnableLambda


logger = logging.getLogger("llm_provider")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 1
DEFAULT_FAILOVER_COOLDOWN = 30.0

PROVIDER_DISPLAY = {"gemini": "Gemini", "groq": "Groq"}
PROVIDER_KEY_ENV = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
PROVIDER_MODEL_ENV = {"gemini": "GEMINI_MODEL", "groq": "GROQ_MODEL"}
PROVIDER_DEFAULT_MODEL = {"gemini": DEFAULT_GEMINI_MODEL, "groq": DEFAULT_GROQ_MODEL}

# Error kinds that justify switching to the fallback provider.
FAILOVER_KINDS = frozenset({"rate_limit", "timeout", "server", "model_unavailable", "auth"})

_CACHE_LIMIT = 16
_CLIENT_CACHE: "OrderedDict[tuple, Any]" = OrderedDict()
_CACHE_LOCK = threading.RLock()
_COOLDOWNS: dict[tuple, float] = {}
_STATUS: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def _env_float(name, default, minimum=0.0, maximum=None):
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("llm_config_invalid name=%s using_default=%s", name, default)
        return default
    if value < minimum:
        return minimum
    if maximum is not None and value > maximum:
        return maximum
    return value


def configured_timeout() -> float:
    return _env_float("LLM_TIMEOUT", DEFAULT_TIMEOUT_SECONDS, minimum=1.0, maximum=600.0)


def configured_max_retries() -> int:
    return int(_env_float("LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES, minimum=0, maximum=5))


def configured_cooldown() -> float:
    return _env_float("LLM_FAILOVER_COOLDOWN", DEFAULT_FAILOVER_COOLDOWN, minimum=0.0)


def fallback_enabled() -> bool:
    return os.getenv("LLM_FALLBACK", "1").strip().lower() not in {"0", "false", "no", "off"}


def configured_primary() -> str:
    value = os.getenv("LLM_PRIMARY", "gemini").strip().lower()
    return value if value in PROVIDER_DISPLAY else "gemini"


def configured_model(provider: str) -> str:
    return os.getenv(PROVIDER_MODEL_ENV[provider], "").strip() or PROVIDER_DEFAULT_MODEL[provider]


def _fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------

def _exception_chain(exc):
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def error_status_code(exc) -> int | None:
    """HTTP-like status of a provider error. Works for Groq/OpenAI-style errors
    (``status_code``), google.api_core errors (``code``) and wrapped errors."""
    for item in _exception_chain(exc):
        for attribute in ("status_code", "code", "http_status"):
            value = getattr(item, attribute, None)
            if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
                return value
        response = getattr(item, "response", None)
        value = getattr(response, "status_code", None)
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    return None


_TIMEOUT_NAMES = ("timeout", "deadlineexceeded", "timedout")
_CONNECTION_NAMES = ("connecterror", "connectionerror", "apiconnectionerror", "serviceunavailable")


def classify_error(exc) -> str:
    """One of rate_limit, timeout, server, model_unavailable, auth, other."""
    status = error_status_code(exc)
    names = " ".join(type(item).__name__.lower() for item in _exception_chain(exc))
    message = " ".join(str(item).lower()[:300] for item in _exception_chain(exc))
    if status == 429 or "ratelimit" in names or "resourceexhausted" in names:
        return "rate_limit"
    if status in (408, 504) or any(name in names for name in _TIMEOUT_NAMES) or "timed out" in message:
        return "timeout"
    if status == 404 or ("model" in message and ("not found" in message or "not supported" in message
                                                 or "decommissioned" in message)):
        return "model_unavailable"
    if status in (401, 403) or "api key not valid" in message or "invalid api key" in message:
        return "auth"
    if (status is not None and status >= 500) or any(name in names for name in _CONNECTION_NAMES):
        return "server"
    return "other"


def _annotate(exc, provider):
    try:
        exc.llm_provider = PROVIDER_DISPLAY.get(provider, provider)
    except Exception:  # some exception types reject new attributes
        pass
    return exc


# ---------------------------------------------------------------------------
# Client cache
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProviderSpec:
    name: str
    model: str
    api_key: str = field(repr=False)
    factory: Callable[..., Any] = field(repr=False, compare=False)

    @property
    def display(self):
        return PROVIDER_DISPLAY[self.name]


def _client_kwargs(spec: ProviderSpec, timeout: float, retries: int) -> dict:
    if spec.name == "gemini":
        # langchain-google-genai: max_retries is the total attempt count.
        return {
            "model": spec.model,
            "temperature": 0.0,
            "google_api_key": spec.api_key,
            "timeout": timeout,
            "max_retries": retries + 1,
        }
    return {
        "model_name": spec.model,
        "temperature": 0.0,
        "groq_api_key": spec.api_key,
        "timeout": timeout,
        "max_retries": retries,
    }


def get_client(spec: ProviderSpec, timeout: float | None = None, retries: int | None = None):
    """Return a cached chat client for ``spec``."""
    timeout = configured_timeout() if timeout is None else timeout
    retries = configured_max_retries() if retries is None else retries
    # The factory object itself is part of the key (kept alive by the cache), so a
    # patched factory in tests can never be confused with a freed one.
    key = (spec.name, spec.model, _fingerprint(spec.api_key), timeout, retries, spec.factory)
    with _CACHE_LOCK:
        client = _CLIENT_CACHE.get(key)
        if client is not None:
            _CLIENT_CACHE.move_to_end(key)
            return client
    client = spec.factory(**_client_kwargs(spec, timeout, retries))
    with _CACHE_LOCK:
        _CLIENT_CACHE[key] = client
        while len(_CLIENT_CACHE) > _CACHE_LIMIT:
            _CLIENT_CACHE.popitem(last=False)
    return client


def clear_cache():
    """Drop cached clients, cooldowns and status (used by tests and after key changes)."""
    with _CACHE_LOCK:
        _CLIENT_CACHE.clear()
        _COOLDOWNS.clear()
        _STATUS.clear()


def _cooldown_key(spec):
    return (spec.name, spec.model, _fingerprint(spec.api_key), spec.factory)


def _in_cooldown(spec) -> float:
    with _CACHE_LOCK:
        until = _COOLDOWNS.get(_cooldown_key(spec), 0.0)
    return max(0.0, until - time.monotonic())


def _record(spec, ok, kind=None, status=None, latency_ms=None):
    entry = _STATUS.setdefault(spec.name, {})
    now = time.time()
    if ok:
        entry["last_success_at"] = now
    else:
        entry["last_error"] = {"kind": kind, "status": status, "at": now}
    if latency_ms is not None:
        entry["last_latency_ms"] = latency_ms


# ---------------------------------------------------------------------------
# Per-request session
# ---------------------------------------------------------------------------

class LLMSession:
    """Provider chain for one chat request.

    ``runnable(purpose)`` returns a Runnable usable in LCEL chains
    (``PROMPT | session.runnable("answer") | StrOutputParser()``) that tries the
    primary provider and fails over to the secondary on transient errors.
    ``calls`` records which provider served each call (for logging / the API).
    """

    def __init__(
        self,
        *,
        gemini_api_key=None,
        groq_api_key=None,
        model_name=None,
        gemini_factory=None,
        groq_factory=None,
    ):
        available = {}
        if gemini_api_key:
            available["gemini"] = gemini_api_key
        if groq_api_key:
            available["groq"] = groq_api_key
        if not available:
            raise ValueError("Configure GEMINI_API_KEY or GROQ_API_KEY to enable AI chat.")
        factories = {"gemini": gemini_factory, "groq": groq_factory}
        order = [configured_primary()] + [name for name in ("gemini", "groq")]
        order = [name for index, name in enumerate(order) if name in available and name not in order[:index]]
        if not fallback_enabled():
            order = order[:1]
        # Legacy callers pass the model of the provider they would have picked:
        # Gemini when its key is set, otherwise Groq.
        model_override_for = "gemini" if gemini_api_key else "groq"
        self.specs = []
        for name in order:
            factory = factories[name]
            if factory is None:
                factory = _default_factory(name)
            model = model_name if (model_name and name == model_override_for) else configured_model(name)
            self.specs.append(ProviderSpec(name=name, model=model, api_key=available[name], factory=factory))
        self.calls: list[dict] = []

    @property
    def primary(self) -> ProviderSpec:
        return self.specs[0]

    def runnable(self, purpose="llm"):
        return RunnableLambda(lambda prompt_value: self.invoke(prompt_value, purpose=purpose))

    def _ordered_specs(self):
        specs = list(self.specs)
        if len(specs) > 1 and _in_cooldown(specs[0]) > 0:
            logger.info(
                "llm_primary_cooldown provider=%s remaining_s=%.0f using=%s",
                specs[0].name, _in_cooldown(specs[0]), specs[1].name,
            )
            specs = specs[1:] + specs[:1]
        return specs

    def invoke(self, prompt_value, purpose="llm"):
        specs = self._ordered_specs()
        last_error = None
        for position, spec in enumerate(specs):
            started = time.monotonic()
            try:
                client = get_client(spec)
                result = client.invoke(prompt_value)
            except Exception as exc:
                latency_ms = int((time.monotonic() - started) * 1000)
                kind = classify_error(exc)
                status = error_status_code(exc)
                _record(spec, False, kind, status, latency_ms)
                _annotate(exc, spec.name)
                last_error = exc
                has_next = position + 1 < len(specs)
                will_failover = has_next and kind in FAILOVER_KINDS
                logger.warning(
                    "llm_call_failed purpose=%s provider=%s model=%s kind=%s status=%s "
                    "error_type=%s latency_ms=%d failover=%s",
                    purpose, spec.name, spec.model, kind, status, type(exc).__name__,
                    latency_ms, will_failover,
                )
                self.calls.append({
                    "purpose": purpose, "provider": spec.name, "model": spec.model,
                    "ok": False, "error_kind": kind, "status": status,
                })
                if kind in FAILOVER_KINDS and spec is self.specs[0] and len(self.specs) > 1:
                    with _CACHE_LOCK:
                        _COOLDOWNS[_cooldown_key(spec)] = time.monotonic() + configured_cooldown()
                if not will_failover:
                    raise
                continue
            latency_ms = int((time.monotonic() - started) * 1000)
            _record(spec, True, latency_ms=latency_ms)
            fallback_used = spec is not self.specs[0]
            logger.info(
                "llm_call purpose=%s provider=%s model=%s latency_ms=%d fallback=%s",
                purpose, spec.name, spec.model, latency_ms, fallback_used,
            )
            self.calls.append({
                "purpose": purpose, "provider": spec.name, "model": spec.model,
                "ok": True, "fallback": fallback_used,
            })
            return result
        raise last_error  # pragma: no cover - loop always returns or raises

    def providers_used(self) -> list[str]:
        return sorted({call["provider"] for call in self.calls if call.get("ok")})


def _default_factory(name):
    if name == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    return ChatGroq


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

def provider_health(live=False, gemini_api_key=None, groq_api_key=None, factories=None) -> dict:
    """Configuration and recent-call status for each provider.

    ``live=True`` sends one tiny prompt to every configured provider (costs a call
    each); otherwise no network request is made. Keys are never included.
    """
    keys = {
        "gemini": gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", ""),
        "groq": groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", ""),
    }
    factories = factories or {}
    primary = configured_primary()
    report = {
        "primary": primary,
        "fallback_enabled": fallback_enabled(),
        "timeout_s": configured_timeout(),
        "max_retries": configured_max_retries(),
        "providers": [],
    }
    for name in ("gemini", "groq"):
        configured = bool(keys[name])
        entry = {
            "name": name,
            "configured": configured,
            "model": configured_model(name),
            "role": "primary" if name == primary else "fallback",
        }
        entry.update({k: v for k, v in _STATUS.get(name, {}).items()})
        if configured:
            spec = ProviderSpec(
                name=name, model=entry["model"], api_key=keys[name],
                factory=factories.get(name) or _default_factory(name),
            )
            entry["cooldown_remaining_s"] = round(_in_cooldown(spec), 1)
            if live:
                started = time.monotonic()
                try:
                    get_client(spec).invoke(StringPromptValue(text="Reply with the single word OK."))
                    entry["live"] = {"ok": True, "latency_ms": int((time.monotonic() - started) * 1000)}
                    _record(spec, True)
                except Exception as exc:
                    kind = classify_error(exc)
                    entry["live"] = {"ok": False, "error_kind": kind, "status": error_status_code(exc)}
                    _record(spec, False, kind, error_status_code(exc))
        report["providers"].append(entry)
    report["healthy"] = any(
        item["configured"] and item.get("live", {"ok": True}).get("ok", False)
        for item in report["providers"]
    )
    return report
