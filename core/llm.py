"""Gemini client with cost-aware model routing, fallback, retries, throttling and caching.

Routing: every call asks for a *tier* ("lite" or "standard"), not a model name.
- ``choose_tier`` sends long or complex contracts to the standard model and the rest
  to Flash-Lite.
- When a model is rate limited (HTTP 429) the call falls back to the other tier's
  model instead of waiting, so a burst on one model does not stall the pipeline.
- Server errors and malformed JSON are retried with exponential backoff and jitter.
- A client-side throttle keeps each model under its free-tier requests-per-minute.
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from core.cache import Cache, build_cache, cache_key
from core.config import Settings, get_settings
from core.schemas import Complexity, LLMCall, Tier

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class RateLimitError(Exception):
    """The model refused the request: quota exceeded (429) or overloaded (503, 504).

    Either way the fastest fix is another model, not waiting for this one.
    """


class TransientError(Exception):
    """A temporary failure worth retrying (5xx, timeout, malformed output)."""


class LLMError(Exception):
    """All models and retries failed."""


@dataclass
class RawResponse:
    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0


class LLMBackend(Protocol):
    def generate(
        self, *, model: str, system: str, prompt: str, schema: type[BaseModel]
    ) -> RawResponse: ...


def gemini_client(api_key: str, timeout_s: float):
    """A google-genai client with a request timeout and the SDK's own retries off
    (retries and fallback are handled here, where they can switch models)."""
    if not api_key:
        raise LLMError("GEMINI_API_KEY is not set. Copy .env.example to .env and add a key.")
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=int(timeout_s * 1000), retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )


@contextmanager
def map_api_errors():
    """Translate SDK/HTTP exceptions into RateLimitError / TransientError."""
    import httpx
    from google.genai import errors

    try:
        yield
    except errors.APIError as e:
        if e.code in (429, 503, 504):
            raise RateLimitError(str(e)[:300]) from e
        if e.code in (500, 502):
            raise TransientError(str(e)[:300]) from e
        raise
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise TransientError(f"{type(e).__name__}: {e}") from e


class GeminiBackend:
    """Thin adapter over the google-genai SDK."""

    def __init__(self, api_key: str, timeout_s: float = 90.0, thinking_level: str = "") -> None:
        self._client = gemini_client(api_key, timeout_s)
        self._thinking_level = thinking_level

    def generate(
        self, *, model: str, system: str, prompt: str, schema: type[BaseModel]
    ) -> RawResponse:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            thinking_config=(
                types.ThinkingConfig(thinking_level=self._thinking_level)
                if self._thinking_level
                else None
            ),
        )
        with map_api_errors():
            resp = self._client.models.generate_content(model=model, contents=prompt, config=config)

        usage = resp.usage_metadata
        return RawResponse(
            text=resp.text or "",
            prompt_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
            thinking_tokens=(usage.thoughts_token_count or 0) if usage else 0,
        )


class Throttle:
    """Spaces out calls to one model so they stay under its RPM limit."""

    def __init__(self, rpm: int, clock: Callable[[], float], sleep: Callable[[float], None]):
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()
        self._clock, self._sleep = clock, sleep

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            delay = self._next - now
            self._next = max(now, self._next) + self._interval
        if delay > 0:
            self._sleep(delay)


class LLMRouter:
    def __init__(
        self,
        settings: Settings | None = None,
        backend: LLMBackend | None = None,
        cache: Cache | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.s = settings or get_settings()
        self._backend = backend
        self.cache = cache if cache is not None else build_cache(self.s)
        self._sleep = sleep
        self.models: dict[Tier, str] = {
            "lite": self.s.model_lite,
            "standard": self.s.model_standard,
        }
        self._throttles = {
            "lite": Throttle(self.s.rpm_lite, clock, sleep),
            "standard": Throttle(self.s.rpm_standard, clock, sleep),
        }

    @property
    def backend(self) -> LLMBackend:
        # Created lazily so that cached runs and tests never need an API key.
        if self._backend is None:
            self._backend = GeminiBackend(
                self.s.gemini_api_key, self.s.llm_timeout_s, self.s.thinking_level
            )
        return self._backend

    def choose_tier(self, *, n_chars: int, complexity: Complexity | None) -> Tier:
        """Long contracts always get the standard model; short ones always get Lite
        (they are cheap and Lite handles them); in between, the classifier decides."""
        if n_chars >= self.s.complex_char_threshold:
            return "standard"
        if n_chars < self.s.simple_char_threshold:
            return "lite"
        return "standard" if complexity == Complexity.complex else "lite"

    def structured(
        self, *, agent: str, tier: Tier, system: str, prompt: str, schema: type[T]
    ) -> tuple[T, LLMCall]:
        schema_sig = json.dumps(schema.model_json_schema(), sort_keys=True)
        key = cache_key(tier, system, prompt, schema_sig)

        if (hit := self.cache.get(key)) is not None:
            try:
                parsed = schema.model_validate(hit["data"])
                return parsed, LLMCall(agent=agent, tier=tier, model=hit["model"], cached=True)
            except ValidationError:
                log.warning("Discarding stale cache entry for %s", agent)

        other: Tier = "standard" if tier == "lite" else "lite"
        order = [tier, other]
        last_err: Exception | None = None

        for i, t in enumerate(order):
            model = self.models[t]
            is_last_model = i == len(order) - 1
            for attempt in range(self.s.max_retries + 1):
                self._throttles[t].wait()
                started = time.perf_counter()
                try:
                    raw = self.backend.generate(
                        model=model, system=system, prompt=prompt, schema=schema
                    )
                    try:
                        parsed = schema.model_validate_json(raw.text)
                    except ValidationError as e:
                        raise TransientError(f"invalid JSON from {model}: {e}") from e
                except RateLimitError as e:
                    last_err = e
                    if not is_last_model:
                        log.warning(
                            "%s rate limited on %s; falling back to %s",
                            agent,
                            model,
                            self.models[order[i + 1]],
                        )
                        break
                    self._backoff(attempt, base=5.0)
                    continue
                except TransientError as e:
                    last_err = e
                    log.warning(
                        "%s transient error on %s (attempt %d): %s", agent, model, attempt + 1, e
                    )
                    self._backoff(attempt)
                    continue

                call = LLMCall(
                    agent=agent,
                    tier=t,
                    model=model,
                    fallback=t != tier,
                    prompt_tokens=raw.prompt_tokens,
                    output_tokens=raw.output_tokens,
                    thinking_tokens=raw.thinking_tokens,
                    latency_s=round(time.perf_counter() - started, 3),
                )
                self.cache.set(key, {"data": parsed.model_dump(mode="json"), "model": model})
                return parsed, call
            # Either rate limited (fall back) or retries exhausted: try the next model.

        raise LLMError(f"{agent}: all models failed; last error: {last_err}")

    def _backoff(self, attempt: int, base: float = 1.0) -> None:
        delay = min(base * (2**attempt), 60.0) * (0.5 + random.random() / 2)
        self._sleep(delay)
