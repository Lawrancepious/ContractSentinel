"""Text embeddings with Gemini, batched, throttled, retried and cached."""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable
from typing import Literal, Protocol

from core.cache import Cache, NullCache, cache_key
from core.config import Settings, get_settings
from core.llm import (
    LLMError,
    RateLimitError,
    Throttle,
    TransientError,
    gemini_client,
    map_api_errors,
)

log = logging.getLogger(__name__)

Task = Literal["document", "query"]
_TASK_TYPES = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}
BATCH_SIZE = 50


def normalise(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str], task: Task) -> list[list[float]]: ...


class GeminiEmbedder:
    def __init__(
        self,
        settings: Settings | None = None,
        cache: Cache | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.s = settings or get_settings()
        self.dim = self.s.embed_dim
        self.model = self.s.embed_model
        self.cache = cache if cache is not None else NullCache()
        self._sleep = sleep
        self._client = None
        self._throttle = Throttle(self.s.rpm_embed, time.monotonic, sleep)

    @property
    def client(self):
        if self._client is None:
            self._client = gemini_client(self.s.gemini_api_key, self.s.llm_timeout_s)
        return self._client

    def _key(self, text: str, task: Task) -> str:
        return cache_key("embed", self.model, str(self.dim), task, text)

    def embed(self, texts: list[str], task: Task) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        for i, t in enumerate(texts):
            hit = self.cache.get(self._key(t, task))
            if hit is not None:
                out[i] = hit["v"]
            else:
                missing.append(i)

        for b in range(0, len(missing), BATCH_SIZE):
            idx = missing[b : b + BATCH_SIZE]
            vectors = self._embed_batch([texts[i] for i in idx], task)
            for i, v in zip(idx, vectors, strict=True):
                out[i] = v
                self.cache.set(self._key(texts[i], task), {"v": v})
        return out  # type: ignore[return-value]

    def _embed_batch(self, batch: list[str], task: Task) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type=_TASK_TYPES[task], output_dimensionality=self.dim
        )
        last: Exception | None = None
        for attempt in range(self.s.max_retries + 1):
            self._throttle.wait()
            try:
                # One Content per text: gemini-embedding-2 is multimodal and merges a
                # plain list of strings into a single input (one embedding back).
                contents = [types.Content(parts=[types.Part(text=t)]) for t in batch]
                with map_api_errors():
                    resp = self.client.models.embed_content(
                        model=self.model, contents=contents, config=config
                    )
                vectors = [normalise(list(e.values)) for e in resp.embeddings]
                if len(vectors) != len(batch):
                    raise TransientError(f"expected {len(batch)} embeddings, got {len(vectors)}")
                return vectors
            except (RateLimitError, TransientError) as e:
                last = e
                log.warning("embedding attempt %d failed: %s", attempt + 1, e)
                self._sleep(min(2**attempt * 2.0, 30.0) * (0.5 + random.random() / 2))
        raise LLMError(f"embedding failed: {last}")
