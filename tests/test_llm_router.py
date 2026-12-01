import pytest
from pydantic import BaseModel

from core.llm import LLMError, RateLimitError, TransientError
from core.schemas import Complexity


class Out(BaseModel):
    answer: str


def call(router):
    return router.structured(agent="t", tier="lite", system="s", prompt="p", schema=Out)


def test_choose_tier(make_router, settings):
    router, _ = make_router()
    short, mid, long = 1_000, settings.simple_char_threshold, settings.complex_char_threshold
    # short contracts stay on Lite even if the classifier calls them complex
    assert router.choose_tier(n_chars=short, complexity=Complexity.complex) == "lite"
    # in the middle band the classifier decides
    assert router.choose_tier(n_chars=mid, complexity=Complexity.simple) == "lite"
    assert router.choose_tier(n_chars=mid, complexity=Complexity.complex) == "standard"
    # long contracts always get the standard model
    assert router.choose_tier(n_chars=long, complexity=None) == "standard"
    assert router.choose_tier(n_chars=long, complexity=Complexity.simple) == "standard"


def test_rate_limit_falls_back_to_other_model(make_router, settings):
    def responder(model, prompt, schema):
        if model == settings.model_lite:
            raise RateLimitError("429")
        return {"answer": "from standard"}

    router, backend = make_router(responder)
    out, meta = call(router)
    assert out.answer == "from standard"
    assert meta.fallback and meta.tier == "standard" and meta.model == settings.model_standard
    assert [m for m, _ in backend.calls] == [settings.model_lite, settings.model_standard]


def test_transient_errors_and_bad_json_are_retried(make_router):
    attempts = iter([TransientError("503"), "not json", {"answer": "ok"}])

    def responder(model, prompt, schema):
        nxt = next(attempts)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    router, backend = make_router(responder)
    out, meta = call(router)
    assert out.answer == "ok" and not meta.fallback and len(backend.calls) == 3


def test_all_models_failing_raises(make_router):
    def responder(model, prompt, schema):
        raise RateLimitError("429")

    router, _ = make_router(responder)
    with pytest.raises(LLMError):
        call(router)


def test_cache_hit_skips_backend(make_router):
    router, backend = make_router(lambda m, p, s: {"answer": "x"})
    _, first = call(router)
    _, second = call(router)
    assert not first.cached and second.cached
    assert len(backend.calls) == 1


def test_missing_api_key_gives_clear_error(settings):
    from core.cache import NullCache
    from core.llm import LLMRouter

    router = LLMRouter(settings, cache=NullCache(), sleep=lambda s: None)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        call(router)
