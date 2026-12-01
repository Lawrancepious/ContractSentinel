from types import SimpleNamespace

from core.cache import MemoryCache
from core.embeddings import GeminiEmbedder


class FakeModels:
    def __init__(self):
        self.requests = []

    def embed_content(self, *, model, contents, config):
        self.requests.append(contents)
        # Like the real API: one embedding per Content object.
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents])


def make(settings):
    emb = GeminiEmbedder(settings, cache=MemoryCache(), sleep=lambda s: None)
    fake = FakeModels()
    emb._client = SimpleNamespace(models=fake)
    return emb, fake


def test_each_text_is_sent_as_its_own_content(settings):
    emb, fake = make(settings)
    out = emb.embed(["a", "b", "c"], "document")
    assert len(out) == 3
    contents = fake.requests[0]
    assert [c.parts[0].text for c in contents] == ["a", "b", "c"]
    assert out[0] == [0.6, 0.8]  # normalised


def test_cached_texts_are_not_re_embedded(settings):
    emb, fake = make(settings)
    emb.embed(["a", "b"], "document")
    emb.embed(["a", "b", "c"], "document")
    assert [len(r) for r in fake.requests] == [2, 1]
    # query and document embeddings are cached separately
    emb.embed(["a"], "query")
    assert len(fake.requests) == 3
