"""Runtime settings, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    gemini_api_key: str = Field(
        default="", validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )

    # Model routing. Names are configurable because Google renames/retires models often.
    model_lite: str = Field(default="gemini-3.5-flash-lite", alias="CG_MODEL_LITE")
    model_standard: str = Field(default="gemini-3.6-flash", alias="CG_MODEL_STANDARD")
    rpm_lite: int = Field(default=15, alias="CG_RPM_LITE")
    rpm_standard: int = Field(default=10, alias="CG_RPM_STANDARD")
    max_retries: int = Field(default=3, alias="CG_MAX_RETRIES")
    llm_timeout_s: float = Field(default=90.0, alias="CG_LLM_TIMEOUT_S")
    # Gemini 3 thinking effort: minimal | low | medium | high. Empty = model default.
    # Extraction is mostly copying text, so deep reasoning only adds latency.
    thinking_level: str = Field(default="low", alias="CG_THINKING_LEVEL")

    # Routing by length: >= complex threshold -> standard model; < simple threshold
    # -> lite model; in between the classifier's complexity verdict decides.
    complex_char_threshold: int = Field(default=60_000, alias="CG_COMPLEX_CHARS")
    simple_char_threshold: int = Field(default=20_000, alias="CG_SIMPLE_CHARS")
    # Extraction chunk size and overlap (characters).
    chunk_chars: int = Field(default=80_000, alias="CG_CHUNK_CHARS")
    chunk_overlap: int = Field(default=2_000, alias="CG_CHUNK_OVERLAP")

    # Overall risk score (0-100) at or above which a contract needs human review.
    review_threshold: int = Field(default=60, alias="CG_REVIEW_THRESHOLD")

    # Embeddings + vector search (Phase 2).
    embed_model: str = Field(default="gemini-embedding-2", alias="CG_EMBED_MODEL")
    embed_dim: int = Field(default=768, alias="CG_EMBED_DIM")
    rpm_embed: int = Field(default=100, alias="CG_RPM_EMBED")
    qdrant_url: str = Field(default="", alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")
    # Used when QDRANT_URL is empty: an embedded, on-disk Qdrant (one process at a time).
    qdrant_path: Path = Field(default=ROOT / ".cache" / "qdrant", alias="CG_QDRANT_PATH")
    qdrant_collection: str = Field(default="contract_passages", alias="CG_QDRANT_COLLECTION")
    passage_chars: int = Field(default=1_200, alias="CG_PASSAGE_CHARS")
    passage_overlap: int = Field(default=200, alias="CG_PASSAGE_OVERLAP")
    # "hybrid" = dense + keyword (sparse, IDF-weighted) fused with RRF; "dense" = embeddings only.
    retrieval_mode: Literal["hybrid", "dense"] = Field(default="hybrid", alias="CG_RETRIEVAL")

    # Copilot (RAG) settings.
    copilot_top_k: int = Field(default=6, alias="CG_COPILOT_TOP_K")
    copilot_tier: Literal["lite", "standard"] = Field(default="lite", alias="CG_COPILOT_TIER")

    mongodb_uri: str = Field(default="", alias="MONGODB_URI")
    mongodb_db: str = Field(default="contractsentinel", alias="CG_MONGODB_DB")
    cache_path: Path = Field(default=ROOT / ".cache" / "llm_cache.sqlite", alias="CG_CACHE_PATH")
    cache_enabled: bool = Field(default=True, alias="CG_CACHE_ENABLED")
    store_path: Path = Field(default=ROOT / ".cache" / "contracts.sqlite", alias="CG_STORE_PATH")

    data_dir: Path = Field(default=ROOT / "data", alias="CG_DATA_DIR")


@lru_cache
def get_settings() -> Settings:
    return Settings()
