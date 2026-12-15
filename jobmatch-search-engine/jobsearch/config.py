"""Central configuration, loaded from .env with sensible defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


@dataclass
class Settings:
    # --- data ---
    data_input: Path = field(default_factory=lambda: Path(os.environ.get(
        "DATA_INPUT", str(ROOT / "data" / "postings.csv"))))
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get(
        "DATA_DIR", str(ROOT / "data"))))
    sample_size: int = field(default_factory=lambda: int(os.environ.get("SAMPLE_SIZE", "12000")))

    # --- embedding ---
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    # local fallback model if no API key
    local_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- qdrant ---
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", ""))
    qdrant_collection: str = field(default_factory=lambda: _env("QDRANT_COLLECTION", "jobs"))

    # --- reranker ---
    openai_rerank_model: str = field(default_factory=lambda: _env("OPENAI_RERANK_MODEL", "gpt-4o-mini"))
    local_rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- personalisation ---
    personalisation_alpha: float = field(default_factory=lambda: float(
        os.environ.get("PERSONALISATION_ALPHA", "0.35")))

    # --- retrieval knobs ---
    dense_k: int = 60
    bm25_k: int = 60
    # Reciprocal Rank Fusion constant
    rrf_k: int = 60

    @property
    def use_openai(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def processed_path(self) -> Path:
        p = self.data_dir / "processed" / "jobs_clean.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def qdrant_path(self) -> Path:
        p = self.data_dir / "qdrant"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def bm25_path(self) -> Path:
        return self.data_dir / "bm25.pkl"

    @property
    def metrics_dir(self) -> Path:
        p = ROOT / "metrics"
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
