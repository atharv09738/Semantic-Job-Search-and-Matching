"""Embeddings: OpenAI text-embedding-3-small, or local MiniLM fallback.

Both expose the same interface: encode(texts) -> np.ndarray (n, dim),
so the rest of the pipeline does not care which one is active.
"""
from __future__ import annotations

import time

import numpy as np

from .config import settings


class LocalEmbedder:
    """sentence-transformers all-MiniLM-L6-v2 (384-dim, runs on CPU)."""

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name or settings.local_embed_model)
        self.dim = self.model.get_embedding_dimension()
        self.name = model_name or settings.local_embed_model

    def encode(self, texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=show_progress,
            normalize_embeddings=True,
        )


class OpenAIEmbedder:
    """text-embedding-3-small (1536-dim). Batched; retries on rate limits."""

    def __init__(self, api_key: str | None = None, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or settings.openai_api_key)
        self.model = model
        self.dim = 1536

    def encode(self, texts: list[str], batch_size: int = 512,
               show_progress: bool = False) -> np.ndarray:
        vecs = []
        n = len(texts)
        for i in range(0, n, batch_size):
            batch = [t if t.strip() else " " for t in texts[i:i + batch_size]]
            for attempt in range(5):
                try:
                    resp = self.client.embeddings.create(model=self.model, input=batch)
                    break
                except Exception as e:  # rate limit / transient
                    if attempt == 4:
                        raise
                    wait = 2 ** attempt
                    print(f"[embed] retry {attempt + 1} after error: {e}; sleeping {wait}s")
                    time.sleep(wait)
            vecs.extend([d.embedding for d in resp.data])
            if show_progress:
                print(f"[embed] {min(i + batch_size, n)}/{n}")
        arr = np.array(vecs, dtype=np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
        return arr


def get_embedder() -> LocalEmbedder | OpenAIEmbedder:
    if settings.use_openai:
        print("[embed] using OpenAI text-embedding-3-small")
        return OpenAIEmbedder()
    print("[embed] OPENAI_API_KEY not set -> local fallback "
          f"{settings.local_embed_model}")
    return LocalEmbedder()
