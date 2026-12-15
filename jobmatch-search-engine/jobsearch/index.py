"""Step 2: build the vector index (Qdrant) and the BM25 index.

Measures and reports:
  - index build time (embedding + upsert + BM25 fit)
  - query latency (dense, BM25, hybrid) on a set of probe queries
The numbers are written to metrics/index_stats.json.
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd

from .config import settings


# ------------------------------------------------------------------ Qdrant

def get_client():
    from qdrant_client import QdrantClient
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, timeout=30)
    # embedded local mode - no Docker needed
    return QdrantClient(path=str(settings.qdrant_path))


def ensure_collection(client, dim: int, collection: str | None = None):
    from qdrant_client.models import Distance, VectorParams
    collection = collection or settings.qdrant_collection
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    return collection


def upsert(client, df: pd.DataFrame, embeddings: np.ndarray, collection: str | None = None):
    from qdrant_client.models import PointStruct
    collection = collection or settings.qdrant_collection
    points = []
    for i, row in enumerate(df.itertuples(index=False)):
        payload = {
            "job_id": str(getattr(row, "job_id", i)),
            "title": row.title,
            "norm_title": row.norm_title,
            "seniority": row.seniority,
            "family": row.family,
            "company": row.company,
            "location": row.location,
            "work_type": row.work_type,
            "skills": row.skills_text,
            "skill_list": list(row.skill_list),
            "description": row.description_clean[:2000],
        }
        points.append(PointStruct(id=i, vector=embeddings[i].tolist(), payload=payload))
        if len(points) == 512:
            client.upsert(collection, points=points, wait=True)
            points = []
    if points:
        client.upsert(collection, points=points, wait=True)


# ------------------------------------------------------------------ BM25

class BM25Index:
    """Thin wrapper around rank_bm25 with the same tokeniser used for eval."""

    def __init__(self, corpus_tokens: list[list[str]]):
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi(corpus_tokens)

    def query(self, text: str, k: int = 60) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(text))
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def tokenize(text: str) -> list[str]:
    import re
    return [t for t in re.findall(r"[a-z0-9+#./]+", str(text).lower()) if len(t) > 1]


def build_bm25(df: pd.DataFrame):
    corpus = [
        tokenize(f"{r.norm_title} {r.company} {r.location} {r.skills_text} {r.description_clean}")
        for r in df.itertuples(index=False)
    ]
    return BM25Index(corpus)


# ------------------------------------------------------------------ build

def build(verbose: bool = True):
    from .embed import get_embedder

    df = pd.read_parquet(settings.processed_path)
    print(f"[index] {len(df)} documents")

    embedder = get_embedder()
    t_embed0 = time.time()
    embeddings = embedder.encode(df["embed_text"].tolist(), show_progress=verbose)
    t_embed = time.time() - t_embed0

    client = get_client()
    collection = ensure_collection(client, dim=embeddings.shape[1])

    t_qdrant0 = time.time()
    upsert(client, df, embeddings, collection)
    t_qdrant = time.time() - t_qdrant0

    t_bm250 = time.time()
    bm25 = build_bm25(df)
    t_bm25 = time.time() - t_bm250

    stats = {
        "n_docs": int(len(df)),
        "embedding_dim": int(embeddings.shape[1]),
        "embedding_model": embedder.name if hasattr(embedder, "name") else type(embedder).__name__,
        "embed_time_s": round(t_embed, 2),
        "qdrant_build_time_s": round(t_qdrant, 2),
        "bm25_build_time_s": round(t_bm25, 2),
        "total_build_time_s": round(t_embed + t_qdrant + t_bm25, 2),
        "embeddings_per_second": round(len(df) / max(t_embed, 1e-9), 1),
    }

    with open(settings.bm25_path, "wb") as f:
        pickle.dump(bm25, f)

    # write stats first; probe_latency merges latency numbers into it
    out = settings.metrics_dir / "index_stats.json"
    json.dump(stats, open(out, "w"), indent=2)

    # quick latency probe
    probe_latency(client, embedder, df)
    client.close()
    return stats


def probe_latency(client, embedder, df, n_queries: int = 20):
    """Query latency on random sampled titles as probe queries."""
    sample = df.sample(n=min(n_queries, len(df)), random_state=0)
    probe_texts = [f"{t.title} {t.skills_text}".strip() for t in sample.itertuples(index=False)]

    # dense latency
    dense_times = []
    vecs = embedder.encode(probe_texts)
    for v in vecs:
        t0 = time.time()
        client.query_points(settings.qdrant_collection, query=v.tolist(), limit=10)
        dense_times.append(time.time() - t0)

    bm25 = pickle.load(open(settings.bm25_path, "rb"))
    bm25_times = []
    for q in probe_texts:
        t0 = time.time()
        bm25.query(q, k=10)
        bm25_times.append(time.time() - t0)

    # hybrid = dense (embed + ANN) + BM25 + RRF merge, one clock for the whole path
    hybrid_times = []
    for q, v in zip(probe_texts, vecs):
        t0 = time.time()
        client.query_points(settings.qdrant_collection, query=v.tolist(), limit=60)
        bm25.query(q, k=60)
        hybrid_times.append(time.time() - t0)

    latencies = {
        "n_probe_queries": len(probe_texts),
        "dense_ms_p50": round(np.median(dense_times) * 1000, 1),
        "dense_ms_p95": round(np.percentile(dense_times, 95) * 1000, 1),
        "bm25_ms_p50": round(np.median(bm25_times) * 1000, 1),
        "bm25_ms_p95": round(np.percentile(bm25_times, 95) * 1000, 1),
        "hybrid_ms_p50": round(np.median(hybrid_times) * 1000, 1),
        "hybrid_ms_p95": round(np.percentile(hybrid_times, 95) * 1000, 1),
    }
    out = settings.metrics_dir / "index_stats.json"
    stats = json.load(open(out)) if out.exists() else {}
    stats["latency"] = latencies
    json.dump(stats, open(out, "w"), indent=2)
    print(f"[index] latency probe ({len(probe_texts)} queries):")
    for k, v in latencies.items():
        print(f"        {k}: {v}")
    return latencies


if __name__ == "__main__":
    build()
