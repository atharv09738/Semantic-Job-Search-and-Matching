"""Step 3: hybrid retrieval - dense (Qdrant) + lexical (BM25) fused with RRF.

Reciprocal Rank Fusion: score(d) = sum over lists L of 1 / (k + rank_L(d)),
k = 60 by convention (Cormack et al. 2009). Simple, no score-scale tuning
needed between cosine scores and BM25 scores.
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass

import pandas as pd

from .config import settings
from .index import tokenize, get_client


@dataclass
class SearchHit:
    doc_id: int          # row index in jobs_clean.parquet
    score: float
    source: str          # "dense" | "bm25" | "hybrid" | "rerank" | "personalised"
    title: str = ""
    company: str = ""
    location: str = ""
    skills: str = ""
    description: str = ""
    detail: dict | None = None  # per-stage debug info (dense/bm25 ranks, rerank score)


class HybridSearch:
    def __init__(self, collection: str | None = None, bm25_path=None):
        self.collection = collection or settings.qdrant_collection
        self.client = get_client()
        self.bm25 = pickle.load(open(bm25_path or settings.bm25_path, "rb"))
        self.embedder = None  # lazy: the eval loop reuses one embedder
        self.df = None
        self._rrf_k = settings.rrf_k

    # ----------------------------------------------------------------
    def dense_search(self, query: str, k: int = 10, embedder=None) -> list[SearchHit]:
        emb = embedder or self._get_embedder()
        vec = emb.encode([query])[0]
        res = self.client.query_points(self.collection, query=vec.tolist(), limit=k)
        hits = []
        for r in res.points:
            p = r.payload
            hits.append(SearchHit(
                doc_id=r.id, score=r.score, source="dense",
                title=p.get("title", ""), company=p.get("company", ""),
                location=p.get("location", ""), skills=p.get("skills", ""),
                description=p.get("description", "")[:400],
            ))
        return hits

    def bm25_search(self, query: str, k: int = 10) -> list[SearchHit]:
        hits = []
        for doc_id, score in self.bm25.query(query, k=k):
            row = self._df().iloc[doc_id]
            hits.append(SearchHit(
                doc_id=doc_id, score=score, source="bm25",
                title=row["title"], company=row["company"],
                location=row["location"], skills=row["skills_text"],
                description=row["description_clean"][:400],
            ))
        return hits

    def hybrid_search(self, query: str, k: int = 10,
                      dense_k: int | None = None, bm25_k: int | None = None,
                      embedder=None) -> list[SearchHit]:
        """Dense + BM25 lists fused with RRF. Returns top-k of the fusion."""
        dense_k = dense_k or settings.dense_k
        bm25_k = bm25_k or settings.bm25_k
        dense = self.dense_search(query, k=dense_k, embedder=embedder)
        lexical = self.bm25_search(query, k=bm25_k)

        rrf: dict[int, float] = {}
        detail: dict[int, dict] = {}
        for hits, name in ((dense, "dense"), (lexical, "bm25")):
            for rank, h in enumerate(hits):
                rrf[h.doc_id] = rrf.get(h.doc_id, 0.0) + 1.0 / (self._rrf_k + rank + 1)
                detail.setdefault(h.doc_id, {})[f"{name}_rank"] = rank + 1
        top = sorted(rrf.items(), key=lambda x: -x[1])[:k]
        return [self._hydrate(doc_id, score, "hybrid", detail.get(doc_id))
                for doc_id, score in top]

    # ----------------------------------------------------------------
    def _get_embedder(self):
        if self.embedder is None:
            from .embed import get_embedder
            self.embedder = get_embedder()
        return self.embedder

    def _df(self):
        if self.df is None:
            self.df = pd.read_parquet(settings.processed_path)
        return self.df

    def _hydrate(self, doc_id, score, source, detail=None) -> SearchHit:
        """doc_id is the row index in jobs_clean.parquet (Qdrant point ids are the same)."""
        row = self._df().iloc[doc_id]
        return SearchHit(
            doc_id=doc_id, score=score, source=source,
            title=row["title"], company=row["company"],
            location=row["location"], skills=row["skills_text"],
            description=row["description_clean"][:400], detail=detail,
        )


def timeit(fn, *args, **kwargs):
    t0 = time.time()
    out = fn(*args, **kwargs)
    return out, (time.time() - t0) * 1000
