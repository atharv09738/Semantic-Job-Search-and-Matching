"""End-to-end SearchEngine facade: query -> hybrid -> [rerank] -> [personalise].

This is the object the API, Streamlit app and eval scripts all use, so the
numbered pipeline stages stay identical everywhere.
"""
from __future__ import annotations

import time

from .config import settings
from .hybrid import HybridSearch, SearchHit
from .rerank import get_reranker
from .personalise import Personalisation


class SearchEngine:
    def __init__(self, collection: str | None = None):
        self.hybrid = HybridSearch(collection=collection)
        self.reranker = None  # lazy-loaded: heavy model
        self.personalisation = Personalisation()

    def search(self, query: str, k: int = 10, rerank: bool = True,
               rerank_depth: int = 30, user: str | None = None) -> dict:
        """Full pipeline. Returns a dict with stage-by-stage results and timings."""
        t0 = time.time()
        candidates = self.hybrid.hybrid_search(query, k=max(rerank_depth, k))
        t_hybrid = time.time() - t0

        hits = candidates[:k]
        t_rerank = 0.0
        if rerank:
            reranker = self._get_reranker()
            t0 = time.time()
            hits = reranker.rerank(query, candidates, top_k=k)
            t_rerank = time.time() - t0

        t_pers = 0.0
        if user:
            t0 = time.time()
            hits = self.personalisation.personalise(
                hits, user, client=self.hybrid.client)
            t_pers = time.time() - t0

        return {
            "query": query,
            "results": hits,
            "timings_ms": {
                "hybrid": round(t_hybrid * 1000, 1),
                "rerank": round(t_rerank * 1000, 1),
                "personalisation": round(t_pers * 1000, 1),
                "total": round((t_hybrid + t_rerank + t_pers) * 1000, 1),
            },
        }

    def _get_reranker(self):
        if self.reranker is None:
            self.reranker = get_reranker()
        return self.reranker

    def close(self):
        try:
            self.hybrid.client.close()
        except Exception:
            pass


def format_hit(h: SearchHit, verbose: bool = False) -> str:
    line = f"[{h.score:.3f}] {h.title} — {h.company} ({h.location})"
    if verbose:
        line += f"\n    skills: {h.skills}"
        line += f"\n    {h.description[:150]}..."
    return line
