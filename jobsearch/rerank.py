"""Step 4: reranking stage.

Two interchangeable backends:
  - LLMBasedReranker: OpenAI chat model scores (query, doc) pairs. No API key
    or on failure -> falls back to the cross-encoder.
  - CrossEncoderReranker: cross-encoder/ms-marco-MiniLM-L-6-v2, local, CPU.
Both implement rerank(query, hits, top_k) -> hits, and record per-doc scores
in hit.detail so the eval script can compare stages.

The reranker runs ONLY on the top-N candidates from hybrid retrieval
(N=30), so cost scales with candidate count, not corpus size.
"""
from __future__ import annotations

import json
import re
import time

from .hybrid import SearchHit


def doc_text(hit: SearchHit, max_len: int = 600) -> str:
    return f"{hit.title} | {hit.skills} | {hit.description[:max_len]}"


class CrossEncoderReranker:
    """ms-marco-MiniLM-L-6-v2: a lightweight cross-encoder trained on MS MARCO
    relevance data. ~40ms/pair on CPU, so top-30 candidates cost ~1.2s."""

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder
        from .config import settings
        self.model = CrossEncoder(model_name or settings.local_rerank_model, max_length=512)
        self.name = model_name or settings.local_rerank_model

    def rerank(self, query: str, hits: list[SearchHit], top_k: int = 10) -> list[SearchHit]:
        if not hits:
            return []
        pairs = [(query, doc_text(h)) for h in hits]
        scores = self.model.predict(pairs, show_progress_bar=False)
        order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))
        out = []
        for rank, i in enumerate(order[:top_k]):
            h = hits[i]
            out.append(SearchHit(
                doc_id=h.doc_id, score=float(scores[i]), source="rerank",
                title=h.title, company=h.company, location=h.location,
                skills=h.skills, description=h.description,
                detail={**(h.detail or {}), "rerank_score": float(scores[i]),
                         "rerank_rank": rank + 1},
            ))
        return out


class LLMBasedReranker:
    """Rerank with an OpenAI chat model: one prompt, numbered candidates,
    the model returns a JSON array of {index, score} on a 0-1 relevance scale."""

    def __init__(self, api_key=None, model=None):
        from .config import settings
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or settings.openai_api_key)
        self.model = model or settings.openai_rerank_model
        self.fallback = None

    def rerank(self, query: str, hits: list[SearchHit], top_k: int = 10) -> list[SearchHit]:
        if not hits:
            return []
        try:
            return self._rerank_llm(query, hits, top_k)
        except Exception as e:
            print(f"[rerank] LLM rerank failed ({e}); falling back to cross-encoder")
            if self.fallback is None:
                self.fallback = CrossEncoderReranker()
            return self.fallback.rerank(query, hits, top_k)

    def _rerank_llm(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        cand_lines = "\n".join(
            f"{i}. {doc_text(h, 400)}" for i, h in enumerate(hits))
        prompt = (
            f"You are ranking job postings for the search query below.\n"
            f"QUERY: {query}\n\n"
            f"CANDIDATES (numbered):\n{cand_lines}\n\n"
            "Score each candidate 0-100 on how relevant it is for the query: "
            "does the role, seniority, skills and location match what the query asks for? "
            "100 = perfectly relevant, 0 = unrelated.\n"
            "Return ONLY a JSON array like [{\"index\": 0, \"score\": 92}, ...], "
            "no other text."
        )
        t0 = time.time()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw = resp.choices[0].message.content.strip()
        pairs = self._parse_scores(raw, len(hits))
        dt = time.time() - t0
        order = sorted(pairs, key=lambda x: -x[1])
        out = []
        for rank, (i, s) in enumerate(order[:top_k]):
            h = hits[i]
            out.append(SearchHit(
                doc_id=h.doc_id, score=s / 100.0, source="rerank",
                title=h.title, company=h.company, location=h.location,
                skills=h.skills, description=h.description,
                detail={**(h.detail or {}), "rerank_score": s / 100.0,
                        "rerank_rank": rank + 1, "llm_latency_s": round(dt, 2),
                        "reranker": f"llm:{self.model}"},
            ))
        return out

    @staticmethod
    def _parse_scores(raw: str, n: int) -> list[tuple[int, float]]:
        """Parse the model output; tolerate markdown fences around the JSON."""
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if not m:
            raise ValueError(f"no JSON array in reranker output: {raw[:200]}")
        pairs = []
        for item in json.loads(m.group(0)):
            i, s = int(item["index"]), float(item["score"])
            if 0 <= i < n:
                pairs.append((i, s))
        if not pairs:
            raise ValueError("empty parsed scores")
        return pairs


def get_reranker():
    """LLM reranker if an OpenAI key is set, else the local cross-encoder."""
    from .config import settings
    if settings.use_openai:
        print(f"[rerank] using LLM reranker ({settings.openai_rerank_model}) "
              "with cross-encoder fallback")
        return LLMBasedReranker()
    print(f"[rerank] OPENAI_API_KEY not set -> local cross-encoder "
          f"({settings.local_rerank_model})")
    return CrossEncoderReranker()
