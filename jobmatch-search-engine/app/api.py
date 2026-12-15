"""FastAPI wrapper around SearchEngine. Run: uvicorn app.api:app --port 8000"""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobsearch.search import SearchEngine  # noqa: E402

app = FastAPI(title="Semantic Job Search", version="1.0")
engine = SearchEngine()


class SearchResponse(BaseModel):
    query: str
    results: list[dict]
    timings_ms: dict


@app.on_event("shutdown")
def _shutdown():
    engine.close()


@app.get("/search")
def search(q: str, k: int = 10, rerank: bool = True, user: str | None = None):
    if not q.strip():
        raise HTTPException(400, "empty query")
    out = engine.search(q, k=k, rerank=rerank, user=user)
    return {
        "query": q,
        "timings_ms": out["timings_ms"],
        "results": [
            {
                "doc_id": h.doc_id, "score": round(h.score, 4), "source": h.source,
                "title": h.title, "company": h.company, "location": h.location,
                "skills": h.skills, "description": h.description[:300],
            }
            for h in out["results"]
        ],
    }


@app.get("/health")
def health():
    return {"status": "ok", "n_docs": len(engine.hybrid._df())}


class LikeRequest(BaseModel):
    user: str
    doc_ids: list[int]


@app.post("/likes")
def likes(req: LikeRequest):
    """Record liked jobs -> updates the user's preference vector."""
    vec = engine.personalisation.update_from_likes(req.user, req.doc_ids)
    if vec is None:
        raise HTTPException(400, "no valid doc_ids")
    return {"user": req.user, "n_liked": len(req.doc_ids),
            "updated": True}
