"""Step 5: personalisation via a preference vector.

The preference vector is the normalised mean of the embeddings of jobs the
user liked. Personalised score = (1-alpha) * relevance + alpha * cosine(preference, doc).
Alpha = 0.35 by default: enough to shift results without drowning relevance.

The preference vector is stored per user in a small JSON file; in a real
system this would live in a feature store / user profile service.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import settings
from .hybrid import SearchHit

PREFS_FILE = settings.data_dir / "user_preferences.json"


class Personalisation:
    def __init__(self, prefs_file: Path | None = None, alpha: float | None = None):
        self.prefs_file = Path(prefs_file) if prefs_file else PREFS_FILE
        self.alpha = settings.personalisation_alpha if alpha is None else alpha
        self.prefs: dict[str, dict] = {}
        self._load()

    # ---------------------------------------------------------- storage
    def _load(self):
        if self.prefs_file.exists():
            self.prefs = json.load(open(self.prefs_file))

    def _save(self):
        self.prefs_file.parent.mkdir(parents=True, exist_ok=True)
        json.dump(self.prefs, open(self.prefs_file, "w"), indent=2)

    # ---------------------------------------------------------- profile
    def update_from_likes(self, user: str, liked_doc_ids: list[int]) -> np.ndarray | None:
        """Recompute user preference vector from liked job doc_ids (row indices)."""
        import pandas as pd
        from .embed import get_embedder

        if not liked_doc_ids:
            return None
        df = pd.read_parquet(settings.processed_path)
        valid = [i for i in liked_doc_ids if 0 <= i < len(df)]
        if not valid:
            return None
        texts = [df.iloc[i]["embed_text"] for i in valid]
        emb = get_embedder()
        vecs = emb.encode(texts)
        pref_vec = np.mean(vecs, axis=0)
        pref_vec /= np.linalg.norm(pref_vec) + 1e-9
        self.prefs[user] = {
            "vector": pref_vec.tolist(),
            "liked_doc_ids": sorted(set(liked_doc_ids)),
        }
        self._save()
        return pref_vec

    def get_vector(self, user: str) -> np.ndarray | None:
        p = self.prefs.get(user)
        return np.array(p["vector"]) if p else None

    # ---------------------------------------------------------- ranking
    def personalise(self, hits: list[SearchHit], user: str,
                    doc_vectors: dict[int, np.ndarray] | None = None,
                    client=None) -> list[SearchHit]:
        """Boost jobs similar to the user's liked jobs.

        score = (1 - alpha) * rerank_score + alpha * cosine(pref_vec, doc_vec)
        Works on any hit list whose source is rerank or hybrid; scores are
        min-max normalised within the candidate set first (cross-encoder
        scores are logits, LLM scores are 0-1).

        `client`: a Qdrant client to fetch document vectors from. Reuse the
        engine's client - the embedded local store allows one client per path.
        """
        pref = self.get_vector(user)
        if pref is None or not hits:
            return hits

        if doc_vectors is None:
            doc_vectors = {h.doc_id: self._doc_vec(h.doc_id, client=client)
                           for h in hits}

        # min-max normalise relevance scores within the candidate set
        scores = np.array([h.score for h in hits], dtype=np.float64)
        lo, hi = scores.min(), scores.max()
        rel = (scores - lo) / (hi - lo) if hi > lo else np.ones_like(scores)

        out = []
        for h, r in zip(hits, rel):
            dv = doc_vectors.get(h.doc_id)
            sim = float(np.dot(pref, dv)) if dv is not None else 0.0
            final = (1 - self.alpha) * r + self.alpha * sim
            out.append(SearchHit(
                doc_id=h.doc_id, score=final, source="personalised",
                title=h.title, company=h.company, location=h.location,
                skills=h.skills, description=h.description,
                detail={**(h.detail or {}), "relevance": float(r),
                        "pref_sim": round(sim, 4),
                        "alpha": self.alpha},
            ))
        out.sort(key=lambda h: -h.score)
        for rank, h in enumerate(out):
            h.detail["personalised_rank"] = rank + 1
        return out

    def _doc_vec(self, doc_id: int, client=None) -> np.ndarray | None:
        """Fetch a document vector from the Qdrant index by point id."""
        try:
            if client is None:
                from .index import get_client
                client = get_client()
            pts = client.retrieve(self.collection_name(), ids=[doc_id], with_vectors=True)
            if pts:
                return np.array(pts[0].vector, dtype=np.float32)
        except Exception as e:
            print(f"[personalise] could not fetch vector for doc {doc_id}: {e}")
        return None

    @staticmethod
    def collection_name() -> str:
        return settings.qdrant_collection
