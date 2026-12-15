"""Step 3+4 evaluation: dense vs BM25 vs hybrid vs reranked.

Metrics on the 50 labelled queries:
  - Recall@10: fraction of labelled-relevant docs that appear in top-10
  - P@5: precision at 5
  - MRR@10
  - top-5 relevance: fraction of the top-5 results that are labelled relevant
    (this is the headline "reranker lift" number the task asks for)

Reads: eval/qrels.json  (query -> [relevant doc_ids])
Writes: metrics/eval_results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobsearch.hybrid import HybridSearch                     # noqa: E402
from jobsearch.rerank import get_reranker                     # noqa: E402
from jobsearch.config import settings                        # noqa: E402

QRELS_PATH = ROOT / "eval" / "qrels.json"
OUT_PATH = settings.metrics_dir / "eval_results.json"


def recall_at_k(ranked_ids: list[int], relevant: set[int], k: int) -> float:
    """Fraction of the relevant set that appears in the top-k."""
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def precision_at_k(ranked_ids: list[int], relevant: set[int], k: int) -> float:
    if not ranked_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / k


def top5_relevance(ranked_ids: list[int], relevant: set[int]) -> float:
    """= precision@5, but named to match the task's "top-5 relevance" ask."""
    return precision_at_k(ranked_ids, relevant, 5)


def mrr_at_k(ranked_ids: list[int], relevant: set[int], k: int = 10) -> float:
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_stages(k_retrieval: int = 10, rerank_depth: int = 30) -> dict:
    qrels = json.load(open(QRELS_PATH))
    searcher = HybridSearch()
    reranker = None
    stages = {
        "dense": lambda q: [h.doc_id for h in searcher.dense_search(q, k=k_retrieval)],
        "bm25": lambda q: [h.doc_id for h in searcher.bm25_search(q, k=k_retrieval)],
        "hybrid": lambda q: [h.doc_id for h in searcher.hybrid_search(q, k=k_retrieval)],
    }

    results: dict[str, dict] = {}
    latencies: dict[str, list[float]] = {s: [] for s in list(stages) + ["rerank", "hybrid+rerank"]}

    for qi, (query, relevant) in enumerate(qrels.items()):
        relevant = set(relevant)
        for name, fn in stages.items():
            t0 = time.time()
            ids = fn(query)
            latencies[name].append((time.time() - t0) * 1000)
            d = results.setdefault(name, {"recall@10": [], "p@5": [],
                                          "mrr@10": [], "top5_rel": []})
            d["recall@10"].append(recall_at_k(ids, relevant, 10))
            d["p@5"].append(precision_at_k(ids, relevant, 5))
            d["mrr@10"].append(mrr_at_k(ids, relevant))
            d["top5_rel"].append(top5_relevance(ids, relevant))

        # rerank stage: hybrid top-30 -> reranker -> top-10
        if reranker is None:
            reranker = get_reranker()
        t0 = time.time()
        cands = searcher.hybrid_search(query, k=rerank_depth)
        t_hybrid = (time.time() - t0) * 1000
        t0 = time.time()
        reranked = reranker.rerank(query, cands, top_k=k_retrieval)
        t_rr = (time.time() - t0) * 1000
        ids = [h.doc_id for h in reranked]
        latencies["rerank"].append(t_rr)
        latencies["hybrid+rerank"].append(t_hybrid + t_rr)
        d = results.setdefault("hybrid+rerank", {"recall@10": [], "p@5": [],
                                                 "mrr@10": [], "top5_rel": []})
        d["recall@10"].append(recall_at_k(ids, relevant, 10))
        d["p@5"].append(precision_at_k(ids, relevant, 5))
        d["mrr@10"].append(mrr_at_k(ids, relevant))
        d["top5_rel"].append(top5_relevance(ids, relevant))
        print(f"[eval] {qi + 1}/{len(qrels)} {query[:45]!r}")

    summary = {}
    for name, d in results.items():
        summary[name] = {
            "recall@10": round(float(np.mean(d["recall@10"])), 4),
            "p@5": round(float(np.mean(d["p@5"])), 4),
            "mrr@10": round(float(np.mean(d["mrr@10"])), 4),
            "top5_relevance": round(float(np.mean(d["top5_rel"])), 4),
            "latency_ms_p50": round(float(np.median(latencies[name])), 1),
        }

    # reranker lift vs the unranked hybrid baseline
    if "hybrid" in summary and "hybrid+rerank" in summary:
        base = summary["hybrid"]["top5_relevance"]
        lifted = summary["hybrid+rerank"]["top5_relevance"]
        summary["reranker_lift"] = {
            "baseline_top5": base,
            "reranked_top5": lifted,
            "absolute_lift": round(lifted - base, 4),
            "relative_lift": round((lifted - base) / base, 4) if base else None,
        }

    summary["n_queries"] = len(qrels)
    json.dump(summary, open(OUT_PATH, "w"), indent=2)
    print(f"\n[eval] results -> {OUT_PATH}")
    return summary


def pretty_print(summary: dict):
    print("\n=== Evaluation on the 50 labelled queries ===")
    cols = ["", "recall@10", "p@5", "mrr@10", "top5_rel", "ms p50"]
    print(f"{'stage':<16}{'recall@10':>10}{'p@5':>8}{'mrr@10':>9}{'top5_rel':>10}{'ms(p50)':>9}")
    for name in ("dense", "bm25", "hybrid", "hybrid+rerank"):
        if name not in summary:
            continue
        s = summary[name]
        print(f"{name:<16}{s['recall@10']:>10.3f}{s['p@5']:>8.3f}"
              f"{s['mrr@10']:>9.3f}{s['top5_relevance']:>10.3f}"
              f"{s['latency_ms_p50']:>9.1f}")
    if "reranker_lift" in summary:
        l = summary["reranker_lift"]
        print(f"\nReranker lift: top-5 relevance {l['baseline_top5']:.1%} -> "
              f"{l['reranked_top5']:.1%} (absolute +{l['absolute_lift']:.1%}, "
              f"relative +{l['relative_lift']:.1%})")


if __name__ == "__main__":
    s = evaluate_stages()
    pretty_print(s)
