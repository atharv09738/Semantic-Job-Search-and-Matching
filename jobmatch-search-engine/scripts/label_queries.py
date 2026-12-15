"""Assisted labelling: pre-label candidates for the 50 eval queries.

For each of the 50 queries, run hybrid retrieval (top-10), then have an LLM
(or a heuristic scorer if no LLM is available) propose relevance labels with
short reasons. The human then reviews these in scripts/label_queries.py's
interactive mode and confirms/overturns each one -> eval/qrels.json.

This is "assisted hand labelling": machine proposes, human disposes.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.eval_queries import EVAL_QUERIES          # noqa: E402
from jobsearch.hybrid import HybridSearch, SearchHit  # noqa: E402
from jobsearch.config import settings               # noqa: E402

QRELS_PATH = ROOT / "eval" / "qrels.json"
CANDIDATES_PATH = ROOT / "eval" / "candidates.json"


# --------------------------------------------------------------- heuristic labeller
def heuristic_relevance(query: str, hit: SearchHit) -> tuple[bool, str]:
    """Cheap offline label: keyword overlap on title + skills.

    Used only when no LLM is available (offline laptop run) and as a second
    opinion next to the LLM label. Deliberately simple so a human can audit it.
    """
    q = set(re.findall(r"[a-z0-9+#]+", query.lower()))
    text = f"{hit.title} {hit.skills}".lower()
    t = set(re.findall(r"[a-z0-9+#]+", text))
    role_words = q & t
    overlap = len(role_words)
    # normalised title match matters most
    return (overlap >= 2), (
        f"keyword overlap {overlap}: {sorted(role_words)[:5]}" if overlap
        else "no title/skill overlap")


# --------------------------------------------------------------- LLM labeller
def llm_relevance(query: str, candidates: list[SearchHit]) -> list[dict]:
    """Ask an LLM to label relevance for the query's top candidates at once."""
    from openai import OpenAI
    client = OpenAI(api_key=settings.openai_api_key)
    lines = "\n".join(
        f"{i}. {h.title} | {h.company} | {h.location} | skills: {h.skills} | "
        f"{h.description[:200]}"
        for i, h in enumerate(candidates))
    prompt = (
        f"A job seeker searched for: \"{query}\"\n\n"
        f"Top retrieved job postings:\n{lines}\n\n"
        "For each posting, decide if it is a relevant result for this search. "
        "Relevant = the role matches the searched job, and stated constraints "
        "(seniority, skills, location, work type) roughly match.\n"
        "Return ONLY a JSON array: [{\"index\": 0, \"relevant\": true, "
        "\"reason\": \"...\"}, ...]"
    )
    resp = client.chat.completions.create(
        model=settings.openai_rerank_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = resp.choices[0].message.content.strip()
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    out = json.loads(m.group(0))
    for item, h in zip(out, candidates):
        item["title"] = h.title
        item["doc_id"] = h.doc_id
    return out


# --------------------------------------------------------------- main flow
def propose_candidates(top_n: int = 10) -> None:
    """Run hybrid retrieval for all 50 queries and save the candidate pools."""
    searcher = HybridSearch()
    df = pd.read_parquet(settings.processed_path)
    all_cands = {}
    for qi, query in enumerate(EVAL_QUERIES):
        hits = searcher.hybrid_search(query, k=top_n)
        all_cands[query] = [
            {"doc_id": h.doc_id, "title": h.title, "company": h.company,
             "location": h.location, "skills": h.skills,
             "description": h.description[:300]}
            for h in hits
        ]
        print(f"[label] {qi + 1}/50: {query!r} -> {len(hits)} candidates")
    json.dump(all_cands, open(CANDIDATES_PATH, "w"), indent=2)
    print(f"[label] wrote {CANDIDATES_PATH}")


def auto_label() -> None:
    """LLM-assisted pre-labelling of all candidate pools -> eval/labels_draft.json."""
    cands = json.load(open(CANDIDATES_PATH))
    drafts = {}
    for qi, (query, pool) in enumerate(cands.items()):
        hits = [SearchHit(doc_id=c["doc_id"], score=0, source="label",
                          title=c["title"], company=c["company"],
                          location=c["location"], skills=c["skills"],
                          description=c.get("description", ""))
                for c in pool]
        if settings.use_openai:
            try:
                labels = llm_relevance(query, hits)
                drafts[query] = labels
                print(f"[label] {qi + 1}/50 LLM-labelled: {query!r}")
                continue
            except Exception as e:
                print(f"[label] LLM failed for {query!r}: {e}; heuristic")
        drafts[query] = [
            {"index": i, "doc_id": c["doc_id"], "title": c["title"],
             "relevant": heuristic_relevance(query, hits[i])[0],
             "reason": heuristic_relevance(query, hits[i])[1]}
            for i, c in enumerate(pool)
        ]
    out = ROOT / "eval" / "labels_draft.json"
    json.dump(drafts, open(out, "w"), indent=2)
    print(f"[label] draft labels -> {out}")


def interactive_review() -> None:
    """Human-in-the-loop: walk through the draft labels, keep or flip each."""
    drafts = json.load(open(ROOT / "eval" / "labels_draft.json"))
    qrels: dict[str, list[int]] = {}
    if QRELS_PATH.exists():
        qrels = json.load(open(QRELS_PATH))
    for qi, (query, labels) in enumerate(drafts.items()):
        print(f"\n=== {qi + 1}/50: {query!r} ===")
        for lab in labels:
            print(f"  [{lab['doc_id']:>5}] {lab.get('title', '')[:60]!r} "
                  f"proposed={'REL' if lab.get('relevant') else 'not'} "
                  f"({lab.get('reason', '')[:70]})")
        print(f"  currently marked relevant: {qrels.get(query, [])}")
        ans = input("doc_ids to mark RELEVANT (space-separated; "
                    "Enter=accept proposals; 'k'=keep current; 's'=skip): ").strip()
        if ans.lower() in ("s", "k"):
            continue
        rel_ids = {int(x) for x in ans.split()} if ans else {
            lab["doc_id"] for lab in labels if lab.get("relevant")}
        qrels[query] = sorted(rel_ids)
    json.dump(qrels, open(QRELS_PATH, "w"), indent=2)
    print(f"\n[label] qrels -> {QRELS_PATH}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "candidates"):
        propose_candidates()
    if mode in ("all", "label"):
        auto_label()
    if mode in ("all", "review"):
        interactive_review()
