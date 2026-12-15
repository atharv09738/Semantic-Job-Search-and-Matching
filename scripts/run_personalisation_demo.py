"""Personalisation before/after demo: python scripts/run_personalisation_demo.py

Simulates a user who likes a few jobs from an initial search, then shows how
the same query's results shift once the preference vector is applied.
Writes metrics/personalisation_examples.json (used by the README).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobsearch.search import SearchEngine, format_hit  # noqa: E402
from jobsearch.config import settings  # noqa: E402

# Demo personas: (profile-building query, liked result positions 1-based,
# broad follow-up query where the preference should visibly shift results).
# The point: likes collected on a SPECIFIC query should bend results of a
# VAGUE query toward the user's taste - that's what personalisation is for.
DEMO_SCENARIOS = [
    # likes Python/backend jobs -> broad "software engineer" tilts Python/backend
    ("software engineer with Python and AWS experience", [1, 2], "software engineer"),
    # likes data-pipeline jobs -> broad "data" roles tilt toward engineering
    ("data engineer Spark Airflow pipelines", [1, 3], "data jobs"),
    # likes healthcare ICU roles -> broad "nurse" tilts toward ICU
    ("registered nurse hospital ICU", [1, 2], "nurse"),
]
DEMO_USER = "demo_user"


def run():
    engine = SearchEngine()
    pers = engine.personalisation
    examples = []

    for profile_query, like_positions, broad_query in DEMO_SCENARIOS:
        # 1. build the profile: user searches a specific query and likes results
        profile_search = engine.search(profile_query, k=10, rerank=True, user=None)
        liked_ids = [profile_search["results"][p - 1].doc_id for p in like_positions
                     if p - 1 < len(profile_search["results"])]
        liked_titles = [h.title for h in profile_search["results"]
                        if h.doc_id in liked_ids]
        pers.update_from_likes(DEMO_USER, liked_ids)

        # 2. BEFORE: the broad query with no personalisation
        before = engine.search(broad_query, k=10, rerank=True, user=None)
        # 3. AFTER: same broad query, preference vector applied
        after = engine.search(broad_query, k=10, rerank=True, user=DEMO_USER)

        def rows(out):
            return [{"rank": i + 1, "title": h.title, "company": h.company,
                     "score": round(h.score, 3),
                     "pref_sim": (h.detail or {}).get("pref_sim")}
                    for i, h in enumerate(out["results"])]

        before_ids = [h.doc_id for h in before["results"]]
        after_ids = [h.doc_id for h in after["results"]]
        entered = [r for r in rows(after)[:5] if r not in rows(before)[:5]]
        examples.append({
            "profile_query": profile_query,
            "liked_titles": liked_titles,
            "broad_query": broad_query,
            "before_top5": rows(before)[:5],
            "after_top5": rows(after)[:5],
            "new_in_top5": [r["title"] for r in entered],
            "rank_changes": {h.title: (before_ids.index(h.doc_id) + 1, after_ids.index(h.doc_id) + 1)
                             for h in after["results"] if h.doc_id in before_ids
                             and before_ids.index(h.doc_id) + 1 != after_ids.index(h.doc_id) + 1},
        })
        print(f"\n=== profile from {profile_query!r} (liked: {liked_titles}) ===")
        print(f"=== broad query: {broad_query!r} ===")
        print("BEFORE top-5:")
        for r in examples[-1]["before_top5"]:
            print(f"  {r['rank']}. {r['title']} — {r['company']} ({r['score']})")
        print("AFTER top-5:")
        for r in examples[-1]["after_top5"]:
            print(f"  {r['rank']}. {r['title']} — {r['company']} "
                  f"(score {r['score']}, pref_sim {r['pref_sim']})")
        if entered:
            print(f"moved into top-5: {[r['title'] for r in entered]}")

    out = settings.metrics_dir / "personalisation_examples.json"
    json.dump(examples, open(out, "w"), indent=2)
    print(f"\n[demo] examples -> {out}")
    engine.close()


if __name__ == "__main__":
    run()
