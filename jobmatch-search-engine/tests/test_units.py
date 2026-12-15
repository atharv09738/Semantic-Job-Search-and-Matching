"""Unit tests: python -m pytest tests/ -q  (no index or models needed)"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobsearch.normalize import normalise_title, normalise_skills      # noqa: E402
from jobsearch.prepare import clean_description, build_embed_text      # noqa: E402
from jobsearch.hybrid import SearchHit                                  # noqa: E402


# ------------------------------------------------------------- normalisation

def test_title_abbreviations():
    assert normalise_title("Sr. SW Eng")[0] == "senior software engineer"
    assert normalise_title("Jr. Software Developer")[1] == "junior"
    assert normalise_title("SDE III")[1] == "senior"
    assert normalise_title("SDE I")[1] == "junior"
    assert normalise_title("Data Scientist, Analytics")[0].startswith("data scientist")


def test_title_seniority_and_family():
    t, s, f = normalise_title("Senior Software Engineer - Backend")
    assert s == "senior"
    assert f == "software engineer"
    t2, s2, f2 = normalise_title("Registered Nurse (ICU)")
    assert s2 == "mid"
    assert f2 == "healthcare"


def test_title_family_other():
    # "chief" maps to management; a title with no family keywords -> "other"
    _, _, f = normalise_title("Mushroom Foraging Specialist")
    assert f == "other"


def test_skills_extraction():
    skills = normalise_skills("Must know Python, SQL and AWS. Kubernetes a plus. javascript")
    assert "Python" in skills and "SQL" in skills and "AWS" in skills
    assert "Kubernetes" in skills and "JavaScript" in skills
    assert normalise_skills("") == []


# ------------------------------------------------------------- text cleaning

def test_clean_description_strips_noise():
    t = clean_description("Job descriptionA leading firm is hiring. " * 40)
    assert not t.lower().startswith("job description")
    assert len(t) <= 2010


def test_build_embed_text():
    txt = build_embed_text("software engineer", "Python, AWS", "We build...")
    assert "Job title: software engineer" in txt
    assert "Skills: Python, AWS" in txt
    assert "Description:" in txt


# ------------------------------------------------------------- metrics helpers

def test_metric_helpers():
    from eval.evaluate import recall_at_k, precision_at_k, mrr_at_k, top5_relevance
    ranked = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    rel = {2, 4, 11}
    assert recall_at_k(ranked, rel, 10) == 2 / 3
    assert precision_at_k(ranked, rel, 5) == 2 / 5
    assert mrr_at_k(ranked, rel) == 1 / 2
    assert top5_relevance(ranked, rel) == 0.4


def test_searchhit_dataclass():
    h = SearchHit(doc_id=1, score=0.5, source="dense", title="t")
    assert h.detail is None
