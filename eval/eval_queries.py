"""The 50 evaluation queries and assisted labelling.

EVAL_QUERIES: 50 diverse, realistic job-search queries (roles, skills,
locations, seniority, work type). These are what a user of a job search
product would actually type.

Assisted labelling flow (scripts/label_queries.py):
  1. for each query, hybrid retrieval proposes top-10 candidates
  2. the LLM (or heuristic scorer offline) pre-labels each candidate
     relevant / not-relevant with a short reason
  3. a human reviews the labels in an interactive loop and keeps/overturns
     them; the final labels go to eval/qrels.json

Honesty note: these are LABELED BY THE ASSISTED PROCESS, not gold-standard
human judgements. The README says this explicitly.
"""
from __future__ import annotations

import json
from pathlib import Path

EVAL_QUERIES: list[str] = [
    # role + skill queries
    "software engineer with Python and AWS experience",
    "senior data scientist machine learning NLP",
    "frontend developer React TypeScript",
    "backend engineer Go Kubernetes cloud infrastructure",
    "full stack developer Node.js and React",
    "data engineer Spark Airflow pipelines",
    "mobile developer iOS Swift",
    "mobile developer Android Kotlin",
    "devops engineer CI/CD Terraform AWS",
    "site reliability engineer large-scale systems",
    # role-only queries
    "product manager SaaS experience",
    "project manager construction",
    "UX designer portfolio required",
    "graphic designer creative agency",
    "marketing manager digital campaigns",
    "social media manager content creation",
    "sales representative territory",
    "account executive B2B software sales",
    "customer service representative call center",
    "recruiter technical hiring",
    "HR business partner employee relations",
    "financial analyst FP&A modeling",
    "accountant tax season CPA",
    "registered nurse hospital ICU",
    "physical therapist outpatient clinic",
    "pharmacy technician retail",
    "teacher elementary school",
    "paralegal litigation support",
    "attorney corporate law firm",
    "operations manager supply chain logistics",
    "warehouse associate forklift certified",
    "electrical engineer power systems",
    "mechanical engineer CAD design",
    "quality assurance engineer software testing",
    "security engineer cybersecurity SOC",
    "machine learning engineer recommendation systems",
    "database administrator PostgreSQL",
    "business analyst requirements gathering",
    "executive assistant CEO scheduling",
    "office administrator receptionist front desk",
    "chef restaurant kitchen",
    # constraint queries (remote / seniority / location)
    "remote junior software engineer entry level",
    "remote data analyst work from home",
    "senior marketing director leadership",
    "entry level graphic designer no experience",
    "part time bookkeeper small business",
    "jobs in New York financial services",
    "jobs in San Francisco Bay Area tech",
    "hybrid work policy product designer",
    "weekend bartender hospitality",
]

EVAL_FILE = Path(__file__).resolve().parent.parent / "eval" / "queries.json"


def save_queries():
    EVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"queries": EVAL_QUERIES}, open(EVAL_FILE, "w"), indent=2)
    print(f"[eval] {len(EVAL_QUERIES)} queries -> {EVAL_FILE}")


if __name__ == "__main__":
    save_queries()
