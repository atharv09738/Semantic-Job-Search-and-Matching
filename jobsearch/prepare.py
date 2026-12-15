"""Step 1: deduplication, normalisation, clean text for embedding.

Input : raw postings (CSV/parquet, Kaggle LinkedIn schema or compatible)
Output: data/processed/jobs_clean.parquet with columns
        job_id, title, norm_title, seniority, family, company, location,
        description, skills (clean text), skill_list (canonical), embed_text
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import pandas as pd

from .config import settings
from .normalize import normalise_title, normalise_skills

# columns we try in order for each field (Kaggle LinkedIn names first)
FIELD_ALIASES = {
    "job_id": ["job_id", "id", "listing_id"],
    "title": ["title", "job_title", "job title"],
    "description": ["description", "job_description", "description_raw"],
    "skills": ["skills_desc", "skills_raw", "skills", "job_skills"],
    "company": ["company_name", "company", "employer"],
    "location": ["location", "job_location", "formatted_location"],
    "work_type": ["formatted_work_type", "work_type", "job_schedule_type"],
    "exp_level": ["formatted_experience_level", "experience_level"],
}


def _resolve(df: pd.DataFrame, field: str) -> pd.Series | None:
    for col in FIELD_ALIASES[field]:
        if col in df.columns:
            return df[col]
    return None


def _content_hash(row) -> str:
    """Stable hash of the semantic content of a posting."""
    src = " ".join([
        str(row.get("title") or ""),
        str(row.get("company") or ""),
        str(row.get("description") or ""),
    ])
    return hashlib.md5(src.encode("utf-8")).hexdigest()


_DESC_NOISE = [
    r"(?i)^\s*job description[:\s]*",
    r"(?i)^\s*about us\s*$",
    r"(?im)^\s*(we|our)[^.\n]{0,80}\b(equal opportunity|affirmative action)[^.\n]{0,200}\.?\s*$",
    r"(?im)^\s*by applying[^.\n]{0,300}\.?\s*$",
]


def clean_description(text: str, max_len: int = 2000) -> str:
    """Light clean-up of posting text for embedding: strip boilerplate, keep prose."""
    if not text or pd.isna(text):
        return ""
    t = str(text)
    for pat in _DESC_NOISE:
        t = re.sub(pat, "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_len:
        # keep the head: job ads front-load requirements in the first paragraphs
        t = t[:max_len].rsplit(" ", 1)[0] + " …"
    return t


def build_embed_text(title: str, skills_text: str, description: str) -> str:
    """The exact text that gets embedded. Title is repeated deliberately:
    it is the strongest signal and MiniLM embeddings over-weight early tokens."""
    parts = [
        f"Job title: {title}" if title else "",
        f"Skills: {skills_text}" if skills_text else "",
        f"Description: {description}" if description else "",
    ]
    return "\n".join(p for p in parts if p)


def prepare(in_path=None, out_path=None, sample_size=None) -> pd.DataFrame:
    in_path = Path(str(in_path or settings.data_input))
    out_path = Path(str(out_path or settings.processed_path))
    sample_size = settings.sample_size if sample_size is None else sample_size
    t0 = time.time()

    print(f"[prepare] reading {in_path}")
    if str(in_path).endswith(".parquet"):
        df = pd.read_parquet(in_path)
    else:
        df = pd.read_csv(in_path)
    n_raw = len(df)
    print(f"[prepare] {n_raw} raw rows, columns: {list(df.columns)[:12]}...")

    # -- resolve fields ------------------------------------------------
    def col(field):
        s = _resolve(df, field)
        return s.fillna("") if s is not None else pd.Series([""] * len(df), index=df.index)

    df["job_id"] = col("job_id")
    df["title"] = col("title").astype(str)
    df["description"] = col("description").astype(str)
    df["skills"] = col("skills").astype(str)
    df["company"] = col("company").astype(str)
    df["location"] = col("location").astype(str)
    df["work_type"] = col("work_type").astype(str)
    df["exp_level"] = col("exp_level").astype(str)

    # -- normalise titles ----------------------------------------------
    norm = df["title"].apply(normalise_title)
    df["norm_title"] = norm.apply(lambda x: x[0])
    df["seniority"] = norm.apply(lambda x: seniority_bucket(x))
    df["family"] = norm.apply(lambda x: x[2])
    df["skill_list"] = df["skills"].apply(normalise_skills)
    df["skills_text"] = df["skill_list"].apply(lambda x: ", ".join(x))

    # -- deduplicate -----------------------------------------------------
    # 1. exact job_id duplicates (same posting ingested twice)
    if (df["job_id"] != "").any():
        before = len(df)
        df = df.drop_duplicates(subset=["job_id"], keep="first")
        print(f"[prepare] -{before - len(df)} exact job_id duplicates")
    # 2. near-duplicates: same normalised title + company + description hash
    df["content_hash"] = df.apply(_content_hash, axis=1)
    before = len(df)
    df = df.drop_duplicates(subset=["norm_title", "company", "content_hash"], keep="first")
    print(f"[prepare] -{before - len(df)} content duplicates (title+company+desc-hash)")
    # 3. cross-company spam: identical description text posted repeatedly
    dup_desc = df["content_hash"].value_counts()
    spam_hashes = set(dup_desc[dup_desc > 5].index)
    before = len(df)
    df = df[~df["content_hash"].isin(spam_hashes)]
    print(f"[dedup] -{before - len(df)} rows in spam/duplicate-description clusters (>5 identical)")
    df = df.reset_index(drop=True)

    # -- clean text for embedding ---------------------------------------
    df["description_clean"] = df.apply(
        lambda r: clean_description(r["description"]), axis=1)
    df["embed_text"] = df.apply(
        lambda r: build_embed_text(r["norm_title"], r["skills_text"], r["description_clean"]),
        axis=1)
    df = df[df["embed_text"].str.len() > 20].reset_index(drop=True)

    # -- sample ------------------------------------------------------------
    if sample_size and sample_size > 0 and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        print(f"[prepare] sampled {len(df)} rows")

    keep = ["job_id", "title", "norm_title", "seniority", "family", "company",
            "location", "work_type", "exp_level", "description_clean",
            "skill_list", "skills_text", "embed_text"]
    df[keep].to_parquet(out_path)
    dt = time.time() - t0
    print(f"[prepare] wrote {len(df)} clean rows -> {out_path} ({dt:.1f}s)")
    print(f"[prepare] dedup: {n_raw} raw -> {len(df)} clean "
          f"({len(df) / max(n_raw, 1):.1%} kept)")
    return df


def seniority_bucket(norm_tuple):
    return norm_tuple[1]


if __name__ == "__main__":
    prepare()
