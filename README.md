# 🔍 JobMatch Search Engine

**Layer 2 of 3 — the retrieval engine of the JobMatch system.**

Keyword + semantic hybrid search over job postings — REST API + web UI.
This is the engine the JobMatch Agent loads through `ENGINE_ROOT`, and the
ranking the Eval Harness measures with retrieval metrics.

> **Part of the JobMatch system — three repos, one product.**
> ① [jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) — the conversational product · ② **this repo — the engine** · ③ [jobmatch-llm-eval-harness](https://github.com/atharv09738/jobmatch-llm-eval-harness) — the quality gate

## The system in one picture

```
 ┌─────────────────────────────────────────┐
 │ ① jobmatch-agent                        │
 │ chat · persistent preferences ·         │
 │ validated MatchReport                   │
 └──────────────────┬──────────────────────┘
                    │ loads the engine via ENGINE_ROOT
                    ▼
 ┌─────────────────────────────────────────┐
 │ ② jobmatch-search-engine  ◀── YOU ARE   │
 │ dense (Qdrant) + BM25 · RRF fusion ·    │
 │ cross-encoder rerank · personalisation  │
 └──────────────────┬──────────────────────┘
                    │ ranked results
                    ▼
 ┌─────────────────────────────────────────┐
 │ ③ jobmatch-llm-eval-harness             │
 │ 48 golden cases · LLM judge ·           │
 │ P@5 / MRR / compliance · CI gate        │
 └─────────────────────────────────────────┘
```

## ✨ Features

- 🔎 Keyword + semantic search over job postings
- 🔗 Hybrid fusion — dense vectors (Qdrant) + BM25, merged with RRF
- 🎯 Cross-encoder reranking on the fused candidates
- 👍 Personalisation — like jobs, and results re-rank toward your taste
- ⚡ FastAPI REST API
- 🖥️ Streamlit web UI
- 🧰 One-command index builder

## 🧰 Technologies Used

| Category | Technology | Role in this layer |
|---|---|---|
| Language | Python 3.10+ | the whole engine |
| Dense retrieval | Qdrant (`qdrant-client`, local mode — no Docker needed; set `QDRANT_URL` for a server) | vector index over posting embeddings |
| Embeddings | sentence-transformers locally; OpenAI embeddings API optionally | dense vectors for postings and queries |
| Lexical retrieval | rank-bm25 (BM25Okapi) | keyword scoring |
| Fusion | Reciprocal Rank Fusion (RRF) — custom implementation | merges the dense and BM25 candidate lists |
| Reranking | CrossEncoder (sentence-transformers, CPU-friendly) | re-scores the fused candidates (~230 ms warm) |
| Deep-learning runtime | PyTorch | runs the transformer models |
| Personalisation | custom like-store + re-ranking | results drift toward the jobs you liked |
| API | FastAPI + Uvicorn | REST API on port 8000 (`/search`, `/likes`, interactive Swagger docs) |
| UI | Streamlit | search demo UI on port 8501 |
| Data handling | pandas · NumPy · PyArrow · tqdm | corpus prep, embedding batches, index stats |
| Testing | pytest | unit tests (`test_units.py`) |

## 📦 Setup (one time)

Clone both repos (Job Agent + Search Engine) into the same folder first.

```bash
cd job-search-engine
pip install -r requirements.txt
copy ..\job-agent\data\postings.csv data\
python scripts\prepare_data.py --sample 60
python scripts\build_index.py
```

💡 If `python` is not recognized → use `py` instead.

The corpus — `data/postings.csv` — lives in the agent repo and is copied
here, so both layers rank the exact same 60 postings the harness labels.

## 🚀 Run

**Terminal 1 — API:**

```bash
cd job-search-engine
python -m uvicorn app.api:app --port 8000
```

**Terminal 2 — UI:**

```bash
cd job-search-engine
python -m streamlit run app\streamlit_app.py
```

👉 Open http://localhost:8501 in the browser. 🎉

## 🌐 Ports

| Service | Port | Link |
|---|---|---|
| 🔍 Search API | 8000 | http://localhost:8000/docs |
| 🔎 Search UI | 8501 | http://localhost:8501 |
| 🤖 Agent API (JobMatch Agent) | 8010 | http://localhost:8010/docs |
| 💬 Agent UI (JobMatch Agent) | 8502 | http://localhost:8502 |

## 📖 API Docs

👉 http://localhost:8000/docs — full interactive Swagger docs.

## ⚡ Live Example

Try it yourself (with the API running):

```powershell
Invoke-RestMethod "http://localhost:8000/search?q=software+engineer&k=5"
```

or with curl:

```bash
curl "http://localhost:8000/search?q=software%20engineer&k=5"
```

Real response (measured on the 60-posting sample index):

```json
{
  "query": "software engineer",
  "timings_ms": { "hybrid": 11.7, "rerank": 227.6, "personalisation": 0.0, "total": 239.2 },
  "results": [
    {
      "doc_id": 44,
      "score": 6.1425,
      "source": "rerank",
      "title": "Entry level software engineer",
      "company": "Verdant Foods",
      "location": "Hyderabad, Telangana, India",
      "skills": "Python, AWS, Kubernetes",
      "description": "Build backend services for our marketplace. We use Python and AWS, ship weekly..."
    },
    {
      "doc_id": 24,
      "score": 5.746,
      "source": "rerank",
      "title": "Mid-level software engineer",
      "company": "Copper Junction",
      "location": "Bengaluru, Karnataka, India",
      "skills": "Python, PostgreSQL, React, AWS, Kubernetes",
      "description": "Build backend services for our marketplace..."
    }
  ]
}
```

💡 The first call after startup includes model loading (~15 s).
Warm calls like the one above finish in ~240 ms.

## 📊 Measured Latency

(60-posting index, `metrics/index_stats.json`)

| Stage | p50 | p95 |
|---|---|---|
| 🧠 Dense (Qdrant) | 0.4 ms | 1.4 ms |
| 📝 BM25 | 0.1 ms | 0.1 ms |
| 🔗 Hybrid fusion (RRF) | 1.3 ms | 1.3 ms |
| 🎯 Cross-encoder rerank (warm) | ~230 ms | — |

Index build: 60 docs in 0.57 s (107 embeddings/s).

## 👍 Personalisation demo

```powershell
# like two jobs as user "me"
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/likes" `
  -Body '{"user":"me","doc_ids":[44,24]}' -ContentType "application/json"

# search again - results now re-rank toward the liked jobs
Invoke-RestMethod "http://localhost:8000/search?q=data+scientist&k=5&user=me"
```

## 🔗 How this layer connects

| Direction | What happens |
|---|---|
| Upstream data | `data/postings.csv` — the 60-posting corpus shared with the agent |
| Consumer | the [JobMatch Agent](https://github.com/atharv09738/jobmatch-agent) loads this engine via `ENGINE_ROOT` |
| Quality gate | the [Eval Harness](https://github.com/atharv09738/jobmatch-llm-eval-harness) scores this ranking: P@5, Recall@5, MRR, Hit@5, latency p50/p95 |

---
**JobMatch system** · ① [jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) · ② **jobmatch-search-engine** (this repo) · ③ [jobmatch-llm-eval-harness](https://github.com/atharv09738/jobmatch-llm-eval-harness)
