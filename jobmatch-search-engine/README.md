<div align="center">

# 🔍 jobmatch-engine

**Hybrid semantic search over job postings — the retrieval core of the JobMatch suite**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009485?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Qdrant](https://img.shields.io/badge/Qdrant-local_mode-DC382D)](https://qdrant.tech/)

**The JobMatch suite** — [🤖 jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) · **🔍 jobmatch-engine (you are here)** · [🧪 jobmatch-evals](https://github.com/atharv09738/jobmatch-evals)

*search smarter, not harder* ⭐

</div>

---

## What this is

**jobmatch-engine** is a semantic + keyword search engine over job postings, served as a REST API and a small web UI. It combines dense vector search (Qdrant) with BM25 keyword search, fuses the two rankings with Reciprocal Rank Fusion (RRF), reranks the top candidates with a cross-encoder, and can personalise results from a user's liked jobs. It runs fully local — no cloud database and no API key required — and it is the retrieval backend that [🤖 jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) talks to and [🧪 jobmatch-evals](https://github.com/atharv09738/jobmatch-evals) measures.

```mermaid
flowchart LR
    U(["👤 User"]) -->|"chat :8502"| AG["🤖 Agent API :8010<br/>MatchReport JSON"]
    AG -->|"search tool"| SE["🔍 Search API :8000<br/>hybrid dense + BM25 → RRF<br/>→ cross-encoder rerank"]
    SE --> DB[("Qdrant local store")]
    EV["🧪 Evals<br/>48 golden cases · judge · CI gate"] -.->|"scorecard"| AG

    style SE stroke-width:4px
```

**You are here:** the search engine. The agent above calls this API through its `search_jobs` tool; the eval harness scores both.

---

## ✨ Features

- 🔎 **Hybrid retrieval** — dense embeddings (sentence-transformers MiniLM, 384-dim) + BM25 keyword search over the same corpus
- 🔗 **RRF fusion** — one ranking from two retrievers, no score-scale tuning needed
- 🎯 **Cross-encoder reranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` rescoring of the fused top-k
- 👍 **Personalisation** — like jobs, get a preference vector; future searches re-rank toward what you liked
- ⚡ **FastAPI REST API** — `/search`, `/health`, `/likes`, interactive Swagger docs at `/docs`
- 🖥️ **Streamlit web UI** — talks to the API over HTTP (so UI and API never fight over the local Qdrant store)
- 🧰 **One-command index builder** — `prepare_data.py` + `build_index.py` take raw CSV to a searchable index
- 🔌 **Optional OpenAI embeddings** — set `OPENAI_API_KEY` to switch from the local MiniLM fallback to `text-embedding-3-small`; nothing else changes

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.11 |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Vector store | Qdrant (local embedded mode) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (local) or OpenAI `text-embedding-3-small` |
| Reranker | sentence-transformers `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Keyword retrieval | BM25 (local pickle postings) |

## 📦 Setup (one time)

> Clone **both** repos into the same folder first — the sample postings CSV ships with the agent repo.
> - 🤖 [jobmatch-agent](https://github.com/atharv09738/jobmatch-agent)
> - 🔍 **jobmatch-engine** (this repo)

```powershell
cd jobmatch-engine
pip install -r requirements.txt

# bring in the shared 60-posting sample corpus from the agent repo
copy ..\jobmatch-agent\data\postings.csv data\

python scripts\prepare_data.py --sample 60
python scripts\build_index.py
```

💡 If `'python'` is not recognized → use `py` instead.

## 🚀 Run

**Terminal 1 — API:**

```powershell
cd jobmatch-engine
python -m uvicorn app.api:app --port 8000
```

**Terminal 2 — UI:**

```powershell
cd jobmatch-engine
python -m streamlit run app\streamlit_app.py
```

👉 Open <http://localhost:8501> in the browser. 🎉

> ⚠️ **Start the API first.** The UI runs in *API mode* — it calls `http://localhost:8000` over HTTP and shows the indexed doc count in its sidebar. This is deliberate: the embedded Qdrant store (`data\qdrant`) allows only **one** process at a time, so the UI and the agent go through the API instead of opening the store directly.

## 🌐 Ports

| Service | Port | Link |
|---|---|---|
| 🔍 Search API (engine) | 8000 | <http://localhost:8000/docs> |
| 🔎 Search UI (engine) | 8501 | <http://localhost:8501> |
| 🤖 Agent API (jobmatch-agent) | 8010 | <http://localhost:8010/docs> |
| 💬 Agent UI (jobmatch-agent) | 8502 | <http://localhost:8502> |

## 📖 API Docs

👉 <http://localhost:8000/docs> — full interactive Swagger docs.

### ⚡ Live example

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
      "doc_id": 44, "score": 6.1425, "source": "rerank",
      "title": "Entry level software engineer",
      "company": "Verdant Foods",
      "location": "Hyderabad, Telangana, India",
      "skills": "Python, AWS, Kubernetes",
      "description": "Build backend services for our marketplace. We use Python and AWS, ship weekly..."
    },
    {
      "doc_id": 24, "score": 5.746, "source": "rerank",
      "title": "Mid-level software engineer",
      "company": "Copper Junction",
      "location": "Bengaluru, Karnataka, India",
      "skills": "Python, PostgreSQL, React, AWS, Kubernetes",
      "description": "Build backend services for our marketplace..."
    }
  ]
}
```

> 💡 **First call vs warm calls.** The first search after startup loads the embedding and reranker models (~15 s). On a **brand-new machine** the very first search also downloads both models from Hugging Face (~175 MB total, cached in `%USERPROFILE%\.cache\huggingface` afterwards) — that can take a few minutes and a client with a short timeout may give up once. Wait for the download to finish and search again; it is a one-time cost. **Warm calls like the one above finish in ~240 ms.**

## 📊 Measured Latency (60-posting index, `metrics/index_stats.json`)

| Stage | p50 | p95 |
|---|---:|---:|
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

## 📂 Project structure

```
jobmatch-engine/
  app/
    api.py            FastAPI wrapper: /search /health /likes
    streamlit_app.py  web UI (API mode)
  jobsearch/
    config.py         env-driven settings (paths, model names)
    normalize.py      raw CSV -> clean postings
    prepare.py        chunking + corpus prep
    embed.py          OpenAI or local MiniLM embedder (same interface)
    index.py          Qdrant local store + BM25 postings
    hybrid.py         dense + BM25 retrieval, RRF fusion
    rerank.py         cross-encoder reranker
    personalise.py    like-based preference vectors
    search.py         SearchEngine orchestrator
  scripts/
    prepare_data.py   build the sample corpus (--sample N)
    build_index.py    embed + index everything
  eval/
    eval_queries.py   offline eval query sets
    evaluate.py       retrieval quality evaluation
  tests/
    test_units.py     unit tests
  data/
    postings.csv      shared corpus (from jobmatch-agent)
    qdrant/           embedded Qdrant store
  metrics/
    index_stats.json  measured latency + index stats
```

## 🔗 Connecting the suite

- **[🤖 jobmatch-agent](https://github.com/atharv09738/jobmatch-agent)** loads this engine through the `ENGINE_ROOT` environment variable (or calls this API over HTTP). See its README for setup.
- **[🧪 jobmatch-evals](https://github.com/atharv09738/jobmatch-evals)** scores the ranked output of this engine and the agent against 48 hand-labelled golden cases.

## 🧯 Troubleshooting

| Symptom | Cause & fix |
|---|---|
| `Storage folder ...data\qdrant is already accessed by another instance` / `PermissionError 13` / `AlreadyLocked` | Only **one** process may open the embedded Qdrant store. Close other terminals running this project (`tasklist \| findstr python`, then `taskkill /PID <pid> /F`), keep **one** API terminal running, and let the UI/agent talk to it over HTTP. For true concurrent access, run a Qdrant server (`docker run -p 6333:6333 qdrant/qdrant`) and switch the client to `QdrantClient(url="http://localhost:6333")`. |
| First search hangs, client shows `ReadTimeout (read timeout=120)` | One-time model download on a fresh machine (~175 MB). Let the API terminal finish, then search again. Clients were bumped to a 300 s timeout; after the cache is warm, responses take ~240 ms. |
| `Warning: You are sending unauthenticated requests to the HF Hub` | Cosmetic. Downloads still work; optionally `set HF_TOKEN=<token>` for higher rate limits. |
| `python` is not recognized | Use `py` (Windows Store Python 3.11). |
| Port already in use | Find the owner: `netstat -ano \| findstr :8000`, then `taskkill /PID <pid> /F`, or start on another port. |

---

<div align="center">

**JobMatch suite** — [🤖 jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) · **🔍 jobmatch-engine** · [🧪 jobmatch-evals](https://github.com/atharv09738/jobmatch-evals)

⭐ *search smarter, not harder* ⭐

</div>
