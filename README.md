<div align="center">

# 🔍 jobmatch-search-engine

**Hybrid semantic + keyword search over job postings, with reranking and personalisation. Runs fully local.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009485?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Qdrant](https://img.shields.io/badge/Qdrant-local_mode-DC382D)](https://qdrant.tech/)
[![Tests](https://img.shields.io/badge/tests-8_passing-brightgreen)](tests/test_units.py)

**The JobMatch system** — [🤖 jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) · **🔍 jobmatch-search-engine (you are here)** · [🧪 jobmatch-llm-eval-harness](https://github.com/atharv09738/jobmatch-llm-eval-harness)

</div>

---

## What this is

**Layer 2 of 3 in the JobMatch system.** Every query is answered by two retrievers at once:

- **dense vectors** (sentence-transformer embeddings in a local Qdrant store), which understand meaning, and
- **BM25 keywords**, which catch exact terms like `Kubernetes` or `C++`.

The two ranked lists are merged with **Reciprocal Rank Fusion (RRF)**, the top candidates are **reranked by a cross-encoder**, and results can optionally be **personalised** toward jobs the user liked.

It needs no cloud database and no API key. An OpenAI key is optional and only swaps the embedder and reranker. It exposes a FastAPI service and a Streamlit demo UI, and it is the retrieval backend that [jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) calls.

```mermaid
flowchart LR
    Q(["🔎 Query"]) --> D["🧠 Dense search<br/>Qdrant · top 60"]
    Q --> B["📝 BM25<br/>top 60"]
    D --> F["🔗 RRF fusion<br/>k = 60"]
    B --> F
    F -->|"top 30 candidates"| R["🎯 Cross-encoder rerank"]
    R --> P["👍 Personalisation<br/>(optional, per user)"]
    P --> O(["📋 Ranked jobs"])

    AG["🤖 jobmatch-agent"] -->|"GET /search"| Q
    EV["🧪 eval harness"] -.->|"scores the ranking"| O
```

## ✨ Features

- 🔎 **Hybrid retrieval**: dense embeddings (MiniLM, 384-dim) plus BM25 over the same corpus
- 🔗 **RRF fusion**: one ranking from two retrievers, with no score-scale tuning between cosine and BM25 scores
- 🎯 **Cross-encoder reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2` rescoring of the fused top 30
- 👍 **Personalisation**: like jobs, get a preference vector, and later searches re-rank toward your taste
- ⚡ **FastAPI REST API**: `/search`, `/likes`, `/health`, with interactive Swagger docs
- 🖥️ **Streamlit UI**: talks to the API over HTTP, so the UI and API never fight over the Qdrant store
- 🧰 **Two-command index builder**: raw CSV → clean corpus → embeddings → searchable index
- 🔌 **Optional OpenAI**: `text-embedding-3-small` embeddings and an LLM reranker, each with a local fallback
- 📊 **Offline evaluation scripts**: 50 queries, assisted labelling, dense vs BM25 vs hybrid vs reranked

## 🛠️ Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.10+ |
| API | FastAPI + Uvicorn (port **8000**) |
| UI | Streamlit (port **8501**) |
| Vector store | Qdrant, local embedded mode (`data/qdrant`, no Docker needed) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) or OpenAI `text-embedding-3-small` |
| Keyword search | BM25 (`rank-bm25`, stored as `data/bm25.pkl`) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) or an OpenAI chat model |
| Data | pandas · NumPy · PyArrow · tqdm |
| Testing | pytest |

## 📦 Setup

Clone both repos side by side (the agent repo owns the shared sample corpus):

```powershell
git clone https://github.com/atharv09738/jobmatch-agent.git
git clone https://github.com/atharv09738/jobmatch-search-engine.git
cd jobmatch-search-engine
pip install -r requirements.txt
```

💡 If `python` is not recognised, use `py` instead. `requirements.txt` includes PyTorch, so the first install is large.

**The repo ships with a prebuilt index** of the 60-posting demo corpus (`data/processed/`, `data/bm25.pkl`, `data/qdrant/`), so you can go straight to **Run**.

To rebuild from the shared corpus:

```powershell
copy ..\jobmatch-agent\data\postings.csv data\

python scripts\prepare_data.py --sample 60
python scripts\build_index.py
```

Rebuild whenever you change the corpus or switch the embedder (see [OpenAI mode](#-optional-openai-mode)).

> ℹ️ The first search after a fresh setup downloads the embedding and reranker models from Hugging Face (about 175 MB in total, cached afterwards). That first call can take a few minutes. Warm searches take roughly a quarter of a second.

## 🚀 Run

**Terminal 1: API** (start this first)

```powershell
python -m uvicorn app.api:app --port 8000
```

**Terminal 2: UI**

```powershell
python -m streamlit run app\streamlit_app.py
```

👉 Open <http://localhost:8501>

> ⚠️ **Start the API first.** The UI runs in *API mode*: it calls `http://localhost:8000` and shows the indexed document count in its sidebar. This is deliberate. The embedded Qdrant store allows only **one** open process, so the UI and the agent go through the API instead of opening the store themselves. To point the UI elsewhere, set `SEARCH_API_URL`.

## 🌐 Ports

| Service | Port | Link |
|---|---|---|
| 🔍 Search API | 8000 | <http://localhost:8000/docs> |
| 🔎 Search UI | 8501 | <http://localhost:8501> |
| 🤖 Agent API ([jobmatch-agent](https://github.com/atharv09738/jobmatch-agent)) | 8010 | <http://localhost:8010/docs> |
| 💬 Agent UI ([jobmatch-agent](https://github.com/atharv09738/jobmatch-agent)) | 8502 | <http://localhost:8502> |

## 📡 API

Full interactive docs: <http://localhost:8000/docs>

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search` | Run the full pipeline. Params: `q` (required), `k` (default 10), `rerank` (default `true`), `user` (enables personalisation) |
| `POST` | `/likes` | Record liked jobs for a user. Body: `{"user": "...", "doc_ids": [..]}` |
| `GET` | `/health` | `{"status": "ok", "n_docs": <indexed documents>}` |

- `doc_id` is the row index in the prepared corpus. It is the same id `/search` returns and `/likes` expects.
- Each result has a `source` field showing the last stage that scored it: `hybrid`, `rerank` or `personalised`.
- An empty `q` returns `400`.

### Live example

With the API running:

```powershell
Invoke-RestMethod "http://localhost:8000/search?q=software+engineer&k=5"
```

or with curl:

```bash
curl "http://localhost:8000/search?q=software%20engineer&k=5"
```

A measured response on the 60-posting index (results trimmed to two):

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

Reranked scores are cross-encoder logits, not probabilities. Compare them within one response, not across queries.

## 👍 Personalisation demo

```powershell
# like two jobs as user "me"
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/likes" `
  -Body '{"user":"me","doc_ids":[44,24]}' -ContentType "application/json"

# search again: results now re-rank toward the liked jobs
Invoke-RestMethod "http://localhost:8000/search?q=data+scientist&k=5&user=me"
```

How it works:

- The user's **preference vector** is the normalised mean of the embeddings of the jobs they liked.
- At search time, relevance scores are min-max normalised within the candidate set, then blended:
  `score = (1 − α) · relevance + α · cosine(preference, job)`, with **α = 0.35** by default (`PERSONALISATION_ALPHA`).
- Vectors are stored per user in `data/user_preferences.json`.

`python scripts\run_personalisation_demo.py` simulates likes and writes a before/after comparison to `metrics/personalisation_examples.json`.

## 🔌 Optional OpenAI mode

Set `OPENAI_API_KEY` and the engine upgrades itself:

- **Embeddings** switch from local MiniLM (384-dim) to `text-embedding-3-small` (1536-dim).
- **Reranking** switches to an OpenAI chat model (default `gpt-4o-mini`). If an LLM call fails, it falls back to the local cross-encoder.

Everything else stays the same. Because the vector sizes differ, **rebuild the index after switching** (`python scripts\build_index.py`) and delete `data/user_preferences.json`, since stored preference vectors are tied to the old embedder.

## ⚙️ Configuration

All settings are environment variables (a `.env` file is loaded if `python-dotenv` is installed).

| Variable | Default | Purpose |
|---|---|---|
| `DATA_INPUT` | `data/postings.csv` | Raw postings file |
| `DATA_DIR` | `data/` | Where the processed corpus, BM25 and Qdrant files live |
| `SAMPLE_SIZE` | `12000` | Rows kept after de-duplication (`--sample` overrides) |
| `OPENAI_API_KEY` | – | Enables OpenAI embeddings and reranker |
| `OPENAI_RERANK_MODEL` | `gpt-4o-mini` | Chat model used for LLM reranking |
| `QDRANT_URL` | – | Use a Qdrant server instead of the embedded store |
| `QDRANT_COLLECTION` | `jobs` | Collection name |
| `PERSONALISATION_ALPHA` | `0.35` | Weight of the preference vector |
| `SEARCH_API_URL` | `http://localhost:8000` | Where the Streamlit UI finds the API |

Fixed in `jobsearch/config.py`: `dense_k = 60`, `bm25_k = 60`, `rrf_k = 60`, and a rerank depth of 30 candidates.

## 📊 Measured latency

60-posting index, from `metrics/index_stats.json` (20 probe queries):

| Stage | p50 | p95 |
|---|---:|---:|
| 🧠 Dense (Qdrant) | 0.4 ms | 1.4 ms |
| 📝 BM25 | 0.1 ms | 0.1 ms |
| 🔗 Hybrid fusion (RRF) | 1.3 ms | 1.3 ms |
| 🎯 Cross-encoder rerank (warm) | ~230 ms | – |

- Index build: 60 documents in 0.57 s (about 107 embeddings per second).
- The first call after startup also loads the models (around 15 s). Warm calls finish in about 240 ms, and rerank dominates.
- The reranker only scores the top 30 fused candidates, so its cost grows with candidate count, not corpus size.

## 🧪 Tests and evaluation

**Unit tests** (no index or models needed):

```powershell
python -m pytest tests -q
```

8 tests cover title normalisation, skill extraction, description cleaning, embedding-text building, the metric helpers and the `SearchHit` dataclass.

**Offline retrieval evaluation** lives in `eval/` and `scripts/`:

- `eval/eval_queries.py`: 50 realistic queries (roles, skills, locations, seniority, work type)
- `scripts/label_queries.py`: **assisted labelling**. Retrieval proposes candidates, a model or heuristic pre-labels them, and a human reviews
- `scripts/apply_labels.py`: writes the final labels to `eval/qrels.json`
- `eval/evaluate.py`: compares **dense vs BM25 vs hybrid vs reranked** on Recall@10, P@5, MRR@10 and top-5 relevance, and writes `metrics/eval_results.json`

> ⚠️ The labels refer to documents in a **larger corpus** (about 12,000 postings, ids up to ~11,900), so they don't apply to the 60-posting demo index. To run the evaluation, prepare the full dataset first (`python scripts\prepare_data.py --input <raw csv>`, then `python scripts\build_index.py`, then `python scripts\apply_labels.py`, then `python eval\evaluate.py`). The labels come from assisted labelling, not independent gold judgements, so treat the numbers as indicative.

For a stricter, separate benchmark, the [jobmatch-llm-eval-harness](https://github.com/atharv09738/jobmatch-llm-eval-harness) scores this ranking (P@5, Recall@5, MRR, Hit@5, latency) against a hand-labelled golden set over the shared 60-posting corpus.

## 📂 Project structure

```
jobmatch-search-engine/
├── app/
│   ├── api.py               FastAPI service: /search /likes /health
│   └── streamlit_app.py     demo UI (API mode)
├── jobsearch/
│   ├── config.py            env-driven settings (paths, models, knobs)
│   ├── normalize.py         title and skill normalisation
│   ├── prepare.py           dedup, cleaning, embedding text, parquet output
│   ├── embed.py             local MiniLM or OpenAI embedder (same interface)
│   ├── index.py             Qdrant store + BM25 index builder
│   ├── hybrid.py            dense + BM25 retrieval and RRF fusion
│   ├── rerank.py            cross-encoder and LLM rerankers
│   ├── personalise.py       like-based preference vectors and re-ranking
│   └── search.py            SearchEngine: the full pipeline facade
├── scripts/
│   ├── prepare_data.py      raw CSV → clean corpus (--input, --sample, --out)
│   ├── build_index.py       embed + index everything
│   ├── run_personalisation_demo.py
│   ├── label_queries.py     assisted labelling for the eval queries
│   └── apply_labels.py      final reviewed labels → eval/qrels.json
├── eval/
│   ├── eval_queries.py      the 50 evaluation queries
│   └── evaluate.py          dense vs BM25 vs hybrid vs reranked
├── tests/test_units.py      8 unit tests
├── data/
│   ├── postings.csv         shared corpus (from jobmatch-agent)
│   ├── processed/           jobs_clean.parquet
│   ├── bm25.pkl             BM25 index
│   └── qdrant/              embedded vector store
├── metrics/index_stats.json measured build time and latency
└── requirements.txt
```

## 🔗 The JobMatch system

| # | Repo | Role |
|---|---|---|
| 1 | [jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) | 💬 conversational layer: chat, memory, validated `MatchReport` |
| 2 | **jobmatch-search-engine** (this repo) | 🔍 retrieval layer: hybrid dense + BM25, RRF, rerank, personalisation |
| 3 | [jobmatch-llm-eval-harness](https://github.com/atharv09738/jobmatch-llm-eval-harness) | 🧪 quality layer: golden cases, LLM judge, retrieval metrics, CI gate |

- The agent reaches this engine through the `ENGINE_ROOT` environment variable (in-process) or `SEARCH_BACKEND=api` (HTTP to this API). See its README.
- Both repos read the same 60-posting corpus, which is `data/postings.csv` in the agent repo, so everything ranks and labels the same documents.

## 🧯 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Storage folder ...data\qdrant is already accessed by another instance` / `PermissionError` / `AlreadyLocked` | Only **one** process may open the embedded Qdrant store. Close other terminals running this project (`tasklist \| findstr python`, then `taskkill /PID <pid> /F`), keep **one** API terminal, and let the UI and agent use it over HTTP. For true concurrent access, run a Qdrant server (`docker run -p 6333:6333 qdrant/qdrant`) and set `QDRANT_URL` |
| First search hangs or the client reports a read timeout | One-time model download on a fresh machine (about 175 MB). Let the API terminal finish, then search again |
| UI shows "Search API is not reachable" | Start the API first: `python -m uvicorn app.api:app --port 8000` |
| Errors after setting `OPENAI_API_KEY` | The index was built with 384-dim local embeddings. Rebuild with `python scripts\build_index.py` |
| `Warning: You are sending unauthenticated requests to the HF Hub` | Cosmetic. Downloads still work. Optionally set `$env:HF_TOKEN = "<token>"` for higher rate limits |
| Port already in use | `netstat -ano \| findstr :8000`, then `taskkill /PID <pid> /F`, or start on another port |
| `python` is not recognised | Use `py` |

---

<div align="center">

**JobMatch system** · [🤖 jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) · **🔍 jobmatch-search-engine** · [🧪 jobmatch-llm-eval-harness](https://github.com/atharv09738/jobmatch-llm-eval-harness)

</div>
