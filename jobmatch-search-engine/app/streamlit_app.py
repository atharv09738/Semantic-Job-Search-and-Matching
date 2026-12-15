"""Streamlit demo UI (API mode).

Calls the Search API over HTTP instead of opening the Qdrant index
directly, so the API and this UI can run at the same time (the embedded
Qdrant store allows only one open process).

Start the API first:   python -m uvicorn app.api:app --port 8000
Then run the UI:        python -m streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os

import requests
import streamlit as st

API = os.environ.get("SEARCH_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Semantic Job Search", layout="wide")

st.title("🔍 Semantic Job Search")
st.caption("Dense + BM25 hybrid retrieval, RRF fusion, reranked, personalised.")

# ------------------------------------------------------------- API check

try:
    health = requests.get(f"{API}/health", timeout=5)
    health.raise_for_status()
    n_docs = health.json().get("n_docs", "?")
    st.sidebar.success(f"Search API online — {n_docs} docs indexed")
except Exception:
    st.error(
        "**Search API is not reachable.** Start it first, then refresh this page:"
    )
    st.code(
        "python -m uvicorn app.api:app --port 8000",
        language="powershell",
    )
    st.stop()

# -------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Options")
    query = st.text_input("Query", "software engineer with Python and AWS")
    k = st.slider("Results", 5, 20, 10)
    rerank = st.checkbox("Reranker", True)
    user = st.text_input("User (for personalisation)", "demo_user")
    st.divider()
    st.markdown("**How to demo personalisation**")
    st.markdown("1. Search with the box below unticked.")
    do_pers = st.checkbox("Personalise results", False)
    st.markdown("2. 👍 like 2-3 results, search again with the box ticked.")

# -------------------------------------------------------------- search

if st.button("Search") or query:
    params: dict = {"q": query, "k": k, "rerank": "true" if rerank else "false"}
    if do_pers:
        params["user"] = user

    with st.spinner("Searching..."):
        resp = requests.get(f"{API}/search", params=params, timeout=300)
        resp.raise_for_status()
        out = resp.json()

    st.write(f"_{out['timings_ms']['total']} ms_")

    for i, h in enumerate(out["results"], start=1):
        with st.container(border=True):
            col1, col2, col3 = st.columns([6, 2, 2])
            with col1:
                st.markdown(f"**{i}. {h['title']}** — {h['company']}")
                st.caption(f"{h['location']} · {h['skills'] or 'no skills listed'}")
                with st.expander("Description"):
                    st.write(h["description"])
            with col2:
                st.metric("Score", f"{h['score']:.3f}")
                st.caption(h["source"])
            with col3:
                if st.button("👍 like", key=f"like_{h['doc_id']}"):
                    like = requests.post(
                        f"{API}/likes",
                        json={"user": user, "doc_ids": [h["doc_id"]]},
                        timeout=5,
                    )
                    if like.ok:
                        st.toast("Preference updated - search again!")
                    else:
                        st.error(f"Could not save like: {like.text}")
