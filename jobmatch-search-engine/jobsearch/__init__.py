"""Search engine for job postings.

Modules:
    config     - environment/settings
    normalize  - title and skill normalisation
    prepare     - deduplication and clean-text construction
    embed      - OpenAI or local sentence-transformers embeddings
    index      - Qdrant vector index + BM25 index, with timing
    hybrid     - dense + BM25 retrieval fused with RRF
    rerank     - LLM (OpenAI) or cross-encoder reranker
    personalise - preference-vector re-ranking from liked jobs
    search      - end-to-end SearchEngine facade
"""
