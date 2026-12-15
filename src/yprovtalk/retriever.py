"""
retriever.py — hybrid BM25 + semantic retrieval over document chunks.

Scoring:
    score = alpha * bm25_norm + (1 - alpha) * cosine_sim
where alpha = 0.35 (favouring semantic similarity slightly more).
"""

from __future__ import annotations
import numpy as np
from rank_bm25 import BM25Okapi

ALPHA = float(__import__("os").environ.get("RETRIEVER_ALPHA", "0.35"))


def _tokenise(text: str) -> list[str]:
    """Simple whitespace+punctuation tokeniser."""
    import re
    return re.split(r"[^a-zA-Z0-9_:\-]+", text.lower())


def _cosine(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between a query vector and each row of matrix."""
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0:
        return np.zeros(len(matrix), dtype=np.float32)
    q = query_vec / q_norm
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = matrix / norms
    return (normed @ q).astype(np.float32)


def precompute_bm25(chunks: list[dict]) -> BM25Okapi:
    """Build and return a BM25Okapi index for *chunks* (call once, cache the result)."""
    return BM25Okapi([_tokenise(c["text"]) for c in chunks])


def retrieve(
    question: str,
    chunks: list[dict],
    embeddings: np.ndarray,
    query_vec: np.ndarray,
    top_k: int = 5,
    bm25: "BM25Okapi | None" = None,
) -> list[dict]:
    """
    Return the top-k most relevant chunks for *question*.

    Parameters
    ----------
    question  : raw user question (used for BM25 only)
    chunks    : list of chunk dicts from chunker
    embeddings: (N, D) float32 from embedder
    query_vec : (D,) float32 from embedder.embed_query
    top_k     : number of chunks to return
    bm25      : pre-built BM25Okapi index (built from precompute_bm25 and cached);
                if None, built on the fly (slower for repeated queries)
    """
    n = len(chunks)
    if n == 0:
        return []

    # BM25
    if bm25 is None:
        bm25 = precompute_bm25(chunks)
    bm25_scores = np.array(bm25.get_scores(_tokenise(question)), dtype=np.float32)
    bm25_max = bm25_scores.max()
    bm25_norm = bm25_scores / bm25_max if bm25_max > 0 else bm25_scores

    # Semantic
    cosine_scores = _cosine(query_vec, embeddings)
    # shift from [-1,1] to [0,1]
    cosine_norm = (cosine_scores + 1.0) / 2.0

    # Hybrid
    hybrid = ALPHA * bm25_norm + (1.0 - ALPHA) * cosine_norm

    # Always include the summary chunk first if present
    summary_idx = next((i for i, c in enumerate(chunks) if c["type"] == "summary"), None)

    top_indices = np.argsort(hybrid)[::-1][:top_k]
    top_set = set(top_indices.tolist())

    result = []
    if summary_idx is not None and summary_idx not in top_set:
        result.append(chunks[summary_idx])
    for idx in top_indices:
        result.append(chunks[idx])

    return result[:top_k + (1 if summary_idx is not None and
                              summary_idx not in top_set else 0)]
