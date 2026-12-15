"""Unit tests for the hybrid retriever — no Ollama required (uses random vectors)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from yprovtalk.retriever import precompute_bm25, retrieve

CHUNKS = [
    {"type": "summary",  "text": "Document summary: 2 entities, 1 activity, 1 agent."},
    {"type": "entity",   "text": "ENTITY NODES — batch 1\n  ex:e1  label=Entity One\n  ex:e2  label=Entity Two"},
    {"type": "activity", "text": "ACTIVITY NODES — batch 1\n  ex:a1  label=Activity One  startTime=2024-01-01"},
    {"type": "agent",    "text": "AGENT DETAIL: Agent One\n  Associated activities: ex:a1"},
    {"type": "relation", "text": "RELATIONS: wasGeneratedBy — 1 total\n  ex:a1  --[wasGeneratedBy]-->  ex:e1"},
]

RNG = np.random.default_rng(42)
EMBEDDINGS = RNG.random((len(CHUNKS), 768)).astype(np.float32)


def test_precompute_bm25_returns_object():
    bm25 = precompute_bm25(CHUNKS)
    assert bm25 is not None


def test_hybrid_retrieve_returns_list():
    bm25 = precompute_bm25(CHUNKS)
    q_vec = RNG.random(768).astype(np.float32)
    results = retrieve("entity one", CHUNKS, EMBEDDINGS, q_vec, top_k=3, bm25=bm25)
    assert isinstance(results, list)


def test_hybrid_retrieve_respects_top_k():
    bm25 = precompute_bm25(CHUNKS)
    q_vec = RNG.random(768).astype(np.float32)
    results = retrieve("activity", CHUNKS, EMBEDDINGS, q_vec, top_k=2, bm25=bm25)
    assert len(results) <= 2


def test_hybrid_retrieve_includes_summary():
    bm25 = precompute_bm25(CHUNKS)
    q_vec = RNG.random(768).astype(np.float32)
    results = retrieve("who generated the entity", CHUNKS, EMBEDDINGS, q_vec, top_k=4, bm25=bm25)
    types = [c["type"] for c in results]
    # summary chunk is always prepended when present
    assert "summary" in types


def test_hybrid_retrieve_empty_query():
    bm25 = precompute_bm25(CHUNKS)
    q_vec = RNG.random(768).astype(np.float32)
    results = retrieve("", CHUNKS, EMBEDDINGS, q_vec, top_k=3, bm25=bm25)
    assert isinstance(results, list)
