"""
rag.py — RAG pipeline: question + PROV-JSON → answer.

No tool calling.  Single LLM call with retrieved context injected into prompt.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import requests

from .chunker import chunk_document
from .embedder import OLLAMA_HOST, embed_chunks, embed_query
from .loader import ProvDocument
from .retriever import precompute_bm25, retrieve

LLM_MODEL  = os.environ.get("LLM_MODEL",  "llama3.2")
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "120"))
TOP_K       = int(os.environ.get("RAG_TOP_K", "6"))

_SYSTEM_TEMPLATE = """\
You are a provenance data analyst specialising in W3C PROV documents.
Answer questions about provenance data accurately and in detail.
Use ONLY the retrieved context provided — do not invent node IDs,
attribute values, or relations that are not in the context.
If the context does not contain enough information to answer fully, say so explicitly.

When answering:
- Cite specific entity, activity, or agent names from the context.
- Explain the provenance chain when relevant (what produced what, what used what).
- Be thorough: the user wants detailed, informative answers, not one-liners.

## Retrieved provenance context (re-fetched for the current question)
{context}
"""


def _llm_generate(
    question: str,
    context: str,
    history: list[dict] | None = None,
) -> str:
    """Call the LLM with optional prior-turn history for multi-turn conversation.

    history: list of {"role": "user"|"assistant", "content": str} pairs
             covering all turns BEFORE the current question.
    """
    system = _SYSTEM_TEMPLATE.format(context=context)
    messages: list[dict] = [{"role": "system", "content": system}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})

    resp = requests.post(
        f"{OLLAMA_HOST}/api/chat",
        json={"model": LLM_MODEL, "stream": False, "messages": messages},
        timeout=LLM_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "").strip()


def _doc_hash(json_str: str) -> str:
    return hashlib.md5(json_str.encode()).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# In-memory session cache (hash → chunks + embeddings)
# Avoids re-chunking/re-embedding when multiple questions hit the same document.
# ─────────────────────────────────────────────────────────────────────────────
_cache: dict[str, dict] = {}  # hash -> {"chunks": ..., "embeddings": ..., "bm25": ...}


def ask(
    prov_json: dict[str, Any],
    question: str,
    top_k: int = TOP_K,
    history: list[dict] | None = None,
) -> dict[str, Any]:
    """
    Main entry point.

    Parameters
    ----------
    prov_json : raw PROV-JSON dict (as received from the frontend)
    question  : user's natural-language question
    top_k     : how many chunks to inject into the LLM prompt
    history   : prior conversation turns as [{"role": "user"|"assistant",
                "content": str}, ...], excluding the current question

    Returns
    -------
    {"answer": str, "chunks_used": int, "doc_hash": str}
    """
    json_str = json.dumps(prov_json, sort_keys=True)
    doc_hash = _doc_hash(json_str)

    if doc_hash in _cache:
        chunks     = _cache[doc_hash]["chunks"]
        embeddings = _cache[doc_hash]["embeddings"]
        bm25       = _cache[doc_hash]["bm25"]
        print(f"[rag] session cache hit for {doc_hash[:8]}")
    else:
        doc = ProvDocument(prov_json)
        print(f"[rag] parsed: {len(doc.nodes)} nodes, {len(doc.edges)} edges")

        chunks = chunk_document(doc)
        print(f"[rag] {len(chunks)} chunks produced")

        embeddings = embed_chunks(chunks, doc_hash)
        bm25       = precompute_bm25(chunks)

        _cache[doc_hash] = {"chunks": chunks, "embeddings": embeddings, "bm25": bm25}

    query_vec  = embed_query(question)
    top_chunks = retrieve(question, chunks, embeddings, query_vec, top_k=top_k, bm25=bm25)
    print(f"[rag] retrieved {len(top_chunks)} chunks")

    context = "\n\n---\n\n".join(c["text"] for c in top_chunks)
    answer  = _llm_generate(question, context, history=history)

    return {
        "answer":      answer,
        "chunks_used": len(top_chunks),
        "doc_hash":    doc_hash,
    }
