"""
embedder.py — embed chunks via Ollama (nomic-embed-text) with on-disk .npz cache.

Cache location: ~/.cache/yprovtalk/<hash>.npz
Cache key:      md5 of the JSON string (fast, deterministic per document)
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import requests

OLLAMA_HOST   = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL   = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CACHE_DIR     = os.path.expanduser(
    os.environ.get("YPROVTALK_CACHE_DIR", "~/.cache/yprovtalk")
)


def _doc_hash(json_str: str) -> str:
    return hashlib.md5(json_str.encode()).hexdigest()


def _cache_path(doc_hash: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{doc_hash}.npz")


def _embed_one(text: str) -> np.ndarray:
    resp = requests.post(
        f"{OLLAMA_HOST}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    resp.raise_for_status()
    vec = resp.json()["embedding"]
    return np.array(vec, dtype=np.float32)


def embed_chunks(
    chunks: list[dict],
    doc_hash: str,
    force_recompute: bool = False,
) -> np.ndarray:
    """
    Return a (N, D) float32 matrix of embeddings for *chunks*.

    If a cache file exists for *doc_hash*, load it; otherwise compute and save.
    *chunks* must be in the same order every time for a given *doc_hash*.
    """
    path = _cache_path(doc_hash)

    if not force_recompute and os.path.exists(path):
        data = np.load(path)
        cached = data["embeddings"]
        if cached.shape[0] == len(chunks):
            print(f"[embedder] loaded {len(chunks)} embeddings from cache")
            return cached
        print(f"[embedder] cache mismatch (expected {len(chunks)}, "
              f"got {cached.shape[0]}), recomputing")

    print(f"[embedder] computing {len(chunks)} embeddings with {EMBED_MODEL} …")
    vecs = []
    for i, chunk in enumerate(chunks):
        vec = _embed_one(chunk["text"])
        vecs.append(vec)
        if (i + 1) % 20 == 0:
            print(f"[embedder]   {i+1}/{len(chunks)}")

    matrix = np.stack(vecs, axis=0)
    np.savez_compressed(path, embeddings=matrix)
    print(f"[embedder] saved to {path}")
    return matrix


def embed_query(text: str) -> np.ndarray:
    """Embed a single query string — always live (no cache)."""
    return _embed_one(text)
