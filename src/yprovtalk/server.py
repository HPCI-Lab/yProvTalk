"""
server.py — Flask REST API for yProvTalk v2 (RAG).

Endpoints
---------
GET  /health          → {"status": "ok", "model": ..., "embed_model": ...}
POST /ask             → {"answer": str, "chunks_used": int, "doc_hash": str}
POST /preload         → {"status": "ok", "chunks": int, "doc_hash": str}
                        (pre-chunks and pre-embeds; useful for large docs)

POST /ask body
--------------
{
    "json":     { ... W3C PROV-JSON ... },
    "question": "What activities were performed?",
    "top_k":    6          (optional, default 6)
}
"""

from __future__ import annotations
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

from .rag import ask as rag_ask, LLM_MODEL
from .embedder import EMBED_MODEL, embed_chunks
from .chunker import chunk_document
from .loader import ProvDocument
from .retriever import precompute_bm25
import hashlib, json

PORT = int(os.environ.get("YPROVTALK_PORT", 8002))

app = Flask(__name__)
CORS(app, origins="*")  # allow yprov-explorer-v3 frontend


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": LLM_MODEL, "embed_model": EMBED_MODEL})


@app.post("/ask")
def ask_endpoint():
    body = request.get_json(force=True, silent=True)
    if not body:
        return jsonify({"error": "request body must be JSON"}), 400

    prov_json = body.get("json")
    question  = body.get("question", "").strip()

    if not prov_json:
        return jsonify({"error": "missing 'json' field"}), 400
    if not question:
        return jsonify({"error": "missing 'question' field"}), 400

    top_k   = int(body.get("top_k", 6))
    history = body.get("history") or []   # [{role, content}, ...]

    try:
        result = rag_ask(prov_json, question, top_k=top_k, history=history)
        return jsonify(result)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.post("/preload")
def preload_endpoint():
    """Pre-chunk and pre-embed a document so /ask is fast."""
    body = request.get_json(force=True, silent=True)
    if not body:
        return jsonify({"error": "request body must be JSON"}), 400

    prov_json = body.get("json")
    if not prov_json:
        return jsonify({"error": "missing 'json' field"}), 400

    try:
        json_str = json.dumps(prov_json, sort_keys=True)
        doc_hash = hashlib.md5(json_str.encode()).hexdigest()

        from .rag import _cache
        if doc_hash not in _cache:
            doc    = ProvDocument(prov_json)
            chunks = chunk_document(doc)
            embeds = embed_chunks(chunks, doc_hash)
            bm25   = precompute_bm25(chunks)
            _cache[doc_hash] = {"chunks": chunks, "embeddings": embeds, "bm25": bm25}

        return jsonify({
            "status":   "ok",
            "chunks":   len(_cache[doc_hash]["chunks"]),
            "doc_hash": doc_hash,
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


def main():
    print(f"[yProvTalk v2] Starting on port {PORT}")
    print(f"  LLM:   {LLM_MODEL}")
    print(f"  Embed: {EMBED_MODEL}")
    app.run(host="0.0.0.0", port=PORT, debug=False)


if __name__ == "__main__":
    main()
