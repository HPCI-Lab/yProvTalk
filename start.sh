#!/usr/bin/env bash
# Start yProvTalk v2 RAG backend
# Usage: ./start.sh [--port 8002]

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python3}"

if [ -f .env ]; then
    echo "[yProvTalk] loading .env"
    export $(grep -v '^#' .env | xargs)
fi

echo "[yProvTalk] starting RAG backend…"
PYTHONPATH="$SCRIPT_DIR/src" "$PYTHON" -m yprovtalk.server
