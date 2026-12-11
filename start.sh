#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "Starting SENSE FastAPI backend on http://localhost:8000 ..."
.venv/bin/uvicorn backend.app.main:app --port 8000 &
BACK_PID=$!

cleanup() {
  kill "$BACK_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Starting SENSE React frontend on http://localhost:5173 ..."
cd "$ROOT_DIR/frontend"
npm run dev

