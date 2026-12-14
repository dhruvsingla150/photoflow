#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT_DIR/backend/.venv/bin/python"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
VITE_PORT="${VITE_PORT:-5173}"

if [ ! -x "$VENV_PY" ]; then
  echo "Backend virtualenv not found at $VENV_PY. Run ./scripts/setup.sh first." >&2
  exit 1
fi

cleanup() {
  trap - INT TERM EXIT
  kill "${BACK_PID:-}" "${FRONT_PID:-}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

cd "$ROOT_DIR"
"$VENV_PY" -m uvicorn app.main:app --app-dir backend --host "$HOST" --port "$PORT" --reload &
BACK_PID=$!

cd "$ROOT_DIR/frontend"
npm run dev -- --host "$HOST" --port "$VITE_PORT" &
FRONT_PID=$!

echo "PhotoFlow dev servers running:"
echo "  Frontend: http://$HOST:$VITE_PORT"
echo "  Backend:  http://$HOST:$PORT"
wait
