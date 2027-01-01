#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$ROOT_DIR/backend/.venv/bin/python"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

if [ ! -x "$VENV_PY" ]; then
  echo "Backend virtualenv not found at $VENV_PY. Run ./scripts/setup.sh first." >&2
  exit 1
fi

if [ "${1:-}" = "--build" ] || [ ! -f "$ROOT_DIR/frontend/dist/index.html" ]; then
  echo "==> Building frontend"
  (cd "$ROOT_DIR/frontend" && npm run build)
fi

cd "$ROOT_DIR"
CUDA_PATHS=$("$VENV_PY" -c "import sys; from pathlib import Path; v=f'python{sys.version_info.major}.{sys.version_info.minor}'; ps=[str(Path(p)/'lib'/v/'site-packages'/'nvidia'/s) for p in (sys.prefix, sys.base_prefix) for s in ('cu13/lib','cudnn/lib','cublas/lib','cuda_runtime/lib','cufft/lib','curand/lib','nvjitlink/lib') if (Path(p)/'lib'/v/'site-packages'/'nvidia'/s).is_dir()]; print(':'.join(dict.fromkeys(ps)))" 2>/dev/null || true)
if [ -n "$CUDA_PATHS" ]; then
  export LD_LIBRARY_PATH="${CUDA_PATHS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
echo "Starting PhotoFlow at http://$HOST:$PORT"
exec "$VENV_PY" -m uvicorn app.main:app --app-dir backend --host "$HOST" --port "$PORT"
