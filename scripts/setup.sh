#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
VENV_PY="$BACKEND_DIR/.venv/bin/python"

echo "==> Checking Python environment"
if [ ! -x "$VENV_PY" ]; then
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  "$PYTHON_BIN" -m venv "$BACKEND_DIR/.venv"
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install \
    fastapi "uvicorn[standard]" pydantic pillow pillow-heif numpy \
    opencv-python-headless scikit-learn insightface onnxruntime-gpu \
    torch transformers ultralytics python-multipart pytest httpx
else
  echo "Using existing venv at $BACKEND_DIR/.venv"
fi

echo "==> Checking model files"
if [ ! -f "$ROOT_DIR/models/antelopev2/scrfd_10g_bnkps.onnx" ]; then
  echo "Warning: InsightFace antelopev2 models missing under $ROOT_DIR/models/antelopev2"
fi
if [ ! -f "$ROOT_DIR/models/yolo11n.pt" ]; then
  echo "Warning: YOLO weights missing at $ROOT_DIR/models/yolo11n.pt"
fi

echo "==> Installing and building frontend"
cd "$FRONTEND_DIR"
npm install
npm run build

echo "==> Setup complete. Start PhotoFlow with: ./scripts/start.sh"
