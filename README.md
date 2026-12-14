# PhotoFlow

A private, local-first photo organizer powered by GPU-accelerated face recognition, vision-language semantic search & tagging, duplicate cleanup, a 3D photo constellation, and rule-based folder organization with full undo.

---

## Screenshots

### Overview & 3D Photo Globe (Light & Dark)

| Light Theme | Dark Theme |
| --- | --- |
| ![PhotoFlow Overview (Light)](docs/screenshots/dashboard-light.png) | ![PhotoFlow Overview (Dark)](docs/screenshots/dashboard-dark.png) |

### Core Workflows

| Gallery & Semantic Search | People & Face Recognition |
| --- | --- |
| ![Gallery & Semantic Search](docs/screenshots/gallery.png) | ![People & Face Recognition](docs/screenshots/people.png) |

| Moments & Scenes (SigLIP) | Organize into Folders |
| --- | --- |
| ![Moments & Scenes](docs/screenshots/moments.png) | ![Organize into Folders](docs/screenshots/organize.png) |

| Safe Duplicate & Burst Cleanup |
| --- |
| ![Safe Duplicate & Burst Cleanup](docs/screenshots/cleanup.png) |

---

## Features

- **100% local & private** — runs entirely on your machine using local SQLite (`photoflow.db`) and local model weights (no cloud uploads, accounts, or telemetry).
- **Interactive 3D Photo Globe** — Three.js dashboard visualization showing indexed photos orbiting into your mapped folder tiles with live progress during analysis and organize runs.
- **People & large-scale face clustering** — multi-pass InsightFace (`antelopev2`) face detection/embeddings, memory-bounded DBSCAN clustering (capped preview sample + chunked keyset assignment with coverage summary), reference photo uploads, lookalike rejection, review queue, and per-person matching thresholds.
- **Semantic search & Moments** — SigLIP (`google/siglip-so400m-patch14-384`) visual embeddings power both:
  - **Free-text semantic search** in Gallery, composable with person, favorites, and inclusive date-range (`start`/`end`) filters.
  - **Moments** — customizable virtual AI categories with positive/negative prompts, thresholds/margins, icons, colors, and live preview (never move files on disk unless used in an Organize rule).
- **Body detection** — `YOLO11n` person detection separates photos containing people without visible faces (back views, silhouettes, wide shots) from scenery and documents.
- **Duplicate & burst cleanup** — groups exact copies (`sha256`), near-duplicates (perceptual hash + SigLIP similarity), and burst shots; lets you pick keepers and safely move extras to `Duplicate cleanup` with undo.
- **Flexible folder organizing & strict existing-folder mode**:
  - Build custom priority-ordered folder rules combining people (`person_exact`, `person_any`, `person_all`, `person_none`), Moments, face/person counts, favorites, dates, and filenames.
  - **Use existing folders (`organize_strict_mapped`)** — import existing folders (e.g. `me`, `gf`, `shared`, `people`, `random`), sort directly inside your library root, disable auto-created `Solo – <Name>` and catch-all folders, point individual people to a chosen **Target folder**, and leave unmapped photos untouched.
  - **In-place safety & full undo** — skips photos already inside their target folder (`already_in_place`) without renaming them, logs every physical move in `move_batches`, and provides collision-safe one-click undo.
- **Accessible Light & Dark UI** — React 19 + TypeScript frontend with light/dark themes, keyboard-accessible focus-trapped dialogs/lightbox/mobile drawer, and automated Axe accessibility checks.

---

## Requirements

- Linux / macOS / Windows (tuned for NVIDIA CUDA GPU; falls back cleanly to CPU if unavailable)
- Python 3.11+
- Node.js 20+
- Model files under `models/`:
  - `models/antelopev2/` (`scrfd_10g_bnkps.onnx`, `glintr100.onnx`, etc.)
  - `models/yolo11n.pt`
  - SigLIP SO400M-384 (`google/siglip-so400m-patch14-384`, downloaded/cached via HuggingFace `transformers`)

---

## Quick Start

1. **Install dependencies and build the frontend:**
   ```bash
   ./scripts/setup.sh
   ```

2. **Start PhotoFlow (production build served by FastAPI):**
   ```bash
   ./scripts/start.sh
   ```
   Pass `--build` (`./scripts/start.sh --build`) to rebuild `frontend/dist` before starting.  
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

3. **Development mode (FastAPI reload + Vite HMR):**
   ```bash
   ./scripts/dev.sh
   ```
   Frontend runs at [http://127.0.0.1:5173](http://127.0.0.1:5173) and proxies `/api` to FastAPI on port `8000`.

---

## Keeping Existing Sorted Folders (`Use existing folders`)

If you already have sorted folders in your photo root (for example `me`, `gf`, `shared`, `people`, `random`) and only want **new/unsorted photos** moved into those folders:

1. Open **Organize folders** and click **Use existing folders**.
2. Keep **Sort directly inside library folder**, **Strict mapped mode**, and **Remove built-in default folders** enabled.
3. Select the folders to keep, order combo/shared rules above solo folders (e.g. `shared` above `me` and `gf`), and map who/what goes into each — or leave a folder **Unmapped** so nothing moves into it yet.
4. From **People**, open any person anytime to set or clear their **Target folder**. Photos already sitting inside their target folder are skipped automatically without creating `(2)` copies, and unmatched photos stay where they are.

> **Note on Moments vs Folders:** **Moments** are automatic virtual AI tags for browsing and searching in Dashboard/Gallery. They never move files on disk unless you explicitly attach a Moment condition (`Matches any of these moments`) to a folder rule in **Organize folders**.

---

## Configuration & Storage

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `PHOTOFLOW_DATA_DIR` | `photoflow/data` | SQLite DB (`photoflow.db`), thumbnails/previews/face/reference caches, and logs |
| `PHOTOFLOW_CLIP_MODEL` | `google/siglip-so400m-patch14-384` | HuggingFace SigLIP model ID |
| `PHOTOFLOW_CLIP_BATCH` | `8` | Batch size for SigLIP inference (safe for 4 GB VRAM) |
| `PHOTOFLOW_YOLO_MODEL` | `models/yolo11n.pt` | Path to YOLO weights |
| `HOST` | `127.0.0.1` | Bind host for `start.sh` / `dev.sh` |
| `PORT` | `8000` | Backend HTTP port for `start.sh` / `dev.sh` |
| `VITE_PORT` | `5173` | Vite dev server port for `dev.sh` |

---

## Project Layout

- `backend/` — FastAPI app, SQLite schema/queries, background job worker, file safety, rule engine, and InsightFace / YOLO / SigLIP ML wrappers.
- `frontend/` — React 19 + TypeScript + Vite editorial UI, Three.js globe (`Constellation`), TanStack Query client, and accessible UI primitives.
- `scripts/` — Setup, startup, accuracy evaluation, clustering benchmark, and Playwright + Axe E2E QA scripts.
- `models/` — Local ONNX (`antelopev2`) and PyTorch (`yolo11n.pt`) weights.

---

## Verification & Testing

- **Backend unit & integration tests (28 tests):**
  ```bash
  backend/.venv/bin/python -m pytest -v backend/tests
  ```
- **Frontend typecheck & production build:**
  ```bash
  cd frontend && npm run typecheck && npm run build
  ```
- **End-to-end Playwright UI mutations & 23-state Axe accessibility scan:**
  ```bash
  node scripts/qa_e2e.mjs
  ```
- **Large-library DBSCAN clustering benchmark (10k / 25k faces):**
  ```bash
  backend/.venv/bin/python scripts/benchmark_clustering.py --faces 10000 25000
  ```
- **Stratified accuracy evaluation (requires labeled collections in parent folder):**
  ```bash
  backend/.venv/bin/python -u scripts/evaluate_accuracy.py
  ```
