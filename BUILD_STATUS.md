# PhotoFlow — Build Status

Last updated: 2026-12-13

## What was asked for

Build a production-ready **local web app** at `/home/dhruv/Downloads/thailand/photoflow` that turns the existing WhatsApp/Thailand sorting scripts into a general-purpose, customizable photo organizer:

- **Local only** — everything runs on this machine; no cloud uploads.
- **Organize by people** — automatic face clustering plus named people/reference photos; support solo-person folders and custom combos ("exactly these people", "any of", "all of", "without").
- **Semantic moments (categories)** — customizable SigLIP prompts, thresholds/margins, live previews, icons/colors; categories like Rooftop, Beach, Celebrations, Food.
- **Duplicate cleanup** — exact / near / burst groups, keeper choice, move extras to a Duplicate cleanup folder; nothing deleted.
- **Custom folder taxonomy** — user-defined folder rules combining people, moments, counts, dates, favorites, duplicates; ordering/priority; preview before moving.
- **Move files into sorted folders, with full undo** — journal every move; restore to original paths safely.
- **Polished UI, both light and dark themes** — warm editorial design, dashboard hero + photo constellation, people/pairs, category cards, cleanup screen, organize rule builder, settings.
- **Accuracy first, then speed** — GPU-accelerated on a 4 GB GTX 1650 Ti; robust defaults; evaluation on labeled data planned.
- Must feel substantially better than the reference dashboard screenshots the user shared.
- Out of scope for v1: video sorting, non-image files.

## Stack and key decisions

- Backend: FastAPI + SQLite, background worker jobs with SSE progress.
- ML: InsightFace antelopev2 (faces), SigLIP SO400M-384 (semantic moments), YOLO11n (body detection), ONNX Runtime GPU.
- Frontend: React 19 + TypeScript + Vite + TanStack Query + React Router.
- Database and derived files live under `photoflow/data`; models under `photoflow/models`.
- Every filesystem move is journaled in `move_batches` / `moves`; undo is collision-safe.
- Duplicates are moved, never deleted.
- Face identity is hybrid: automatic DBSCAN clusters + named people + reference photos.
- Folder rules are evaluated leaf-only in priority order; first match wins.
- Custom folder leaves default to priority 20 so combos win over auto solo-person folders (priority 100+).
- Thumbnails/previews cached; SQLite WAL mode; ORT CUDA library paths configured from conda.

## Completed

### Backend — implemented and smoke-tested
- [x] Configuration, DB schema, migrations/init, settings defaults
- [x] Library CRUD, folder picker API, stats, albums, constellation
- [x] Scanner + EXIF date, HEIC support, missing-file handling
- [x] Face detection/embeddings (antelopev2), quality scores, detection metadata
- [x] SigLIP image/text embeddings (transformers 5.x `pooler_output` fix)
- [x] YOLO body detection
- [x] Background job runner, stages, progress, cancellation, SSE events
- [x] Semantic category seeding, prompt scoring, category preview
- [x] Face matching (prototype bank, margins, review band), unknown banks
- [x] DBSCAN clustering, cluster review/assign/ignore, reference-from-face
- [x] People CRUD, merge, reference upload/delete, per-person threshold
- [x] Albums: people cards, pairs, category cards, system cards, stats
- [x] Duplicate detection: exact sha256, near pHash + CLIP, burst window
- [x] Taxonomy engine: rule validation/evaluation, seeded People & Groups, auto person nodes
- [x] Organize preview, move execution, filename collision handling, move journal
- [x] Undo batches, collision-safe restoration
- [x] Combination-folder suggestions from frequent pairs
- [x] All HTTP routers: libraries, jobs, photos/media, people, clusters, categories, duplicates, organize, system
- [x] Global `ValueError` → HTTP 400, SPA static serving, CORS, logging
- [x] End-to-end smoke tests passed: library create → analyze 4 photos → people/refs/rematch → review faces → categories/taxonomy/pairs → organize move → undo → duplicate detection → cleanup → delete
- [x] Fixes: refs passed as numpy not PIL; cover fallback uses `cover_ref_ids`; album pair SQL scoped to library; review counts; disabled categories; unknown-face query

### Frontend — implemented, typecheck passing
- [x] Vite/TS scaffold, dependencies installed, `/api` proxy
- [x] Typed API client, shared types, formatting helpers, cover URL helper
- [x] Theme provider (light/dark/system) and toast system
- [x] Library/Job context with SSE progress and query invalidation
- [x] UI kit: buttons/badges/fields/toggles/range fields/segmented/spinner/progress/modal/confirm/empty states/face image/page headers
- [x] App shell: sidebar, library switcher, mobile nav, GPU status, theme toggle
- [x] Folder picker, job dock, photo grid/card, photo lightbox, constellation canvas
- [x] Welcome page (add library, folder picker, models, existing libraries)
- [x] Dashboard (hero constellation, status, quick cards, people/pairs, moments, recent, next steps)
- [x] Gallery (albums/filters/search/sort/infinite scroll/lightbox)
- [x] People (people grid, suggested clusters naming modal, review faces, add person)
- [x] Person detail (cover, refs, faces, merge/delete, thresholds)
- [x] Moments/categories (cards, editor prompts, negatives, icon/color, threshold/margin, live preview, delete)
- [x] Cleanup (tabs, groups, keeper picker, ignore, multi-select, move confirm)
- [x] Organize (rule tree, add/edit folder, rule builder + JSON, reorder, preview, move, history/undo, suggestions)
- [x] Settings (library paths, thresholds, semantic/duplicate/performance settings, re-run modes, appearance, system/storage, recent jobs, delete library)
- [x] Routes (`/welcome`, `/l/:id`, photos/people/person/categories/cleanup/organize/settings) and app entry
- [x] `npm install` and `tsc -b` pass
- [x] Full stylesheet set written: `base`, `shell`, `components`, `welcome`, `dashboard`, `gallery`, `people` (people + person), `categories`, `cleanup`, `organize`, `settings`, aggregated by `styles/index.css`
- [x] Production build passes: `npm run build` (`tsc -b && vite build`, 1661 modules, CSS 107.74 kB / 18.39 kB gzip, JS 474.45 kB / 142.33 kB gzip)
- [x] Demo library analyzed end to end: 128 photos, 362 faces, Me 44 / GF 40 photos, 14 moments (9 populated), 7 duplicate groups, 9 suggested clusters, 4 review faces
- [x] Final visual & responsive QA (`scripts/qa_e2e.mjs`): desktop 1440×960 and mobile 390×844 light/dark screenshots in `/tmp/photoflow_screens_final` (with `photoflow.theme` persistence), zero console/page/HTTP>=400 errors, zero mobile horizontal overflow across routes
- [x] UI & UX fixes: responsive cleanup 2-col grid + `.dupe-group--wide` + side-by-side pairs + conditional batch bar, `DashboardPage` 10 recent items & `coverUrl`, `PersonPage` 18-item `Known faces` cap/expand + lightbox open + dynamic `match_threshold` + clean `removeQueries` on delete/merge, `PhotoLightbox` inline reassign toggle, `OrganizePage` `#1`/`#2` global evaluation rank + optional priority input + sibling reorder, `JobProvider` fast-job completion sync alongside SSE, mobile `.segmented` horizontal scroll + compact padding
- [x] End-to-end mutation QA (`scripts/qa_e2e.mjs`) passed across all workflows: Organize create/edit/sibling reorder/move/details/undo/delete, Moments live preview + create/delete, Cleanup keeper swap/move extras/cleaned tab, Person faces pagination/create/EXIF ref upload/merge/delete, Gallery lightbox favorite, Settings save & reload persist

### Hardening, tests, accuracy & ops
- [x] Backend hardening: `jobs.create_job` coalesces same `(kind, mode)`, `cancel_library_jobs`, `check_cancel` on deleted jobs/libraries, quiet worker exit, dead code/import cleanup, `_release_torch_cache` + ONNX `kSameAsRequested` 1800 MiB VRAM cap for 4 GB GTX 1650 Ti, SigLIP `local_files_only=True` fast load, cached `thumb_512` reuse in semantics, `/api/categories/preview` descending score sort, `face_rejections` table + `REF_DIR` crop isolation, `list_clusters(status="open")` filtering, `merge_people` rejection preservation, subset sibling `/taxonomy/reorder` priority preservation, `EXIF` orientation transpose & `HEIF` registration in `upload_refs`, `404` on missing `GET /api/people/{person_id}`
- [x] Backend `pytest` suite (`backend/tests/`: 5 test files, 11 passing tests covering taxonomy rules/subset reorder, exact/near/burst duplicates, organize moves/collisions/undo, face rejections/merge/clustering/job cancellation, category preview order & library CRUD)
- [x] Stratified accuracy evaluation (`scripts/evaluate_accuracy.py` across 262 stratified labeled images from `Whatsapp unsorted` and `Thailand sorted`): tuned `DEFAULT_SETTINGS["match_threshold"]` from `0.38` to `0.42` (`avg_F1=0.860`: `Me` F1 `0.943`, `GF` F1 `0.948`, `Friend1` F1 `0.833`, `Friend2` F1 `0.714`) and tightened unreviewed cluster negative centroid threshold (`< 0.38`; `ignored` `< 0.52`)
- [x] Removed duplicate `photoflow/yolo11n.pt` at repo root after SHA256 verification against `models/yolo11n.pt`
- [x] Added `README.md` and executable scripts (`scripts/setup.sh`, `scripts/dev.sh`, `scripts/start.sh`)

### Remaining / status
- None — all planned v1 items in this tracker are complete.

## Notes & operational context

- Screenshots in `/tmp/photoflow_screens_final` and demo data in `/tmp/photoflow_ui` are local QA/demo artifacts outside the repo.
- Pre-existing fixture libraries (such as `/tmp/photoflow_ui`) retain their stored per-library `match_threshold` (`0.38`) until updated in Settings; newly created libraries default to `0.42`.
- Gallery filter pills and segmented tab bars scroll horizontally inside bounded containers on narrow mobile viewports (`390px`) with zero page-level horizontal overflow.

## How it runs

Setup (install dependencies and build frontend):
```bash
./scripts/setup.sh
```

Production (builds if needed and serves API + `frontend/dist` at `http://127.0.0.1:8000`):
```bash
./scripts/start.sh
```

Development (FastAPI `--reload` on `8000` + Vite HMR on `5173`):
```bash
./scripts/dev.sh
```

## Verification log

- 2026-12-13 — Backend end-to-end smoke: 68 API routes, analysis of 4 photos, organize/undo, duplicates, refs/rematch all passed.
- 2026-12-13 — SigLIP transformer output fix verified with GPU embeddings.
- 2026-12-13 — Stratified accuracy evaluation (`scripts/evaluate_accuracy.py`, 262 labeled images): optimal `match_threshold=0.42` (`avg_F1=0.860`), ONNX VRAM capped at `1800 MiB` (`kSameAsRequested`).
- 2026-12-13 — Backend test suite: `backend/.venv/bin/python -m pytest -v backend/tests` → 11 passed in 0.79s.
- 2026-12-13 — Frontend typecheck & production build: `npm run typecheck && npm run build` passed cleanly (`1661` modules, built in 2.07s).
- 2026-12-13 — End-to-end Playwright QA (`node scripts/qa_e2e.mjs`): desktop (`1440×960`) and mobile (`390×844`) light/dark screenshots verified plus all 8 mutation workflows passed with zero console, page, HTTP>=400, or mobile overflow errors.
- 2026-12-13 — `./scripts/start.sh` production smoke test verified `/api/health` (`{"ok":true,"version":"1.0.0"}`) and SPA `index.html` serving at `/`.
