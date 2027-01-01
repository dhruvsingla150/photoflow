# PhotoFlow Performance Notes: Slow Thumbnails During Face Pass

Investigation of slow `GET /api/media/photo/{id}/thumb/128` (4–12s) and `GET /api/libraries/{id}/albums` (~360–400ms) responses observed while a `past`-mode face-detection pass is running.

---

## Observed Symptom

During an active face pass (`1.2–1.3 img/s`), `photoflow.http` logs show bursts of 4–5 concurrent `/api/media/photo/{id}/thumb/128` requests all stalling for **4–12 seconds** and then completing within ~100ms of each other immediately after a face-pass progress update:

```text
16:16:41.046 | INFO | photoflow.faces | Face pass progress for library #6: 120/1069 (1.3 img/s, detected=108, copied=0, errors=0)
16:16:41.074 | INFO | photoflow.http  | SLOW GET /api/media/photo/17295/thumb/128 -> 200 (5948.3ms)
16:16:41.106 | INFO | photoflow.http  | SLOW GET /api/media/photo/17297/thumb/128 -> 200 (5775.2ms)
16:16:41.115 | INFO | photoflow.http  | SLOW GET /api/media/photo/17294/thumb/128 -> 200 (6128.8ms)
16:16:41.125 | INFO | photoflow.http  | SLOW GET /api/media/photo/17298/thumb/128 -> 200 (5714.4ms)
16:16:41.173 | INFO | photoflow.http  | SLOW GET /api/media/photo/17296/thumb/128 -> 200 (5969.7ms)
```

Right after a commit boundary (e.g. `16:16:54.1` → `16:16:55.0`), unblocked `/thumb/128` requests drop to **364–475ms**, before stalling again during the next batch.

---

## Root Causes

### 1. Primary Cause (4–12s stalls): SQLite Write-Lock Contention

Even with `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=30000` (`backend/app/db.py`), SQLite only allows **one writer at a time**.

1. **Lazy thumbnail generation writes to SQLite on every cache miss:**
   - In `past` mode (`run_past` in `backend/app/services/pipeline.py`), `scan_library(..., lightweight=True)` (`backend/app/services/scanner.py`) skips upfront `sha256_file()` hashing and thumbnail generation.
   - When the UI fetches `/api/media/photo/{id}/thumb/128`, `photo_thumb` (`backend/app/api/photos.py`) hits a cache miss, generates thumbnails on demand, and runs:
     ```python
     db.ex(
         "UPDATE photos SET sha256=?, thumb_512=?, thumb_128=?, sharpness=?, brightness=?, phash=? WHERE id=?",
         ...,
     )
     ```
2. **`run_faces` holds an open SQLite write transaction across 10-photo batches:**
   - In `run_faces` (`backend/app/services/faces.py`), `conn = db.connect()` executes `DELETE FROM faces` / `INSERT INTO faces` / `UPDATE photos` without committing after each photo; its explicit batch commit only triggers at `pending_commits >= 50`.
   - Every `processed % 10 == 0`, `run_faces` calls `ctx.progress(...)` → `JobContext._update()` (`backend/app/services/jobs.py`), which executes `db.ex("UPDATE jobs ...")` on the **same thread-local connection**, forcing a `conn.commit()` every **10 photos**.
   - Between those commits (~8–12 seconds at `1.2–1.3 img/s`), the face-detection worker holds SQLite's single-writer lock continuously while running InsightFace inference and saving JPEG face crops.
   - Any concurrent `photo_thumb` requests waiting to `UPDATE photos` block on `busy_timeout` until `ctx.progress()` commits the 10-photo batch—at which point all stalled HTTP threads (e.g. the 5–6 browser connections) unblock simultaneously.

### 2. Secondary Cause (~365–475ms unblocked baseline): Heavy Synchronous Cache Work

Even when the SQLite write lock is free, a cache miss in `photo_thumb` calls `sha256_file()` and `generate_cache_images()` (`backend/app/services/images.py`) synchronously on the request thread:
- Reads the entire source image to compute SHA-256
- Decodes the image, converts ICC profiles, and writes **both** `512px` and `128px` `LANCZOS` JPEGs
- Computes `sharpness` (`np.gradient`), `brightness`, and `compute_phash` (`cv2.dct`)
- Competes for CPU/GIL and disk I/O with `run_faces`'s 3 background decode threads (`_iter_prefetched_faces`) and ONNX/InsightFace inference.

### 3. Slow `/api/libraries/{id}/albums` (~360–400ms)

`get_albums` (`backend/app/services/albums.py`) performs an N+1 query loop per person (`count`, `person_cover_data` in `backend/app/services/people_service.py`, `review_count`) and per enabled category (`count`, `covers`) while CPU and disk I/O are saturated by the face pass and lazy thumbnailing.

---

## Recommended Fixes

1. **Commit per photo in `run_faces` (`backend/app/services/faces.py`):**
   Commit immediately after each photo's `faces`/`photos` SQLite updates (never hold an uncommitted write transaction across the next photo's decode or `engine.detect()` call).
2. **Decouple `/thumb/128` serving from heavy cache/DB work (`backend/app/api/photos.py`, `backend/app/services/images.py`):**
   - For lazy `128px` requests, avoid computing `phash` (`cv2.dct`), `sharpness`, `512px` thumbnails, or full-file `sha256` inline if not needed yet—or move metadata/DB persistence to a background/deferred writer so the JPEG response isn't blocked by SQLite write locks.
3. **Batch queries in `get_albums` (`backend/app/services/albums.py`):**
   Replace per-person and per-category `db.scalar`/`db.q` loops with grouped SQL queries.

---

## Past Mode GPU Acceleration (TensorRT)

TensorRT FP16 execution is enabled automatically when `tensorrt-cu13-libs` (`libnvinfer.so.10`) is installed in the backend environment (`pip install --no-deps tensorrt-cu13-libs==10.16.1.11`). It uses ONNX Runtime's `TensorrtExecutionProvider` for:

- `glintr100` ArcFace with a dynamic batch profile (1–32, FP16)
- SCRFD 640×640 fixed batch 4 for primary detection (FP16)
- SCRFD 320×320 fixed batch 8 for close-up rescue (FP16)

Measured on GTX 1650 Ti 4 GB (`sm75`), i5-10300H, 1000-image WhatsApp mix with 1501 faces:

| Configuration | 1k mix | 262-image eval | Eval F1 | Faces |
| --- | ---: | ---: | ---: | ---: |
| CUDA baseline (pre-TRT) | 32.38 img/s | 26.65 img/s | 0.767 | 557 |
| TensorRT FP16 (before CPU tuning) | 38.80 img/s | 38.78 img/s | 0.767 | 557 |
| TensorRT FP16 + OpenCV 1 thread + 4 prefetch / 2 crop workers | **56.7 img/s** | **37.7–43 img/s** | **0.767** | **557 / 1501** |

Accuracy is unchanged on the 262-image evaluation set (identical TP/FP/FN and average F1), and evaluation and 1k-mix face counts match the CUDA baseline exactly.

### Tuning and environment variables

- `PHOTOFLOW_TRT=0` disables TensorRT and uses the CUDA fallback.
- `PHOTOFLOW_TENSORRT_LIBS=/path/to/tensorrt_libs` overrides library discovery.
- `PHOTOFLOW_TRT_CACHE_DIR=/path/to/cache` overrides the engine cache (default `data/cache/models/trt`).
- `PHOTOFLOW_CV_THREADS=1` (default) stops OpenCV's per-call thread pool from oversubscribing the CPU alongside prefetch/crop workers.

### Notes and limitations

- First run with TensorRT builds engines (about 11 minutes total for the three engines on this GPU); subsequent runs load the cached engines in ~3 seconds. Engine files are GPU-architecture and TensorRT-version specific (~245 MB total on `sm75`).
- The realistic ceiling on this GTX 1650 Ti is roughly 60–70 img/s with these models: SCRFD 640 TRT (~157 img/s) and ArcFace (~240 faces/s at ~1.5–2.1 faces/img) plus context/filtering overhead. Reaching 200 img/s would require materially lighter models or lower detection/recognition resolution, which reduces accuracy.
