"""Stratified accuracy evaluation and threshold sweep for PhotoFlow ML pipeline.

Builds a temporary library from stratified samples of the ground-truth folders
in `Whatsapp unsorted/images/` and `Thailand sorted/photos/`, runs PhotoFlow's
actual FaceEngine, SigLIP, YOLO, clustering, matching, and duplicate engines,
and reports precision/recall/F1 and optimal thresholds.
"""
from __future__ import annotations

import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

THAILAND_ROOT = ROOT.parent
WA_IMAGES = THAILAND_ROOT / "Whatsapp unsorted" / "images"
TH_PHOTOS = THAILAND_ROOT / "Thailand sorted" / "photos"


def sample_files(folder: Path, k: int, seed: int = 42) -> list[Path]:
    if not folder.is_dir():
        return []
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".heic"}
    )
    rng = random.Random(seed)
    if len(files) <= k:
        return files
    return sorted(rng.sample(files, k))


def prepare_dataset(tmp: Path) -> tuple[Path, dict[str, dict]]:
    lib_dir = tmp / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)
    truth: dict[str, dict] = {}

    # Stratified sample across both collections (240 images total)
    plan = [
        ("wa_me", WA_IMAGES / "me", 40, {"people": {"Me"}, "has_person": True}),
        ("wa_gf", WA_IMAGES / "gf", 40, {"people": {"GF"}, "has_person": True}),
        ("wa_shared", WA_IMAGES / "shared", 30, {"people": {"Me", "GF"}, "has_person": True}),
        ("wa_sep", WA_IMAGES / "separated_girl", 15, {"people": set(), "has_person": True}),
        ("wa_people", WA_IMAGES / "people", 40, {"people": set(), "has_person": True}),
        ("wa_random", WA_IMAGES / "random", 40, {"people": set(), "has_person": False}),
        ("th_me", TH_PHOTOS / "me", 15, {"people": {"Me"}, "has_person": True}),
        ("th_f1", TH_PHOTOS / "friends" / "friend_1", 10, {"people": {"Friend1"}, "has_person": True}),
        ("th_f2", TH_PHOTOS / "friends" / "friend_2", 10, {"people": {"Friend2"}, "has_person": True}),
        ("th_scenery", TH_PHOTOS / "scenery", 20, {"people": set(), "has_person": False}),
    ]
    for prefix, folder, k, expected in plan:
        for i, src in enumerate(sample_files(folder, k, seed=2026)):
            name = f"{prefix}_{i:03d}{src.suffix.lower()}"
            shutil.copy2(src, lib_dir / name)
            truth[name] = {**expected, "bucket": prefix, "src": str(src)}

    # Inject 4 controlled duplicate pairs (2 exact, 2 re-encoded near-dupes)
    from PIL import Image

    exact_src = next(p for p in sorted(lib_dir.glob("wa_gf_*.jpg")))
    shutil.copy2(exact_src, lib_dir / "dup_exact_gf.jpg")
    truth["dup_exact_gf.jpg"] = {**truth[exact_src.name], "dupe_of": exact_src.name, "dupe_kind": "exact"}

    near_src = next(p for p in sorted(lib_dir.glob("wa_me_*.jpg")))
    with Image.open(near_src) as im:
        im.save(lib_dir / "dup_near_me.jpg", "JPEG", quality=72)
    truth["dup_near_me.jpg"] = {**truth[near_src.name], "dupe_of": near_src.name, "dupe_kind": "near"}

    return lib_dir, truth


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="photoflow_eval_"))
    os.environ["PHOTOFLOW_DATA_DIR"] = str(tmp / "data")
    print(f"Eval workspace: {tmp}")

    from PIL import Image
    import numpy as np

    from app import db
    from app.services import clustering, duplicates, matching, people_service, pipeline, scanner, semantics
    from app.services.jobs import JobContext

    db.init_db()
    lib_dir, truth = prepare_dataset(tmp)
    print(f"Prepared {len(truth)} stratified images")

    lib_id = db.ex(
        "INSERT INTO libraries (name, root_path, output_dir, status, settings_json) VALUES (?,?,?,?,?)",
        ("Eval", str(lib_dir), str(tmp / "out"), "new", "{}"),
    )
    semantics.seed_categories(lib_id)

    job_id = db.ex(
        "INSERT INTO jobs (library_id, kind, status, meta_json, created_at) VALUES (?,?,?,?,?)",
        (lib_id, "analyze", "running", "{}", "2026-12-13T00:00:00+00:00"),
    )
    ctx = JobContext(job_id, lib_id)

    t0 = time.time()
    pipeline.run_full(ctx, lib_id)
    print(f"Full pipeline finished in {time.time() - t0:.1f}s")

    # Add primary reference photos for Me and GF (1 photo each!)
    me = people_service.create_person(lib_id, "Me")
    gf = people_service.create_person(lib_id, "GF")

    me_ref = THAILAND_ROOT / "20261105_170404.jpg"
    gf_ref = THAILAND_ROOT / "20250619_211957.jpg"
    with Image.open(me_ref) as im:
        people_service.add_reference_upload(me["id"], im.copy())
    with Image.open(gf_ref) as im:
        people_service.add_reference_upload(gf["id"], im.copy())

    # Add 1 reference photo each for Friend1 and Friend2 (picked outside eval sample)
    for fname, folder in [("Friend1", TH_PHOTOS / "friends" / "friend_1"), ("Friend2", TH_PHOTOS / "friends" / "friend_2")]:
        used = {v["src"] for v in truth.values()}
        cand = next(p for p in sorted(folder.glob("*.jpg")) if str(p) not in used)
        p_obj = people_service.create_person(lib_id, fname)
        with Image.open(cand) as im:
            people_service.add_reference_upload(p_obj["id"], im.copy())

    def eval_config(label: str, settings_override: dict) -> dict:
        db.ex("UPDATE libraries SET settings_json=? WHERE id=?", (db.dumps(settings_override), lib_id))
        db.ex("UPDATE faces SET person_id=NULL, match_score=NULL, match_margin=NULL, match_status='unassigned', is_confirmed=0")
        matching.run_matching(ctx, lib_id, 0.0, 1.0)
        rows = db.q(
            """SELECT p.id, p.filename, p.face_count, p.body_count, p.recognized_count,
                      GROUP_CONCAT(pe.name) AS names
               FROM photos p
               LEFT JOIN photo_people pp ON pp.photo_id=p.id
               LEFT JOIN people pe ON pe.id=pp.person_id
               WHERE p.library_id=? GROUP BY p.id""",
            (lib_id,),
        )
        metrics = {}
        for target in ("Me", "GF", "Friend1", "Friend2"):
            tp = fp = fn = 0
            for r in rows:
                exp = target in truth[r["filename"]]["people"]
                pred = target in (r["names"].split(",") if r["names"] else [])
                if exp and pred:
                    tp += 1
                elif pred and not exp:
                    fp += 1
                elif exp and not pred:
                    fn += 1
            prec = tp / (tp + fp) if (tp + fp) else 1.0
            rec = tp / (tp + fn) if (tp + fn) else 1.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            metrics[target] = {"tp": tp, "fp": fp, "fn": fn, "prec": prec, "rec": rec, "f1": f1}

        # Person vs no-person accuracy
        p_tp = p_fp = p_fn = 0
        for r in rows:
            if truth[r["filename"]]["bucket"] in ("wa_random", "th_scenery", "wa_people", "wa_me", "wa_gf", "wa_shared"):
                exp_p = truth[r["filename"]]["has_person"]
                pred_p = (r["recognized_count"] > 0 or r["face_count"] > 0 or r["body_count"] > 0)
                if exp_p and pred_p:
                    p_tp += 1
                elif pred_p and not exp_p:
                    p_fp += 1
                elif exp_p and not pred_p:
                    p_fn += 1
        review_cnt = db.scalar("SELECT COUNT(*) FROM faces WHERE match_status='review'", default=0)
        avg_f1 = sum(m["f1"] for m in metrics.values()) / len(metrics)
        total_fp = sum(m["fp"] for m in metrics.values())
        print(f"\n[{label}] avg_F1={avg_f1:.3f} total_FP={total_fp} review_queue={review_cnt} person_detect_TP/FP/FN={p_tp}/{p_fp}/{p_fn}")
        for target, m in metrics.items():
            print(f"  {target:8s}: P={m['prec']:.3f} R={m['rec']:.3f} F1={m['f1']:.3f} (TP={m['tp']} FP={m['fp']} FN={m['fn']})")
        return {"avg_f1": avg_f1, "total_fp": total_fp, "metrics": metrics}

    # Sweep thresholds on single-reference cold start
    for thresh in (0.36, 0.38, 0.40, 0.42, 0.44):
        for margin in (0.04, 0.06, 0.08):
            eval_config(f"thresh={thresh:.2f} margin={margin:.2f}", {"match_threshold": thresh, "match_margin": margin})

    # Inspect duplicates & semantics
    dupes = db.q("SELECT id, kind, member_count FROM duplicate_groups WHERE library_id=?", (lib_id,))
    print("\nDuplicate groups found:", dupes)
    for c in db.q("SELECT c.name, COUNT(pt.photo_id) n FROM categories c LEFT JOIN photo_tags pt ON pt.category_id=c.id WHERE c.library_id=? GROUP BY c.id ORDER BY n DESC", (lib_id,)):
        print(f"  Moment {c['name']:20s}: {c['n']}")

    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
