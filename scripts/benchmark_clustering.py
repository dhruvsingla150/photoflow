#!/usr/bin/env python3
"""Benchmark bounded face clustering on synthetic libraries."""
from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.clustering import cluster_face_embeddings  # noqa: E402


def synthetic_faces(total: int, identities: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bases = rng.normal(size=(identities, 512)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)
    labels = rng.integers(0, identities, size=total)
    vectors = bases[labels] + rng.normal(scale=0.03, size=(total, 512)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--faces", type=int, nargs="+", default=[10000, 25000])
    parser.add_argument("--cap", type=int, default=8000)
    parser.add_argument("--identities", type=int, default=120)
    parser.add_argument("--eps", type=float, default=0.45)
    parser.add_argument("--min-samples", type=int, default=3)
    args = parser.parse_args()

    print(f"Bounded clustering benchmark (cap={args.cap:,}, eps={args.eps}, min_samples={args.min_samples})")
    print(f"{'faces':>8}  {'sample':>7}  {'clusters':>8}  {'clustered':>10}  {'seconds':>8}  {'peak RSS MB':>11}  {'full DBSCAN matrix':>19}")
    for total in sorted(args.faces):
        embeddings = synthetic_faces(total, args.identities)
        before = peak_rss_mb()
        started = time.perf_counter()
        result = cluster_face_embeddings(
            embeddings,
            eps=args.eps,
            min_samples=args.min_samples,
            max_faces=args.cap,
        )
        elapsed = time.perf_counter() - started
        peak = peak_rss_mb()
        matrix_mb = total * total * 8 / (1024 * 1024)
        print(
            f"{total:>8,}  {result['sampled_faces']:>7,}  {len(result['clusters']):>8,}  "
            f"{result['clustered_faces']:>10,}  {elapsed:>8.2f}  {max(0.0, peak - before):>11.1f}  "
            f"{matrix_mb:>16,.0f} MB"
        )


if __name__ == "__main__":
    main()
