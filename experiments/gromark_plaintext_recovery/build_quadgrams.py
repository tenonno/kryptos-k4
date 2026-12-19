#!/usr/bin/env python3
"""Build a disjoint English 4-gram (quadgram) binary log-probability table (f32[26^4])
strictly from 14 Project Gutenberg training books, holding out pg120 & pg36 for blind validation.
Stored in %TEMP%/k4_gromark_tmp/quadgrams_train14.f32 (outside git).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

PG_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_gromark_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = Path(__file__).resolve().parent

HELDOUT_BOOKS = {"pg120.alpha", "pg36.alpha"}


def main() -> None:
    t0 = time.time()
    counts = np.zeros(26 ** 4, dtype=np.uint64)
    train_books = []
    total_chars = 0

    for p in sorted(PG_DIR.glob("*.alpha")):
        if p.name in HELDOUT_BOOKS:
            continue
        raw = p.read_bytes()
        arr = np.frombuffer(raw, dtype=np.uint8)
        arr = arr[(arr >= 65) & (arr <= 90)] - 65
        if len(arr) < 4:
            continue
        a = arr.astype(np.int64)
        idx = ((a[:-3] * 26 + a[1:-2]) * 26 + a[2:-1]) * 26 + a[3:]
        counts += np.bincount(idx, minlength=26 ** 4).astype(np.uint64)
        train_books.append({"name": p.name, "chars": int(len(arr))})
        total_chars += int(len(arr))

    # Laplace / floor smoothing: log10((count + 0.01) / (total + 0.01 * 26^4))
    total_q = float(counts.sum())
    probs = (counts.astype(np.float64) + 0.01) / (total_q + 0.01 * (26 ** 4))
    logp = np.log(probs).astype(np.float32)  # natural log per quadgram

    bin_path = TMP_DIR / "quadgrams_train14.f32"
    bin_path.write_bytes(logp.tobytes())
    sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()

    meta = {
        "train_books": train_books,
        "heldout_books": sorted(HELDOUT_BOOKS),
        "total_train_chars": total_chars,
        "total_quadgrams": int(total_q),
        "bin_path": str(bin_path),
        "sha256": sha,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    (OUT_DIR / "quadgram_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built quadgrams_train14.f32 from {len(train_books)} books ({total_chars:,} chars) in {meta['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
