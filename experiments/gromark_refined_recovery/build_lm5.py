#!/usr/bin/env python3
"""Build disjoint interpolated 5-gram hash table + 4-gram table from the 14 training books
(9,068,059 chars), strictly holding out pg120 & pg36 for blind synthetic validation.
Stores compact binary files in %TEMP%/k4_gromark_tmp/ (outside git).
"""

from __future__ import annotations

import hashlib
import json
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
HT_SIZE = 1 << 20  # 1,048,576 slots (~8 MB)
HT_MASK = HT_SIZE - 1


def main() -> None:
    t0 = time.time()
    q_counts = np.zeros(26 ** 4, dtype=np.uint64)
    p5_counts: dict[int, int] = {}

    # Use numpy for ultra-fast 5-gram counting per book
    all_5_chunks = []
    total_chars = 0
    for p in sorted(PG_DIR.glob("*.alpha")):
        if p.name in HELDOUT_BOOKS:
            continue
        raw = p.read_bytes()
        arr = np.frombuffer(raw, dtype=np.uint8)
        arr = arr[(arr >= 65) & (arr <= 90)] - 65
        a = arr.astype(np.int64)
        total_chars += len(a)
        idx4 = ((a[:-3] * 26 + a[1:-2]) * 26 + a[2:-1]) * 26 + a[3:]
        q_counts += np.bincount(idx4, minlength=26 ** 4).astype(np.uint64)
        idx5 = (idx4[:-1] * 26 + a[4:]).astype(np.uint32)
        all_5_chunks.append(idx5)

    all_5 = np.concatenate(all_5_chunks)
    total_5 = float(len(all_5))
    uniq5, cnt5 = np.unique(all_5, return_counts=True)
    # Keep 5-grams with count >= 3 (fits cleanly in 1M-slot open-addressing table at ~25% load!)
    keep = cnt5 >= 3
    kept_keys = uniq5[keep]
    kept_cnts = cnt5[keep]

    # Build 4-gram logp
    total_4 = float(q_counts.sum())
    logp4 = np.log((q_counts.astype(np.float64) + 0.01) / (total_4 + 0.01 * (26 ** 4))).astype(np.float32)

    # Conditional 5-gram logp: log P(c5 | c1..c4) = log((cnt5 + 0.05) / (cnt4 + 0.05 * 26))
    # Plus interpolated 5-gram joint-like score: log(0.75 * P(c5|c1..c4) + 0.25 * P(c5|c2..c4))
    # Even simpler and exact: store log((cnt5 + 0.05) / (total_5 + 0.05 * 26^5)) as f32!
    logp5 = np.log((kept_cnts.astype(np.float64) + 0.05) / (total_5 + 0.05 * (26 ** 5))).astype(np.float32)

    # Pack into open-addressing hash table: keys u32[HT_SIZE] (0xFFFFFFFF = empty), vals f32[HT_SIZE]
    ht_keys = np.full(HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)
    ht_vals = np.zeros(HT_SIZE, dtype=np.float32)
    for k, v in zip(kept_keys.tolist(), logp5.tolist()):
        h = ((k * 2654435761) & 0xFFFFFFFF) & HT_MASK
        while ht_keys[h] != 0xFFFFFFFF:
            h = (h + 1) & HT_MASK
        ht_keys[h] = k
        ht_vals[h] = v

    q_path = TMP_DIR / "quadgrams_train14.f32"
    k_path = TMP_DIR / "pentagrams_keys_train14.u32"
    v_path = TMP_DIR / "pentagrams_vals_train14.f32"
    q_path.write_bytes(logp4.tobytes())
    k_path.write_bytes(ht_keys.tobytes())
    v_path.write_bytes(ht_vals.tobytes())

    meta = {
        "total_train_chars": total_chars,
        "heldout_books": sorted(HELDOUT_BOOKS),
        "total_5grams": int(total_5),
        "unique_5grams": int(len(uniq5)),
        "kept_5grams_cnt_ge_3": int(len(kept_keys)),
        "ht_size": HT_SIZE,
        "load_factor": round(len(kept_keys) / HT_SIZE, 4),
        "elapsed_sec": round(time.time() - t0, 3),
    }
    (OUT_DIR / "lm5_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built 4-gram + 5-gram HT ({len(kept_keys):,} kept 5-grams, load={meta['load_factor']}) in {meta['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
