#!/usr/bin/env python3
"""Fetch and verify the 10 author-disjoint Project Gutenberg English books (6 train / 4 eval).

Caches all raw files strictly outside git in %TEMP%/k4_token_prior_cache.
Writes corpus_manifest.json under experiments/running_key_followup/token_prior/.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = OUT_DIR / "corpus_manifest.json"
CACHE_DIR = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "k4_token_prior_cache"

BOOKS: list[dict[str, Any]] = [
    # --- Training Split (6 disjoint authors, 6 genres) ---
    {"book_id": "austen_pride", "split": "train", "author": "Jane Austen", "genre": "novel", "pg_id": 1342, "title": "Pride and Prejudice"},
    {"book_id": "doyle_holmes", "split": "train", "author": "Arthur Conan Doyle", "genre": "detective", "pg_id": 1661, "title": "The Adventures of Sherlock Holmes"},
    {"book_id": "darwin_origin", "split": "train", "author": "Charles Darwin", "genre": "science", "pg_id": 1228, "title": "On the Origin of Species"},
    {"book_id": "melville_moby", "split": "train", "author": "Herman Melville", "genre": "maritime", "pg_id": 2701, "title": "Moby-Dick"},
    {"book_id": "poe_works1", "split": "train", "author": "Edgar Allan Poe", "genre": "mystery", "pg_id": 2147, "title": "The Works of Edgar Allan Poe, Vol. 1"},
    {"book_id": "federalist", "split": "train", "author": "Hamilton/Madison/Jay", "genre": "essays", "pg_id": 1404, "title": "The Federalist Papers"},
    # --- Held-Out Evaluation Split (4 completely disjoint authors, 4 genres) ---
    {"book_id": "smith_tut", "split": "eval", "author": "G. Elliot Smith", "genre": "archaeology", "pg_id": 59783, "title": "Tutankhamen and the Discovery of His Tomb"},
    {"book_id": "wells_worlds", "split": "eval", "author": "H. G. Wells", "genre": "scifi", "pg_id": 36, "title": "The War of the Worlds"},
    {"book_id": "stevenson_treasure", "split": "eval", "author": "Robert Louis Stevenson", "genre": "adventure", "pg_id": 120, "title": "Treasure Island"},
    {"book_id": "buchan_39steps", "split": "eval", "author": "John Buchan", "genre": "espionage", "pg_id": 558, "title": "The Thirty-Nine Steps"},
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def strip_pg_boilerplate(raw: str) -> str:
    m_s = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
    if m_s:
        raw = raw[m_s.end() :]
    m_e = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
    if m_e:
        raw = raw[: m_e.start()]
    return raw


def fetch_pg(pg_id: int, target: Path) -> bytes:
    if target.exists() and target.stat().st_size > 20000:
        return target.read_bytes()
    # Check local reuse for pg59783
    if pg_id == 59783:
        for alt in [
            Path(os.environ.get("TEMP", tempfile.gettempdir())) / "k4_sources_rk_cache" / "pg59783.txt",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "carter_volume_rk_cache" / "pg59783.txt",
        ]:
            if alt.exists() and alt.stat().st_size > 50000:
                data = alt.read_bytes()
                target.write_bytes(data)
                return data
    urls = [
        f"https://gutenberg.pglaf.org/cache/epub/{pg_id}/pg{pg_id}.txt",
        f"https://www.gutenberg.org/cache/epub/{pg_id}/pg{pg_id}.txt",
        f"https://www.gutenberg.org/files/{pg_id}/{pg_id}-0.txt",
    ]
    last_err: Exception | None = None
    for u in urls:
        for attempt in range(3):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "K4TokenPriorAudit/1.0"})
                with urllib.request.urlopen(req, timeout=45) as r:
                    data = r.read()
                if len(data) > 20000:
                    target.write_bytes(data)
                    return data
            except Exception as exc:
                last_err = exc
                time.sleep(1.5)
    assert last_err is not None
    raise last_err


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"cache_dir": str(CACHE_DIR), "books": []}
    for b in BOOKS:
        pg_id = b["pg_id"]
        path = CACHE_DIR / f"pg{pg_id}.txt"
        data = fetch_pg(pg_id, path)
        body = strip_pg_boilerplate(data.decode("utf-8", errors="replace"))
        n_words = len(re.findall(r"[A-Za-z]+", body.replace("'", "").replace("\u2019", "")))
        rec = {
            **b,
            "url": f"https://www.gutenberg.org/cache/epub/{pg_id}/pg{pg_id}.txt",
            "raw_bytes": len(data),
            "raw_sha256": sha256_bytes(data),
            "body_words_default": n_words,
        }
        manifest["books"].append(rec)
        print(f"[{b['split']:5s}] {b['book_id']:20s} (PG #{pg_id:5d}, {b['genre']:11s}): {n_words:7,d} words | sha={rec['raw_sha256'][:12]}")

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
