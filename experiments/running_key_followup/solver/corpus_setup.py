#!/usr/bin/env python3
"""Acquire and verify three strictly disjoint public-domain English corpora.

Splits (strictly disjoint by author and work; zero Kryptos/Carter overlap):
  - TRAIN_EN: 6 classic 19th-century English prose works (~3.0M+ A-Z chars)
      Used ONLY to train character n-gram language models.
  - POWER_EN: 6 unseen authors/works (~1.5M+ A-Z chars)
      Used ONLY for planted running-key power tests and reversed/shifted controls.
  - CONFIRM_EN_UNLIKE: 4 nonfiction/political/economic/philosophical works (~1.5M+ A-Z chars)
      Unlike genre/register; reserved for cross-genre robustness and independent
      confirmation if any real-K4 result survives the frozen global test.

All raw and cleaned corpus files are stored outside the git repository in
%LOCALAPPDATA%/Temp/running_key_followup_corpus (or --cache-dir).
Only metadata and SHA-256 hashes are written to experiments/running_key_followup/solver/.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata
import urllib.request
from typing import Any

JST = timezone(timedelta(hours=9))
SOLVER_DIR = Path(__file__).resolve().parent

DEFAULT_CACHE_DIR = (
    Path(os.environ.get("LOCALAPPDATA", Path.home()))
    / "Temp"
    / "running_key_followup_corpus"
)

# Strictly disjoint public-domain English works (Project Gutenberg)
CORPUS_SPEC: dict[str, list[dict[str, Any]]] = {
    "TRAIN_EN": [
        {"pg_id": 1342, "author": "Jane Austen", "title": "Pride and Prejudice", "year": 1813, "genre": "fiction"},
        {"pg_id": 1400, "author": "Charles Dickens", "title": "Great Expectations", "year": 1861, "genre": "fiction"},
        {"pg_id": 2701, "author": "Herman Melville", "title": "Moby-Dick", "year": 1851, "genre": "fiction"},
        {"pg_id": 1228, "author": "Charles Darwin", "title": "On the Origin of Species", "year": 1859, "genre": "science"},
        {"pg_id": 1661, "author": "Arthur Conan Doyle", "title": "The Adventures of Sherlock Holmes", "year": 1892, "genre": "mystery"},
        {"pg_id": 76, "author": "Mark Twain", "title": "Adventures of Huckleberry Finn", "year": 1884, "genre": "fiction"},
    ],
    "POWER_EN": [
        {"pg_id": 84, "author": "Mary Shelley", "title": "Frankenstein", "year": 1818, "genre": "fiction"},
        {"pg_id": 120, "author": "Robert Louis Stevenson", "title": "Treasure Island", "year": 1883, "genre": "adventure"},
        {"pg_id": 36, "author": "H. G. Wells", "title": "The War of the Worlds", "year": 1898, "genre": "scifi"},
        {"pg_id": 1260, "author": "Charlotte Bronte", "title": "Jane Eyre", "year": 1847, "genre": "fiction"},
        {"pg_id": 219, "author": "Joseph Conrad", "title": "Heart of Darkness", "year": 1899, "genre": "fiction"},
        {"pg_id": 205, "author": "Henry David Thoreau", "title": "Walden", "year": 1854, "genre": "essay"},
    ],
    "CONFIRM_EN_UNLIKE": [
        {"pg_id": 1404, "author": "Hamilton/Madison/Jay", "title": "The Federalist Papers", "year": 1788, "genre": "political_essay"},
        {"pg_id": 3300, "author": "Adam Smith", "title": "The Wealth of Nations", "year": 1776, "genre": "economics"},
        {"pg_id": 34901, "author": "John Stuart Mill", "title": "On Liberty", "year": 1859, "genre": "philosophy"},
        {"pg_id": 2940, "author": "Thomas Henry Huxley", "title": "Evolution and Ethics and Other Essays", "year": 1894, "genre": "science_essay"},
    ],
}

LIGATURE_MAP = {
    "\u00e6": "ae",
    "\u00c6": "AE",
    "\u0153": "oe",
    "\u0152": "OE",
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}

START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", re.IGNORECASE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strip_gutenberg_boilerplate(text: str) -> str:
    m_start = START_RE.search(text)
    if m_start:
        text = text[m_start.end():]
    m_end = END_RE.search(text)
    if m_end:
        text = text[:m_end.start()]
    return text


def clean_to_az(text: str) -> str:
    for k, v in LIGATURE_MAP.items():
        if k in text:
            text = text.replace(k, v)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed.upper() if "A" <= ch <= "Z")


def download_pg_text(pg_id: int, raw_path: Path) -> str:
    urls = [
        f"https://www.gutenberg.org/cache/epub/{pg_id}/pg{pg_id}.txt",
        f"https://gutenberg.pglaf.org/cache/epub/{pg_id}/pg{pg_id}.txt",
        f"https://www.gutenberg.org/ebooks/{pg_id}.txt.utf-8",
    ]
    if raw_path.exists() and raw_path.stat().st_size > 1000:
        return urls[0]
    last_err: Exception | None = None
    for attempt in range(4):
        for url in urls:
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) K4Audit/1.0"},
                )
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = resp.read()
                if len(data) > 5000:
                    raw_path.write_bytes(data)
                    time.sleep(0.3)
                    return url
            except Exception as exc:
                last_err = exc
                time.sleep(0.5)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download PG #{pg_id}: {last_err}")


def build_corpora(cache_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = cache_dir / "raw"
    alpha_dir = cache_dir / "alpha"
    raw_dir.mkdir(exist_ok=True)
    alpha_dir.mkdir(exist_ok=True)

    # Assert strict disjointness of authors and PG IDs across splits
    seen_ids: set[int] = set()
    seen_authors: set[str] = set()
    for split, items in CORPUS_SPEC.items():
        for item in items:
            assert item["pg_id"] not in seen_ids, f"Duplicate PG ID {item['pg_id']}"
            assert item["author"] not in seen_authors, f"Duplicate author {item['author']}"
            seen_ids.add(item["pg_id"])
            seen_authors.add(item["author"])

    manifest: dict[str, Any] = {
        "created_jst": datetime.now(JST).isoformat(),
        "cache_dir": str(cache_dir),
        "splits": {},
    }

    for split, items in CORPUS_SPEC.items():
        split_books: list[dict[str, Any]] = []
        split_chunks: list[str] = []
        for item in items:
            pg_id = item["pg_id"]
            raw_path = raw_dir / f"pg{pg_id}.txt"
            alpha_path = alpha_dir / f"pg{pg_id}.alpha"
            url = download_pg_text(pg_id, raw_path)
            raw_bytes = raw_path.read_bytes()
            text = raw_bytes.decode("utf-8-sig", errors="replace")
            body = strip_gutenberg_boilerplate(text)
            cleaned = clean_to_az(body)
            assert len(cleaned) >= 50_000, f"Unexpectedly short cleaned text for PG #{pg_id}: {len(cleaned)}"
            alpha_path.write_text(cleaned, encoding="ascii")
            split_chunks.append(cleaned)
            split_books.append({
                **item,
                "url": url,
                "raw_bytes": len(raw_bytes),
                "raw_sha256": sha256_bytes(raw_bytes),
                "cleaned_chars": len(cleaned),
                "cleaned_sha256": sha256_bytes(cleaned.encode("ascii")),
                "alpha_file": str(alpha_path),
            })

        # Write split boundary-preserved manifest (books kept separate so passages never cross books)
        combined_hash = sha256_bytes("\n".join(split_chunks).encode("ascii"))
        manifest["splits"][split] = {
            "num_books": len(split_books),
            "total_chars": sum(b["cleaned_chars"] for b in split_books),
            "split_sha256": combined_hash,
            "books": split_books,
        }

    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    out_path = SOLVER_DIR / "corpus_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify disjoint English corpora.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    manifest = build_corpora(args.cache_dir)
    for split, info in manifest["splits"].items():
        print(f"{split}: {info['num_books']} books, {info['total_chars']:,} A-Z chars, sha256={info['split_sha256'][:16]}")
    print(f"Elapsed: {manifest['elapsed_sec']} s -> {SOLVER_DIR / 'corpus_manifest.json'}")


if __name__ == "__main__":
    main()
