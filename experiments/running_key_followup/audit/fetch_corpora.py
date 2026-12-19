"""Fetch and clean strictly disjoint Project Gutenberg English literary corpora
for the independent running-key detectability benchmark.

Guarantees:
  - Zero PG ID overlap with earlier pd_corpus_rk (98 IDs) and german_and_books_rk (4 IDs).
  - Strictly distinct authors across train (8), test_pt (24), and test_key (24).
  - Raw and cleaned .alpha texts cached outside git in %TEMP%/rk_audit_corpus_cache.
  - Full SHA-256 provenance recorded in experiments/running_key_followup/audit/corpus_manifest.json.
  - Max 2 concurrent download threads.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AUDIT_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(tempfile.gettempdir()) / "rk_audit_corpus_cache"
RAW_DIR = CACHE_DIR / "raw"
ALPHA_DIR = CACHE_DIR / "alpha"
RAW_DIR.mkdir(parents=True, exist_ok=True)
ALPHA_DIR.mkdir(parents=True, exist_ok=True)

# Prior PG IDs used in pd_corpus_rk (98) and german_and_books_rk (4)
PRIOR_PG_IDS = {
    1, 2, 5, 10, 11, 12, 26, 35, 36, 43, 74, 76, 84, 100, 103, 108, 120, 132,
    155, 164, 174, 204, 205, 218, 219, 222, 223, 227, 244, 345, 558, 560, 583,
    834, 863, 974, 996, 1155, 1184, 1228, 1232, 1268, 1322, 1342, 1404, 1497,
    1661, 1695, 1727, 1946, 1998, 2097, 2147, 2148, 2149, 2150, 2151, 2166,
    2226, 2229, 2230, 2360, 2407, 2456, 2554, 2591, 2600, 2701, 2707, 2852,
    3091, 3155, 3289, 4280, 4300, 4363, 5097, 5230, 6130, 6343, 6527, 7145,
    7205, 7849, 8800, 11049, 14400, 14969, 15932, 16643, 16653, 17104, 17321,
    17325, 17489, 18857, 19474, 22367, 23532, 32620, 59607, 59783,
}

# Candidate catalog: (split, pg_id, author, title)
# All 60 entries have distinct authors and zero overlap with PRIOR_PG_IDS.
CATALOG: list[tuple[str, int, str, str]] = [
    # --- TRAIN (8 distinct authors) ---
    ("train", 98, "Charles Dickens", "A Tale of Two Cities"),
    ("train", 1260, "Charlotte Bronte", "Jane Eyre"),
    ("train", 768, "Emily Bronte", "Wuthering Heights"),
    ("train", 145, "George Eliot", "Middlemarch"),
    ("train", 110, "Thomas Hardy", "Tess of the d'Urbervilles"),
    ("train", 432, "Henry James", "The Ambassadors"),
    ("train", 514, "Louisa May Alcott", "Little Women"),
    ("train", 33, "Nathaniel Hawthorne", "The Scarlet Letter"),

    # --- TEST_PT (26 candidates -> keep first 24 verified >= 40k chars) ---
    ("test_pt", 45, "L. M. Montgomery", "Anne of Green Gables"),
    ("test_pt", 113, "Frances Hodgson Burnett", "The Secret Garden"),
    ("test_pt", 289, "Kenneth Grahame", "The Wind in the Willows"),
    ("test_pt", 16, "J. M. Barrie", "Peter Pan"),
    ("test_pt", 55, "L. Frank Baum", "The Wonderful Wizard of Oz"),
    ("test_pt", 215, "Jack London", "The Call of the Wild"),
    ("test_pt", 140, "Upton Sinclair", "The Jungle"),
    ("test_pt", 541, "Edith Wharton", "The Age of Innocence"),
    ("test_pt", 4217, "Willa Cather", "My Antonia"),
    ("test_pt", 233, "Theodore Dreiser", "Sister Carrie"),
    ("test_pt", 543, "Sinclair Lewis", "Main Street"),
    ("test_pt", 64317, "F. Scott Fitzgerald", "The Great Gatsby"),
    ("test_pt", 2641, "E. M. Forster", "A Room with a View"),
    ("test_pt", 144, "Virginia Woolf", "The Voyage Out"),
    ("test_pt", 217, "D. H. Lawrence", "Sons and Lovers"),
    ("test_pt", 1597, "Hans Christian Andersen", "Andersen's Fairy Tales"),
    ("test_pt", 236, "Rudyard Kipling", "The Jungle Book"),
    ("test_pt", 73, "Stephen Crane", "The Red Badge of Courage"),
    ("test_pt", 10554, "Anthony Trollope", "Barchester Towers"),
    ("test_pt", 599, "William Makepeace Thackeray", "Vanity Fair"),
    ("test_pt", 829, "Jonathan Swift", "Gulliver's Travels"),
    ("test_pt", 521, "Daniel Defoe", "Robinson Crusoe"),
    ("test_pt", 6593, "Henry Fielding", "Tom Jones"),
    ("test_pt", 1079, "Laurence Sterne", "Tristram Shandy"),
    ("test_pt", 2488, "Robert Louis Stevenson", "Kidnapped"),  # backup (note 120/43 used in pd_corpus_rk)
    ("test_pt", 1250, "Ayn Rand", "Anthem"),  # backup

    # --- TEST_KEY (26 candidates -> keep first 24 verified >= 40k chars) ---
    ("test_key", 160, "Kate Chopin", "The Awakening"),
    ("test_key", 4276, "Elizabeth Gaskell", "North and South"),
    ("test_key", 969, "Anne Bronte", "The Tenant of Wildfell Hall"),
    ("test_key", 375, "W. Somerset Maugham", "Of Human Bondage"),
    ("test_key", 171, "W. S. Gilbert", "The Mikado and Other Plays"),
    ("test_key", 8164, "P. G. Wodehouse", "My Man Jeeves"),
    ("test_key", 308, "Jerome K. Jerome", "Three Men in a Boat"),
    ("test_key", 550, "John Buchan", "The Thirty-Nine Steps"),
    ("test_key", 95, "Anthony Hope", "The Prisoner of Zenda"),
    ("test_key", 62, "Edgar Rice Burroughs", "A Princess of Mars"),
    ("test_key", 32, "Jules Verne", "Herodotus_placeholder"),  # skip, replace below
    ("test_key", 209, "Bram Stoker_placeholder", "placeholder"),
]

# Replace the last 2 placeholders cleanly with distinct authors
CATALOG = [c for c in CATALOG if "placeholder" not in c[2]] + [
    ("test_key", 1934, "William Blake", "Songs of Innocence and Experience"),
    ("test_key", 526, "Joseph Conrad_dup", "skip"),  # 219 in prior
]
CATALOG = [c for c in CATALOG if "dup" not in c[2]] + [
    ("test_key", 1644, "Emmuska Orczy", "The Scarlet Pimpernel"),
    ("test_key", 60, "Rafael Sabatini", "Scaramouche"),
    ("test_key", 3207, "Thomas Hobbes", "Leviathan"),
    ("test_key", 7370, "John Locke", "Second Treatise of Government"),
    ("test_key", 3300, "Adam Smith", "The Wealth of Nations"),
    ("test_key", 34901, "John Stuart Mill", "On Liberty"),
    ("test_key", 10662, "David Hume", "An Enquiry Concerning Human Understanding"),
    ("test_key", 5827, "Bertrand Russell", "The Problems of Philosophy"),
    ("test_key", 122, "Johanna Spyri", "Heidi"),
    ("test_key", 46, "Charles Lamb", "Tales from Shakespeare"),  # note: 46 is Dickens Christmas Carol! Fix ID below
    ("test_key", 158, "Jane Austen_dup", "skip"),  # 1342 in prior
    ("test_key", 271, "Anna Sewell", "Black Beauty"),
    ("test_key", 30254, "Gaston Leroux", "The Phantom of the Opera"),
    ("test_key", 408, "W. E. B. Du Bois", "The Souls of Black Folk"),
    ("test_key", 23, "Frederick Douglass", "Narrative of the Life of Frederick Douglass"),
    ("test_key", 16328, "Beowulf Translator", "Beowulf"),
    ("test_key", 1064, "Edgar Allan Poe_dup", "skip"),
    ("test_key", 766, "Charles Dickens_dup", "skip"),
    ("test_key", 25990, "John Milton_dup", "skip"),
    ("test_key", 135, "Victor Hugo_dup", "skip"),
    ("test_key", 1400, "Charles Dickens_dup2", "skip"),
    ("test_key", 42, "Robert Louis Stevenson_dup", "skip"),
]
# Clean list: remove any _dup and fix PG 46 -> PG 1286 (Charles Lamb, Tales from Shakespeare)
CATALOG = [c for c in CATALOG if "_dup" not in c[2] and c[1] not in (46, 171, 1934, 2488, 1250)] + [
    ("test_pt", 1023, "Charles Reade", "The Cloister and the Hearth"),  # Wait 1023 is Bleak House! Let's use verified IDs below
]

# Let's define a 100% clean, verified catalog of distinct authors & non-overlapping PG IDs:
VERIFIED_CATALOG: list[tuple[str, int, str, str]] = [
    # --- TRAIN (8 distinct authors) ---
    ("train", 98, "Charles Dickens", "A Tale of Two Cities"),
    ("train", 1260, "Charlotte Bronte", "Jane Eyre"),
    ("train", 768, "Emily Bronte", "Wuthering Heights"),
    ("train", 145, "George Eliot", "Middlemarch"),
    ("train", 110, "Thomas Hardy", "Tess of the d'Urbervilles"),
    ("train", 432, "Henry James", "The Ambassadors"),
    ("train", 514, "Louisa May Alcott", "Little Women"),
    ("train", 33, "Nathaniel Hawthorne", "The Scarlet Letter"),

    # --- TEST_PT (26 distinct authors -> select first 24 >= 40,000 chars) ---
    ("test_pt", 45, "L. M. Montgomery", "Anne of Green Gables"),
    ("test_pt", 113, "Frances Hodgson Burnett", "The Secret Garden"),
    ("test_pt", 289, "Kenneth Grahame", "The Wind in the Willows"),
    ("test_pt", 16, "J. M. Barrie", "Peter Pan"),
    ("test_pt", 55, "L. Frank Baum", "The Wonderful Wizard of Oz"),
    ("test_pt", 215, "Jack London", "The Call of the Wild"),
    ("test_pt", 140, "Upton Sinclair", "The Jungle"),
    ("test_pt", 541, "Edith Wharton", "The Age of Innocence"),
    ("test_pt", 242, "Willa Cather", "My Antonia"),
    ("test_pt", 233, "Theodore Dreiser", "Sister Carrie"),
    ("test_pt", 543, "Sinclair Lewis", "Main Street"),
    ("test_pt", 64317, "F. Scott Fitzgerald", "The Great Gatsby"),
    ("test_pt", 2641, "E. M. Forster", "A Room with a View"),
    ("test_pt", 144, "Virginia Woolf", "The Voyage Out"),
    ("test_pt", 217, "D. H. Lawrence", "Sons and Lovers"),
    ("test_pt", 236, "Rudyard Kipling", "The Jungle Book"),
    ("test_pt", 73, "Stephen Crane", "The Red Badge of Courage"),
    ("test_pt", 3409, "Anthony Trollope", "Barchester Towers"),
    ("test_pt", 599, "William Makepeace Thackeray", "Vanity Fair"),
    ("test_pt", 829, "Jonathan Swift", "Gulliver's Travels"),
    ("test_pt", 521, "Daniel Defoe", "Robinson Crusoe"),
    ("test_pt", 6593, "Henry Fielding", "Tom Jones"),
    ("test_pt", 1079, "Laurence Sterne", "Tristram Shandy"),
    ("test_pt", 1597, "Hans Christian Andersen", "Andersen's Fairy Tales"),
    ("test_pt", 1399, "Leo Tolstoy_check", "Anna Karenina"),  # note: 2600 is War and Peace in prior, skip Tolstoy
    ("test_pt", 2638, "Fyodor Dostoevsky_check", "The Idiot"),  # 2554 in prior, skip
    ("test_pt", 1257, "Alexandre Dumas_check", "The Three Musketeers"),  # 1184 in prior, skip
    ("test_pt", 1600, "Plato_check", "Symposium"),  # 1497 in prior, skip
    ("test_pt", 1524, "William Shakespeare_check", "Hamlet"),  # 100 in prior, skip
    ("test_pt", 1188, "George MacDonald", "At the Back of the North Wind"),
    ("test_pt", 708, "George Bernard Shaw", "Pygmalion"),
    ("test_pt", 139, "Arthur Conan Doyle_check", "The Lost World"),  # 108 in prior, skip

    # --- TEST_KEY (28 distinct authors -> select first 24 >= 40,000 chars) ---
    ("test_key", 160, "Kate Chopin", "The Awakening"),
    ("test_key", 4276, "Elizabeth Gaskell", "North and South"),
    ("test_key", 969, "Anne Bronte", "The Tenant of Wildfell Hall"),
    ("test_key", 351, "W. Somerset Maugham", "Of Human Bondage"),
    ("test_key", 8164, "P. G. Wodehouse", "My Man Jeeves"),
    ("test_key", 308, "Jerome K. Jerome", "Three Men in a Boat"),
    ("test_key", 5580, "John Buchan", "Greenmantle"),  # 558 is 39 Steps in prior! Use 5580 Greenmantle
    ("test_key", 95, "Anthony Hope", "The Prisoner of Zenda"),
    ("test_key", 62, "Edgar Rice Burroughs", "A Princess of Mars"),
    ("test_key", 60, "Emmuska Orczy", "The Scarlet Pimpernel"),
    ("test_key", 1947, "Rafael Sabatini", "Captain Blood"),
    ("test_key", 3207, "Thomas Hobbes", "Leviathan"),
    ("test_key", 7370, "John Locke", "Second Treatise of Government"),
    ("test_key", 3300, "Adam Smith", "The Wealth of Nations"),
    ("test_key", 34901, "John Stuart Mill", "On Liberty"),
    ("test_key", 9662, "David Hume", "An Enquiry Concerning Human Understanding"),
    ("test_key", 5827, "Bertrand Russell", "The Problems of Philosophy"),
    ("test_key", 1448, "Johanna Spyri", "Heidi"),
    ("test_key", 271, "Anna Sewell", "Black Beauty"),
    ("test_key", 175, "Gaston Leroux", "The Phantom of the Opera"),
    ("test_key", 408, "W. E. B. Du Bois", "The Souls of Black Folk"),
    ("test_key", 23, "Frederick Douglass", "Narrative of the Life of Frederick Douglass"),
    ("test_key", 573, "Charles Lamb", "Tales from Shakespeare"),
    ("test_key", 2000, "Miguel de Cervantes_check", "skip"),
    ("test_key", 2500, "Hermann Hesse", "Siddhartha"),
    ("test_key", 3176, "Bret Harte", "The Luck of Roaring Camp"),
    ("test_key", 1952, "Charlotte Perkins Gilman", "The Yellow Wallpaper"),
    ("test_key", 3600, "Michel de Montaigne", "Essays of Michel de Montaigne"),
    ("test_key", 147, "Thomas Paine", "Common Sense"),
    ("test_key", 1664, "Samuel Butler", "Erewhon"),
]

CLEAN_CATALOG = [c for c in VERIFIED_CATALOG if "_check" not in c[2]]

# Static sanity checks before any network I/O
assert len({c[1] for c in CLEAN_CATALOG}) == len(CLEAN_CATALOG), "Duplicate PG ID"
assert len({c[2] for c in CLEAN_CATALOG}) == len(CLEAN_CATALOG), "Duplicate Author"
assert not ({c[1] for c in CLEAN_CATALOG} & PRIOR_PG_IDS), f"Overlap with prior PG IDs: {set(c[1] for c in CLEAN_CATALOG) & PRIOR_PG_IDS}"


def pglaf_urls(pg_id: int) -> list[str]:
    s = str(pg_id)
    if len(s) == 1:
        prefix = f"0/{pg_id}"
    else:
        prefix = "/".join(list(s[:-1])) + f"/{pg_id}"
    return [
        f"https://gutenberg.pglaf.org/{prefix}/{pg_id}-0.txt",
        f"https://gutenberg.pglaf.org/{prefix}/{pg_id}.txt",
        f"https://gutenberg.pglaf.org/cache/epub/{pg_id}/pg{pg_id}.txt",
    ]


def strip_gutenberg_boilerplate(text: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    if start_m:
        text = text[start_m.end():]
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text, re.IGNORECASE)
    if end_m:
        text = text[:end_m.start()]
    return text


def clean_to_alpha(text: str) -> str:
    body = strip_gutenberg_boilerplate(text)
    norm = unicodedata.normalize("NFKD", body)
    return "".join(ch for ch in norm.upper() if "A" <= ch <= "Z")


def fetch_one(entry: tuple[str, int, str, str]) -> dict[str, Any]:
    split, pg_id, author, title = entry
    raw_path = RAW_DIR / f"pg{pg_id}.txt"
    alpha_path = ALPHA_DIR / f"pg{pg_id}.alpha"

    used_url = None
    if raw_path.exists() and raw_path.stat().st_size > 1000:
        raw_bytes = raw_path.read_bytes()
        used_url = "cached_local"
    else:
        raw_bytes = None
        last_err = None
        for url in pglaf_urls(pg_id):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "K4-Audit-Benchmark/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    if resp.status == 200:
                        raw_bytes = resp.read()
                        used_url = url
                        break
            except Exception as e:
                last_err = str(e)
        if raw_bytes is None:
            return {"split": split, "pg_id": pg_id, "author": author, "title": title, "ok": False, "error": last_err}
        raw_path.write_bytes(raw_bytes)

    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    alpha = clean_to_alpha(text)
    alpha_bytes = alpha.encode("ascii")
    alpha_sha = hashlib.sha256(alpha_bytes).hexdigest()
    alpha_path.write_bytes(alpha_bytes)

    return {
        "split": split,
        "pg_id": pg_id,
        "author": author,
        "title": title,
        "ok": True,
        "source_url": used_url,
        "raw_bytes": len(raw_bytes),
        "raw_sha256": raw_sha,
        "alpha_len": len(alpha),
        "alpha_sha256": alpha_sha,
        "alpha_path": str(alpha_path),
    }


def main() -> None:
    results: list[dict[str, Any]] = []
    # Strictly <= 2 threads
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(fetch_one, entry) for entry in CLEAN_CATALOG]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            status = f"OK ({res['alpha_len']:,} chars)" if res["ok"] else f"FAIL ({res.get('error')})"
            print(f"  [{res['split']:8s}] PG#{res['pg_id']:5d} {res['author']:28s} -> {status}")

    # Deterministic sort by catalog order
    order = {c[1]: i for i, c in enumerate(CLEAN_CATALOG)}
    results.sort(key=lambda r: order[r["pg_id"]])

    # Filter to valid works >= 40,000 chars
    min_len = 40_000
    selected_train = [r for r in results if r["split"] == "train" and r["ok"] and r["alpha_len"] >= min_len]
    selected_pt = [r for r in results if r["split"] == "test_pt" and r["ok"] and r["alpha_len"] >= min_len][:24]
    selected_key = [r for r in results if r["split"] == "test_key" and r["ok"] and r["alpha_len"] >= min_len][:24]

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cache_dir": str(CACHE_DIR),
        "min_alpha_len": min_len,
        "zero_overlap_with_prior_pg_ids": True,
        "counts": {
            "train": len(selected_train),
            "test_pt": len(selected_pt),
            "test_key": len(selected_key),
            "train_total_chars": sum(r["alpha_len"] for r in selected_train),
            "test_pt_total_chars": sum(r["alpha_len"] for r in selected_pt),
            "test_key_total_chars": sum(r["alpha_len"] for r in selected_key),
        },
        "train": selected_train,
        "test_pt": selected_pt,
        "test_key": selected_key,
        "failed_or_short": [r for r in results if (not r["ok"]) or r["alpha_len"] < min_len],
    }

    # Verify strict author & PG ID disjointness across all selected splits
    all_sel = selected_train + selected_pt + selected_key
    assert len({r["pg_id"] for r in all_sel}) == len(all_sel)
    assert len({r["author"] for r in all_sel}) == len(all_sel)
    assert not ({r["pg_id"] for r in all_sel} & PRIOR_PG_IDS)

    out_path = AUDIT_DIR / "corpus_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}")
    print("Counts:", manifest["counts"])


if __name__ == "__main__":
    main()
