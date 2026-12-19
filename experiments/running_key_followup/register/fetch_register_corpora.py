"""Fetch, clean, and duplicate-audit 3 distinct public-domain English registers
under experiments/running_key_followup/register/:
  1. literary       (6 train authors, 8 test authors — reused from local audit cache if present)
  2. expedition_nav (4 train authors, 8 test authors — polar/maritime/survey logs & journals)
  3. technical_inst (4 train authors, 8 test authors — physics/engineering/institutional treatises)

Excludes K4 derivatives, crypto-challenge feeds, Carter books, and CIA speeches.
Performs 16-gram Jaccard near-duplicate detection across ALL pairs of works.
Raw & cleaned .alpha files cached outside git in %TEMP%/rk_register_corpus_cache.
Max threads: 2.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REG_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(tempfile.gettempdir()) / "rk_register_corpus_cache"
AUDIT_CACHE_DIR = Path(tempfile.gettempdir()) / "rk_audit_corpus_cache"
RAW_DIR = CACHE_DIR / "raw"
ALPHA_DIR = CACHE_DIR / "alpha"
RAW_DIR.mkdir(parents=True, exist_ok=True)
ALPHA_DIR.mkdir(parents=True, exist_ok=True)

# (register, split, pg_id, author, title) — strictly distinct authors & PG IDs
CATALOG: list[tuple[str, str, int, str, str]] = [
    # --- Register 1: literary ---
    ("literary", "train", 98, "Charles Dickens", "A Tale of Two Cities"),
    ("literary", "train", 1260, "Charlotte Bronte", "Jane Eyre"),
    ("literary", "train", 768, "Emily Bronte", "Wuthering Heights"),
    ("literary", "train", 145, "George Eliot", "Middlemarch"),
    ("literary", "train", 110, "Thomas Hardy", "Tess of the d'Urbervilles"),
    ("literary", "train", 432, "Henry James", "The Ambassadors"),
    ("literary", "test", 45, "L. M. Montgomery", "Anne of Green Gables"),
    ("literary", "test", 113, "Frances Hodgson Burnett", "The Secret Garden"),
    ("literary", "test", 289, "Kenneth Grahame", "The Wind in the Willows"),
    ("literary", "test", 541, "Edith Wharton", "The Age of Innocence"),
    ("literary", "test", 242, "Willa Cather", "My Antonia"),
    ("literary", "test", 140, "Upton Sinclair", "The Jungle"),
    ("literary", "test", 233, "Theodore Dreiser", "Sister Carrie"),
    ("literary", "test", 543, "Sinclair Lewis", "Main Street"),

    # --- Register 2: expedition_nav (maritime, polar, geographic survey journals) ---
    ("expedition_nav", "train", 944, "Charles Darwin", "The Voyage of the Beagle"),
    ("expedition_nav", "train", 5199, "Ernest Shackleton", "South! Shackleton's Last Expedition"),
    ("expedition_nav", "train", 11579, "Robert Falcon Scott", "Scott's Last Expedition Vol. I"),
    ("expedition_nav", "train", 1039, "David Livingstone", "Missionary Travels in South Africa"),
    ("expedition_nav", "train", 1015, "Francis Parkman", "The Oregon Trail"),  # backup train
    ("expedition_nav", "test", 2055, "Richard Henry Dana Jr.", "Two Years Before the Mast"),
    ("expedition_nav", "test", 6317, "Joshua Slocum", "Sailing Alone Around the World"),
    ("expedition_nav", "test", 8419, "Lewis and Clark", "History of the Expedition"),
    ("expedition_nav", "test", 8082, "John Wesley Powell", "Canyons of the Colorado"),
    ("expedition_nav", "test", 4229, "Roald Amundsen", "The South Pole"),
    ("expedition_nav", "test", 14363, "Apsley Cherry-Garrard", "The Worst Journey in the World"),
    ("expedition_nav", "test", 6112, "John Muir", "The Mountains of California"),
    ("expedition_nav", "test", 30197, "Fridtjof Nansen", "Farthest North"),
    ("expedition_nav", "test", 6886, "Richard F. Burton", "First Footsteps in East Africa"),
    ("expedition_nav", "test", 5157, "Henry M. Stanley", "How I Found Livingstone"),

    # --- Register 3: technical_inst (scientific, engineering, institutional treatises) ---
    ("technical_inst", "train", 14986, "Michael Faraday", "Experimental Researches in Electricity"),
    ("technical_inst", "train", 33504, "Isaac Newton", "Opticks"),
    ("technical_inst", "train", 5001, "Albert Einstein", "Relativity: Special and General Theory"),
    ("technical_inst", "train", 4238, "Charles Babbage", "On the Economy of Machinery and Manufactures"),
    ("technical_inst", "train", 4212, "James Clerk Maxwell", "Matter and Motion"),  # backup train
    ("technical_inst", "test", 13476, "Nikola Tesla", "Experiments with Alternate Currents"),
    ("technical_inst", "test", 37157, "Henri Poincare", "Science and Hypothesis"),
    ("technical_inst", "test", 37729, "Galileo Galilei", "Dialogues Concerning Two New Sciences"),
    ("technical_inst", "test", 45988, "Francis Bacon", "Novum Organum"),
    ("technical_inst", "test", 4239, "Thomas Robert Malthus", "An Essay on the Principle of Population"),
    ("technical_inst", "test", 15679, "Edmund Burke", "Reflections on the Revolution in France"),
    ("technical_inst", "test", 15776, "John Maynard Keynes", "The Economic Consequences of the Peace"),
    ("technical_inst", "test", 13529, "Alfred Thayer Mahan", "The Influence of Sea Power Upon History"),
    ("technical_inst", "test", 57628, "William James", "The Principles of Psychology"),
    ("technical_inst", "test", 1228, "Charles Darwin_skip", "skip"),  # exclude Darwin dup
]

CATALOG = [c for c in CATALOG if "_skip" not in c[3]]
assert len({c[2] for c in CATALOG}) == len(CATALOG), "Duplicate PG ID"
assert len({c[3] for c in CATALOG}) == len(CATALOG), "Duplicate Author"


def pglaf_urls(pg_id: int) -> list[str]:
    s = str(pg_id)
    prefix = f"0/{pg_id}" if len(s) == 1 else "/".join(list(s[:-1])) + f"/{pg_id}"
    return [
        f"https://gutenberg.pglaf.org/{prefix}/{pg_id}-0.txt",
        f"https://gutenberg.pglaf.org/{prefix}/{pg_id}.txt",
        f"https://gutenberg.pglaf.org/cache/epub/{pg_id}/pg{pg_id}.txt",
    ]


def strip_gutenberg(text: str) -> str:
    s_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    if s_m:
        text = text[s_m.end():]
    e_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text, re.IGNORECASE)
    if e_m:
        text = text[:e_m.start()]
    return text


def clean_alpha(text: str) -> str:
    body = strip_gutenberg(text)
    norm = unicodedata.normalize("NFKD", body)
    return "".join(ch for ch in norm.upper() if "A" <= ch <= "Z")


def fetch_one(entry: tuple[str, str, int, str, str]) -> dict[str, Any]:
    reg, split, pg_id, author, title = entry
    raw_path = RAW_DIR / f"pg{pg_id}.txt"
    alpha_path = ALPHA_DIR / f"pg{pg_id}.alpha"
    audit_raw = AUDIT_CACHE_DIR / "raw" / f"pg{pg_id}.txt"

    used_url = None
    if raw_path.exists() and raw_path.stat().st_size > 1000:
        raw_bytes = raw_path.read_bytes()
        used_url = "cached_register"
    elif audit_raw.exists() and audit_raw.stat().st_size > 1000:
        raw_bytes = audit_raw.read_bytes()
        raw_path.write_bytes(raw_bytes)
        used_url = "reused_local_audit_cache"
    else:
        raw_bytes = None
        last_err = None
        for url in pglaf_urls(pg_id):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "K4-Register-Study/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    if resp.status == 200:
                        raw_bytes = resp.read()
                        used_url = url
                        break
            except Exception as e:
                last_err = str(e)
        if raw_bytes is None:
            return {"register": reg, "split": split, "pg_id": pg_id, "author": author, "title": title, "ok": False, "error": last_err}
        raw_path.write_bytes(raw_bytes)

    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    alpha = clean_alpha(raw_bytes.decode("utf-8", errors="replace"))
    alpha_bytes = alpha.encode("ascii")
    alpha_sha = hashlib.sha256(alpha_bytes).hexdigest()
    alpha_path.write_bytes(alpha_bytes)

    # Register linguistic signature: directional/coordinate tokens per 100k chars
    dir_tokens = ("NORTH", "SOUTH", "EAST", "WEST", "DEGREE", "LATITUDE", "LONGITUDE", "COMPASS", "MILE")
    dir_hits = sum(alpha.count(tok) for tok in dir_tokens)
    dir_per_100k = round(dir_hits * 100_000.0 / max(len(alpha), 1), 2)

    return {
        "register": reg,
        "split": split,
        "pg_id": pg_id,
        "author": author,
        "title": title,
        "ok": True,
        "source_url": used_url,
        "raw_sha256": raw_sha,
        "alpha_len": len(alpha),
        "alpha_sha256": alpha_sha,
        "alpha_path": str(alpha_path),
        "dir_coord_tokens_per_100k": dir_per_100k,
    }


def shingle_set(alpha_path: str, k: int = 16, n_samples: int = 4000) -> set[str]:
    txt = Path(alpha_path).read_text(encoding="ascii")
    if len(txt) <= k:
        return set()
    step = max(1, (len(txt) - k) // n_samples)
    return {txt[i : i + k] for i in range(0, len(txt) - k, step)}


def main() -> None:
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(fetch_one, entry) for entry in CATALOG]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            st = f"OK ({r['alpha_len']:,} chars, dir={r['dir_coord_tokens_per_100k']}/100k)" if r["ok"] else f"FAIL ({r.get('error')})"
            print(f"  [{r['register']:14s} {r['split']:5s}] PG#{r['pg_id']:5d} {r['author']:24s} -> {st}", flush=True)

    order = {c[2]: i for i, c in enumerate(CATALOG)}
    results.sort(key=lambda r: order[r["pg_id"]])

    min_len = 35_000
    targets = {
        ("literary", "train"): 6, ("literary", "test"): 8,
        ("expedition_nav", "train"): 4, ("expedition_nav", "test"): 8,
        ("technical_inst", "train"): 4, ("technical_inst", "test"): 8,
    }
    selected: dict[str, dict[str, list[dict[str, Any]]]] = {r: {"train": [], "test": []} for r in ("literary", "expedition_nav", "technical_inst")}
    for (reg, sp), cap in targets.items():
        valid = [r for r in results if r["register"] == reg and r["split"] == sp and r["ok"] and r["alpha_len"] >= min_len]
        selected[reg][sp] = valid[:cap]

    # Exact & near-duplicate 16-gram Jaccard audit across ALL selected works
    all_sel = [w for reg in selected.values() for sp in reg.values() for w in sp]
    assert len({w["pg_id"] for w in all_sel}) == len(all_sel)
    assert len({w["author"] for w in all_sel}) == len(all_sel)

    shingles = {w["pg_id"]: shingle_set(w["alpha_path"]) for w in all_sel}
    max_jaccard = 0.0
    max_pair = None
    for i in range(len(all_sel)):
        for j in range(i + 1, len(all_sel)):
            a, b = all_sel[i]["pg_id"], all_sel[j]["pg_id"]
            sa, sb = shingles[a], shingles[b]
            inter = len(sa & sb)
            uni = len(sa | sb)
            jac = inter / max(uni, 1)
            if jac > max_jaccard:
                max_jaccard = jac
                max_pair = (a, b)
    assert max_jaccard < 0.01, f"Near-duplicate detected: {max_pair} Jaccard={max_jaccard}"

    summary_counts = {}
    for reg in ("literary", "expedition_nav", "technical_inst"):
        summary_counts[reg] = {
            "train_works": len(selected[reg]["train"]),
            "train_chars": sum(w["alpha_len"] for w in selected[reg]["train"]),
            "test_works": len(selected[reg]["test"]),
            "test_chars": sum(w["alpha_len"] for w in selected[reg]["test"]),
            "mean_dir_coord_tokens_per_100k": round(
                sum(w["dir_coord_tokens_per_100k"] for w in selected[reg]["train"] + selected[reg]["test"])
                / max(1, len(selected[reg]["train"]) + len(selected[reg]["test"])),
                2,
            ),
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cache_dir": str(CACHE_DIR),
        "duplicate_audit_16gram_jaccard": {
            "pairs_checked": len(all_sel) * (len(all_sel) - 1) // 2,
            "max_cross_work_jaccard": round(max_jaccard, 6),
            "max_pair_pg_ids": max_pair,
            "passed_lt_0.01": True,
        },
        "summary": summary_counts,
        "registers": selected,
        "failed_or_short": [r for r in results if (not r["ok"]) or r["alpha_len"] < min_len],
    }
    out_path = REG_DIR / "corpus_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}")
    print("Duplicate audit:", manifest["duplicate_audit_16gram_jaccard"])
    print("Summary:", json.dumps(summary_counts, indent=2))


if __name__ == "__main__":
    main()
