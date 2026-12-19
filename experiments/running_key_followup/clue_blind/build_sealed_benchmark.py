#!/usr/bin/env python3
"""Phase 1: Build Sealed Synthetic Benchmark from 8 Fresh Project Gutenberg Authors.

Downloads and caches 8 completely fresh Project Gutenberg books (disjoint from both
the 6 token_prior training books and the 4 open_alphabet evaluation books), records
full SHA-256 provenance in corpus_manifest.json, and writes strictly separated:
  - public_benchmark.json  (ONLY case_id, author_cluster, ct, bc_crib)
  - sealed_labels.json     (true_ca, true_mode, true_delta, family, ene_pt, full_pt, full_rk)
  - null_calibration.json  (16 independent synthetic null CTs for predeclared tau_null calibration)

Strictly <= 2 threads. NO actual K4 ciphertext is used.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import STD_ALPHABET
from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    N_K4,
)
from experiments.running_key_followup.keyed_tableau.run_keyed_tableau import (
    DICT_PATH,
    MODE_NAMES,
    canon_alphabet,
    encrypt_keyed_tableau,
)

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "corpus_cache"
MANIFEST_PATH = OUT_DIR / "corpus_manifest.json"
PUBLIC_PATH = OUT_DIR / "public_benchmark.json"
SEALED_PATH = OUT_DIR / "sealed_labels.json"
NULL_CAL_PATH = OUT_DIR / "null_calibration.json"

FRESH_BOOKS = [
    ("carroll_alice", 11, "Lewis Carroll", "Alice's Adventures in Wonderland", "fantasy"),
    ("shelley_frankenstein", 84, "Mary Shelley", "Frankenstein", "gothic"),
    ("stoker_dracula", 345, "Bram Stoker", "Dracula", "horror"),
    ("wilde_dorian", 174, "Oscar Wilde", "The Picture of Dorian Gray", "fiction"),
    ("dickens_twocities", 98, "Charles Dickens", "A Tale of Two Cities", "historical"),
    ("verne_80days", 103, "Jules Verne", "Around the World in Eighty Days", "adventure"),
    ("twain_huckfinn", 76, "Mark Twain", "Adventures of Huckleberry Finn", "americana"),
    ("conrad_darkness", 219, "Joseph Conrad", "Heart of Darkness", "novella"),
]


def strip_gutenberg_body(raw_text: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw_text, re.IGNORECASE)
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", raw_text, re.IGNORECASE)
    s = start_m.end() if start_m else 0
    e = end_m.start() if end_m else len(raw_text)
    body = raw_text[s:e]
    return re.sub(r"[^A-Za-z]+", "", body).upper()


def fetch_or_load_books() -> tuple[dict[str, str], list[dict[str, Any]]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    texts: dict[str, str] = {}
    manifest_books: list[dict[str, Any]] = []

    for book_id, pg_id, author, title, genre in FRESH_BOOKS:
        url = f"https://gutenberg.pglaf.org/cache/epub/{pg_id}/pg{pg_id}.txt"
        cache_file = CACHE_DIR / f"pg{pg_id}.txt"
        if not cache_file.exists():
            print(f"[Fetch] Downloading {book_id} (pg{pg_id}) from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "K4-Research-ClueBlind/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_bytes = resp.read()
            cache_file.write_bytes(raw_bytes)
        else:
            raw_bytes = cache_file.read_bytes()

        sha = hashlib.sha256(raw_bytes).hexdigest()
        clean = strip_gutenberg_body(raw_bytes.decode("utf-8", errors="replace"))
        assert len(clean) >= 80000, f"Book {book_id} too short after cleaning: {len(clean)}"
        texts[book_id] = clean
        manifest_books.append({
            "book_id": book_id,
            "pg_id": pg_id,
            "author": author,
            "title": title,
            "genre": genre,
            "url": url,
            "raw_bytes": len(raw_bytes),
            "raw_sha256": sha,
            "clean_alpha_len": len(clean),
        })
    return texts, manifest_books


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_near_edit_alphabet(base_ca: str, rng: random.Random, edits: int = 1) -> str:
    arr = list(base_ca)
    for _ in range(edits):
        i, j = rng.sample(range(26), 2)
        arr[i], arr[j] = arr[j], arr[i]
    return canon_alphabet("".join(arr))


def encrypt_periodic_vigenere(pt: str, period_key: str) -> str:
    out = []
    L = len(period_key)
    for i, ch in enumerate(pt):
        p = ord(ch) - 65
        k = ord(period_key[i % L]) - 65
        out.append(chr(((p + k) % 26) + 65))
    return "".join(out)


def main() -> None:
    texts, manifest_books = fetch_or_load_books()
    MANIFEST_PATH.write_text(json.dumps({"books": manifest_books}, indent=2), encoding="utf-8")

    all_words = [w.strip().upper() for w in DICT_PATH.read_text(encoding="utf-8").splitlines() if w.strip().isalpha()]
    rng = random.Random(0x434C5545424C494E)  # "CLUEBLIN"

    # Property-matched single keywords (length 6..10, at least 5 distinct letters)
    len6_10 = [w for w in all_words if 6 <= len(w) <= 10 and len(set(w)) >= 5]
    rng.shuffle(len6_10)

    # Disjoint pools so single keywords, two-word phrases, and alias/near-table never share stems
    single_kws = len6_10[:64]
    phrase_w1 = len6_10[100:140]
    phrase_w2 = len6_10[140:180]
    alias_base_kws = [w for w in len6_10[200:600] if len(set(w)) < len(w)][:32]  # guaranteed duplicate letters!
    near_base_kws = len6_10[600:640]

    book_ids = [b[0] for b in FRESH_BOOKS]
    public_cases: list[dict[str, Any]] = []
    sealed_cases: list[dict[str, Any]] = []

    kw_ptr = 0
    ph_ptr = 0
    al_ptr = 0
    nr_ptr = 0

    for a_idx, rk_book in enumerate(book_ids):
        pt_book = book_ids[(a_idx + 1) % len(book_ids)]
        rk_text = texts[rk_book]
        pt_text = texts[pt_book]

        # 10 cases per author cluster:
        #   0..3: unlisted_keyword (4)
        #   4..5: two_word_phrase (2)
        #   6:    alias_duplicate (1)
        #   7:    near_edit_d1 (1)
        #   8:    ctrl_null_shuffle (1)
        #   9:    ctrl_periodic (1)
        for j in range(10):
            case_idx = a_idx * 10 + j
            case_id = f"cb_{case_idx:03d}_{rk_book.split('_')[0]}"
            off_pt = 8000 + case_idx * 310
            off_rk = 12000 + case_idx * 310

            pt_chars = list(pt_text[off_pt : off_pt + N_K4])
            pt_chars[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_chars[BC_START : BC_START + 11] = list(BC_WORD)
            pt_str = "".join(pt_chars)
            rk_str = rk_text[off_rk : off_rk + N_K4]

            true_mode_idx = case_idx % 3
            true_delta = (case_idx * 7 + 3) % 26

            if j < 4:
                family = "unlisted_keyword"
                kw = single_kws[kw_ptr]
                kw_ptr += 1
                true_ca = canon_alphabet(make_keyed_alphabet(kw))
                ct_str = encrypt_keyed_tableau(pt_str, rk_str, true_ca, MODE_NAMES[true_mode_idx], true_delta)
                meta = {"keyword": kw, "in_family": True}
            elif j < 6:
                family = "two_word_phrase"
                w1, w2 = phrase_w1[ph_ptr], phrase_w2[ph_ptr]
                ph_ptr += 1
                kw = w1 + w2
                true_ca = canon_alphabet(make_keyed_alphabet(kw))
                ct_str = encrypt_keyed_tableau(pt_str, rk_str, true_ca, MODE_NAMES[true_mode_idx], true_delta)
                meta = {"keyword": f"{w1}_{w2}", "in_family": True}
            elif j == 6:
                family = "alias_duplicate"
                kw = alias_base_kws[al_ptr]
                al_ptr += 1
                true_ca = canon_alphabet(make_keyed_alphabet(kw))
                ct_str = encrypt_keyed_tableau(pt_str, rk_str, true_ca, MODE_NAMES[true_mode_idx], true_delta)
                meta = {"keyword": kw, "in_family": True}
            elif j == 7:
                family = "near_edit_d1"
                kw = near_base_kws[nr_ptr]
                nr_ptr += 1
                base_ca = canon_alphabet(make_keyed_alphabet(kw))
                true_ca = make_near_edit_alphabet(base_ca, rng, edits=1)
                ct_str = encrypt_keyed_tableau(pt_str, rk_str, true_ca, MODE_NAMES[true_mode_idx], true_delta)
                meta = {"keyword": kw, "base_ca": base_ca, "in_family": True}
            elif j == 8:
                family = "ctrl_null_shuffle"
                kw = single_kws[kw_ptr % len(single_kws)]
                tmp_ca = canon_alphabet(make_keyed_alphabet(kw))
                raw_ct = list(encrypt_keyed_tableau(pt_str, rk_str, tmp_ca, MODE_NAMES[true_mode_idx], true_delta))
                rng.shuffle(raw_ct)
                ct_str = "".join(raw_ct)
                true_ca = ""
                true_mode_idx = -1
                true_delta = -1
                meta = {"in_family": False}
            else:
                family = "ctrl_periodic"
                period_len = 5 + (a_idx % 5)  # 5..9
                pkey = "".join(rng.choice(STD_ALPHABET) for _ in range(period_len))
                ct_str = encrypt_periodic_vigenere(pt_str, pkey)
                true_ca = ""
                true_mode_idx = -1
                true_delta = -1
                meta = {"period_key": pkey, "period_len": period_len, "in_family": False}

            public_cases.append({
                "case_id": case_id,
                "case_idx": case_idx,
                "author_cluster": rk_book,
                "pt_source_cluster": pt_book,
                "ct": ct_str,
                "bc_crib": {str(BC_START + i): BC_WORD[i] for i in range(11)},
            })
            sealed_cases.append({
                "case_id": case_id,
                "case_idx": case_idx,
                "author_cluster": rk_book,
                "pt_source_cluster": pt_book,
                "family": family,
                "in_family": meta["in_family"],
                "true_ca": true_ca,
                "true_mode": true_mode_idx,
                "true_delta": true_delta,
                "ene_pt": ENE_WORD,
                "full_pt": pt_str,
                "full_rk": rk_str,
                "meta": meta,
            })

    # Separate 16-case synthetic null calibration set (2 per author cluster, disjoint offsets)
    null_cal_cases: list[dict[str, Any]] = []
    for a_idx, rk_book in enumerate(book_ids):
        pt_book = book_ids[(a_idx + 2) % len(book_ids)]
        for j in range(2):
            off = 55000 + (a_idx * 2 + j) * 250
            pt_c = list(texts[pt_book][off : off + N_K4])
            pt_c[BC_START : BC_START + 11] = list(BC_WORD)
            rk_s = texts[rk_book][off : off + N_K4]
            raw_ct = list(encrypt_keyed_tableau("".join(pt_c), rk_s, STD_ALPHABET, "vigenere", 0))
            rng.shuffle(raw_ct)
            null_cal_cases.append({
                "cal_id": f"nullcal_{a_idx * 2 + j:02d}",
                "author_cluster": rk_book,
                "ct": "".join(raw_ct),
            })

    PUBLIC_PATH.write_text(json.dumps({"n_cases": len(public_cases), "cases": public_cases}, indent=2), encoding="utf-8")
    SEALED_PATH.write_text(json.dumps({"n_cases": len(sealed_cases), "cases": sealed_cases}, indent=2), encoding="utf-8")
    NULL_CAL_PATH.write_text(json.dumps({"n_cases": len(null_cal_cases), "cases": null_cal_cases}, indent=2), encoding="utf-8")

    print(f"[Phase 1] Built {len(public_cases)} benchmark cases (64 in-family + 16 controls) + 16 null calibration cases.")
    print(f"  public_benchmark.json sha256 : {sha256_file(PUBLIC_PATH)}")
    print(f"  sealed_labels.json    sha256 : {sha256_file(SEALED_PATH)}")
    print(f"  null_calibration.json sha256 : {sha256_file(NULL_CAL_PATH)}")


if __name__ == "__main__":
    main()
