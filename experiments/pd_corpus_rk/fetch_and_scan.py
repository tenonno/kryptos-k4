#!/usr/bin/env python3
"""Fetch a large public-domain corpus (Project Gutenberg) into %TEMP% and run
the Rust ultra-fast posting-list K4 Running Key mega-scanner.

All downloaded/cleaned texts and compiled binaries are stored strictly inside
--cache-dir (default: %TEMP%/pd_corpus_rk_cache), NEVER inside the git repo.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.carter_rk_routes.routes import (
    ALPHABETS,
    MODES,
    build_route_catalog,
    decrypt_direct,
    encrypt_direct,
)
from k4.data import K4_CIPHERTEXT

# (pg_id, category, tier1_route_scan, lang_hint, label)
CATALOG: list[tuple[int, str, bool, str, str]] = [
    # 1. Crypto / Mystery / Detective Classics (tier1=True)
    (2147, "crypto_mystery", True, "en", "Poe - Works Vol. 1 (incl. The Gold-Bug)"),
    (2148, "crypto_mystery", True, "en", "Poe - Works Vol. 2"),
    (2149, "crypto_mystery", True, "en", "Poe - Works Vol. 3"),
    (2150, "crypto_mystery", True, "en", "Poe - Works Vol. 4"),
    (2151, "crypto_mystery", True, "en", "Poe - Works Vol. 5"),
    (108, "crypto_mystery", True, "en", "Doyle - The Return of Sherlock Holmes (Dancing Men)"),
    (1661, "crypto_mystery", True, "en", "Doyle - The Adventures of Sherlock Holmes"),
    (244, "crypto_mystery", True, "en", "Doyle - A Study in Scarlet"),
    (2852, "crypto_mystery", True, "en", "Doyle - The Hound of the Baskervilles"),
    (2097, "crypto_mystery", True, "en", "Doyle - The Sign of the Four"),
    (834, "crypto_mystery", True, "en", "Doyle - The Memoirs of Sherlock Holmes"),
    (3289, "crypto_mystery", True, "en", "Doyle - The Valley of Fear"),
    (18857, "crypto_mystery", True, "en", "Verne - A Journey to the Centre of the Earth"),
    (3091, "crypto_mystery", True, "en", "Verne - Eight Hundred Leagues on the Amazon"),
    (164, "crypto_mystery", True, "en", "Verne - Twenty Thousand Leagues under the Sea"),
    (1268, "crypto_mystery", True, "en", "Verne - The Mysterious Island"),
    (103, "crypto_mystery", True, "en", "Verne - Around the World in Eighty Days"),
    (59607, "crypto_mystery", True, "en", "Parker Hitt - Manual for the Solution of Military Ciphers"),
    (204, "crypto_mystery", True, "en", "Chesterton - The Innocence of Father Brown"),
    (223, "crypto_mystery", True, "en", "Chesterton - The Wisdom of Father Brown"),
    (1695, "crypto_mystery", True, "en", "Chesterton - The Man Who Was Thursday"),
    (155, "crypto_mystery", True, "en", "Wilkie Collins - The Moonstone"),
    (583, "crypto_mystery", True, "en", "Wilkie Collins - The Woman in White"),
    (863, "crypto_mystery", True, "en", "Agatha Christie - The Mysterious Affair at Styles"),
    (1155, "crypto_mystery", True, "en", "Agatha Christie - The Secret Adversary"),

    # 2. Ancient Egypt / Archaeology / Adventure (tier1=True)
    (7145, "egypt_archaeology", True, "en", "Budge - The Egyptian Book of the Dead / Egypt"),
    (15932, "egypt_archaeology", True, "en", "Budge - Egyptian Magic"),
    (59783, "egypt_archaeology", True, "en", "G. Elliot Smith - Tutankhamen and the Discovery of His Tomb"),
    (17325, "egypt_archaeology", True, "en", "Amelia B. Edwards - A Thousand Miles up the Nile"),
    (14400, "egypt_archaeology", True, "en", "Maspero - History of Egypt Vol. 1"),
    (17321, "egypt_archaeology", True, "en", "Maspero - History of Egypt Vol. 2"),
    (2707, "egypt_archaeology", True, "en", "Herodotus - The History of Herodotus Vol. 1"),
    (2456, "egypt_archaeology", True, "en", "Herodotus - The History of Herodotus Vol. 2"),
    (19474, "egypt_archaeology", True, "en", "Flinders Petrie - Ten Years Digging in Egypt"),
    (32620, "egypt_archaeology", True, "en", "Flinders Petrie - The Religion of Ancient Egypt"),
    (16653, "egypt_archaeology", True, "en", "Budge - The Literature of the Ancient Egyptians"),
    (14969, "egypt_archaeology", True, "en", "Budge - Egyptian Ideas of the Future Life"),
    (11049, "egypt_archaeology", True, "en", "Budge - Legends of the Gods"),
    (17104, "egypt_archaeology", True, "en", "Breasted - Ancient Times / Egypt"),
    (2166, "egypt_archaeology", True, "en", "H. Rider Haggard - King Solomon's Mines"),
    (3155, "egypt_archaeology", True, "en", "H. Rider Haggard - She"),

    # 3. German Classics / Berlin-related (umlaut AE/OE/UE/SS for de)
    (2229, "german_berlin", False, "de", "Goethe - Faust Erster Teil (DE)"),
    (2230, "german_berlin", False, "de", "Goethe - Faust Zweiter Teil (DE)"),
    (22367, "german_berlin", False, "de", "Kafka - Die Verwandlung (DE)"),
    (7849, "german_berlin", False, "en", "Kafka - The Trial (EN)"),
    (7205, "german_berlin", False, "de", "Nietzsche - Also sprach Zarathustra (DE)"),
    (1998, "german_berlin", False, "en", "Nietzsche - Thus Spake Zarathustra (EN)"),
    (4363, "german_berlin", False, "en", "Nietzsche - Beyond Good and Evil (EN)"),
    (2591, "german_berlin", False, "en", "Brothers Grimm - Grimms' Fairy Tales (EN)"),
    (6527, "german_berlin", False, "de", "Schiller - Die Raeuber (DE)"),
    (6343, "german_berlin", False, "de", "Kant - Kritik der reinen Vernunft (DE)"),
    (4280, "german_berlin", False, "en", "Kant - The Critique of Pure Reason (EN)"),
    (1946, "german_berlin", True, "en", "Clausewitz - On War (EN)"),
    (2407, "german_berlin", False, "de", "Goethe - Die Leiden des jungen Werther (DE)"),
    (23532, "german_berlin", False, "de", "Theodor Fontane - Effi Briest (DE)"),

    # 4. Espionage / Military / Geopolitics (tier1=True)
    (132, "spy_military", True, "en", "Sun Tzu - The Art of War"),
    (1232, "spy_military", True, "en", "Machiavelli - The Prince"),
    (2226, "spy_military", True, "en", "Rudyard Kipling - Kim"),
    (974, "spy_military", True, "en", "Joseph Conrad - The Secret Agent"),
    (219, "spy_military", True, "en", "Joseph Conrad - Heart of Darkness"),
    (558, "spy_military", True, "en", "John Buchan - The Thirty-Nine Steps"),
    (560, "spy_military", True, "en", "John Buchan - Greenmantle"),
    (2360, "spy_military", True, "en", "Erskine Childers - The Riddle of the Sands"),
    (222, "spy_military", True, "en", "W. Somerset Maugham - The Moon and Sixpence"),
    (36, "spy_military", True, "en", "H. G. Wells - The War of the Worlds"),
    (5230, "spy_military", True, "en", "H. G. Wells - The Invisible Man"),
    (120, "spy_military", True, "en", "R. L. Stevenson - Treasure Island"),

    # 5. US Founding / Bible / Shakespeare / Famous Classics
    (1, "founding_classics", True, "en", "US Declaration of Independence"),
    (5, "founding_classics", True, "en", "US Constitution"),
    (2, "founding_classics", True, "en", "US Bill of Rights"),
    (1404, "founding_classics", True, "en", "The Federalist Papers"),
    (11, "founding_classics", True, "en", "Lewis Carroll - Alice's Adventures in Wonderland"),
    (12, "founding_classics", True, "en", "Lewis Carroll - Through the Looking-Glass"),
    (10, "founding_classics", False, "en", "The King James Bible"),
    (100, "founding_classics", False, "en", "Shakespeare - Complete Works"),
    (2701, "founding_classics", False, "en", "Herman Melville - Moby-Dick"),
    (35, "founding_classics", False, "en", "H. G. Wells - The Time Machine"),
    (26, "founding_classics", False, "en", "John Milton - Paradise Lost"),
    (8800, "founding_classics", False, "en", "Dante - The Divine Comedy"),
    (6130, "founding_classics", False, "en", "Homer - The Iliad"),
    (1727, "founding_classics", False, "en", "Homer - The Odyssey"),
    (1497, "founding_classics", False, "en", "Plato - The Republic"),
    (1228, "founding_classics", False, "en", "Charles Darwin - On the Origin of Species"),
    (205, "founding_classics", False, "en", "Henry David Thoreau - Walden"),
    (1322, "founding_classics", False, "en", "Walt Whitman - Leaves of Grass"),
    (16643, "founding_classics", False, "en", "Ralph Waldo Emerson - Essays"),
    (84, "founding_classics", False, "en", "Mary Shelley - Frankenstein"),
    (345, "founding_classics", False, "en", "Bram Stoker - Dracula"),
    (1342, "founding_classics", False, "en", "Jane Austen - Pride and Prejudice"),
    (2600, "founding_classics", False, "en", "Leo Tolstoy - War and Peace"),
    (2554, "founding_classics", False, "en", "Fyodor Dostoevsky - Crime and Punishment"),
    (996, "founding_classics", False, "en", "Cervantes - Don Quixote"),
    (4300, "founding_classics", False, "en", "James Joyce - Ulysses"),
    (174, "founding_classics", False, "en", "Oscar Wilde - The Picture of Dorian Gray"),
    (43, "founding_classics", False, "en", "R. L. Stevenson - Dr. Jekyll and Mr. Hyde"),
    (74, "founding_classics", False, "en", "Mark Twain - The Adventures of Tom Sawyer"),
    (76, "founding_classics", False, "en", "Mark Twain - Adventures of Huckleberry Finn"),
    (1184, "founding_classics", False, "en", "Alexandre Dumas - The Count of Monte Cristo"),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_to_alpha(text: str, is_german: bool = False) -> str:
    """Normalize text to ASCII A-Z. Applies German umlaut/eszett expansion for German texts."""
    if is_german:
        text = (
            text.replace("ä", "ae")
            .replace("Ä", "AE")
            .replace("ö", "oe")
            .replace("Ö", "OE")
            .replace("ü", "ue")
            .replace("Ü", "UE")
            .replace("ß", "ss")
            .replace("ẞ", "SS")
        )
    text = (
        text.replace("\u00e6", "ae")
        .replace("\u00c6", "AE")
        .replace("\u0153", "oe")
        .replace("\u0152", "OE")
        .replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
    )
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed.upper() if "A" <= ch <= "Z")


def parse_pg_header(raw: str) -> tuple[str, str, str]:
    """Extract Title, Author, Language from the first 4000 chars of a PG text."""
    head = raw[:4000]
    m_title = re.search(r"^Title:\s*(.+)$", head, re.MULTILINE)
    m_author = re.search(r"^Author:\s*(.+)$", head, re.MULTILINE)
    m_lang = re.search(r"^Language:\s*(.+)$", head, re.MULTILINE)
    title = m_title.group(1).strip() if m_title else ""
    author = m_author.group(1).strip() if m_author else ""
    lang = m_lang.group(1).strip() if m_lang else ""
    return title, author, lang


def strip_pg_boilerplate(raw: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.IGNORECASE)
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.IGNORECASE)
    s = start_m.end() if start_m else 0
    e = end_m.start() if end_m else len(raw)
    if e <= s:
        return raw
    return raw[s:e]


def fetch_one_book(
    entry: tuple[int, str, bool, str, str],
    raw_dir: Path,
    clean_dir: Path,
    skip_download: bool = False,
) -> dict:
    pg_id, category, tier1, lang_hint, label = entry
    raw_path = raw_dir / f"pg{pg_id}.txt"
    urls = [
        f"https://www.gutenberg.org/cache/epub/{pg_id}/pg{pg_id}.txt",
        f"https://www.gutenberg.org/files/{pg_id}/{pg_id}-0.txt",
        f"https://www.gutenberg.org/files/{pg_id}/{pg_id}.txt",
    ]
    used_url = urls[0]
    if not raw_path.exists():
        if skip_download:
            return {"pg_id": pg_id, "label": label, "ok": False, "error": "not cached (--skip-download)"}
        last_err = ""
        fetched = False
        for url in urls:
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "K4-PD-Corpus-Research/1.0 (+public-domain-cryptanalysis)"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                if len(data) < 500:
                    last_err = f"too small ({len(data)} bytes) from {url}"
                    continue
                raw_path.write_bytes(data)
                used_url = url
                fetched = True
                break
            except Exception as exc:
                last_err = f"{url}: {exc}"
        if not fetched:
            return {"pg_id": pg_id, "label": label, "ok": False, "error": last_err}

    raw_bytes = raw_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    pg_title, pg_author, pg_lang = parse_pg_header(raw_text)
    is_german = (lang_hint == "de") or ("german" in pg_lang.lower())
    lang_final = "de" if is_german else "en"

    body = strip_pg_boilerplate(raw_text)
    alpha = normalize_to_alpha(body, is_german=is_german)
    if len(alpha) < 500:
        return {"pg_id": pg_id, "label": label, "ok": False, "error": f"cleaned alpha too short ({len(alpha)})"}

    alpha_path = clean_dir / f"pg{pg_id}.alpha"
    alpha_bytes = alpha.encode("ascii")
    alpha_path.write_bytes(alpha_bytes)

    return {
        "ok": True,
        "pg_id": pg_id,
        "category": category,
        "tier1": tier1,
        "lang": lang_final,
        "label": label,
        "pg_title": pg_title or label,
        "pg_author": pg_author,
        "pg_lang": pg_lang or lang_final,
        "url": used_url,
        "raw_bytes": len(raw_bytes),
        "cleaned_chars": len(alpha),
        "cleaned_sha256": sha256_bytes(alpha_bytes),
        "alpha_path": str(alpha_path),
    }


def build_synthetic_cases(
    books: list[dict],
    route_maps: list[dict],
) -> list[dict]:
    """Generate 6 independent synthetic K4 positives embedded in real downloaded books:
      - 2 direct (STD/vigenere/fwd in Poe or book 0, KRYPTOS/beaufort/rev in Bible or largest book)
      - 2 route-combined (1 ragged_4_31x3 + 1 k3_restricted in tier1 books)
      - 2 fuzzy/indel-shifted (delta = -2 insertion, delta = +2 deletion in real books)
    """
    rng = random.Random(20261207)
    base_pt = list("X" * 97)
    for i in range(97):
        base_pt[i] = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    base_pt[21:34] = list("EASTNORTHEAST")
    base_pt[63:74] = list("BERLINCLOCK")
    pt_str = "".join(base_pt)

    # Pick books for embedding
    tier1_books = [b for b in books if b["tier1"] and b["cleaned_chars"] >= 50000]
    large_books = sorted(books, key=lambda b: b["cleaned_chars"], reverse=True)
    b_poe = next((b for b in books if b["pg_id"] == 2147), tier1_books[0])
    b_bible = next((b for b in books if b["pg_id"] == 10), large_books[0])
    b_t1_a = tier1_books[0]
    b_t1_b = tier1_books[min(1, len(tier1_books) - 1)]

    variant_list = [
        ("STD", "vigenere"),
        ("STD", "beaufort"),
        ("STD", "variant"),
        ("KRYPTOS", "vigenere"),
        ("KRYPTOS", "beaufort"),
        ("KRYPTOS", "variant"),
    ]

    def load_alpha(b: dict) -> str:
        return Path(b["alpha_path"]).read_text(encoding="ascii")

    cases: list[dict] = []

    # 1. Direct fwd: STD/vigenere on Poe
    text0 = load_alpha(b_poe)
    s0 = min(12345, len(text0) - 200)
    m0 = route_maps[0]  # identity fwd
    v0 = 0  # STD/vigenere
    ct0 = encrypt_direct(pt_str, text0[s0 : s0 + 97], m0["c_pos"], m0["order"], m0["key_orient"], ALPHABETS["STD"], "vigenere")
    assert decrypt_direct(ct0, text0[s0 : s0 + 97], m0["c_pos"], m0["order"], m0["key_orient"], ALPHABETS["STD"], "vigenere") == pt_str
    cases.append({
        "case_id": 0, "kind": "direct", "book_id": b_poe["book_id"], "pg_id": b_poe["pg_id"],
        "expected_map_id": m0["id"], "expected_variant_idx": v0, "expected_start": s0, "expected_delta": 0, "ct": ct0,
        "desc": f"direct STD/vigenere/fwd in PG#{b_poe['pg_id']}@{s0}",
    })

    # 2. Direct rev: KRYPTOS/beaufort on Bible
    text1 = load_alpha(b_bible)
    s1 = min(234567, len(text1) - 200)
    m1 = route_maps[1]  # identity rev
    v1 = 4  # KRYPTOS/beaufort
    ct1 = encrypt_direct(pt_str, text1[s1 : s1 + 97], m1["c_pos"], m1["order"], m1["key_orient"], ALPHABETS["KRYPTOS"], "beaufort")
    assert decrypt_direct(ct1, text1[s1 : s1 + 97], m1["c_pos"], m1["order"], m1["key_orient"], ALPHABETS["KRYPTOS"], "beaufort") == pt_str
    cases.append({
        "case_id": 1, "kind": "direct", "book_id": b_bible["book_id"], "pg_id": b_bible["pg_id"],
        "expected_map_id": m1["id"], "expected_variant_idx": v1, "expected_start": s1, "expected_delta": 0, "ct": ct1,
        "desc": f"direct KRYPTOS/beaufort/rev in PG#{b_bible['pg_id']}@{s1}",
    })

    # 3. Route-combined: ragged_4_31x3/col_snake_lr/fwd|trans_then_rk|fwd
    m2 = next(m for m in route_maps if m["label"] == "ragged_4_31x3/col_snake_lr/fwd|trans_then_rk|fwd")
    v2 = 3  # KRYPTOS/vigenere
    text2 = load_alpha(b_t1_a)
    s2 = min(31415, len(text2) - 200)
    ct2 = encrypt_direct(pt_str, text2[s2 : s2 + 97], m2["c_pos"], m2["order"], m2["key_orient"], ALPHABETS["KRYPTOS"], "vigenere")
    assert decrypt_direct(ct2, text2[s2 : s2 + 97], m2["c_pos"], m2["order"], m2["key_orient"], ALPHABETS["KRYPTOS"], "vigenere") == pt_str
    cases.append({
        "case_id": 2, "kind": "route", "book_id": b_t1_a["book_id"], "pg_id": b_t1_a["pg_id"],
        "expected_map_id": m2["id"], "expected_variant_idx": v2, "expected_start": s2, "expected_delta": 0, "ct": ct2,
        "desc": f"route {m2['label']} KRYPTOS/vigenere in PG#{b_t1_a['pg_id']}@{s2}",
    })

    # 4. Route-combined: k3_plain_window/last97/inv|rk_then_trans|rev
    m3 = next(m for m in route_maps if m["label"] == "k3_plain_window/last97/inv|rk_then_trans|rev")
    v3 = 2  # STD/variant
    text3 = load_alpha(b_t1_b)
    s3 = min(42424, len(text3) - 200)
    ct3 = encrypt_direct(pt_str, text3[s3 : s3 + 97], m3["c_pos"], m3["order"], m3["key_orient"], ALPHABETS["STD"], "variant")
    assert decrypt_direct(ct3, text3[s3 : s3 + 97], m3["c_pos"], m3["order"], m3["key_orient"], ALPHABETS["STD"], "variant") == pt_str
    cases.append({
        "case_id": 3, "kind": "route", "book_id": b_t1_b["book_id"], "pg_id": b_t1_b["pg_id"],
        "expected_map_id": m3["id"], "expected_variant_idx": v3, "expected_start": s3, "expected_delta": 0, "ct": ct3,
        "desc": f"route {m3['label']} STD/variant in PG#{b_t1_b['pg_id']}@{s3}",
    })

    # 5. Fuzzy indel (fwd, +2 chars inserted in book between ENE and BC -> delta = -2 when anchored on BC)
    s4 = min(20000, len(text0) - 200)
    # Construct key where ENE (21..34) comes from text0[s4+21..s4+34] and BC (63..74) comes from text0[s4+65..s4+76]
    key_indel_fwd = text0[s4 : s4 + 45] + text0[s4 + 47 : s4 + 99]
    assert len(key_indel_fwd) == 97
    assert key_indel_fwd[21:34] == text0[s4 + 21 : s4 + 34]
    assert key_indel_fwd[63:74] == text0[s4 + 65 : s4 + 76]
    v4 = 5  # KRYPTOS/variant
    ct4 = encrypt_direct(pt_str, key_indel_fwd, m0["c_pos"], m0["order"], m0["key_orient"], ALPHABETS["KRYPTOS"], "variant")
    # Scanner anchors on BC at s_bc = s4 + 2 (since s_bc + 63 = s4 + 65), and finds ENE at s_bc + 21 + (-2) = s4 + 21
    cases.append({
        "case_id": 4, "kind": "fuzzy", "book_id": b_poe["book_id"], "pg_id": b_poe["pg_id"],
        "expected_map_id": 0, "expected_variant_idx": v4, "expected_start": s4 + 2, "expected_delta": -2, "ct": ct4,
        "desc": f"fuzzy fwd indel(delta=-2) KRYPTOS/variant in PG#{b_poe['pg_id']}@{s4+2}",
    })

    # 6. Fuzzy indel (fwd, -3 chars deleted in book between ENE and BC -> delta = +3 when anchored on BC)
    s5 = min(150000, len(text1) - 200)
    # ENE (21..34) from text1[s5+21..s5+34], BC (63..74) from text1[s5+60..s5+71]
    key_indel_del = text1[s5 : s5 + 45] + "AAA" + text1[s5 + 45 : s5 + 94]
    assert len(key_indel_del) == 97
    assert key_indel_del[21:34] == text1[s5 + 21 : s5 + 34]
    assert key_indel_del[63:74] == text1[s5 + 60 : s5 + 71]
    v5 = 1  # STD/beaufort
    ct5 = encrypt_direct(pt_str, key_indel_del, m0["c_pos"], m0["order"], m0["key_orient"], ALPHABETS["STD"], "beaufort")
    # Scanner anchors on BC at s_bc = s5 - 3 (since s_bc + 63 = s5 + 60), and finds ENE at s_bc + 21 + (+3) = s5 + 21
    cases.append({
        "case_id": 5, "kind": "fuzzy", "book_id": b_bible["book_id"], "pg_id": b_bible["pg_id"],
        "expected_map_id": 0, "expected_variant_idx": v5, "expected_start": s5 - 3, "expected_delta": 3, "ct": ct5,
        "desc": f"fuzzy fwd indel(delta=+3) STD/beaufort in PG#{b_bible['pg_id']}@{s5-3}",
    })

    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "pd_corpus_rk_cache",
    )
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shuffles", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP fetch workers")
    args = ap.parse_args()

    exp_dir = Path(__file__).resolve().parent
    raw_dir = args.cache_dir / "raw"
    clean_dir = args.cache_dir / "clean"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    print(f"[corpus] Cache dir: {args.cache_dir}")
    print(f"[corpus] Fetching/cleaning {len(CATALOG)} public-domain Project Gutenberg texts...")
    t0 = time.time()
    results_fetch: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(fetch_one_book, entry, raw_dir, clean_dir, args.skip_download)
            for entry in CATALOG
        ]
        for fut in concurrent.futures.as_completed(futs):
            results_fetch.append(fut.result())

    # Preserve catalog order
    order_map = {entry[0]: idx for idx, entry in enumerate(CATALOG)}
    results_fetch.sort(key=lambda r: order_map[r["pg_id"]])

    books: list[dict] = []
    failed: list[dict] = []
    for r in results_fetch:
        if r.get("ok"):
            r["book_id"] = len(books)
            books.append(r)
        else:
            failed.append(r)

    total_chars = sum(b["cleaned_chars"] for b in books)
    tier1_books = [b for b in books if b["tier1"]]
    tier1_chars = sum(b["cleaned_chars"] for b in tier1_books)
    fetch_sec = time.time() - t0
    print(
        f"[corpus] Done in {fetch_sec:.1f}s: {len(books)}/{len(CATALOG)} succeeded "
        f"({total_chars:,} total chars; Tier-1 route subset: {len(tier1_books)} books, {tier1_chars:,} chars; "
        f"failed: {len(failed)})"
    )
    if failed:
        for f in failed:
            print(f"  [skip] PG #{f['pg_id']} ({f['label']}): {f['error']}")

    assert len(books) >= 50, f"Expected at least 50 books, only got {len(books)}"

    # Write books.tsv
    books_tsv = args.cache_dir / "books.tsv"
    lines = ["# book_id\tpg_id\tcategory\ttier1\tlang\tchars\talpha_path\ttitle"]
    for b in books:
        safe_title = b["pg_title"].replace("\t", " ").replace("\n", " ").replace("\r", " ")
        lines.append(
            f"{b['book_id']}\t{b['pg_id']}\t{b['category']}\t{1 if b['tier1'] else 0}\t"
            f"{b['lang']}\t{b['cleaned_chars']}\t{b['alpha_path']}\t{safe_title}"
        )
    books_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build 92 unique route maps (552 models)
    route_cat = build_route_catalog()
    route_maps = route_cat["unique_maps"]
    route_tsv = args.cache_dir / "route_maps.tsv"
    rlines = ["# id\tfamily\tlabel\tc_pos\tk_pos"]
    for m in route_maps:
        c_str = ",".join(str(x) for x in m["c_pos"])
        k_str = ",".join(str(x) for x in m["k_pos"])
        rlines.append(f"{m['id']}\t{m['family']}\t{m['label']}\t{c_str}\t{k_str}")
    route_tsv.write_text("\n".join(rlines) + "\n", encoding="utf-8")

    # Build synthetic positive cases
    synth_cases = build_synthetic_cases(books, route_maps)
    synth_tsv = args.cache_dir / "synthetic_cases.tsv"
    slines = ["# case_id\tkind\tbook_id\texpected_map_id\texpected_variant_idx\texpected_start\texpected_delta\tct"]
    for sc in synth_cases:
        slines.append(
            f"{sc['case_id']}\t{sc['kind']}\t{sc['book_id']}\t{sc['expected_map_id']}\t"
            f"{sc['expected_variant_idx']}\t{sc['expected_start']}\t{sc['expected_delta']}\t{sc['ct']}"
        )
    synth_tsv.write_text("\n".join(slines) + "\n", encoding="utf-8")

    # Compile Rust mega-scanner into cache_dir (NOT in git repo)
    rs_src = exp_dir / "rk_mega_scan.rs"
    exe_name = "rk_mega_scan.exe" if os.name == "nt" else "rk_mega_scan"
    bin_path = args.cache_dir / exe_name
    print(f"[build] Compiling {rs_src.name} -> {bin_path} ...")
    t_comp = time.time()
    subprocess.run(
        ["rustc", "--edition=2021", "-O", "-C", "target-cpu=native", str(rs_src), "-o", str(bin_path)],
        check=True,
    )
    print(f"[build] Compiled in {time.time() - t_comp:.1f}s")

    # Run Rust scanner
    rust_out_json = args.cache_dir / "rust_scan_out.json"
    cmd = [
        str(bin_path),
        str(books_tsv),
        str(route_tsv),
        str(synth_tsv),
        str(args.shuffles),
        str(rust_out_json),
        "--threads",
        str(min(max(args.threads, 1), 4)),
    ]
    print(f"[scan] Running Rust scanner (threads={min(max(args.threads, 1), 4)}, shuffles={args.shuffles})...")
    subprocess.run(cmd, check=True)

    rust_data = json.loads(rust_out_json.read_text(encoding="utf-8"))

    # Enrich top direct & fuzzy hits with plaintext/key excerpts and independent Python verification!
    book_by_id = {b["book_id"]: b for b in books}
    variant_meta = [
        ("STD", "vigenere"),
        ("STD", "beaufort"),
        ("STD", "variant"),
        ("KRYPTOS", "vigenere"),
        ("KRYPTOS", "beaufort"),
        ("KRYPTOS", "variant"),
    ]
    alpha_cache: dict[int, str] = {}

    def get_book_alpha(bid: int) -> str:
        if bid not in alpha_cache:
            alpha_cache[bid] = Path(book_by_id[bid]["alpha_path"]).read_text(encoding="ascii")
        return alpha_cache[bid]

    for hit in rust_data.get("direct_top_hits", []):
        b = book_by_id[hit["book_id"]]
        txt = get_book_alpha(hit["book_id"])
        s = hit["start"]
        key_win = txt[s : s + 97]
        m = route_maps[hit["map_id"]]
        aname, mode = variant_meta[hit["variant_idx"]]
        pt = decrypt_direct(K4_CIPHERTEXT, key_win, m["c_pos"], m["order"], m["key_orient"], ALPHABETS[aname], mode)
        bc_check = sum(1 for a, c in zip(pt[63:74], "BERLINCLOCK") if a == c)
        ene_check = sum(1 for a, c in zip(pt[21:34], "EASTNORTHEAST") if a == c)
        assert bc_check == hit["bc_score"] and ene_check == hit["ene_score"], (
            f"Python verification mismatch on direct hit: {hit} vs ({bc_check}, {ene_check})"
        )
        hit["pg_id"] = b["pg_id"]
        hit["title"] = b["pg_title"]
        hit["category"] = b["category"]
        hit["mode_label"] = f"{aname}/{mode}/{m['key_orient']}"
        hit["key_window_97"] = key_win
        hit["pt_97"] = pt
        hit["pt_bc_slice"] = pt[63:74]
        hit["pt_ene_slice"] = pt[21:34]
        hit["verified_by_python"] = True

    for hit in rust_data.get("fuzzy_top_hits", []):
        b = book_by_id[hit["book_id"]]
        txt = get_book_alpha(hit["book_id"])
        s = hit["start"]
        delta = hit["delta"]
        m = route_maps[hit["map_id"]]
        aname, mode = variant_meta[hit["variant_idx"]]
        key_win = txt[s : s + 97]
        pt = decrypt_direct(K4_CIPHERTEXT, key_win, m["c_pos"], m["order"], m["key_orient"], ALPHABETS[aname], mode)
        bc_check = sum(1 for a, c in zip(pt[63:74], "BERLINCLOCK") if a == c)
        assert bc_check == hit["bc_score"], f"Fuzzy BC mismatch: {hit} vs {bc_check}"
        hit["pg_id"] = b["pg_id"]
        hit["title"] = b["pg_title"]
        hit["category"] = b["category"]
        hit["mode_label"] = f"{aname}/{mode}/{m['key_orient']}"
        hit["pt_bc_slice"] = pt[63:74]
        # Extract shifted ENE slice
        if m["key_orient"] == "fwd":
            ene_key = txt[s + 21 + delta : s + 34 + delta]
        else:
            ene_key = txt[s + 63 + delta : s + 76 + delta][::-1]
        # Decrypt ENE with shifted key
        from experiments.carter_rk_routes.routes import _dec_sub
        pt_ene_shifted = _dec_sub(K4_CIPHERTEXT[21:34], ene_key, ALPHABETS[aname], mode)
        ene_check = sum(1 for a, c in zip(pt_ene_shifted, "EASTNORTHEAST") if a == c)
        assert ene_check == hit["ene_score"], f"Fuzzy ENE mismatch: {hit} vs {ene_check}"
        hit["pt_ene_shifted"] = pt_ene_shifted
        hit["verified_by_python"] = True

    for hit in rust_data.get("route_exact_11_hits", []):
        b = book_by_id[hit["book_id"]]
        hit["pg_id"] = b["pg_id"]
        hit["title"] = b["pg_title"]
        hit["category"] = b["category"]

    # Build per-category summary
    cat_summary: dict[str, dict] = {}
    for b in books:
        c = b["category"]
        if c not in cat_summary:
            cat_summary[c] = {"books": 0, "chars": 0, "tier1_books": 0, "tier1_chars": 0}
        cat_summary[c]["books"] += 1
        cat_summary[c]["chars"] += b["cleaned_chars"]
        if b["tier1"]:
            cat_summary[c]["tier1_books"] += 1
            cat_summary[c]["tier1_chars"] += b["cleaned_chars"]

    # Strip local filesystem alpha_path from results.json (keep clean metadata only)
    books_clean_meta = [
        {
            "book_id": b["book_id"],
            "pg_id": b["pg_id"],
            "category": b["category"],
            "tier1": b["tier1"],
            "lang": b["lang"],
            "pg_title": b["pg_title"],
            "pg_author": b["pg_author"],
            "url": b["url"],
            "cleaned_chars": b["cleaned_chars"],
            "cleaned_sha256": b["cleaned_sha256"],
        }
        for b in books
    ]

    final_results = {
        "experiment": "pd_corpus_rk",
        "corpus_summary": {
            "books_attempted": len(CATALOG),
            "books_succeeded": len(books),
            "books_failed": len(failed),
            "total_cleaned_chars": total_chars,
            "tier1_route_books": len(tier1_books),
            "tier1_route_chars": tier1_chars,
            "categories": cat_summary,
            "failed_list": failed,
        },
        "synthetic_cases": [
            {k: v for k, v in sc.items() if k != "ct"} for sc in synth_cases
        ],
        "scan_results": rust_data,
        "books": books_clean_meta,
    }

    out_path = exp_dir / "results.json"
    out_path.write_text(json.dumps(final_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
