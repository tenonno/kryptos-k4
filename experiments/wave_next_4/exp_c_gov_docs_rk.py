#!/usr/bin/env python3
"""Experiment C: US Government (CIA/NSA/Cold War/Berlin Crisis) & Classical Cryptography
Public-Domain Primary Source Running-Key Mega-Scan for Kryptos K4.

All downloaded texts are cached EXCLUSIVELY in %TEMP%/gov_docs_rk_cache
(never stored inside the git repository).

Scan stages:
  1. Direct Running Key (12 modes: STD/KRYPTOS x Vig/Beau/Var x fwd/rev):
     Exact BERLINCLOCK (11/11), EASTNORTHEAST (13/13), combined (24/24), and max near-matches.
  2. Fuzzy crib spacing (42 +/- 3):
     Anchor on BC >= 6/11 and evaluate EASTNORTHEAST at offset - 45 .. offset - 39.
  3. Major Route + Running Key (552 unique cipher models from physical 4x31 ragged rows + K3 restricted):
     Exact posting-list search for BC 11/11 (and ENE evaluation on any BC hit).
  4. Verification:
     - Synthetic positive tests (direct fwd/rev, route+RK, indel/fuzzy 42+/-3) with assert.
     - 100-trial shuffled-ciphertext negative control with exact empirical p-values.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import html
import json
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.carter_rk_routes.routes import (
    ALPHABETS,
    MODES,
    build_route_catalog,
    decrypt_direct,
    encrypt_direct,
)

OUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUT_DIR / "exp_c_results.json"
CACHE_DIR = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "gov_docs_rk_cache"

USER_AGENT = "K4ResearchBot/1.0 (academic public-domain corpus analysis)"
MAX_THREADS = 2
N_SHUFFLES = 100
SENTINEL = 255
SEP_LEN = 100

ENE_START = 21
ENE_WORD = CRIBS[21]  # "EASTNORTHEAST" (13)
BC_START = 63
BC_WORD = CRIBS[63]   # "BERLINCLOCK" (11)
assert ENE_WORD == "EASTNORTHEAST" and BC_WORD == "BERLINCLOCK"
assert BC_START - ENE_START == 42

# ---------------------------------------------------------------------------
# Curated Free Public-Domain Primary Sources
# ---------------------------------------------------------------------------

SOURCES: list[dict[str, str]] = [
    # --- Category 1: US Government / CIA Founding / Cold War / Berlin Crisis ---
    {
        "doc_id": "cia_factbook_1990",
        "category": "us_gov_cold_war",
        "title": "CIA World Factbook 1990 (Project Gutenberg #14, Kryptos dedication year)",
        "kind": "gutenberg",
        "url": "https://www.gutenberg.org/cache/epub/14/pg14.txt",
    },
    {
        "doc_id": "cia_factbook_1991",
        "category": "us_gov_cold_war",
        "title": "CIA World Factbook 1991 (Project Gutenberg #25)",
        "kind": "gutenberg",
        "url": "https://www.gutenberg.org/cache/epub/25/pg25.txt",
    },
    {
        "doc_id": "cia_factbook_1992",
        "category": "us_gov_cold_war",
        "title": "CIA World Factbook 1992 (Project Gutenberg #48)",
        "kind": "gutenberg",
        "url": "https://www.gutenberg.org/cache/epub/48/pg48.txt",
    },
    {
        "doc_id": "nsa_1947_cia_act_1949",
        "category": "us_gov_cold_war",
        "title": "National Security Act of 1947 (CIA Provisions) & CIA Act of 1949 (CIA Reading Room)",
        "kind": "ia_txt",
        "url": "https://archive.org/download/cia-readingroom-document-cia-rdp80-01370r000400010001-6/cia-rdp80-01370r000400010001-6_djvu.txt",
    },
    {
        "doc_id": "usc_title50_ch15",
        "category": "us_gov_cold_war",
        "title": "United States Code Title 50 Chapter 15 (National Security Act of 1947)",
        "kind": "wikisource",
        "page": "United States Code/Title 50/Chapter 15",
        "url": "https://en.wikisource.org/wiki/United_States_Code/Title_50/Chapter_15",
    },
    {
        "doc_id": "truman_doctrine_1947",
        "category": "us_gov_cold_war",
        "title": "Truman Doctrine (March 12, 1947)",
        "kind": "wikisource",
        "page": "Truman Doctrine",
        "url": "https://en.wikisource.org/wiki/Truman_Doctrine",
    },
    {
        "doc_id": "marshall_plan_1947",
        "category": "us_gov_cold_war",
        "title": "The Marshall Plan Speech (George C. Marshall, June 5, 1947)",
        "kind": "wikisource",
        "page": "The Marshall Plan Speech",
        "url": "https://en.wikisource.org/wiki/The_Marshall_Plan_Speech",
    },
    {
        "doc_id": "churchill_sinews_1946",
        "category": "us_gov_cold_war",
        "title": "Winston Churchill, 'The Sinews of Peace' (Iron Curtain Speech, March 5, 1946)",
        "kind": "html",
        "url": "https://www.nationalchurchillmuseum.org/sinews-of-peace-iron-curtain-speech.html",
    },
    {
        "doc_id": "eisenhower_farewell_1961",
        "category": "us_gov_cold_war",
        "title": "Dwight D. Eisenhower's Farewell Address (January 17, 1961)",
        "kind": "wikisource",
        "page": "Eisenhower's farewell address (reading copy)",
        "url": "https://en.wikisource.org/wiki/Eisenhower%27s_farewell_address_(reading_copy)",
    },
    {
        "doc_id": "jfk_inaugural_1961",
        "category": "us_gov_cold_war",
        "title": "John F. Kennedy's Inaugural Address (January 20, 1961)",
        "kind": "wikisource",
        "page": "John F. Kennedy's Inaugural Address",
        "url": "https://en.wikisource.org/wiki/John_F._Kennedy%27s_Inaugural_Address",
    },
    {
        "doc_id": "jfk_cuban_missile_1962",
        "category": "us_gov_cold_war",
        "title": "John F. Kennedy's Address on the Buildup of Arms in Cuba (October 22, 1962)",
        "kind": "wikisource",
        "page": "John F. Kennedy's Address on the Buildup of Arms in Cuba",
        "url": "https://en.wikisource.org/wiki/John_F._Kennedy%27s_Address_on_the_Buildup_of_Arms_in_Cuba",
    },
    {
        "doc_id": "jfk_berliner_1963",
        "category": "us_gov_cold_war",
        "title": "John F. Kennedy, 'Ich bin ein Berliner' (June 26, 1963)",
        "kind": "wikisource",
        "page": "Ich bin ein Berliner",
        "url": "https://en.wikisource.org/wiki/Ich_bin_ein_Berliner",
    },
    {
        "doc_id": "helsinki_final_act_1975",
        "category": "us_gov_cold_war",
        "title": "Helsinki Final Act (August 1, 1975)",
        "kind": "wikisource",
        "page": "Helsinki Final Act",
        "url": "https://en.wikisource.org/wiki/Helsinki_Final_Act",
    },
    {
        "doc_id": "reagan_berlin_wall_1987",
        "category": "us_gov_cold_war",
        "title": "Ronald Reagan's Berlin Wall Speech ('Tear down this wall', June 12, 1987)",
        "kind": "wikisource",
        "page": "Ronald Reagan's Berlin Wall Speech",
        "url": "https://en.wikisource.org/wiki/Ronald_Reagan%27s_Berlin_Wall_Speech",
    },
    {
        "doc_id": "bush_inaugural_1989",
        "category": "us_gov_cold_war",
        "title": "George H. W. Bush's Inaugural Address (January 20, 1989)",
        "kind": "wikisource",
        "page": "George H. W. Bush's Inaugural Address",
        "url": "https://en.wikisource.org/wiki/George_H._W._Bush%27s_Inaugural_Address",
    },
    {
        "doc_id": "bush_mainz_1989",
        "category": "us_gov_cold_war",
        "title": "George H. W. Bush, Remarks in Mainz ('A Europe Whole and Free', May 31, 1989)",
        "kind": "html",
        "url": "https://www.presidency.ucsb.edu/documents/remarks-the-citizens-mainz-federal-republic-germany",
    },
    {
        "doc_id": "bush_sotu_1990",
        "category": "us_gov_cold_war",
        "title": "George H. W. Bush's Second State of the Union Address (January 31, 1990)",
        "kind": "wikisource",
        "page": "George Herbert Walker Bush's Second State of the Union Address",
        "url": "https://en.wikisource.org/wiki/George_Herbert_Walker_Bush%27s_Second_State_of_the_Union_Address",
    },
    {
        "doc_id": "constitution_of_berlin",
        "category": "us_gov_cold_war",
        "title": "Constitution of Berlin (Wikisource)",
        "kind": "wikisource",
        "page": "Constitution of Berlin",
        "url": "https://en.wikisource.org/wiki/Constitution_of_Berlin",
    },
    # --- Category 2: Classical Cryptography History & Military Cipher Manuals ---
    {
        "doc_id": "hitt_military_ciphers_1916",
        "category": "classical_crypto",
        "title": "Parker Hitt, Manual for the Solution of Military Ciphers (1916, PG #48871)",
        "kind": "gutenberg",
        "url": "https://www.gutenberg.org/cache/epub/48871/pg48871.txt",
    },
    {
        "doc_id": "friedman_ic_1922",
        "category": "classical_crypto",
        "title": "William F. Friedman, The Index of Coincidence and Its Applications in Cryptanalysis (1922, IA)",
        "kind": "ia_txt",
        "url": "https://archive.org/download/41761039080018/41761039080018_djvu.txt",
    },
    {
        "doc_id": "friedman_elements_cryptanalysis",
        "category": "classical_crypto",
        "title": "William F. Friedman, Elements of Cryptanalysis (Training Pamphlet No. 3, 1924, IA)",
        "kind": "ia_txt",
        "url": "https://archive.org/download/41760269079943/41760269079943_djvu.txt",
    },
    {
        "doc_id": "kerckhoffs_1883",
        "category": "classical_crypto",
        "title": "Auguste Kerckhoffs, La Cryptographie Militaire (1883, IA)",
        "kind": "ia_txt",
        "url": "https://archive.org/download/lacryptographie00kercgoog/lacryptographie00kercgoog_djvu.txt",
    },
    {
        "doc_id": "poe_secret_writing_1841",
        "category": "classical_crypto",
        "title": "Edgar Allan Poe, A Few Words on Secret Writing (1841, Wikisource)",
        "kind": "wikisource",
        "page": "A Few Words on Secret Writing",
        "url": "https://en.wikisource.org/wiki/A_Few_Words_on_Secret_Writing",
    },
    {
        "doc_id": "bacon_advancement_learning",
        "category": "classical_crypto",
        "title": "Francis Bacon, The Advancement of Learning (1605, PG #5500)",
        "kind": "gutenberg",
        "url": "https://www.gutenberg.org/cache/epub/5500/pg5500.txt",
    },
    {
        "doc_id": "wilkins_mercury_1641",
        "category": "classical_crypto",
        "title": "John Wilkins, Mercury, or the Secret and Swift Messenger (1641/1694, IA)",
        "kind": "ia_txt",
        "url": "https://archive.org/download/gu_mercuryorthes00wilk/gu_mercuryorthes00wilk_djvu.txt",
    },
    {
        "doc_id": "jefferson_papers",
        "category": "classical_crypto",
        "title": "Thomas Jefferson, Memoir, Correspondence, and Miscellanies (PG #16781)",
        "kind": "gutenberg",
        "url": "https://www.gutenberg.org/cache/epub/16781/pg16781.txt",
    },
]


# ---------------------------------------------------------------------------
# Fetching & Text Normalization
# ---------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 45, retries: int = 3) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 and attempt < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript|nav|header|footer)[^>]*>.*?</\1>", " ", raw_html)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    return html.unescape(text)


def _strip_gutenberg(raw_text: str) -> str:
    m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw_text, re.I)
    if m_start:
        raw_text = raw_text[m_start.end():]
    m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw_text, re.I)
    if m_end:
        raw_text = raw_text[:m_end.start()]
    return raw_text


def _to_az(text: str) -> str:
    return re.sub(r"[^A-Za-z]+", "", text).upper()


def fetch_source(src: dict[str, str]) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    doc_id = src["doc_id"]
    raw_cache = CACHE_DIR / f"{doc_id}.raw"
    az_cache = CACHE_DIR / f"{doc_id}.az.txt"

    kind = src["kind"]
    if raw_cache.exists() and az_cache.exists():
        raw_bytes = raw_cache.read_bytes()
        az_text = az_cache.read_text(encoding="ascii")
    else:
        if kind == "wikisource":
            api_url = (
                "https://en.wikisource.org/w/api.php?action=parse&page="
                + urllib.parse.quote(src["page"])
                + "&prop=text&format=json&redirects=1"
            )
            time.sleep(0.55)
            raw_bytes = _http_get(api_url)
            payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            if "error" in payload:
                raise RuntimeError(f"Wikisource API error: {payload['error']}")
            parsed_html = payload["parse"]["text"]["*"]
            # Strip Wikisource header/navigation boxes
            parsed_html = re.sub(r'(?is)<div[^>]*class="[^"]*(?:ws-noexport|headertemplate|footertemplate|noprint)[^"]*"[^>]*>.*?</div>', " ", parsed_html)
            plain = _strip_html(parsed_html)
            az_text = _to_az(plain)
        elif kind == "gutenberg":
            raw_bytes = _http_get(src["url"])
            plain = _strip_gutenberg(raw_bytes.decode("utf-8", errors="replace"))
            az_text = _to_az(plain)
        elif kind == "ia_txt":
            raw_bytes = _http_get(src["url"], timeout=60)
            plain = raw_bytes.decode("utf-8", errors="replace")
            az_text = _to_az(plain)
        elif kind == "html":
            raw_bytes = _http_get(src["url"])
            plain = _strip_html(raw_bytes.decode("utf-8", errors="replace"))
            az_text = _to_az(plain)
        else:
            raise ValueError(f"Unknown kind: {kind}")

        raw_cache.write_bytes(raw_bytes)
        az_cache.write_text(az_text, encoding="ascii")

    if len(az_text) < 200:
        raise RuntimeError(f"Extracted text too short ({len(az_text)} A-Z chars)")

    return {
        "doc_id": doc_id,
        "category": src["category"],
        "title": src["title"],
        "url": src["url"],
        "raw_bytes": len(raw_bytes),
        "az_chars": len(az_text),
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "az_sha256": hashlib.sha256(az_text.encode("ascii")).hexdigest(),
        "az_text": az_text,
    }


def load_corpus() -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch all sources, build contiguous uint8 corpus (0..25, 255 sentinel between docs)."""
    docs_meta: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    chunks: list[np.ndarray] = []
    sep = np.full(SEP_LEN, SENTINEL, dtype=np.uint8)

    offset = 0
    for src in SOURCES:
        try:
            info = fetch_source(src)
            az_text = info.pop("az_text")
            arr = np.frombuffer(az_text.encode("ascii"), dtype=np.uint8) - ord("A")
            start = offset
            end = offset + len(arr)
            info["corpus_start"] = start
            info["corpus_end"] = end
            docs_meta.append(info)
            chunks.append(arr)
            chunks.append(sep)
            offset = end + SEP_LEN
            print(f"  [OK] {info['doc_id']:32s} {info['az_chars']:>9,d} A-Z chars  sha256={info['az_sha256'][:12]}")
        except Exception as exc:
            print(f"  [FAIL] {src['doc_id']:30s} {exc}")
            failed.append({"doc_id": src["doc_id"], "url": src["url"], "error": str(exc)})

    corpus = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8)
    corpus_rev = np.ascontiguousarray(corpus[::-1])
    return corpus, corpus_rev, docs_meta, failed


def locate_doc(pos: int, docs_meta: list[dict[str, Any]], total_len: int, is_rev: bool) -> tuple[str, int]:
    """Map a corpus (or reversed corpus) index to (doc_id, offset_within_doc)."""
    fwd_pos = (total_len - 1 - pos) if is_rev else pos
    for d in docs_meta:
        if d["corpus_start"] <= fwd_pos < d["corpus_end"]:
            return d["doc_id"], fwd_pos - d["corpus_start"]
    return "UNKNOWN", -1


# ---------------------------------------------------------------------------
# Required Key Computation
# ---------------------------------------------------------------------------

def required_key_bytes(ct_seg: str, pt_seg: str, alpha: str, mode: str) -> np.ndarray:
    """Return required key chars as uint8 indices in 0..25 (A=0..Z=25)."""
    idx = {ch: i for i, ch in enumerate(alpha)}
    out = np.empty(len(ct_seg), dtype=np.uint8)
    for i, (c_ch, p_ch) in enumerate(zip(ct_seg, pt_seg)):
        cv, pv = idx[c_ch], idx[p_ch]
        if mode == "vigenere":
            kv = (cv - pv) % 26
        elif mode == "beaufort":
            kv = (cv + pv) % 26
        elif mode == "variant":
            kv = (pv - cv) % 26
        else:
            raise ValueError(mode)
        out[i] = ord(alpha[kv]) - ord("A")
    return out


# ---------------------------------------------------------------------------
# Stage 1 & 2: Direct Running Key (12 modes) + Fuzzy (42 +/- 3)
# ---------------------------------------------------------------------------

def scan_direct_and_fuzzy_one_ct(
    ct: str,
    corpus: np.ndarray,
    corpus_rev: np.ndarray,
    docs_meta: list[dict[str, Any]] | None = None,
    collect_details: bool = False,
) -> dict[str, Any]:
    """Scan all 12 direct modes + fuzzy 42+/-3 (BC >= 6 anchor) for a 97-char ciphertext."""
    n = len(corpus)
    chunk_size = 2_000_000

    best_direct_total = 0
    best_direct_bc = 0
    best_direct_ene = 0
    best_fuzzy_total = 0

    exact_bc_hits: list[dict[str, Any]] = []
    exact_ene_hits: list[dict[str, Any]] = []
    exact_both_hits: list[dict[str, Any]] = []
    top_direct_hits: list[dict[str, Any]] = []
    top_fuzzy_hits: list[dict[str, Any]] = []

    ct_ene = ct[ENE_START : ENE_START + len(ENE_WORD)]
    ct_bc = ct[BC_START : BC_START + len(BC_WORD)]

    # Pre-allocate reusable chunk buffers
    bc_buf = np.empty(chunk_size, dtype=np.uint8)
    ene_buf = np.empty(chunk_size, dtype=np.uint8)

    for aname, alpha in ALPHABETS.items():
        for mode in MODES:
            req_ene = required_key_bytes(ct_ene, ENE_WORD, alpha, mode)
            req_bc = required_key_bytes(ct_bc, BC_WORD, alpha, mode)

            for orient, arr in (("fwd", corpus), ("rev", corpus_rev)):
                is_rev = orient == "rev"
                mode_label = f"{aname}/{mode}/{orient}"
                max_w = n - 97

                for start in range(0, max_w, chunk_size):
                    end = min(start + chunk_size, max_w)
                    m = end - start
                    bc_m = bc_buf[:m]
                    ene_m = ene_buf[:m]

                    # BC (11 chars at w + 63..73)
                    np.equal(arr[start + 63 : end + 63], req_bc[0], out=bc_m)
                    for i in range(1, 11):
                        bc_m += arr[start + 63 + i : end + 63 + i] == req_bc[i]

                    # ENE (13 chars at w + 21..33)
                    np.equal(arr[start + 21 : end + 21], req_ene[0], out=ene_m)
                    for i in range(1, 13):
                        ene_m += arr[start + 21 + i : end + 21 + i] == req_ene[i]

                    c_max_bc = int(bc_m.max())
                    c_max_ene = int(ene_m.max())
                    if c_max_bc > best_direct_bc:
                        best_direct_bc = c_max_bc
                    if c_max_ene > best_direct_ene:
                        best_direct_ene = c_max_ene

                    tot_m = bc_m + ene_m
                    c_max_tot = int(tot_m.max())
                    if c_max_tot > best_direct_total:
                        best_direct_total = c_max_tot

                    if collect_details:
                        if c_max_bc == 11:
                            for rel in np.flatnonzero(bc_m == 11):
                                w = start + int(rel)
                                doc_id, doc_off = locate_doc(w + 63, docs_meta or [], n, is_rev)
                                exact_bc_hits.append({
                                    "mode": mode_label, "w": w, "doc_id": doc_id, "doc_off": doc_off,
                                    "bc": 11, "ene": int(ene_m[rel]), "total": int(tot_m[rel]),
                                })
                        if c_max_ene == 13:
                            for rel in np.flatnonzero(ene_m == 13):
                                w = start + int(rel)
                                doc_id, doc_off = locate_doc(w + 21, docs_meta or [], n, is_rev)
                                exact_ene_hits.append({
                                    "mode": mode_label, "w": w, "doc_id": doc_id, "doc_off": doc_off,
                                    "bc": int(bc_m[rel]), "ene": 13, "total": int(tot_m[rel]),
                                })
                        if c_max_tot == 24:
                            for rel in np.flatnonzero(tot_m == 24):
                                w = start + int(rel)
                                doc_id, doc_off = locate_doc(w, docs_meta or [], n, is_rev)
                                exact_both_hits.append({
                                    "mode": mode_label, "w": w, "doc_id": doc_id, "doc_off": doc_off,
                                    "bc": 11, "ene": 13, "total": 24,
                                })
                        if c_max_tot >= max(8, best_direct_total - 1):
                            for rel in np.flatnonzero(tot_m >= max(8, best_direct_total - 1)):
                                w = start + int(rel)
                                doc_id, doc_off = locate_doc(w + 21, docs_meta or [], n, is_rev)
                                top_direct_hits.append({
                                    "mode": mode_label, "w": w, "doc_id": doc_id, "doc_off": doc_off,
                                    "bc": int(bc_m[rel]), "ene": int(ene_m[rel]), "total": int(tot_m[rel]),
                                })

                    # Stage 2: Fuzzy crib spacing (42 +/- 3), anchored on BC >= 6/11
                    if c_max_bc >= 6:
                        anchors = np.flatnonzero(bc_m >= 6)
                        for rel in anchors:
                            w = start + int(rel)
                            bc_pos = w + 63
                            bc_sc = int(bc_m[rel])
                            # Check ENE at bc_pos - delta for delta in 39..45 (42 +/- 3)
                            for delta in range(39, 46):
                                epos = bc_pos - delta
                                if epos < 0 or epos + 13 > n:
                                    continue
                                ene_sc = int(np.sum(arr[epos : epos + 13] == req_ene))
                                f_tot = bc_sc + ene_sc
                                if f_tot > best_fuzzy_total:
                                    best_fuzzy_total = f_tot
                                if collect_details and f_tot >= 9:
                                    doc_id, doc_off = locate_doc(bc_pos, docs_meta or [], n, is_rev)
                                    top_fuzzy_hits.append({
                                        "mode": mode_label, "bc_pos": bc_pos, "ene_pos": epos,
                                        "delta": delta, "doc_id": doc_id, "doc_off": doc_off,
                                        "bc": bc_sc, "ene": ene_sc, "total": f_tot,
                                    })

    res: dict[str, Any] = {
        "best_direct_total": best_direct_total,
        "best_direct_bc": best_direct_bc,
        "best_direct_ene": best_direct_ene,
        "best_fuzzy_total": best_fuzzy_total,
    }
    if collect_details:
        top_direct_hits.sort(key=lambda x: (-x["total"], -x["bc"], -x["ene"]))
        top_fuzzy_hits.sort(key=lambda x: (-x["total"], -x["bc"], -x["ene"]))
        res.update({
            "exact_bc_count": len(exact_bc_hits),
            "exact_ene_count": len(exact_ene_hits),
            "exact_both_count": len(exact_both_hits),
            "exact_bc_hits": exact_bc_hits[:20],
            "exact_ene_hits": exact_ene_hits[:20],
            "exact_both_hits": exact_both_hits[:20],
            "top_direct_hits": top_direct_hits[:15],
            "top_fuzzy_hits": top_fuzzy_hits[:15],
        })
    return res


# ---------------------------------------------------------------------------
# Stage 3: 552 Route Models Exact Posting-List Search (BC 11/11)
# ---------------------------------------------------------------------------

def build_posting_lists(corpus: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Build 26 single-letter posting lists (int32) and letter frequencies."""
    postings = [np.flatnonzero(corpus == c).astype(np.int32) for c in range(26)]
    counts = np.array([len(p) for p in postings], dtype=np.int64)
    return postings, counts


def scan_routes_552_one_ct(
    ct: str,
    corpus: np.ndarray,
    postings: list[np.ndarray],
    char_counts: np.ndarray,
    catalog: dict[str, Any],
    docs_meta: list[dict[str, Any]] | None = None,
    collect_details: bool = False,
) -> dict[str, Any]:
    """Exact BC 11/11 posting-list scan across all 552 route models."""
    n = len(corpus)
    max_w = n - 97
    bc_hits: list[dict[str, Any]] = []
    hit_count = 0
    best_ene_given_bc11 = -1

    for m in catalog["unique_maps"]:
        c_pos = m["c_pos"]
        k_pos = m["k_pos"]
        ct_bc = "".join(ct[c_pos[p]] for p in range(BC_START, BC_START + 11))
        ct_ene = "".join(ct[c_pos[p]] for p in range(ENE_START, ENE_START + 13))
        bc_k_offs = [k_pos[p] for p in range(BC_START, BC_START + 11)]
        ene_k_offs = np.array([k_pos[p] for p in range(ENE_START, ENE_START + 13)], dtype=np.int32)

        for aname, alpha in ALPHABETS.items():
            for mode in MODES:
                req_bc = required_key_bytes(ct_bc, BC_WORD, alpha, mode)
                # Order 11 constraints by rarest letter in corpus first
                order_idx = sorted(range(11), key=lambda i: int(char_counts[req_bc[i]]))
                first_i = order_idx[0]
                off0 = bc_k_offs[first_i]
                ch0 = int(req_bc[first_i])

                cand = postings[ch0] - off0
                cand = cand[(cand >= 0) & (cand <= max_w)]
                if len(cand) == 0:
                    continue

                for idx_i in order_idx[1:]:
                    off_i = bc_k_offs[idx_i]
                    ch_i = int(req_bc[idx_i])
                    cand = cand[corpus[cand + off_i] == ch_i]
                    if len(cand) == 0:
                        break

                if len(cand) > 0:
                    req_ene = required_key_bytes(ct_ene, ENE_WORD, alpha, mode)
                    for w_np in cand:
                        w = int(w_np)
                        # Reject if window overlaps a document separator sentinel
                        if np.any(corpus[w : w + 97] == SENTINEL):
                            continue
                        hit_count += 1
                        ene_sc = int(np.sum(corpus[w + ene_k_offs] == req_ene))
                        if ene_sc > best_ene_given_bc11:
                            best_ene_given_bc11 = ene_sc
                        if collect_details:
                            doc_id, doc_off = locate_doc(w, docs_meta or [], n, False)
                            key_win = "".join(chr(int(c) + ord("A")) for c in corpus[w : w + 97])
                            pt_dec = decrypt_direct(
                                ct, key_win, c_pos, m["order"], m["key_orient"], alpha, mode
                            )
                            bc_hits.append({
                                "model": f"{m['label']}|{aname}|{mode}",
                                "w": w,
                                "doc_id": doc_id,
                                "doc_off": doc_off,
                                "bc": 11,
                                "ene": ene_sc,
                                "total": 11 + ene_sc,
                                "pt_preview": pt_dec,
                            })

    res: dict[str, Any] = {
        "models_scanned": catalog["total_unique_cipher_models"],
        "bc11_hit_count": hit_count,
        "best_ene_given_bc11": best_ene_given_bc11,
    }
    if collect_details:
        bc_hits.sort(key=lambda x: -x["total"])
        res["bc11_hits"] = bc_hits[:20]
    return res


# ---------------------------------------------------------------------------
# Stage 4a: Synthetic Positive Tests (assert 100% detection)
# ---------------------------------------------------------------------------

def run_synthetic_positive_tests(
    corpus: np.ndarray,
    corpus_rev: np.ndarray,
    postings: list[np.ndarray],
    char_counts: np.ndarray,
    catalog: dict[str, Any],
    docs_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Plant synthetic K4 ciphertexts from real fetched documents and assert 100% detection."""
    rng = random.Random(20261206)
    base_pt = list("".join(rng.choice(STD_ALPHABET) for _ in range(97)))
    base_pt[ENE_START : ENE_START + 13] = list(ENE_WORD)
    base_pt[BC_START : BC_START + 11] = list(BC_WORD)
    pt_str = "".join(base_pt)

    # Pick CIA World Factbook 1990 (or first large doc) and a second gov/crypto doc
    doc_by_id = {d["doc_id"]: d for d in docs_meta}
    doc1 = doc_by_id.get("cia_factbook_1990", docs_meta[0])
    doc2 = doc_by_id.get("nsa_1947_cia_act_1949", docs_meta[min(1, len(docs_meta) - 1)])

    results: dict[str, Any] = {}

    # 1. Direct Running Key (fwd) from doc1 (KRYPTOS / vigenere / fwd)
    w1 = doc1["corpus_start"] + 12345 % max(1, doc1["az_chars"] - 200)
    key1 = "".join(chr(int(c) + ord("A")) for c in corpus[w1 : w1 + 97])
    ct1 = encrypt_direct(pt_str, key1, list(range(97)), "rk_then_trans", "fwd", KRYPTOS_ALPHABET, "vigenere")
    r1 = scan_direct_and_fuzzy_one_ct(ct1, corpus, corpus_rev, docs_meta, collect_details=True)
    assert r1["best_direct_total"] == 24 and r1["exact_both_count"] >= 1, f"Direct fwd failed: {r1}"
    assert any(h["doc_id"] == doc1["doc_id"] and h["mode"] == "KRYPTOS/vigenere/fwd" for h in r1["exact_both_hits"])
    results["direct_fwd"] = {"passed": True, "source_doc": doc1["doc_id"], "offset": w1 - doc1["corpus_start"], "score": 24}

    # 2. Direct Running Key (rev) from doc2 (STD / beaufort / rev)
    w2 = doc2["corpus_start"] + 500 % max(1, doc2["az_chars"] - 200)
    key2 = "".join(chr(int(c) + ord("A")) for c in corpus[w2 : w2 + 97])
    ct2 = encrypt_direct(pt_str, key2, list(range(97)), "rk_then_trans", "rev", STD_ALPHABET, "beaufort")
    r2 = scan_direct_and_fuzzy_one_ct(ct2, corpus, corpus_rev, docs_meta, collect_details=True)
    assert r2["best_direct_total"] == 24 and r2["exact_both_count"] >= 1, f"Direct rev failed: {r2}"
    assert any(h["doc_id"] == doc2["doc_id"] and h["mode"] == "STD/beaufort/rev" for h in r2["exact_both_hits"])
    results["direct_rev"] = {"passed": True, "source_doc": doc2["doc_id"], "offset": w2 - doc2["corpus_start"], "score": 24}

    # 3. Route + Running Key (Physical ragged_4_31x3 + K3 restricted)
    m_rag = next(m for m in catalog["unique_maps"] if m["label"] == "ragged_4_31x3/col_snake_lr/fwd|trans_then_rk|rev")
    w3 = doc1["corpus_start"] + 54321 % max(1, doc1["az_chars"] - 200)
    key3 = "".join(chr(int(c) + ord("A")) for c in corpus[w3 : w3 + 97])
    ct3 = encrypt_direct(pt_str, key3, m_rag["c_pos"], m_rag["order"], m_rag["key_orient"], KRYPTOS_ALPHABET, "variant")
    r3 = scan_routes_552_one_ct(ct3, corpus, postings, char_counts, catalog, docs_meta, collect_details=True)
    assert r3["bc11_hit_count"] >= 1 and r3["best_ene_given_bc11"] == 13, f"Route ragged failed: {r3}"
    assert any(h["doc_id"] == doc1["doc_id"] and h["total"] == 24 and h["model"].startswith(m_rag["label"]) for h in r3["bc11_hits"])
    results["route_ragged"] = {"passed": True, "source_doc": doc1["doc_id"], "model": f"{m_rag['label']}|KRYPTOS|variant", "score": 24}

    m_k3 = next(m for m in catalog["unique_maps"] if m["label"] == "k3_cipher_window/first97/fwd|rk_then_trans|fwd")
    w4 = doc2["corpus_start"] + 777 % max(1, doc2["az_chars"] - 200)
    key4 = "".join(chr(int(c) + ord("A")) for c in corpus[w4 : w4 + 97])
    ct4 = encrypt_direct(pt_str, key4, m_k3["c_pos"], m_k3["order"], m_k3["key_orient"], STD_ALPHABET, "vigenere")
    r4 = scan_routes_552_one_ct(ct4, corpus, postings, char_counts, catalog, docs_meta, collect_details=True)
    assert r4["bc11_hit_count"] >= 1 and r4["best_ene_given_bc11"] == 13, f"Route K3 failed: {r4}"
    assert any(h["doc_id"] == doc2["doc_id"] and h["total"] == 24 and h["model"].startswith(m_k3["label"]) for h in r4["bc11_hits"])
    results["route_k3"] = {"passed": True, "source_doc": doc2["doc_id"], "model": f"{m_k3['label']}|STD|vigenere", "score": 24}

    # 4. Indel / Fuzzy crib spacing (delta = 40, i.e., 2-char deletion in key between ENE and BC)
    w5 = doc1["corpus_start"] + 98765 % max(1, doc1["az_chars"] - 200)
    # Construct key where ENE aligns at w5+21..33, but 2 chars were deleted at pos 45 -> BC aligns at w5+61..71 (delta=40)
    key5_chars = list(
        "".join(chr(int(c) + ord("A")) for c in corpus[w5 : w5 + 45])
        + "XX"
        + "".join(chr(int(c) + ord("A")) for c in corpus[w5 + 45 : w5 + 95])
    )
    assert len(key5_chars) == 97
    ct5 = encrypt_direct(pt_str, "".join(key5_chars), list(range(97)), "rk_then_trans", "fwd", STD_ALPHABET, "vigenere")
    r5 = scan_direct_and_fuzzy_one_ct(ct5, corpus, corpus_rev, docs_meta, collect_details=True)
    assert r5["best_fuzzy_total"] == 24, f"Fuzzy indel failed: {r5}"
    assert any(h["doc_id"] == doc1["doc_id"] and h["delta"] == 40 and h["total"] == 24 for h in r5["top_fuzzy_hits"])
    results["fuzzy_indel_delta40"] = {"passed": True, "source_doc": doc1["doc_id"], "delta": 40, "score": 24}

    return results


# ---------------------------------------------------------------------------
# Stage 4b: 100-Trial Shuffled Negative Control (max 2 threads)
# ---------------------------------------------------------------------------

def run_shuffled_control(
    corpus: np.ndarray,
    corpus_rev: np.ndarray,
    postings: list[np.ndarray],
    char_counts: np.ndarray,
    catalog: dict[str, Any],
    k4_direct: dict[str, Any],
    k4_routes: dict[str, Any],
    n_trials: int = N_SHUFFLES,
) -> dict[str, Any]:
    rng = random.Random(20261206)
    base_chars = list(K4_CIPHERTEXT)
    shuffled_cts: list[str] = []
    for _ in range(n_trials):
        c = base_chars[:]
        rng.shuffle(c)
        shuffled_cts.append("".join(c))

    def _eval_one(ct: str) -> dict[str, int]:
        d = scan_direct_and_fuzzy_one_ct(ct, corpus, corpus_rev, collect_details=False)
        r = scan_routes_552_one_ct(ct, corpus, postings, char_counts, catalog, collect_details=False)
        return {
            "best_direct_total": d["best_direct_total"],
            "best_direct_bc": d["best_direct_bc"],
            "best_direct_ene": d["best_direct_ene"],
            "best_fuzzy_total": d["best_fuzzy_total"],
            "route_bc11_hits": r["bc11_hit_count"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        trial_results = list(ex.map(_eval_one, shuffled_cts))

    def _emp_p(key: str, k4_val: int) -> dict[str, Any]:
        vals = [t[key] for t in trial_results]
        ge = sum(1 for v in vals if v >= k4_val)
        return {
            "k4_value": k4_val,
            "ctrl_mean": round(float(np.mean(vals)), 3),
            "ctrl_std": round(float(np.std(vals)), 3),
            "ctrl_min": int(min(vals)),
            "ctrl_max": int(max(vals)),
            "ctrl_ge_k4": ge,
            "empirical_p": round((1 + ge) / (1 + n_trials), 5),
        }

    return {
        "n_trials": n_trials,
        "direct_total": _emp_p("best_direct_total", k4_direct["best_direct_total"]),
        "direct_bc": _emp_p("best_direct_bc", k4_direct["best_direct_bc"]),
        "direct_ene": _emp_p("best_direct_ene", k4_direct["best_direct_ene"]),
        "fuzzy_total": _emp_p("best_fuzzy_total", k4_direct["best_fuzzy_total"]),
        "route_bc11_hits": _emp_p("route_bc11_hits", k4_routes["bc11_hit_count"]),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print(f"[exp_c] Cache directory: {CACHE_DIR}")
    print("[exp_c] Fetching public-domain US Gov / Cold War / Classical Crypto primary sources...")
    corpus, corpus_rev, docs_meta, failed = load_corpus()
    total_az = sum(d["az_chars"] for d in docs_meta)
    print(f"[exp_c] Loaded {len(docs_meta)}/{len(SOURCES)} docs, total {total_az:,d} A-Z chars ({time.perf_counter() - t0:.1f}s).")
    if failed:
        print(f"[exp_c] Failed ({len(failed)}): {[f['doc_id'] for f in failed]}")

    t_idx = time.perf_counter()
    catalog = build_route_catalog()
    postings, char_counts = build_posting_lists(corpus)
    print(f"[exp_c] Built 26-letter posting lists & {catalog['total_unique_cipher_models']} route models ({time.perf_counter() - t_idx:.2f}s).")

    # Stage 4a: Synthetic positive tests FIRST (proves pipeline sensitivity)
    t_syn = time.perf_counter()
    syn_results = run_synthetic_positive_tests(corpus, corpus_rev, postings, char_counts, catalog, docs_meta)
    print(f"[exp_c] PASS: all {len(syn_results)} synthetic positive tests detected 100% ({time.perf_counter() - t_syn:.2f}s).")

    # Stage 1 & 2: K4 Direct (12 modes) + Fuzzy (42 +/- 3)
    t_k4d = time.perf_counter()
    k4_direct = scan_direct_and_fuzzy_one_ct(K4_CIPHERTEXT, corpus, corpus_rev, docs_meta, collect_details=True)
    print(
        f"[exp_c] K4 Direct+Fuzzy ({time.perf_counter() - t_k4d:.2f}s): "
        f"direct_max={k4_direct['best_direct_total']}/24 "
        f"(BC={k4_direct['best_direct_bc']}/11, ENE={k4_direct['best_direct_ene']}/13), "
        f"exact_bc={k4_direct['exact_bc_count']}, exact_ene={k4_direct['exact_ene_count']}, "
        f"fuzzy_max={k4_direct['best_fuzzy_total']}/24"
    )

    # Stage 3: K4 552 Route Models
    t_k4r = time.perf_counter()
    k4_routes = scan_routes_552_one_ct(K4_CIPHERTEXT, corpus, postings, char_counts, catalog, docs_meta, collect_details=True)
    print(
        f"[exp_c] K4 552-Route scan ({time.perf_counter() - t_k4r:.2f}s): "
        f"BC 11/11 hits={k4_routes['bc11_hit_count']}, best_ene_given_bc11={k4_routes['best_ene_given_bc11']}"
    )

    # Stage 4b: 100-trial shuffled negative control
    t_ctrl = time.perf_counter()
    ctrl_results = run_shuffled_control(
        corpus, corpus_rev, postings, char_counts, catalog, k4_direct, k4_routes, n_trials=N_SHUFFLES
    )
    print(f"[exp_c] 100-shuffle negative control completed ({time.perf_counter() - t_ctrl:.1f}s):")
    for metric in ("direct_total", "direct_bc", "direct_ene", "fuzzy_total", "route_bc11_hits"):
        m = ctrl_results[metric]
        print(
            f"  {metric:16s}: K4={m['k4_value']}  ctrl={m['ctrl_mean']:.2f}+/-{m['ctrl_std']:.2f} "
            f"[{m['ctrl_min']}..{m['ctrl_max']}]  p={m['empirical_p']:.4f}"
        )

    elapsed = time.perf_counter() - t0
    output = {
        "experiment": "exp_c_gov_docs_rk",
        "cache_dir": str(CACHE_DIR),
        "elapsed_seconds": round(elapsed, 2),
        "corpus_summary": {
            "docs_succeeded": len(docs_meta),
            "docs_failed": len(failed),
            "total_az_chars": total_az,
            "categories": {
                cat: {
                    "count": sum(1 for d in docs_meta if d["category"] == cat),
                    "az_chars": sum(d["az_chars"] for d in docs_meta if d["category"] == cat),
                }
                for cat in sorted({d["category"] for d in docs_meta})
            },
        },
        "documents": [
            {k: v for k, v in d.items() if k not in ("corpus_start", "corpus_end")}
            for d in docs_meta
        ],
        "failed_documents": failed,
        "synthetic_positive_tests": syn_results,
        "k4_direct_and_fuzzy": k4_direct,
        "k4_routes_552": k4_routes,
        "shuffled_negative_control": ctrl_results,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[exp_c] Wrote results to {RESULTS_PATH} (total {elapsed:.1f}s).")


if __name__ == "__main__":
    main()
