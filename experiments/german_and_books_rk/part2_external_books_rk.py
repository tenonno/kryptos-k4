#!/usr/bin/env python3
"""Part 2: External Primary Texts Running-Key Exact & Fuzzy Scan for Kryptos K4.

Fetches public-domain / official primary texts into the system temp directory
(never storing large texts in the git repository):
  - Howard Carter, The Tomb of Tut-Ankh-Amen, Vol. II (1927) — 2 independent IA scans
  - Howard Carter, The Tomb of Tut-Ankh-Amen, Vol. III (1933) — 2 independent IA scans
  - John F. Kennedy, "Ich bin ein Berliner" (June 26, 1963) — Wikisource full text
  - Ronald Reagan, "Remarks at the Brandenburg Gate / Tear down this wall" (June 12, 1987)
    — Ronald Reagan Presidential Library official transcript
  - Berlin Declaration (June 5, 1945) — Wikisource full text
  - Weltzeituhr (Alexanderplatz) — German (AE/OE/UE/SS and A/O/U/S) & English
  - Berliner Mauer / Fall of the Berlin Wall (1989) — German (AE/OE/UE/SS and A/O/U/S) & English

Scans every cleaned text across all 12 modes (STD/KRY x Vig/Beau/Var x fwd/rev):
  - Exact crib match (EASTNORTHEAST len 13, BERLINCLOCK len 11, paired at delta=42)
  - Fuzzy Hamming match across spacing delta in [39..45] (42 +- 3)
  - Fuzzy 1-char indel (insertion or deletion per crib) + spacing delta in [39..45]

Includes:
  - Synthetic positive controls (exact match AND 1-char indel + spacing shift on real fetched texts)
    with strict assert verification.
  - 100-trial ciphertext-shuffle negative control per text across all 12 modes.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import recover_key_stream
from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.carter_rk_routes.routes import encrypt_direct

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(tempfile.gettempdir()) / "german_and_books_rk_cache" / "external_texts"
UA = {"User-Agent": "K4-Research-Audit/1.0 (academic cryptography study)"}

SIZE = 97
ENE_START, ENE_TEXT = 21, "EASTNORTHEAST"
BC_START, BC_TEXT = 63, "BERLINCLOCK"
EXACT_DELTA = BC_START - ENE_START  # 42
DELTA_MIN, DELTA_MAX = EXACT_DELTA - 3, EXACT_DELTA + 3  # 39..45

ALPHABETS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
MODES = ("vigenere", "beaufort", "variant")
MODE_SHORT = {"vigenere": "vig", "beaufort": "beau", "variant": "var"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_alpha(text: str, german_umlaut: str = "strip") -> str:
    if german_umlaut == "expand":
        for src, dst in (
            ("Ä", "AE"), ("Ö", "OE"), ("Ü", "UE"),
            ("ä", "ae"), ("ö", "oe"), ("ü", "ue"),
            ("ß", "SS"), ("ẞ", "SS"),
        ):
            text = text.replace(src, dst)
    else:
        text = text.replace("ß", "S").replace("ẞ", "S")
    for src, dst in (
        ("\u00e6", "ae"), ("\u00c6", "AE"),
        ("\u0153", "oe"), ("\u0152", "OE"),
        ("\ufb01", "fi"), ("\ufb02", "fl"),
        ("\ufb00", "ff"), ("\ufb03", "ffi"), ("\ufb04", "ffl"),
    ):
        text = text.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed.upper() if "A" <= ch <= "Z")


def fetch_raw(cache_name: str, url: str) -> bytes:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / cache_name
    if not p.exists():
        time.sleep(0.35)
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        p.write_bytes(data)
        print(f"[fetch] {cache_name}: {len(data):,} bytes")
    return p.read_bytes()


def fetch_wikimedia_extract(cache_name: str, host: str, title: str) -> tuple[str, str, int, str]:
    url = (
        f"https://{host}/w/api.php?action=query&titles={urllib.parse.quote(title)}"
        f"&prop=extracts&explaintext=1&redirects=1&format=json"
    )
    raw_bytes = fetch_raw(cache_name, url)
    data = json.loads(raw_bytes.decode("utf-8"))
    pages = data.get("query", {}).get("pages", {})
    text = ""
    for _, page in pages.items():
        if page.get("extract"):
            text = page["extract"]
            break
    return text, url, len(raw_bytes), sha256_bytes(raw_bytes)


def extract_reagan_speech(raw_html: str) -> str:
    """Extract the speech body from the Ronald Reagan Presidential Library HTML page."""
    # Find the paragraph starting with 'Chancellor Kohl' or 'Thank you very much'
    m_start = re.search(r"Chancellor\s+Kohl,\s+Governing\s+Mayor\s+Diepgen", raw_html, re.IGNORECASE)
    if not m_start:
        m_start = re.search(r"We\s+come\s+to\s+Berlin", raw_html, re.IGNORECASE)
    m_end = re.search(r"Thank\s+you,\s+and\s+God\s+bless\s+you\s+all\.", raw_html, re.IGNORECASE)
    if m_start and m_end and m_end.end() > m_start.start():
        chunk = raw_html[m_start.start() : m_end.end()]
    else:
        chunk = raw_html
    # Remove page markers like (Pg. 636)
    chunk = re.sub(r"\(Pg\.\s*\d+\)", " ", chunk)
    # Strip HTML tags
    chunk = re.sub(r"<[^>]+>", " ", chunk)
    chunk = html.unescape(chunk)
    return re.sub(r"\s+", " ", chunk).strip()


def load_corpus() -> tuple[list[dict], list[dict]]:
    """Fetch and clean all external primary texts. Return (corpus_entries, failed_entries)."""
    entries: list[dict] = []
    failed: list[dict] = []

    def add_entry(
        key_id: str,
        title: str,
        category: str,
        lang: str,
        umlaut_mode: str,
        url: str,
        raw_bytes_len: int,
        raw_sha256: str,
        cleaned_az: str,
    ) -> None:
        entries.append(
            {
                "id": key_id,
                "title": title,
                "category": category,
                "lang": lang,
                "umlaut_mode": umlaut_mode,
                "url": url,
                "raw_bytes": raw_bytes_len,
                "raw_sha256": raw_sha256,
                "cleaned_chars": len(cleaned_az),
                "cleaned_sha256": sha256_bytes(cleaned_az.encode("ascii")),
                "text": cleaned_az,
            }
        )

    # 1. Carter Vol. II (1927) & Vol. III (1933) from Internet Archive
    ia_books = [
        (
            "carter_vol2_doran_1927",
            "Howard Carter, The Tomb of Tut-Ankh-Amen, Vol. II (1927, IA tomboftutankhame02cart)",
            "carter_vol2",
            "tomboftutankhame02cart_djvu.txt",
            "https://archive.org/download/tomboftutankhame02cart/tomboftutankhame02cart_djvu.txt",
        ),
        (
            "carter_vol2_ignca_1927",
            "Howard Carter, The Tomb of Tut-Ankh-Amen, Vol. II (1927, IA in.gov.ignca.17095)",
            "carter_vol2",
            "17095_djvu.txt",
            "https://archive.org/download/in.gov.ignca.17095/17095_djvu.txt",
        ),
        (
            "carter_vol3_ignca_1933",
            "Howard Carter, The Tomb of Tut-Ankh-Amen, Vol. III (1933, IA in.gov.ignca.17096)",
            "carter_vol3",
            "17096_djvu.txt",
            "https://archive.org/download/in.gov.ignca.17096/17096_djvu.txt",
        ),
        (
            "carter_vol3_dli_1933",
            "Howard Carter, The Tomb of Tut-Ankh-Amen, Vol. III (1933, IA in.ernet.dli.2015.106169)",
            "carter_vol3",
            "2015.106169.Tomb-Of-Tut-Ankh-Amen-Vol3_djvu.txt",
            "https://archive.org/download/in.ernet.dli.2015.106169/2015.106169.Tomb-Of-Tut-Ankh-Amen-Vol3_djvu.txt",
        ),
    ]
    for key_id, title, cat, cname, url in ia_books:
        try:
            rb = fetch_raw(cname, url)
            az = normalize_alpha(rb.decode("utf-8", errors="replace"), "strip")
            add_entry(key_id, title, cat, "EN", "N/A", url, len(rb), sha256_bytes(rb), az)
        except Exception as e:
            failed.append({"id": key_id, "url": url, "error": str(e)})

    # 2. Reagan 1987 "Tear down this wall" (Reagan Presidential Library)
    reagan_url = "https://www.reaganlibrary.gov/archives/speech/remarks-east-west-relations-brandenburg-gate-west-berlin"
    try:
        rb = fetch_raw("reagan_1987_berlin.html", reagan_url)
        speech_txt = extract_reagan_speech(rb.decode("utf-8", errors="replace"))
        assert "tear down this wall" in speech_txt.lower(), "Reagan speech extraction sanity check failed"
        az = normalize_alpha(speech_txt, "strip")
        add_entry(
            "reagan_1987_brandenburg_gate",
            "Ronald Reagan, Remarks at the Brandenburg Gate (June 12, 1987, Reagan Library)",
            "berlin_coldwar_speech",
            "EN",
            "N/A",
            reagan_url,
            len(rb),
            sha256_bytes(rb),
            az,
        )
    except Exception as e:
        failed.append({"id": "reagan_1987_brandenburg_gate", "url": reagan_url, "error": str(e)})

    # 3. Wikimedia primary speeches & Berlin / Weltzeituhr texts
    wiki_sources = [
        ("jfk_1963_ich_bin_ein_berliner", "John F. Kennedy, Ich bin ein Berliner (June 26, 1963, Wikisource)", "berlin_coldwar_speech", "EN", "en.wikisource.org", "Ich bin ein Berliner", "ws_jfk_1963.json"),
        ("berlin_declaration_1945", "Berlin Declaration (June 5, 1945, Four-Power Official Text, Wikisource)", "berlin_coldwar_official", "EN", "en.wikisource.org", "Berlin Declaration (1945)", "ws_berlin_1945.json"),
        ("weltzeituhr_en", "World Clock (Alexanderplatz) — English Reference Text", "weltzeituhr", "EN", "en.wikipedia.org", "World Clock (Alexanderplatz)", "wp_weltzeituhr_en.json"),
        ("weltzeituhr_de", "Weltzeituhr (Alexanderplatz) — German Reference Text", "weltzeituhr", "DE", "de.wikipedia.org", "Weltzeituhr (Alexanderplatz)", "wp_weltzeituhr_de.json"),
        ("berlin_wall_fall_1989_en", "Fall of the Berlin Wall (1989) — English Reference Text", "berlin_1989", "EN", "en.wikipedia.org", "Fall of the Berlin Wall", "wp_wall_1989_en.json"),
        ("berliner_mauer_1989_de", "Berliner Mauer / Mauerfall (1989) — German Reference Text", "berlin_1989", "DE", "de.wikipedia.org", "Mauerfall", "wp_mauer_1989_de.json"),
    ]
    for key_id, title, cat, lang, host, wtitle, cname in wiki_sources:
        try:
            txt, url, rlen, rsha = fetch_wikimedia_extract(cname, host, wtitle)
            if len(txt) < 100:
                failed.append({"id": key_id, "url": url, "error": f"Empty/short extract ({len(txt)} chars)"})
                continue
            if lang == "DE":
                az_ae = normalize_alpha(txt, "expand")
                az_sp = normalize_alpha(txt, "strip")
                add_entry(f"{key_id}_ae", f"{title} [AE/OE/UE/SS]", cat, "DE", "AE/OE/UE/SS", url, rlen, rsha, az_ae)
                add_entry(f"{key_id}_simple", f"{title} [A/O/U/S]", cat, "DE", "A/O/U/S", url, rlen, rsha, az_sp)
            else:
                az = normalize_alpha(txt, "strip")
                add_entry(key_id, title, cat, lang, "N/A", url, rlen, rsha, az)
        except Exception as e:
            failed.append({"id": key_id, "url": f"https://{host}/wiki/{wtitle}", "error": str(e)})

    return entries, failed


def required_crib_keys(ct: str) -> list[dict]:
    """Return the 12 (alpha, mode, orient) crib key requirements for a 97-char ciphertext.

    For `rev` orientation, matching (K_ene, K_bc) in reversed text T[::-1] at spacing 42
    is equivalent to matching (K_bc[::-1], K_ene[::-1]) in forward text T at spacing 42!
    Let's verify:
      If key_window = T[off : off+97][::-1]:
        key_window[21:34] == T[off+63 : off+76][::-1]  => T[off+63 : off+76] == K_ene[::-1]
        key_window[63:74] == T[off+23 : off+34][::-1]  => T[off+23 : off+34] == K_bc[::-1]
      Start of K_bc[::-1] in T is off+23; start of K_ene[::-1] in T is off+63.
      Spacing = (off+63) - (off+23) = 40! (Because len(K_ene)=13 != len(K_bc)=11: 97-34 - (97-74) = 63 - 23 = 40!)
    GOOD CATCH! To avoid any off-by-2 spacing bugs, we simply scan T_fwd with (K_ene, K_bc, delta=42)
    and T_rev = T[::-1] with (K_ene, K_bc, delta=42)!
    """
    ct_ene = ct[ENE_START : ENE_START + len(ENE_TEXT)]
    ct_bc = ct[BC_START : BC_START + len(BC_TEXT)]
    reqs: list[dict] = []
    for aname, alpha in ALPHABETS.items():
        for mode in MODES:
            k_ene = recover_key_stream(ct_ene, ENE_TEXT, alpha, mode)
            k_bc = recover_key_stream(ct_bc, BC_TEXT, alpha, mode)
            for orient in ("fwd", "rev"):
                reqs.append(
                    {
                        "label": f"{aname}/{MODE_SHORT[mode]}/{orient}",
                        "alpha": aname,
                        "mode": mode,
                        "orient": orient,
                        "k_ene": k_ene,
                        "k_bc": k_bc,
                        "k_ene_arr": np.frombuffer(k_ene.encode("ascii"), dtype=np.uint8) - 65,
                        "k_bc_arr": np.frombuffer(k_bc.encode("ascii"), dtype=np.uint8) - 65,
                    }
                )
    return reqs


def hamming_scores(t_arr: np.ndarray, pat: np.ndarray) -> np.ndarray:
    """Return uint8 array of exact-position match counts for every start i in 0..len(t)-len(pat)."""
    m = len(pat)
    n_pos = len(t_arr) - m + 1
    if n_pos <= 0:
        return np.empty(0, dtype=np.uint8)
    s = (t_arr[0:n_pos] == pat[0]).astype(np.uint8)
    for k in range(1, m):
        s += (t_arr[k : n_pos + k] == pat[k]).astype(np.uint8)
    return s


def indel1_at_pos(t_arr: np.ndarray, pos: int, pat: np.ndarray) -> int:
    """Exact 0/1-indel max match count of `pat` (len m) at single start `pos`."""
    m = len(pat)
    if pos < 0 or pos + m >= len(t_arr):
        return 0
    # 0-indel prefix sums
    pref = [0] * (m + 1)
    for k in range(m):
        pref[k + 1] = pref[k] + (1 if t_arr[pos + k] == pat[k] else 0)
    best = pref[m]
    # 1-insertion in T
    suff_ins = 0
    for s in range(m - 1, 0, -1):
        if t_arr[pos + s + 1] == pat[s]:
            suff_ins += 1
        v = pref[s] + suff_ins
        if v > best:
            best = v
    # 1-deletion in T
    suff_del = 0
    for s in range(m - 2, 0, -1):
        if t_arr[pos + s] == pat[s + 1]:
            suff_del += 1
        v = pref[s] + suff_del
        if v > best:
            best = v
    return best


def indel1_upper_bound(h0: np.ndarray, m: int) -> np.ndarray:
    """Exact mathematical upper bound on indel1_scores from 0-indel Hamming array h0.

    Proof:
      - 0-indel: h0[i]
      - 1-ins at split s: pref[s] <= h0[i], suff_ins[s] <= h0[i+1] => sum <= h0[i] + h0[i+1]
      - 1-del at split s: pref[s] <= h0[i], suff_del[s] <= h0[i-1] => sum <= h0[i] + h0[i-1]
    """
    n = len(h0)
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    adj_max = np.empty(n, dtype=np.uint8)
    adj_max[0] = m
    if n > 1:
        adj_max[-1] = m
    if n > 2:
        np.maximum(h0[:-2], h0[2:], out=adj_max[1:-1])
    ub = h0 + adj_max
    np.minimum(ub, m, out=ub)
    return ub


def rolling_max_window(arr: np.ndarray, start_shift: int, end_shift: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """For each i in 0..length-1, return max(arr[i + d]) and argmax d for d in [start_shift..end_shift]."""
    best_val = arr[start_shift : start_shift + length].copy()
    best_d = np.full(length, start_shift, dtype=np.int16)
    for d in range(start_shift + 1, end_shift + 1):
        sl = arr[d : d + length]
        mask = sl > best_val
        best_val = np.where(mask, sl, best_val)
        best_d = np.where(mask, d, best_d)
    return best_val, best_d


def scan_text_all_modes(
    text_str: str,
    t_fwd: np.ndarray,
    t_rev: np.ndarray,
    reqs: list[dict],
    with_details: bool = True,
) -> dict:
    """Scan one text across all 12 modes for exact, fuzzy-spacing, and fuzzy-indel matches."""
    L = len(t_fwd)
    best_exact_pair = 0
    best_win_pair = 0
    best_indel_pair = 0
    best_ene_ham = 0
    best_bc_ham = 0
    exact_ene_hits: list[dict] = []
    exact_bc_hits: list[dict] = []
    exact_pair_hits: list[dict] = []
    best_win_info: dict = {}
    best_indel_info: dict = {}

    if L < 97:
        return {
            "best_exact_pair": 0,
            "best_win_pair": 0,
            "best_indel_pair": 0,
            "best_ene_ham": 0,
            "best_bc_ham": 0,
            "exact_ene_hits": [],
            "exact_bc_hits": [],
            "exact_pair_hits": [],
        }

    for req in reqs:
        t_arr = t_fwd if req["orient"] == "fwd" else t_rev
        h_ene = hamming_scores(t_arr, req["k_ene_arr"])
        h_bc = hamming_scores(t_arr, req["k_bc_arr"])

        max_e = int(h_ene.max())
        max_b = int(h_bc.max())
        if max_e > best_ene_ham:
            best_ene_ham = max_e
        if max_b > best_bc_ham:
            best_bc_ham = max_b

        if with_details:
            if max_e == 13:
                for pos in np.where(h_ene == 13)[0][:5]:
                    exact_ene_hits.append({"mode": req["label"], "offset": int(pos)})
            if max_b == 11:
                for pos in np.where(h_bc == 11)[0][:5]:
                    exact_bc_hits.append({"mode": req["label"], "offset": int(pos)})

        # Exact spacing delta=42
        n_ex = min(len(h_ene), len(h_bc) - EXACT_DELTA)
        if n_ex > 0:
            pair_ex = h_ene[:n_ex] + h_bc[EXACT_DELTA : EXACT_DELTA + n_ex]
            m_ex = int(pair_ex.max())
            if m_ex > best_exact_pair:
                best_exact_pair = m_ex
            if with_details and m_ex == 24:
                for pos in np.where(pair_ex == 24)[0][:5]:
                    exact_pair_hits.append({"mode": req["label"], "offset": int(pos)})

        # Fuzzy spacing delta in 39..45 (Hamming)
        n_win = min(len(h_ene), len(h_bc) - DELTA_MAX)
        if n_win > 0:
            bc_wmax, bc_wd = rolling_max_window(h_bc, DELTA_MIN, DELTA_MAX, n_win)
            pair_w = h_ene[:n_win] + bc_wmax
            idx_w = int(np.argmax(pair_w))
            m_w = int(pair_w[idx_w])
            if m_w > best_win_pair:
                best_win_pair = m_w
                if with_details:
                    d_best = int(bc_wd[idx_w])
                    t_src = text_str if req["orient"] == "fwd" else text_str[::-1]
                    best_win_info = {
                        "score": m_w,
                        "mode": req["label"],
                        "offset_ene": idx_w,
                        "delta": d_best,
                        "ene_score": int(h_ene[idx_w]),
                        "bc_score": int(bc_wmax[idx_w]),
                        "text_ene": t_src[idx_w : idx_w + 13],
                        "req_ene": req["k_ene"],
                        "text_bc": t_src[idx_w + d_best : idx_w + d_best + 11],
                        "req_bc": req["k_bc"],
                    }

        # Fuzzy spacing delta in 39..45 + 1-char indel (exact via mathematical upper-bound pruning)
        if best_win_pair > best_indel_pair:
            best_indel_pair = best_win_pair
            if with_details and best_win_info:
                best_indel_info = {
                    "score": best_win_info["score"],
                    "mode": best_win_info["mode"],
                    "offset_ene": best_win_info["offset_ene"],
                    "delta": best_win_info["delta"],
                    "ene_indel_score": best_win_info["ene_score"],
                    "bc_indel_score": best_win_info["bc_score"],
                    "text_ene_window": best_win_info["text_ene"],
                    "req_ene": best_win_info["req_ene"],
                    "text_bc_window": best_win_info["text_bc"],
                    "req_bc": best_win_info["req_bc"],
                }

        ub_ene = indel1_upper_bound(h_ene, 13)
        ub_bc = indel1_upper_bound(h_bc, 11)
        n_in = min(len(ub_ene) - 1, len(ub_bc) - 1 - DELTA_MAX)
        if n_in > 0:
            ub_bc_wmax, _ = rolling_max_window(ub_bc, DELTA_MIN, DELTA_MAX, n_in)
            ub_pair = ub_ene[:n_in] + ub_bc_wmax
            cand_positions = np.where(ub_pair > best_indel_pair)[0]
            if len(cand_positions) > 0:
                # Sort descending by upper bound so threshold rises immediately
                order = np.argsort(ub_pair[cand_positions])[::-1]
                k_ene_arr = req["k_ene_arr"]
                k_bc_arr = req["k_bc_arr"]
                for idx_c in cand_positions[order]:
                    i_pos = int(idx_c)
                    if int(ub_pair[i_pos]) <= best_indel_pair:
                        break
                    s_ene = indel1_at_pos(t_arr, i_pos, k_ene_arr)
                    if s_ene + int(ub_bc_wmax[i_pos]) <= best_indel_pair:
                        continue
                    best_bc_here = -1
                    best_d_here = EXACT_DELTA
                    for d in range(DELTA_MIN, DELTA_MAX + 1):
                        if s_ene + int(ub_bc[i_pos + d]) <= best_indel_pair:
                            continue
                        s_bc = indel1_at_pos(t_arr, i_pos + d, k_bc_arr)
                        if s_bc > best_bc_here:
                            best_bc_here = s_bc
                            best_d_here = d
                    if best_bc_here >= 0 and s_ene + best_bc_here > best_indel_pair:
                        best_indel_pair = s_ene + best_bc_here
                        if with_details:
                            t_src = text_str if req["orient"] == "fwd" else text_str[::-1]
                            best_indel_info = {
                                "score": best_indel_pair,
                                "mode": req["label"],
                                "offset_ene": i_pos,
                                "delta": best_d_here,
                                "ene_indel_score": s_ene,
                                "bc_indel_score": best_bc_here,
                                "text_ene_window": t_src[i_pos : i_pos + 14],
                                "req_ene": req["k_ene"],
                                "text_bc_window": t_src[i_pos + best_d_here : i_pos + best_d_here + 12],
                                "req_bc": req["k_bc"],
                            }

    out = {
        "best_exact_pair": best_exact_pair,
        "best_win_pair": best_win_pair,
        "best_indel_pair": best_indel_pair,
        "best_ene_ham": best_ene_ham,
        "best_bc_ham": best_bc_ham,
    }
    if with_details:
        out["exact_ene_hits"] = exact_ene_hits
        out["exact_bc_hits"] = exact_bc_hits
        out["exact_pair_hits"] = exact_pair_hits
        out["best_win_hit"] = best_win_info
        out["best_indel_hit"] = best_indel_info
    return out


def run_synthetic_positive_controls(entries: list[dict]) -> dict:
    """Verify 100% exact AND 1-indel+spacing-shift detection on real fetched primary texts."""
    rng = random.Random(20261207)
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(SIZE)]
    for start, word in CRIBS.items():
        for i, ch in enumerate(word):
            pt_chars[start + i] = ch
    fake_pt = "".join(pt_chars)
    id_perm = list(range(SIZE))

    # Find Carter Vol II and a German Weltzeituhr text
    carter2 = next(e for e in entries if e["id"] == "carter_vol2_doran_1927")
    welt_de = next(e for e in entries if e["id"] == "weltzeituhr_de_ae")

    # Test 1: Exact running key from Carter Vol II (offset 50,000, KRY/vig/fwd)
    off1 = 50000
    key1 = carter2["text"][off1 : off1 + SIZE]
    ct1 = encrypt_direct(fake_pt, key1, id_perm, "rk_then_trans", "fwd", KRYPTOS_ALPHABET, "vigenere")
    reqs1 = required_crib_keys(ct1)
    t_fwd1 = np.frombuffer(carter2["text"].encode("ascii"), dtype=np.uint8) - 65
    t_rev1 = t_fwd1[::-1].copy()
    r1 = scan_text_all_modes(carter2["text"], t_fwd1, t_rev1, reqs1, with_details=True)
    assert r1["best_exact_pair"] == 24, f"Synth exact test failed: {r1}"
    assert any(
        h["mode"] == "KRY/vig/fwd" and h["offset"] == off1 + ENE_START
        for h in r1["exact_pair_hits"]
    ), f"Synth exact offset mismatch: {r1['exact_pair_hits']}"

    # Test 2: OCR-corrupted German Weltzeituhr key (1-char insertion inside ENE key + 1-char deletion between cribs -> delta=41, STD/beau/rev)
    off2 = 500
    raw_excerpt = welt_de["text"][off2 : off2 + SIZE]
    # Simulate a 1-char OCR insertion in the book text inside the ENE key window (at relative pos 27)
    # and a 1-char OCR deletion between ENE and BC (at relative pos 45), so the true key has 1-indel & delta shift!
    corrupted_key_97 = (
        raw_excerpt[:27]
        + raw_excerpt[28:45]  # skipped 1 char -> book has 1 extra char inside ENE!
        + "X"                 # inserted 1 char -> book is 1 char shorter between ENE and BC!
        + raw_excerpt[45 : SIZE]
    )[:SIZE]
    ct2 = encrypt_direct(fake_pt, corrupted_key_97, id_perm, "rk_then_trans", "rev", STD_ALPHABET, "beaufort")
    reqs2 = required_crib_keys(ct2)
    t_fwd2 = np.frombuffer(welt_de["text"].encode("ascii"), dtype=np.uint8) - 65
    t_rev2 = t_fwd2[::-1].copy()
    r2 = scan_text_all_modes(welt_de["text"], t_fwd2, t_rev2, reqs2, with_details=True)
    # Exact Hamming fails (< 24), while fuzzy+indel recovers >= 23/24!
    assert r2["best_exact_pair"] < 24, "Corrupted key should not be an exact 24/24 match"
    assert r2["best_indel_pair"] >= 23, f"Synth indel+shift test failed: {r2}"
    assert r2["best_indel_hit"]["mode"] == "STD/beau/rev", f"Synth indel mode mismatch: {r2['best_indel_hit']}"

    print(
        f"[synth] PASS: Carter Vol II exact 24/24 detected at offset {off1 + ENE_START}; "
        f"Weltzeituhr DE indel+shift detected {r2['best_indel_pair']}/24 "
        f"(vs exact {r2['best_exact_pair']}/24, delta={r2['best_indel_hit']['delta']})"
    )
    return {
        "carter_vol2_exact_KRY_vig_fwd": {
            "source_id": carter2["id"],
            "true_offset_ene": off1 + ENE_START,
            "best_exact_pair": r1["best_exact_pair"],
            "exact_pair_hits": r1["exact_pair_hits"],
            "passed": True,
        },
        "weltzeituhr_de_indel_shift_STD_beau_rev": {
            "source_id": welt_de["id"],
            "best_exact_pair": r2["best_exact_pair"],
            "best_win_pair": r2["best_win_pair"],
            "best_indel_pair": r2["best_indel_pair"],
            "best_indel_hit": r2["best_indel_hit"],
            "passed": True,
        },
    }


def main() -> None:
    t0 = time.time()
    print("=== Part 2: External Primary Texts Running-Key Exact & Fuzzy Scan ===")

    entries, failed = load_corpus()
    print(f"[corpus] Loaded {len(entries)} cleaned texts ({sum(e['cleaned_chars'] for e in entries):,} total A-Z chars); failed={len(failed)}")
    for e in entries:
        print(f"  - {e['id']:32s}: {e['cleaned_chars']:8,d} chars | {e['umlaut_mode']:11s} | sha256={e['cleaned_sha256'][:12]}...")

    # 1. Synthetic positive controls
    synth_res = run_synthetic_positive_controls(entries)

    # 2. Prebuild uint8 arrays for each text
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for e in entries:
        f = np.frombuffer(e["text"].encode("ascii"), dtype=np.uint8) - 65
        arrays[e["id"]] = (f, f[::-1].copy())

    # 3. Scan actual K4 across all texts & 12 modes
    k4_reqs = required_crib_keys(K4_CIPHERTEXT)
    k4_scans: dict[str, dict] = {}
    for e in entries:
        f, r = arrays[e["id"]]
        k4_scans[e["id"]] = scan_text_all_modes(e["text"], f, r, k4_reqs, with_details=True)

    # 4. 100-trial shuffle negative control across all texts & 12 modes
    n_shuffles = 100
    rng = random.Random(20261207)
    base_ct = list(K4_CIPHERTEXT)
    null_stats: dict[str, dict[str, list[int]]] = {
        e["id"]: {"exact": [], "win": [], "indel": []} for e in entries
    }
    global_null = {"exact": [], "win": [], "indel": []}

    t_shuf = time.time()
    for s_idx in range(n_shuffles):
        sh = base_ct[:]
        rng.shuffle(sh)
        sh_reqs = required_crib_keys("".join(sh))
        g_ex = 0
        g_win = 0
        g_in = 0
        for e in entries:
            f, r = arrays[e["id"]]
            res = scan_text_all_modes(e["text"], f, r, sh_reqs, with_details=False)
            null_stats[e["id"]]["exact"].append(res["best_exact_pair"])
            null_stats[e["id"]]["win"].append(res["best_win_pair"])
            null_stats[e["id"]]["indel"].append(res["best_indel_pair"])
            if res["best_exact_pair"] > g_ex:
                g_ex = res["best_exact_pair"]
            if res["best_win_pair"] > g_win:
                g_win = res["best_win_pair"]
            if res["best_indel_pair"] > g_in:
                g_in = res["best_indel_pair"]
        global_null["exact"].append(g_ex)
        global_null["win"].append(g_win)
        global_null["indel"].append(g_in)
        if (s_idx + 1) % 25 == 0:
            print(f"[null] {s_idx + 1}/{n_shuffles} shuffles done ({time.time() - t_shuf:.1f}s)")

    def summarize_null(obs: int, arr: list[int]) -> dict:
        a = np.array(arr, dtype=np.float64)
        mean = float(a.mean())
        std = float(a.std(ddof=1)) if len(a) > 1 else 1e-9
        p_emp = float((1 + np.sum(a >= obs)) / (len(a) + 1))
        return {
            "k4_obs": obs,
            "null_mean": round(mean, 3),
            "null_std": round(std, 3),
            "null_max": int(a.max()),
            "p_empirical": round(p_emp, 4),
        }

    text_results: list[dict] = []
    for e in entries:
        k4r = k4_scans[e["id"]]
        ns = null_stats[e["id"]]
        text_results.append(
            {
                "id": e["id"],
                "title": e["title"],
                "category": e["category"],
                "lang": e["lang"],
                "umlaut_mode": e["umlaut_mode"],
                "url": e["url"],
                "raw_bytes": e["raw_bytes"],
                "raw_sha256": e["raw_sha256"],
                "cleaned_chars": e["cleaned_chars"],
                "cleaned_sha256": e["cleaned_sha256"],
                "k4_scan": k4r,
                "significance": {
                    "exact_delta42": summarize_null(k4r["best_exact_pair"], ns["exact"]),
                    "fuzzy_delta39_45": summarize_null(k4r["best_win_pair"], ns["win"]),
                    "fuzzy_indel1_delta39_45": summarize_null(k4r["best_indel_pair"], ns["indel"]),
                },
            }
        )

    global_k4 = {
        "exact": max(r["k4_scan"]["best_exact_pair"] for r in text_results),
        "win": max(r["k4_scan"]["best_win_pair"] for r in text_results),
        "indel": max(r["k4_scan"]["best_indel_pair"] for r in text_results),
    }
    global_sig = {
        "exact_delta42": summarize_null(global_k4["exact"], global_null["exact"]),
        "fuzzy_delta39_45": summarize_null(global_k4["win"], global_null["win"]),
        "fuzzy_indel1_delta39_45": summarize_null(global_k4["indel"], global_null["indel"]),
    }

    elapsed = round(time.time() - t0, 2)
    payload = {
        "elapsed_seconds": elapsed,
        "n_texts": len(entries),
        "total_cleaned_chars": sum(e["cleaned_chars"] for e in entries),
        "n_modes": len(k4_reqs),
        "modes": [r["label"] for r in k4_reqs],
        "n_shuffles": n_shuffles,
        "failed_sources": failed,
        "synthetic_positive_controls": synth_res,
        "global_corpus_significance": global_sig,
        "texts": text_results,
    }

    out_path = OUT_DIR / "part2_results.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== Part 2 Summary (elapsed {elapsed:.2f}s) ===")
    for r in text_results:
        s_ex = r["significance"]["exact_delta42"]
        s_wi = r["significance"]["fuzzy_delta39_45"]
        s_in = r["significance"]["fuzzy_indel1_delta39_45"]
        print(
            f"  {r['id']:32s} ({r['cleaned_chars']:7,d} ch) | "
            f"ex={s_ex['k4_obs']:2d} (null {s_ex['null_mean']:4.1f}, p={s_ex['p_empirical']:.3f}) | "
            f"win={s_wi['k4_obs']:2d} (null {s_wi['null_mean']:4.1f}, p={s_wi['p_empirical']:.3f}) | "
            f"indel={s_in['k4_obs']:2d} (null {s_in['null_mean']:4.1f}, p={s_in['p_empirical']:.3f})"
        )
    print(
        f"\n[GLOBAL] exact={global_sig['exact_delta42']['k4_obs']}/24 (p={global_sig['exact_delta42']['p_empirical']}), "
        f"win={global_sig['fuzzy_delta39_45']['k4_obs']}/24 (p={global_sig['fuzzy_delta39_45']['p_empirical']}), "
        f"indel={global_sig['fuzzy_indel1_delta39_45']['k4_obs']}/24 (p={global_sig['fuzzy_indel1_delta39_45']['p_empirical']})"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
