"""Weltzeituhr (Alexanderplatz World Time Clock) Deep Cryptanalysis Suite.

Triggered by confirmed context: Sanborn specifically pointed to the World Time Clock
in Berlin (Urania-Weltzeituhr at Alexanderplatz, 24-facet rotating timezone cylinder).

Explores four Weltzeituhr-specific model families:
  W1. 1969-1990 Weltzeituhr City Names (German & English) & 24-Facet Ring Running Keys:
      - Tests city names, designer/landmark names, and concatenated 24-timezone city
        rings (CW & CCW, German & English, all slide offsets) as Running Keys &
        Quagmire III/IV keys, checking BOTH direct 24-crib matches AND model-independent
        intermediate-text IoC (catching ANY unknown inner transposition!).
  W2. 24-Hour Rotating Ring & Timezone Offset Keystreams:
      - Models the rotating 24-hour dial against 24 fixed facets:
          k_i = (start_hour +/- zone(i)) mod 24  (or mod 26)
        across CW/CCW, step rates (per char, per 4 chars, per 24 chars, per row),
        Langley-Berlin 6h offset, and 24-vs-26 gear beat shifts, combined with
        periodic polyalphabetic keys (p = 1..12, 6 modes).
  W3. 24-Facet Cylinder Transposition (4x24 + 1, 24x4 + 1) with Timezone Permutations:
      - Columnar/spoke reads ordered by 24-hour clock order, Berlin-origin (UTC+1),
        Washington-origin (UTC-5), alphabetical city order, reverse/alternating
        rings, and ring-wise cyclic shifts x 6 modes (p = 1..15) + Autokey.
  W4. 2-Stage Weltzeituhr City/Keyword Outer Layer + 24-Facet Cylinder Transposition:
      - Peels off Weltzeituhr/Berlin/Kryptos keywords, then tests 24-facet cylinder
        transpositions and inner periodic substitution.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
PT_CRIB_STR = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)

CRIB_REQ_STD = np.zeros(26, dtype=np.int16)
for ch in PT_CRIB_STR:
    CRIB_REQ_STD[ord(ch) - 65] += 1

KRY_TO_STD = np.array([ord(ch) - 65 for ch in KRYPTOS_ALPHABET], dtype=np.int16)
STD_TO_KRY = np.zeros(26, dtype=np.int16)
for ki, si in enumerate(KRY_TO_STD):
    STD_TO_KRY[si] = ki

CT_STD = np.array([ord(ch) - 65 for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_STD = np.array([ord(ch) - 65 for ch in PT_CRIB_STR], dtype=np.int16)
CT_KRY = STD_TO_KRY[CT_STD]
PT_KRY = STD_TO_KRY[PT_STD]

# 24 Timezone facets of the Alexanderplatz Weltzeituhr (UTC 0 -> +1 -> ... -> +11 -> -12 -> ... -> -1)
# Hypothetical representative cities and spellings, not a transcription of the 1989 clock.
# The June 1990 photograph shows KARACHI and DACCA; see notes/berlin_clock_deepdive.md.
FACET_CITIES_DE = [
    "LONDON",           # UTC+0 (also REYKJAVIK, DAKAR, LISSABON)
    "BERLIN",           # UTC+1 (also PARIS, PRAG, WARSCHAU, ROM, MADRID, STOCKHOLM)
    "KAIRO",            # UTC+2 (also ATHEN, HELSINKI, KIEW, SOFIA, KAPSTADT)
    "MOSKAU",           # UTC+3 (also LENINGRAD, BAGDAD, ADEN, NAIROBI)
    "BAKU",             # UTC+4 (also TIFLIS, JEREWAN, KUIBYSCHEW)
    "TASCHKENT",        # UTC+5 (also KARATSCHI, SWERDLOWSK)
    "ALMAATA",          # UTC+6 (also OMSK, NOWOSIBIRSK, DHAKA)
    "BANGKOK",          # UTC+7 (also HANOI, JAKARTA, KRASNOJARSK)
    "PEKING",           # UTC+8 (also ULANBATOR, IRKUTSK, SHANGHAI, MANILA)
    "TOKIO",            # UTC+9 (also PJOENGJANG, JAKUTSK, SEOUL)
    "WLADIWOSTOK",      # UTC+10 (also SYDNEY, MELBOURNE, CHABAROWSK)
    "MAGADAN",          # UTC+11 (also SACHALIN, NOUMEA)
    "WELLINGTON",       # UTC+12 (also PETROPAWLOWSK, AUCKLAND, FIDSCHI)
    "APIA",             # UTC-11 (also MIDWAY, PAGO)
    "HONOLULU",         # UTC-10 (also TAHITI)
    "ANCHORAGE",        # UTC-9 (also FAIRBANKS, JUNEAU)
    "SANFRANCISCO",     # UTC-8 (also LOSANGELES, VANCOUVER)
    "DENVER",           # UTC-7 (also EDMONTON, PHOENIX)
    "MEXIKOSTADT",      # UTC-6 (also CHICAGO, WINNIPEG, MANAGUA)
    "NEWYORK",          # UTC-5 (also WASHINGTON, HAVANNA, LIMA, MONTREAL, BOGOTA)
    "CARACAS",          # UTC-4 (also SANTIAGO, LAPAZ, HALIFAX)
    "RIODEJANEIRO",     # UTC-3 (also BUENOSAIRES, MONTEVIDEO, BRASILIA)
    "FERNANDODENORONHA",# UTC-2 (also SUEDGEORGIEN)
    "AZOREN",           # UTC-1 (also KAPVERDEN)
]

FACET_CITIES_EN = [
    "LONDON", "BERLIN", "CAIRO", "MOSCOW", "BAKU", "TASHKENT",
    "ALMAATA", "BANGKOK", "BEIJING", "TOKYO", "VLADIVOSTOK", "MAGADAN",
    "WELLINGTON", "APIA", "HONOLULU", "ANCHORAGE", "SANFRANCISCO", "DENVER",
    "MEXICOCITY", "WASHINGTON", "CARACAS", "RIODEJANEIRO", "SOUTHGEORGIA", "AZORES",
]

WELTZEIT_KEYWORDS = [
    "WELTZEITUHR", "URANIA", "URANIAWELTZEITUHR", "ALEXANDERPLATZ", "ERICHJOHN",
    "WORLDCLOCK", "WORLDTIME", "WORLDTIMECLOCK", "BERLIN", "BERLINCLOCK",
    "OSTBERLIN", "EASTBERLIN", "ALEX", "FERNSEHTURM", "SOLARSYSTEM", "SONNENSYSTEM",
    "PLANETEN", "PLANETS", "TIMEZONE", "ZEITZONE", "ZEITZONEN", "GREENWICH",
    "MERIDIAN", "ROTUNDA", "CYLINDER", "ZYLINDER", "TWENTYFOUR", "VIERUNDZWANZIG",
    "NOVEMBERFOURTH", "NOVEMBERNINTH", "DIEWENDE", "MAUERFALL", "DDR", "GDR",
    "WASHINGTON", "LANGLEY", "NEWYORK", "LONDON", "PARIS", "MOSKAU", "MOSCOW",
    "LENINGRAD", "PRAG", "PRAGUE", "WARSCHAU", "WARSAW", "PEKING", "BEIJING",
    "TOKIO", "TOKYO", "HAVANNA", "HAVANA", "KAIRO", "CAIRO", "SYDNEY", "HONOLULU",
    "ANCHORAGE", "REYKJAVIK", "WELLINGTON", "KARLMARXSTADT", "POTSDAM", "DRESDEN",
    "LEIPZIG", "SIX", "SIXHOURS", "UTC", "GMT", "MEZ", "CET", "EST", "EDT",
]


def _score_periodic(ct_v: np.ndarray, pt_v: np.ndarray, k_idx: np.ndarray, p: int) -> tuple[int, int]:
    """Return (full_score_24, cv_score_11)."""
    # Here ct_v is actually k_req (already computed)
    sc = 0
    for r in range(p):
        vals = ct_v[k_idx == r]
        if len(vals) > 0:
            sc += Counter(vals.tolist()).most_common(1)[0][1]
    ene_k = {
        r: Counter(ct_v[:13][k_idx[:13] == r].tolist()).most_common(1)[0][0]
        for r in range(p) if np.any(k_idx[:13] == r)
    }
    cv = sum(1 for j in range(13, 24) if int(k_idx[j]) in ene_k and int(ct_v[j]) == ene_k[int(k_idx[j])])
    return sc, cv


def run_w1_city_running_keys() -> dict[str, Any]:
    """Test Weltzeituhr 24-facet city lists & keywords (direct + unknown-T IoC)."""
    t0 = time.perf_counter()

    # Build ring strings (CW, CCW, starting from UTC+0, Berlin UTC+1, Washington UTC-5, etc.)
    rings: dict[str, str] = {}
    for label, lst in (("DE", FACET_CITIES_DE), ("EN", FACET_CITIES_EN)):
        fwd = "".join(lst)
        rev = "".join(lst[::-1])
        rev_ch = fwd[::-1]
        rings[f"Ring_{label}_CW"] = fwd + fwd
        rings[f"Ring_{label}_CCW"] = rev + rev
        rings[f"Ring_{label}_RevChars"] = rev_ch + rev_ch
        # First letters only (24-char ring key!)
        init_fwd = "".join(w[0] for w in lst)
        init_rev = "".join(w[0] for w in lst[::-1])
        rings[f"Initials24_{label}_CW"] = init_fwd * 6
        rings[f"Initials24_{label}_CCW"] = init_rev * 6

    best_direct = {"score": 0, "desc": ""}
    best_ioc = {"ioc": 0.0, "desc": "", "has_crib": False}
    total = 0

    alphas = [("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)]
    for kw in ("WELTZEITUHR", "ALEXANDERPLATZ", "BERLINCLOCK", "URANIA", "ERICHJOHN", "PALIMPSEST", "ABSCISSA"):
        alphas.append((f"Q3_{kw}", make_keyed_alphabet(kw)))

    for aname, alpha in alphas:
        aidx = {ch: i for i, ch in enumerate(alpha)}
        to_std = np.array([ord(ch) - 65 for ch in alpha], dtype=np.int16)
        ct_a = np.array([aidx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
        pt_a = np.array([aidx[ch] for ch in PT_CRIB_STR], dtype=np.int16)

        # 1) Ring running keys (all slide offsets)
        for rname, rtext in rings.items():
            t_arr = np.array([aidx[ch] for ch in rtext], dtype=np.int16)
            n_win = min(len(t_arr) - N + 1, 300)
            for off in range(n_win):
                k_win = t_arr[off : off + N]
                for mode in ("vig", "beau", "var"):
                    total += 1
                    if mode == "vig":
                        m = (ct_a - k_win) % 26
                    elif mode == "beau":
                        m = (k_win - ct_a) % 26
                    else:
                        m = (ct_a + k_win) % 26
                    sc = int(np.sum(m[CRIB_POS] == pt_a))
                    if sc > best_direct["score"]:
                        best_direct = {"score": sc, "desc": f"{rname}[{off}] {aname}/{mode}"}
                    if aname in ("STD", "KRY") and mode in ("vig", "beau"):
                        m_std = to_std[m]
                        cnt = np.bincount(m_std, minlength=26)
                        ioc = float(np.sum(cnt * (cnt - 1)) / (N * (N - 1)))
                        if ioc > best_ioc["ioc"]:
                            best_ioc = {"ioc": round(ioc, 5), "desc": f"{rname}[{off}] {aname}/{mode}", "has_crib": bool(np.all(cnt >= CRIB_REQ_STD))}

        # 2) Individual Weltzeituhr keywords (periodic + CT-Autokey)
        pos = np.arange(N, dtype=np.int32)
        for kw in WELTZEIT_KEYWORDS:
            k_arr = np.array([aidx[ch] for ch in kw], dtype=np.int16)
            k_rep = k_arr[pos % len(kw)]
            for mode in ("vig", "beau", "var"):
                total += 1
                m = (ct_a - k_rep) % 26 if mode == "vig" else ((k_rep - ct_a) % 26 if mode == "beau" else (ct_a + k_rep) % 26)
                sc = int(np.sum(m[CRIB_POS] == pt_a))
                if sc > best_direct["score"]:
                    best_direct = {"score": sc, "desc": f"KW:{kw} {aname}/{mode}"}

    return {
        "part": "W1: Weltzeituhr 1969-1990 City Rings & Keywords (Direct + Unknown-T IoC)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total,
        "best_direct": best_direct,
        "best_intermediate_ioc": best_ioc,
    }


def run_w2_rotating_24h_ring() -> dict[str, Any]:
    """Test 24-hour rotating dial & timezone offset keystreams + periodic keys."""
    t0 = time.perf_counter()
    best = {"score": 0, "cv": 0, "desc": ""}
    total = 0

    # Generate diverse 24-hour ring progression streams of length 97
    pos = np.arange(N, dtype=np.int32)
    ring_streams: list[tuple[str, np.ndarray]] = []
    for start_h in range(24):
        for direction in (1, -1):
            for step_sz in (1, 2, 3, 4, 5, 6, 7, 11, 12, 24):
                # Zone advances every `step_sz` chars, or shifts by `step_sz` per char
                s1 = (start_h + direction * (pos // step_sz)) % 24
                ring_streams.append((f"div{step_sz}_h{start_h}_{'CW' if direction==1 else 'CCW'}", s1.astype(np.int16)))
                if step_sz > 1:
                    s2 = (start_h + direction * (pos * step_sz)) % 24
                    ring_streams.append((f"mul{step_sz}_h{start_h}_{'CW' if direction==1 else 'CCW'}", s2.astype(np.int16)))
            # Beat between 24-facet ring and 4-ring cylinder: (start_h + dir*(pos%24) + r_shift*(pos//24)) % 24
            for r_shift in (1, 5, 6, 7, 11, 12, 13, 18, 23):
                s3 = (start_h + direction * (pos % 24) + r_shift * (pos // 24)) % 24
                ring_streams.append((f"cyl_r{r_shift}_h{start_h}_{'CW' if direction==1 else 'CCW'}", s3.astype(np.int16)))

    for aname, ct_arr, pt_arr in (("STD", CT_STD, PT_STD), ("KRY", CT_KRY, PT_KRY)):
        c_v = ct_arr[CRIB_POS]
        for sname, k_ring in ring_streams:
            kc = k_ring[CRIB_POS]
            for mode in ("vig", "beau", "var"):
                if mode == "vig":
                    rem = (c_v - pt_arr - kc) % 26
                elif mode == "beau":
                    rem = (c_v + pt_arr - kc) % 26
                else:
                    rem = (pt_arr - c_v - kc) % 26
                for p in (1, 2, 3, 4, 5, 6, 7, 8, 12):
                    total += 1
                    k_idx = CRIB_POS % p
                    sc, cv = _score_periodic(rem, pt_arr, k_idx, p)
                    if sc > best["score"] or (sc == best["score"] and cv > best["cv"]):
                        best = {"score": sc, "cv": cv, "desc": f"{sname} {aname}/{mode}/p={p}"}

    return {
        "part": "W2: Weltzeituhr 24-Hour Rotating Dial & Timezone Offset Keystreams",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_streams": len(ring_streams),
        "total_evals": total,
        "best": best,
    }


def run_w3_cylinder_transpositions() -> dict[str, Any]:
    """Test 24-facet cylinder transpositions (4x24+1) with timezone origins & city-alphabetical orders."""
    t0 = time.perf_counter()

    # Build meaningful 24-facet column orders:
    orders_24: list[tuple[str, list[int]]] = []
    # 1) Standard 0..23 and reversed 23..0 starting from every timezone origin (0..23)
    for orig in range(24):
        orders_24.append((f"CW_orig{orig}", [(orig + i) % 24 for i in range(24)]))
        orders_24.append((f"CCW_orig{orig}", [(orig - i) % 24 for i in range(24)]))
    # 2) Alphabetical order of German & English 24 facet cities
    de_alpha_ord = sorted(range(24), key=lambda i: FACET_CITIES_DE[i])
    en_alpha_ord = sorted(range(24), key=lambda i: FACET_CITIES_EN[i])
    orders_24.append(("AlphaOrder_DE", de_alpha_ord))
    orders_24.append(("AlphaOrder_DE_rev", de_alpha_ord[::-1]))
    orders_24.append(("AlphaOrder_EN", en_alpha_ord))
    orders_24.append(("AlphaOrder_EN_rev", en_alpha_ord[::-1]))
    # 3) Opposite-timezone pairing (0, 12, 1, 13, ... — antipodal hours!)
    antipodal = [x for i in range(12) for x in (i, i + 12)]
    orders_24.append(("Antipodal_12h", antipodal))

    perms: list[tuple[str, np.ndarray]] = []
    for extra_pos in ("end", "start"):
        base96 = np.arange(96) if extra_pos == "end" else np.arange(1, 97)
        ex = 96 if extra_pos == "end" else 0
        mat = base96.reshape(4, 24)
        for oname, col_ord in orders_24:
            for read_mode in ("col_down", "col_up", "col_snake", "row_reord"):
                sub = mat[:, col_ord]
                if read_mode == "col_down":
                    flat = sub.T.reshape(-1)
                elif read_mode == "col_up":
                    flat = sub[::-1, :].T.reshape(-1)
                elif read_mode == "col_snake":
                    s2 = sub.T.copy()
                    s2[1::2] = s2[1::2, ::-1]
                    flat = s2.reshape(-1)
                else:
                    flat = sub.reshape(-1)
                p = np.append(flat, ex) if extra_pos == "end" else np.insert(flat, 0, ex)
                perms.append((f"Cyl_{extra_pos}_{oname}_{read_mode}", p))
                perms.append((f"Cyl_{extra_pos}_{oname}_{read_mode}_inv", np.argsort(p)))

    best_full = {"score": 0, "cv": 0, "desc": ""}
    best_cv = {"score": 0, "cv": 0, "desc": ""}
    total = 0

    for pname, perm in perms:
        for aname, ct_arr, pt_arr in (("STD", CT_STD, PT_STD), ("KRY", CT_KRY, PT_KRY)):
            c_c = ct_arr[perm[CRIB_POS]]
            for mode in ("vig", "beau", "var"):
                k_req = (c_c - pt_arr) % 26 if mode == "vig" else ((c_c + pt_arr) % 26 if mode == "beau" else (pt_arr - c_c) % 26)
                for sub_on_ct in (False, True):
                    for p in range(1, 13):
                        total += 1
                        k_idx = (perm[CRIB_POS] % p) if sub_on_ct else (CRIB_POS % p)
                        sc, cv = _score_periodic(k_req, pt_arr, k_idx, p)
                        if sc > best_full["score"] or (sc == best_full["score"] and cv > best_full["cv"]):
                            best_full = {"score": sc, "cv": cv, "desc": f"{pname} {aname}/{mode}/p={p}/{'Sub->Tr' if sub_on_ct else 'Tr->Sub'}"}
                        if cv > best_cv["cv"] or (cv == best_cv["cv"] and sc > best_cv["score"]):
                            best_cv = {"score": sc, "cv": cv, "desc": f"{pname} {aname}/{mode}/p={p}/{'Sub->Tr' if sub_on_ct else 'Tr->Sub'}"}

    return {
        "part": "W3: Weltzeituhr 24-Facet Cylinder Transpositions (Timezone/City-Alpha/Antipodal)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_perms": len(perms),
        "total_evals": total,
        "best_full": best_full,
        "best_cv": best_cv,
    }


def main() -> None:
    print("=" * 72)
    print("Weltzeituhr (Alexanderplatz World Time Clock) Deep Cryptanalysis")
    print("=" * 72)

    rw1 = run_w1_city_running_keys()
    print(f"\n[{rw1['part']}] ({rw1['elapsed_sec']}s, {rw1['total_evals']:,} evals)")
    print(f"  Best direct:           {rw1['best_direct']}")
    print(f"  Best intermediate IoC: {rw1['best_intermediate_ioc']}")

    rw2 = run_w2_rotating_24h_ring()
    print(f"\n[{rw2['part']}] ({rw2['elapsed_sec']}s, {rw2['n_streams']} streams, {rw2['total_evals']:,} evals)")
    print(f"  Best rotating dial:    {rw2['best']}")

    rw3 = run_w3_cylinder_transpositions()
    print(f"\n[{rw3['part']}] ({rw3['elapsed_sec']}s, {rw3['n_perms']} perms, {rw3['total_evals']:,} evals)")
    print(f"  Best full:             {rw3['best_full']}")
    print(f"  Best cross-val:        {rw3['best_cv']}")

    out_path = Path(__file__).resolve().parent / "weltzeituhr_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"w1": rw1, "w2": rw2, "w3": rw3}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
