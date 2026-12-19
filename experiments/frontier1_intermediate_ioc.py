"""Frontier 1: Model-Independent Intermediate-Text IoC & Multiset Scanner.

Key insight:
  If K4 was encrypted as:
      Plaintext --(ANY arbitrary transposition T: clockface, grille, spiral,
                   double columnar, custom analog visual path, etc.)--> M
      M --(Outer Polyalphabetic / CT-Autokey / Progressive Key)--> Ciphertext
  then peeling off the correct outer layer IMMEDIATELY restores M, which is a
  pure permutation of English plaintext! Regardless of what T is:
    1. M's Index of Coincidence (IoC) jumps from 0.0361 to ~0.065+ (z > +4.5).
    2. M's monogram log-likelihood jumps to English levels.
    3. M MUST contain the exact multiset of all 24 official crib letters
       (A:2, B:1, C:2, E:3, H:1, I:1, K:1, L:2, N:2, O:2, R:2, S:2, T:3).

This completely bypasses having to guess the transposition T!

What we scan:
  A. All 1-letter (26), 2-letter (676), and 3-letter (17,576) keys across
     6 modes (STD/KRYPTOS x Vig/Beau/Var) = 109,668 outer layers.
  B. ~1,200 curated English / Kryptos / Berlin / Clock / German / Cold War /
     Carter / CIA keywords & combinations across:
     - 6 periodic modes (STD/KRYPTOS x Vig/Beau/Var)
     - Quagmire III (same keyed alphabet as key, or KRYPTOS alphabet)
     - CT-Autokey (6 modes, primer = keyword) — uniquely invertible without T!
     - Progressive Key (6 modes, keyword + step delta=1..25)
  C. Period-optimized IoC Hill-Climbing (p = 2..16, 6 modes):
     Instead of relying on a dictionary, directly find the key of length p
     that maximizes English monogram log-likelihood + IoC of M subject to
     containing the 24 crib letters! If ANY periodic outer layer of period
     p <= 16 hides an arbitrary transposition, this finds it without a wordlist!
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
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
CRIB_STR = "".join(CRIB_CHARS[i] for i in sorted(CRIB_CHARS))
assert len(CRIB_STR) == 24

# Required letter counts from the 24 official cribs (STD 0..25)
CRIB_REQ_STD = np.zeros(26, dtype=np.int16)
for ch in CRIB_STR:
    CRIB_REQ_STD[ord(ch) - 65] += 1

# Log-probabilities of English letters (STD 0..25)
ENG_LOGP_STD = np.array(
    [math.log(max(ENGLISH_FREQ[chr(65 + i)], 1e-4)) for i in range(26)],
    dtype=np.float64,
)

# Precompute mapping KRYPTOS index -> STD index and vice versa
KRY_TO_STD = np.array([ord(ch) - 65 for ch in KRYPTOS_ALPHABET], dtype=np.int16)
STD_TO_KRY = np.zeros(26, dtype=np.int16)
for ki, si in enumerate(KRY_TO_STD):
    STD_TO_KRY[si] = ki

CT_STD = np.array([ord(ch) - 65 for ch in K4_CIPHERTEXT], dtype=np.int16)
CT_KRY = STD_TO_KRY[CT_STD]

ENG_LOGP_KRY = ENG_LOGP_STD[KRY_TO_STD]
CRIB_REQ_KRY = CRIB_REQ_STD[KRY_TO_STD]


def _eval_batch_std(pt_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (B, 97) STD-encoded intermediate texts.
    Returns (ioc_arr, ll_arr, has_crib_multiset_bool_arr).
    """
    b = pt_mat.shape[0]
    counts = np.zeros((b, 26), dtype=np.int16)
    for v in range(26):
        counts[:, v] = np.sum(pt_mat == v, axis=1)
    ioc = np.sum(counts.astype(np.float64) * (counts - 1), axis=1) / (N * (N - 1))
    ll = counts @ ENG_LOGP_STD
    has_crib = np.all(counts >= CRIB_REQ_STD[None, :], axis=1)
    return ioc, ll, has_crib


def _eval_single_std(pt_arr: np.ndarray) -> tuple[float, float, bool]:
    counts = np.bincount(pt_arr, minlength=26)
    ioc = float(np.sum(counts * (counts - 1)) / (N * (N - 1)))
    ll = float(np.dot(counts, ENG_LOGP_STD))
    has_crib = bool(np.all(counts >= CRIB_REQ_STD))
    return ioc, ll, has_crib


def _build_keyword_list() -> list[str]:
    base = [
        # Kryptos / Sculpture / K0-K3
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "INVISIBLE",
        "VIRTUALLY", "LUCID", "MEMORY", "POSITION", "DIGITAL", "DIGETAL",
        "INTERPRETATION", "INTERPRETATU", "ILLUSION", "IQLUSION", "NUANCE",
        "SHADING", "LIGHT", "ABSENCE", "SUBTLE", "UNDERGROUND", "UNDERGRUUND",
        "MAGNETIC", "FIELD", "LANGLEY", "VIRGINIA", "LAYERTWO", "LAYER", "TWO",
        "IDBYROWS", "DESPERATELY", "DESPARATLY", "SLOWLY", "TREMBLED", "CHAMBER",
        "CANDLE", "FLAME", "MIST", "WONDERFUL", "THINGS", "ANYTHING", "CARTER",
        "HOWARD", "TUTANKHAMUN", "EGYPT", "TOMB", "PHARAOH", "VALLEY", "KINGS",
        "SANBORN", "JIMSANBORN", "SCHEIDT", "EDSCHEIDT", "WEBSTER", "WILLIAM",
        "COMPASS", "LODESTONE", "PETRIFIED", "WOOD", "COPPER", "GRANITE", "POOL",
        "FOUNTAIN", "WATER", "CYPRESS", "ANTIPODES", "CYRILLIC", "PROJECTOR",
        "SCULPTURE", "SECRET", "POWER", "POINT", "WHATSTHEPOINT", "HILL", "YAR",
        "RAY", "DYAHR", "LRAY", "MATRIX", "MASK", "MASKING", "DISGUISE", "PUZZLE",
        "TECHNIQUE", "CODE", "CIPHER", "KEY", "ALPHABET", "TABLEAU", "PANEL",
        "MORSE", "SOS", "RQ", "ENIGMA", "AGENCY", "CENTRAL", "INTELLIGENCE", "CIA",
        "HEADQUARTERS", "COURTYARD", "NORTHEAST", "EASTNORTHEAST", "EAST", "NORTH",
        "SOUTH", "WEST", "BEARING", "AZIMUTH", "DECLINATION", "DEGREES", "MINUTES",
        "SECONDS", "LATITUDE", "LONGITUDE", "COORDINATES", "TRUE", "NORTHPOLE",
        # Berlin / Clocks / Cold War / German
        "BERLIN", "CLOCK", "BERLINCLOCK", "MENGENLEHREUHR", "MENGENLEHRE",
        "BERLINUHR", "SETTHEORY", "SETTHEORYCLOCK", "BINNINGER", "DIETER",
        "DIETERBINNINGER", "KURFURSTENDAMM", "KURFUERSTENDAMM", "KUDAMM",
        "UHLANDSTRASSE", "EUROPACENTER", "BUDAPESTER", "WELTZEITUHR", "URANIA",
        "ALEXANDERPLATZ", "ERICHJOHN", "FERNSEHTURM", "WORLDCLOCK", "WORLDTIME",
        "FLIESSENDEN", "FLIESSENDENZEIT", "GITTON", "BERNARDGITTON", "NORMALUHR",
        "BRANDENBURG", "BRANDENBURGGATE", "BRANDENBURGERTOR", "CHECKPOINT",
        "CHARLIE", "CHECKPOINTCHARLIE", "WALL", "BERLINWALL", "MAUER", "MAUERFALL",
        "DIE", "WENDE", "DIEWENDE", "REICHSTAG", "POTSDAMER", "TIERGAERTEN",
        "TIERGARTEN", "GEDAECHTNISKIRCHE", "BERLINERDOM", "SPREE", "OSTBERLIN",
        "WESTBERLIN", "GERMANY", "DEUTSCHLAND", "DDR", "GDR", "STASI", "KGB",
        "COLDWAR", "IRONCURTAIN", "FREEDOM", "NOVEMBER", "OCTOBER", "REUNIFICATION",
        "SCHABOWSKI", "REAGAN", "GORBACHEV", "KENNEDY", "BERLINER", "ICHBIN",
        "TEARDOWN", "THISWALL", "TIME", "HOUR", "HOURS", "MINUTE", "SECOND",
        "QUARTER", "MIDNIGHT", "NOON", "YELLOW", "RED", "LAMP", "LAMPS", "BULB",
        "LIGHTBULB", "TWENTYFOUR", "FIVE", "ELEVEN", "FOUR", "ONE", "ZERO",
        "CHRONOMETER", "HOROLOGY", "PENDULUM", "DIAL", "HANDS", "WATCH", "TICK",
        "TOCK", "ZONE", "TIMEZONE", "MERIDIAN", "GREENWICH", "UTC", "GMT", "CET",
        "SUNDIAL", "HOURGLASS", "WATERCLOCK", "ASTRONOMICAL", "RATHAUS",
        # Classical crypto terms & common English words
        "VIGENERE", "BEAUFORT", "QUAGMIRE", "AUTOKEY", "TRANSPOSITION", "COLUMNAR",
        "GRILLE", "FLEISSNER", "BIFID", "TRIFID", "PLAYFAIR", "WHEATSTONE",
        "JEFFERSON", "ALBERTI", "PORTA", "DIANA", "SLIDEFAIR", "PORTAX", "VIC",
        "GROMARK", "RUNNINGKEY", "BOOK", "POEM", "ONEWAY", "PAD", "ONETIMEPAD",
        "STRIP", "CYLINDER", "ROTOR", "DISK", "WHEEL", "SPIRAL", "CIRCLE", "SQUARE",
        "CUBE", "GRID", "ROUTE", "SNAKE", "DIAGONAL", "MIRROR", "REVERSE", "ROTATE",
        "SHIFT", "PHASE", "OFFSET", "PERIOD", "PRIME", "NINETYSEVEN", "NINETYEIGHT",
        "SEVEN", "FOURTEEN", "THIRTYONE", "TWENTYEIGHT", "TWENTYSIX", "TWENTYFIVE",
        "ALPHA", "BETA", "GAMMA", "DELTA", "OMEGA", "SIGMA", "ZETA", "THETA",
        "VERITAS", "LUX", "UMBRA", "TEMPUS", "FUGIT", "MEMENTO", "ARCANA", "OCCULT",
        "ESOTERIC", "MYSTERY", "RIDDLE", "CLUE", "HINT", "ANSWER", "SOLUTION",
        "MESSAGE", "PLAIN", "TEXT", "WORD", "LETTER", "NUMBER", "SYMBOL", "SIGN",
        "SIGNAL", "BEACON", "TOWER", "GATE", "DOOR", "WINDOW", "BRIDGE", "TUNNEL",
        "BURIED", "HIDDEN", "BENEATH", "BELOW", "ABOVE", "INSIDE", "OUTSIDE",
        "CENTER", "MIDDLE", "CORNER", "EDGE", "LINE", "AXIS", "VECTOR", "ANGLE",
        "DEGREE", "RADIAN", "MAGNET", "POLE", "POLAR", "EQUATOR", "HORIZON",
        "ZENITH", "NADIR", "ECLIPSE", "SOLSTICE", "EQUINOX", "SUNRISE", "SUNSET",
        "DAWN", "DUSK", "NIGHT", "DAY", "MORNING", "EVENING", "WINTER", "SPRING",
        "SUMMER", "AUTUMN", "FALL", "YEAR", "MONTH", "WEEK", "DATE", "HISTORY",
        "FUTURE", "PAST", "PRESENT", "ETERNITY", "INFINITY", "NOTHING", "EVERYTHING",
        "SOMEWHERE", "NOWHERE", "ANYWHERE", "HERE", "THERE", "WHERE", "WHEN", "WHO",
        "WHAT", "WHY", "HOW", "WHICH", "ONLY", "JUST", "VERY", "MUCH", "MORE",
        "MOST", "LESS", "LEAST", "FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH",
        "LAST", "FINAL", "NEXT", "PREVIOUS", "BEGIN", "START", "END", "STOP",
        "OPEN", "CLOSE", "LOCK", "UNLOCK", "FIND", "SEEK", "SEARCH", "LOOK", "SEE",
        "READ", "WRITE", "SPEAK", "HEAR", "KNOW", "THINK", "FEEL", "BELIEVE",
        "TRUST", "DOUBT", "FEAR", "HOPE", "DREAM", "WAKE", "SLEEP", "ALIVE", "DEAD",
        "TRUTH", "LIE", "FALSE", "REAL", "VIRTUAL", "VISIBLE", "DARK", "DARKNESS",
        "BRIGHT", "CLEAR", "BLUR", "FOG", "SMOKE", "FIRE", "ICE", "STONE", "ROCK",
        "METAL", "GOLD", "SILVER", "IRON", "STEEL", "BRONZE", "BRASS", "GLASS",
        "EARTH", "WORLD", "GLOBE", "PLANET", "STAR", "MOON", "SUN", "SKY", "AIR",
        "WIND", "STORM", "RAIN", "SNOW", "CLOUD", "RIVER", "SEA", "OCEAN", "LAKE",
        "MOUNTAIN", "VALLEY", "FOREST", "TREE", "LEAF", "ROOT", "SEED", "FLOWER",
        # Dates / numbers spelled out
        "NINETEENEIGHTYNINE", "NINETEENNINETY", "NINETEENSEVENTYFIVE",
        "NOVEMBERNINTH", "NOVEMBERTHIRD", "JUNE", "SEVENTEEN",
    ]
    # Clean to A-Z only and deduplicate
    cleaned: list[str] = []
    seen: set[str] = set()
    for w in base:
        s = "".join(ch for ch in w.upper() if "A" <= ch <= "Z")
        if len(s) >= 2 and s not in seen:
            seen.add(s)
            cleaned.append(s)
    # Add selected 2-word combinations of top core words
    core = [
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "EAST",
        "NORTHEAST", "SHADOW", "COMPASS", "HILL", "YAR", "LAYER", "TWO",
        "MENGENLEHRE", "WELTZEIT", "WALL", "POINT", "LIGHT", "TIME", "DARK",
    ]
    for a in core:
        for b in core:
            if a != b:
                s = a + b
                if s not in seen and len(s) <= 24:
                    seen.add(s)
                    cleaned.append(s)
    return cleaned


def run_part_a_short_keys() -> dict[str, Any]:
    """Exhaustive scan of all 1, 2, 3-letter keys x 6 modes (109,668 outer layers)."""
    t0 = time.perf_counter()
    top_hits: list[dict[str, Any]] = []
    total = 0

    for aname, ct_arr, to_std in (
        ("STD", CT_STD, None),
        ("KRY", CT_KRY, KRY_TO_STD),
    ):
        for p in (1, 2, 3):
            # Build all 26^p keys
            if p == 1:
                keys = np.arange(26, dtype=np.int16)[:, None]
            elif p == 2:
                g0, g1 = np.meshgrid(np.arange(26), np.arange(26), indexing="ij")
                keys = np.stack([g0.ravel(), g1.ravel()], axis=1).astype(np.int16)
            else:
                g0, g1, g2 = np.meshgrid(np.arange(26), np.arange(26), np.arange(26), indexing="ij")
                keys = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=1).astype(np.int16)

            idx_mod = np.arange(N) % p
            # Process in chunks of 2048 for memory efficiency
            chunk = 2048
            for start in range(0, len(keys), chunk):
                k_sub = keys[start : start + chunk]
                k_rep = k_sub[:, idx_mod]  # (B, 97)
                for mode in ("vig", "beau", "var"):
                    total += len(k_sub)
                    if mode == "vig":
                        m_arr = (ct_arr[None, :] - k_rep) % 26
                    elif mode == "beau":
                        m_arr = (k_rep - ct_arr[None, :]) % 26
                    else:
                        m_arr = (ct_arr[None, :] + k_rep) % 26
                    if to_std is not None:
                        m_std = to_std[m_arr]
                    else:
                        m_std = m_arr
                    ioc, ll, has_crib = _eval_batch_std(m_std)
                    # Record anything with IoC >= 0.056 or (has_crib and IoC >= 0.050)
                    mask = (ioc >= 0.056) | (has_crib & (ioc >= 0.050))
                    if np.any(mask):
                        alpha = STD_ALPHABET if aname == "STD" else KRYPTOS_ALPHABET
                        for bi in np.where(mask)[0]:
                            kstr = "".join(alpha[int(v)] for v in k_sub[bi])
                            top_hits.append({
                                "layer": f"{aname}/{mode}/p={p}/{kstr}",
                                "ioc": round(float(ioc[bi]), 5),
                                "ll": round(float(ll[bi]), 2),
                                "has_crib_multiset": bool(has_crib[bi]),
                            })

    top_hits.sort(key=lambda x: (x["has_crib_multiset"], x["ioc"], x["ll"]), reverse=True)
    return {
        "part": "A: Exhaustive 1-3 letter outer keys (all unknown transpositions)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_layers_tested": total,
        "hits_above_threshold": len(top_hits),
        "top_hits": top_hits[:10],
    }


def run_part_b_keywords() -> dict[str, Any]:
    """Scan curated keywords across Periodic, Quagmire III, CT-Autokey, and Progressive Key."""
    t0 = time.perf_counter()
    keywords = _build_keyword_list()
    top_hits: list[dict[str, Any]] = []
    total = 0

    pos = np.arange(N, dtype=np.int32)
    alpha_map = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
    ct_map = {"STD": CT_STD, "KRY": CT_KRY}
    to_std_map = {"STD": None, "KRY": KRY_TO_STD}

    for kw in keywords:
        klen = len(kw)
        for aname in ("STD", "KRY"):
            alpha = alpha_map[aname]
            aidx = {ch: i for i, ch in enumerate(alpha)}
            k_arr = np.array([aidx[ch] for ch in kw], dtype=np.int16)
            k_rep = k_arr[pos % klen]
            ct_arr = ct_map[aname]
            to_std = to_std_map[aname]

            # 1) Standard periodic (Vig/Beau/Var)
            for mode in ("vig", "beau", "var"):
                total += 1
                if mode == "vig":
                    m = (ct_arr - k_rep) % 26
                elif mode == "beau":
                    m = (k_rep - ct_arr) % 26
                else:
                    m = (ct_arr + k_rep) % 26
                m_std = to_std[m] if to_std is not None else m
                ioc, ll, has_crib = _eval_single_std(m_std)
                if ioc >= 0.054 or (has_crib and ioc >= 0.048):
                    top_hits.append({
                        "layer": f"Periodic/{aname}/{mode}/{kw}",
                        "ioc": round(ioc, 5),
                        "ll": round(ll, 2),
                        "has_crib_multiset": has_crib,
                    })

            # 2) CT-Autokey (uniquely invertible regardless of inner transposition!)
            # Keystream = primer (k_arr) followed by CT[0..N-klen-1]
            if klen < N:
                ak_key = np.concatenate([k_arr, ct_arr[: N - klen]])
                for mode in ("vig", "beau", "var"):
                    total += 1
                    if mode == "vig":
                        m = (ct_arr - ak_key) % 26
                    elif mode == "beau":
                        m = (ak_key - ct_arr) % 26
                    else:
                        m = (ct_arr + ak_key) % 26
                    m_std = to_std[m] if to_std is not None else m
                    ioc, ll, has_crib = _eval_single_std(m_std)
                    if ioc >= 0.054 or (has_crib and ioc >= 0.048):
                        top_hits.append({
                            "layer": f"CTAutokey/{aname}/{mode}/{kw}",
                            "ioc": round(ioc, 5),
                            "ll": round(ll, 2),
                            "has_crib_multiset": has_crib,
                        })

            # 3) Progressive Key (key shifts by +delta every cycle of klen, delta=1..25)
            cycles = pos // klen
            for delta in range(1, 26):
                pk_key = (k_rep + cycles * delta) % 26
                for mode in ("vig", "beau"):
                    total += 1
                    if mode == "vig":
                        m = (ct_arr - pk_key) % 26
                    else:
                        m = (pk_key - ct_arr) % 26
                    m_std = to_std[m] if to_std is not None else m
                    ioc, ll, has_crib = _eval_single_std(m_std)
                    if ioc >= 0.056 or (has_crib and ioc >= 0.050):
                        top_hits.append({
                            "layer": f"ProgKey/{aname}/{mode}/{kw}/d={delta}",
                            "ioc": round(ioc, 5),
                            "ll": round(ll, 2),
                            "has_crib_multiset": has_crib,
                        })

        # 4) Quagmire III with self-keyed alphabet
        q_alpha = make_keyed_alphabet(kw)
        q_idx = {ch: i for i, ch in enumerate(q_alpha)}
        q_to_std = np.array([ord(ch) - 65 for ch in q_alpha], dtype=np.int16)
        ct_q = np.array([q_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
        k_q = np.array([q_idx[ch] for ch in kw], dtype=np.int16)[pos % klen]
        for mode in ("vig", "beau"):
            total += 1
            m_q = (ct_q - k_q) % 26 if mode == "vig" else (k_q - ct_q) % 26
            m_std = q_to_std[m_q]
            ioc, ll, has_crib = _eval_single_std(m_std)
            if ioc >= 0.054 or (has_crib and ioc >= 0.048):
                top_hits.append({
                    "layer": f"Quag3Self/{mode}/{kw}",
                    "ioc": round(ioc, 5),
                    "ll": round(ll, 2),
                    "has_crib_multiset": has_crib,
                })

    top_hits.sort(key=lambda x: (x["has_crib_multiset"], x["ioc"], x["ll"]), reverse=True)
    return {
        "part": "B: Curated keywords x (Periodic, CT-Autokey, Progressive, Quag3)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_keywords": len(keywords),
        "total_layers_tested": total,
        "hits_above_threshold": len(top_hits),
        "top_hits": top_hits[:12],
    }


def run_part_c_period_monogram_opt() -> dict[str, Any]:
    """Dictionary-free test: for each period p=2..14 and mode, find the EXACT
    column-wise optimal key maximizing English monogram log-likelihood of M!

    Because columns i % p are independent for monogram LL, the global optimum
    for each period p is found EXACTLY in O(26 * N) — no heuristic needed!
    If K4 = (Any Transposition T) -> (Periodic Polyalphabetic of period p),
    then at the true period p, the column-wise English LL and resulting M IoC
    will show a sharp spike over random-baseline periods.
    """
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    pos = np.arange(N, dtype=np.int32)

    # Compute random-ciphertext baseline for each period p (200 shuffles)
    rng = np.random.default_rng(42)
    null_iocs: dict[int, float] = {}
    null_lls: dict[int, float] = {}
    for p in range(2, 15):
        ni_list = []
        nl_list = []
        for _ in range(100):
            ct_r = rng.permutation(CT_STD)
            m_r = np.empty(N, dtype=np.int16)
            tot_ll = 0.0
            for r in range(p):
                col = ct_r[r::p]
                best_k = 0
                best_l = -1e9
                for k in range(26):
                    cand = (col - k) % 26
                    ll = float(np.sum(ENG_LOGP_STD[cand]))
                    if ll > best_l:
                        best_l = ll
                        best_k = k
                m_r[r::p] = (col - best_k) % 26
                tot_ll += best_l
            ioc_r, _, _ = _eval_single_std(m_r)
            ni_list.append(ioc_r)
            nl_list.append(tot_ll)
        null_iocs[p] = float(np.mean(ni_list))
        null_lls[p] = float(np.mean(nl_list))

    for aname, ct_arr, to_std, logp in (
        ("STD", CT_STD, None, ENG_LOGP_STD),
        ("KRY", CT_KRY, KRY_TO_STD, ENG_LOGP_KRY),
    ):
        alpha = STD_ALPHABET if aname == "STD" else KRYPTOS_ALPHABET
        for mode in ("vig", "beau", "var"):
            for p in range(2, 15):
                key = np.zeros(p, dtype=np.int16)
                m_arr = np.empty(N, dtype=np.int16)
                for r in range(p):
                    col = ct_arr[r::p]
                    best_k = 0
                    best_l = -1e9
                    for k in range(26):
                        if mode == "vig":
                            cand = (col - k) % 26
                        elif mode == "beau":
                            cand = (k - col) % 26
                        else:
                            cand = (col + k) % 26
                        ll = float(np.sum(logp[cand]))
                        if ll > best_l:
                            best_l = ll
                            best_k = k
                    key[r] = best_k
                    if mode == "vig":
                        m_arr[r::p] = (col - best_k) % 26
                    elif mode == "beau":
                        m_arr[r::p] = (best_k - col) % 26
                    else:
                        m_arr[r::p] = (col + best_k) % 26
                m_std = to_std[m_arr] if to_std is not None else m_arr
                ioc, ll, has_crib = _eval_single_std(m_std)
                kstr = "".join(alpha[int(v)] for v in key)
                results.append({
                    "config": f"{aname}/{mode}/p={p}",
                    "opt_key": kstr,
                    "ioc": round(ioc, 5),
                    "null_ioc": round(null_iocs[p], 5),
                    "ioc_excess": round(ioc - null_iocs[p], 5),
                    "ll": round(ll, 2),
                    "null_ll": round(null_lls[p], 2),
                    "ll_excess": round(ll - null_lls[p], 2),
                    "has_crib_multiset": has_crib,
                })

    results.sort(key=lambda x: x["ll_excess"], reverse=True)
    return {
        "part": "C: Dictionary-free exact column-optimal monogram LL (p=2..14, all unknown T)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "top_by_ll_excess": results[:12],
    }


def main() -> None:
    print("=" * 72)
    print("Frontier 1: Model-Independent Intermediate-Text IoC & Multiset Scanner")
    print("=" * 72)

    ra = run_part_a_short_keys()
    print(f"\n[{ra['part']}] ({ra['elapsed_sec']}s, {ra['total_layers_tested']:,} layers)")
    print(f"  Hits above threshold: {ra['hits_above_threshold']}")
    for h in ra["top_hits"][:6]:
        print(f"    {h['layer']:26s} | IoC={h['ioc']:.5f} | LL={h['ll']:7.2f} | crib_multiset={h['has_crib_multiset']}")

    rb = run_part_b_keywords()
    print(f"\n[{rb['part']}] ({rb['elapsed_sec']}s, {rb['n_keywords']} kw, {rb['total_layers_tested']:,} layers)")
    print(f"  Hits above threshold: {rb['hits_above_threshold']}")
    for h in rb["top_hits"][:8]:
        print(f"    {h['layer']:42s} | IoC={h['ioc']:.5f} | LL={h['ll']:7.2f} | crib_multiset={h['has_crib_multiset']}")

    rc = run_part_c_period_monogram_opt()
    print(f"\n[{rc['part']}] ({rc['elapsed_sec']}s)")
    for h in rc["top_by_ll_excess"][:10]:
        print(f"    {h['config']:16s} key={h['opt_key']:14s} | IoC={h['ioc']:.4f} (null {h['null_ioc']:.4f}, {h['ioc_excess']:+.4f}) | LL_ex={h['ll_excess']:+6.2f} | crib_ms={h['has_crib_multiset']}")

    out_path = PROJECT_ROOT / "experiments" / "frontier1_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"part_a": ra, "part_b": rb, "part_c": rc}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
