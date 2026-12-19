"""Experiment H39: 2-Tap Non-Adjacent Feedback Keystreams (incl. Lag 7) & 2-Stage Homophonic Masking.

Tests two untouched manual/masking cipher families against Kryptos K4:

  Part A -- 2-Tap Non-Adjacent Feedback Keystreams (especially involving lag d = 7):
    All 6 cipher modes: (STD, KRYPTOS) x (Vigenere, Beaufort, Variant Beaufort).

    - A1 (CT 2-tap, constant offset c):
        K[i] = (s1 * CT[i - d1] + s2 * CT[i - d2] + c) mod 26
        Exact exhaustive search over 1 <= d1 < d2 <= 20 (190 pairs),
        s1, s2 in {+1, -1}, c in 0..25, all 6 modes (118,560 configs).
        Also highlights all pairs involving lag 7 (d1 == 7 or d2 == 7).

    - A1p (CT 2-tap + periodic base, p = 2..8):
        K[i] = (base[i % p] + s1 * CT[i - d1] + s2 * CT[i - d2]) mod 26
        Exact per-residue-class optimization over ALL 26^p periodic base keys
        for p = 2..8, 1 <= d1 < d2 <= 20, s1, s2 in {+1, -1}, all 6 modes.

    - A2 (PT 2-tap):
        K[i] = (s1 * PT[i - d1] + s2 * PT[i - d2] + c) mod 26
        1 <= d1 < d2 <= 10 (45 pairs), s1, s2 in {+1, -1}, c in 0..25, all 6 modes
        (28,080 configs). Checked directly inside the EASTNORTHEAST (21..33) and
        BERLINCLOCK (63..73) windows where i, i-d1, i-d2 are all known
        (N_valid = 24 - 2*d2 positions), PLUS exact forward/backward propagation
        from EASTNORTHEAST across positions 0..96 to verify full 24/24 cribs and IoC
        for every internally consistent candidate.

    - A3 (Mixed PT + CT 2-tap):
        K[i] = (s1 * PT[i - d1] + s2 * CT[i - d2] + c) mod 26
        d1 = 1..10, d2 = 1..20 (200 pairs), s1, s2 in {+1, -1}, c in 0..25,
        all 6 modes (124,800 configs). Checked directly on all N_valid = 24 - 2*d1
        crib positions, PLUS exact forward propagation from EASTNORTHEAST (21..33)
        through BERLINCLOCK (63..73) for every internally consistent candidate.

  Part B -- 2-Stage Homophonic Masking + Outer Vigenere/Beaufort/Variant/Quagmire:
    Model: PT --(Homophonic substitution)--> INT --(Outer polyalphabetic)--> CT.
    Peels off outer polyalphabetic layers and checks Homophonic Decryption Uniqueness
    on all 24 cribs (INT -> PT must be a well-defined function: 0 conflicts, i.e.
    homophonic_score = 24/24).
    - B1: 70 Kryptos/historical keywords x all phase offsets (0..len-1) x
          (STD, KRYPTOS) x (Vig, Beau, Var).
    - B2: Quagmire III (16 keyed alphabets x 70 keywords x Vig/Beau/Var, offset 0).
    - B3: Exhaustive arbitrary periodic outer keys of period p = 2, 3, 4
          (modulo global shift bijection, fixing k[0] = 0) x 6 modes.
    For every 0-conflict candidate, evaluates homophonic English frequency fit
    (implied PT frequency vs ENGLISH_FREQ, excess-rate check, IoC of INT).

All solvers are verified via synthetic roundtrip tests before scanning K4.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
)

N = len(K4_CIPHERTEXT)
TOTAL_CRIBS = len(CRIB_CHARS)
CRIB_POSITIONS: tuple[int, ...] = tuple(sorted(CRIB_CHARS.keys()))
BLOCK1_START, BLOCK1_END = 21, 34  # EASTNORTHEAST (len 13)
BLOCK2_START, BLOCK2_END = 63, 74  # BERLINCLOCK   (len 11)
BLOCK1_POS: tuple[int, ...] = tuple(range(BLOCK1_START, BLOCK1_END))
BLOCK2_POS: tuple[int, ...] = tuple(range(BLOCK2_START, BLOCK2_END))

ALPHABETS: tuple[tuple[str, str], ...] = (
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
)
MODES: tuple[str, ...] = ("vigenere", "beaufort", "variant")
SIGNS: tuple[tuple[int, int], ...] = ((1, 1), (1, -1), (-1, 1), (-1, -1))

KRYPTOS_KEYWORDS: tuple[str, ...] = (
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "BERLIN",
    "CLOCK",
    "EAST",
    "NORTH",
    "NORTHEAST",
    "MENGENLEHREUHR",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "VIRGINIA",
    "CIA",
    "SHADOW",
    "LIGHT",
    "YAR",
    "RAY",
    "HILL",
    "LAYERTWO",
    "DYAHR",
    "ENDYAHR",
    "EGYPT",
    "CARTER",
    "TUTANKHAMUN",
    "DESPERATELY",
    "SLOWLY",
    "LUCID",
    "MEMORY",
    "IQLUSION",
    "ILLUSION",
    "UNDERGRUUND",
    "UNDERGROUND",
    "INVISIBLE",
    "MAGNETIC",
    "FIELD",
    "COMPASS",
    "LODESTONE",
    "ENIGMA",
    "CIPHER",
    "SECRET",
    "SCULPTURE",
    "COPPER",
    "GRANITE",
    "MORSE",
    "VIRTUALLY",
    "TISYOURPOSITION",
    "WEBSTER",
    "SHADOWFORCES",
    "DIGITAL",
    "INTERPRETATU",
    "INTERPRETATION",
    "WHATSTHEPOINT",
    "COORDINATES",
    "LATITUDE",
    "LONGITUDE",
    "CHECKPOINT",
    "CHARLIE",
    "PHARAOH",
    "CHAMBER",
    "WONDERFUL",
    "KRYPTOSPALIMPSEST",
    "KRYPTOSABSCISSA",
    "HOMOPHONIC",
    "MASKING",
    "ANTIPODES",
    "NORTHEASTEAST",
    "BERLINWALL",
)

QUAGMIRE_ALPHA_KEYWORDS: tuple[str, ...] = (
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "BERLIN",
    "CLOCK",
    "SANBORN",
    "SCHEIDT",
    "SHADOW",
    "UNDERGROUND",
    "LAYERTWO",
    "YAR",
    "LANGLEY",
    "CARTER",
    "ENIGMA",
    "MAGNETIC",
)


def _alpha_index(alphabet: str) -> dict[str, int]:
    return {ch: i for i, ch in enumerate(alphabet)}


def _required_key(c_val: int, p_val: int, mode: str) -> int:
    if mode == "vigenere":
        return (c_val - p_val) % 26
    if mode == "beaufort":
        return (c_val + p_val) % 26
    if mode == "variant":
        return (p_val - c_val) % 26
    raise ValueError(f"Unknown mode: {mode}")


def _decrypt_val(c_val: int, k_val: int, mode: str) -> int:
    if mode == "vigenere":
        return (c_val - k_val) % 26
    if mode == "beaufort":
        return (k_val - c_val) % 26
    if mode == "variant":
        return (c_val + k_val) % 26
    raise ValueError(f"Unknown mode: {mode}")


def _encrypt_val(p_val: int, k_val: int, mode: str) -> int:
    if mode == "vigenere":
        return (p_val + k_val) % 26
    if mode == "beaufort":
        return (k_val - p_val) % 26
    if mode == "variant":
        return (p_val - k_val) % 26
    raise ValueError(f"Unknown mode: {mode}")


def _precompute_mode_arrays(
    ct: str,
    cribs: dict[int, str],
) -> list[tuple[str, str, str, list[int], dict[int, int], dict[int, int]]]:
    """Return list of (alpha_name, alphabet, mode, ct_vals, pt_crib_vals, k_req_map)."""
    out = []
    for alpha_name, alphabet in ALPHABETS:
        idx = _alpha_index(alphabet)
        ct_vals = [idx[ch] for ch in ct]
        pt_vals = {pos: idx[ch] for pos, ch in cribs.items()}
        for mode in MODES:
            k_req = {
                pos: _required_key(ct_vals[pos], pt_vals[pos], mode)
                for pos in cribs
            }
            out.append((alpha_name, alphabet, mode, ct_vals, pt_vals, k_req))
    return out


# =============================================================================
# Part A1: CT 2-Tap (Constant offset & Periodic Base p = 2..8)
# =============================================================================

@dataclass
class CT2TapHit:
    score: int
    alpha_name: str
    mode: str
    d1: int
    d2: int
    s1: int
    s2: int
    period: int
    base: tuple[int, ...]
    ioc_valid: float
    pt_preview: str


def decrypt_ct_2tap(
    ct_vals: list[int],
    alphabet: str,
    mode: str,
    d1: int,
    d2: int,
    s1: int,
    s2: int,
    base: tuple[int, ...],
) -> tuple[str, str]:
    """Decrypt CT 2-tap. Returns (full_97_with_0_pad, valid_tail_from_d2)."""
    p = len(base)
    out = []
    for i, c_val in enumerate(ct_vals):
        if i >= d2:
            k_val = (base[i % p] + s1 * ct_vals[i - d1] + s2 * ct_vals[i - d2]) % 26
        else:
            k_val = base[i % p]
        out.append(alphabet[_decrypt_val(c_val, k_val, mode)])
    full = "".join(out)
    return full, full[d2:]


def run_part_a1(
    ct: str = K4_CIPHERTEXT,
    cribs: dict[int, str] = CRIB_CHARS,
    max_lag: int = 20,
    max_period: int = 8,
) -> dict:
    """Exhaustive CT 2-tap (c in 0..25) and periodic-base CT 2-tap (p = 2..8)."""
    mode_data = _precompute_mode_arrays(ct, cribs)
    crib_pos = tuple(sorted(cribs.keys()))
    # Precompute residue buckets for p = 2..max_period
    pos_by_p: dict[int, list[list[int]]] = {}
    for p in range(2, max_period + 1):
        buckets: list[list[int]] = [[] for _ in range(p)]
        for idx_i, pos in enumerate(crib_pos):
            buckets[pos % p].append(idx_i)
        pos_by_p[p] = buckets

    const_tested = 0
    const_best: CT2TapHit | None = None
    const_lag7_best: CT2TapHit | None = None
    const_top: list[CT2TapHit] = []

    per_best_by_p: dict[int, CT2TapHit | None] = {p: None for p in range(2, max_period + 1)}
    per_lag7_by_p: dict[int, CT2TapHit | None] = {p: None for p in range(2, max_period + 1)}
    per_combos_by_p: dict[int, int] = {p: 0 for p in range(2, max_period + 1)}
    per_effective_keys_total = 0

    for alpha_name, alphabet, mode, ct_vals, _pt_vals, k_req in mode_data:
        k_req_list = [k_req[pos] for pos in crib_pos]
        for d1 in range(1, max_lag):
            ct_d1 = [ct_vals[pos - d1] for pos in crib_pos]
            for d2 in range(d1 + 1, max_lag + 1):
                ct_d2 = [ct_vals[pos - d2] for pos in crib_pos]
                has_lag7 = (d1 == 7 or d2 == 7)
                for s1, s2 in SIGNS:
                    # Residuals r[k] = (k_req - s1*CT[i-d1] - s2*CT[i-d2]) mod 26
                    res = [
                        (k_req_list[k] - s1 * ct_d1[k] - s2 * ct_d2[k]) % 26
                        for k in range(len(crib_pos))
                    ]

                    # Constant offset c in 0..25 (26 configs evaluated simultaneously)
                    const_tested += 26
                    counts = [0] * 26
                    best_c = 0
                    best_cnt = 0
                    for r in res:
                        nv = counts[r] + 1
                        counts[r] = nv
                        if nv > best_cnt:
                            best_cnt = nv
                            best_c = r

                    if const_best is None or best_cnt > const_best.score:
                        full_pt, tail_pt = decrypt_ct_2tap(
                            ct_vals, alphabet, mode, d1, d2, s1, s2, (best_c,)
                        )
                        const_best = CT2TapHit(
                            score=best_cnt,
                            alpha_name=alpha_name,
                            mode=mode,
                            d1=d1,
                            d2=d2,
                            s1=s1,
                            s2=s2,
                            period=1,
                            base=(best_c,),
                            ioc_valid=index_of_coincidence(tail_pt),
                            pt_preview=full_pt,
                        )
                    if has_lag7 and (const_lag7_best is None or best_cnt > const_lag7_best.score):
                        full_pt, tail_pt = decrypt_ct_2tap(
                            ct_vals, alphabet, mode, d1, d2, s1, s2, (best_c,)
                        )
                        const_lag7_best = CT2TapHit(
                            score=best_cnt,
                            alpha_name=alpha_name,
                            mode=mode,
                            d1=d1,
                            d2=d2,
                            s1=s1,
                            s2=s2,
                            period=1,
                            base=(best_c,),
                            ioc_valid=index_of_coincidence(tail_pt),
                            pt_preview=full_pt,
                        )
                    if best_cnt >= 6:
                        full_pt, tail_pt = decrypt_ct_2tap(
                            ct_vals, alphabet, mode, d1, d2, s1, s2, (best_c,)
                        )
                        const_top.append(
                            CT2TapHit(
                                score=best_cnt,
                                alpha_name=alpha_name,
                                mode=mode,
                                d1=d1,
                                d2=d2,
                                s1=s1,
                                s2=s2,
                                period=1,
                                base=(best_c,),
                                ioc_valid=index_of_coincidence(tail_pt),
                                pt_preview=full_pt,
                            )
                        )

                    # Periodic base p = 2..max_period (exact over all 26^p base keys)
                    for p in range(2, max_period + 1):
                        per_combos_by_p[p] += 1
                        per_effective_keys_total += 26 ** p
                        buckets = pos_by_p[p]
                        score_p = 0
                        base_p = [0] * p
                        for r_idx in range(p):
                            b = buckets[r_idx]
                            if not b:
                                continue
                            # Small bucket (size 2..12): fast frequency count
                            bc: dict[int, int] = {}
                            best_v = 0
                            best_m = 0
                            for k in b:
                                rv = res[k]
                                nv = bc.get(rv, 0) + 1
                                bc[rv] = nv
                                if nv > best_m:
                                    best_m = nv
                                    best_v = rv
                            score_p += best_m
                            base_p[r_idx] = best_v

                        cur_best = per_best_by_p[p]
                        if cur_best is None or score_p > cur_best.score:
                            bt = tuple(base_p)
                            full_pt, tail_pt = decrypt_ct_2tap(
                                ct_vals, alphabet, mode, d1, d2, s1, s2, bt
                            )
                            per_best_by_p[p] = CT2TapHit(
                                score=score_p,
                                alpha_name=alpha_name,
                                mode=mode,
                                d1=d1,
                                d2=d2,
                                s1=s1,
                                s2=s2,
                                period=p,
                                base=bt,
                                ioc_valid=index_of_coincidence(tail_pt),
                                pt_preview=full_pt,
                            )
                        if has_lag7:
                            cur_l7 = per_lag7_by_p[p]
                            if cur_l7 is None or score_p > cur_l7.score:
                                bt = tuple(base_p)
                                full_pt, tail_pt = decrypt_ct_2tap(
                                    ct_vals, alphabet, mode, d1, d2, s1, s2, bt
                                )
                                per_lag7_by_p[p] = CT2TapHit(
                                    score=score_p,
                                    alpha_name=alpha_name,
                                    mode=mode,
                                    d1=d1,
                                    d2=d2,
                                    s1=s1,
                                    s2=s2,
                                    period=p,
                                    base=bt,
                                    ioc_valid=index_of_coincidence(tail_pt),
                                    pt_preview=full_pt,
                                )

    const_top.sort(key=lambda h: (h.score, h.ioc_valid), reverse=True)
    return {
        "const_tested": const_tested,
        "const_best": const_best,
        "const_lag7_best": const_lag7_best,
        "const_top": const_top[:10],
        "per_best_by_p": per_best_by_p,
        "per_lag7_by_p": per_lag7_by_p,
        "per_combos_by_p": per_combos_by_p,
        "per_effective_keys_total": per_effective_keys_total,
    }


# =============================================================================
# Part A2: PT 2-Tap (1 <= d1 < d2 <= 10)
# =============================================================================

@dataclass
class PT2TapHit:
    window_matches: int
    window_total: int
    window_ratio: float
    full_cribs: int
    alpha_name: str
    mode: str
    d1: int
    d2: int
    s1: int
    s2: int
    c: int
    ioc_full: float
    pt_full: str


def propagate_pt_2tap_from_block1(
    ct_vals: list[int],
    pt_block1: list[int],  # positions 21..33
    alphabet: str,
    mode: str,
    d1: int,
    d2: int,
    s1: int,
    s2: int,
    c: int,
) -> str:
    """Propagate PT 2-tap forward (21+d2..96) and backward (20..0) from the d2-char seed PT[21..21+d2-1]."""
    n = len(ct_vals)
    pt = [0] * n
    # Only seed the minimal d2-character state at positions 21..21+d2-1
    for offset in range(d2):
        pt[BLOCK1_START + offset] = pt_block1[offset]

    # Forward from 21+d2..n-1 (genuinely decrypts the rest of EASTNORTHEAST and all of BERLINCLOCK)
    for i in range(BLOCK1_START + d2, n):
        k_val = (s1 * pt[i - d1] + s2 * pt[i - d2] + c) % 26
        pt[i] = _decrypt_val(ct_vals[i], k_val, mode)

    # Backward from 20..0 using i = pos + d2 (where i >= 21 and i - d1 > pos)
    for pos in range(BLOCK1_START - 1, -1, -1):
        i = pos + d2
        k_req = _required_key(ct_vals[i], pt[i], mode)
        # k_req = (s1 * pt[i - d1] + s2 * pt[pos] + c) mod 26
        # Since s2 in {+1, -1}, s2^-1 == s2
        pt[pos] = (s2 * (k_req - s1 * pt[i - d1] - c)) % 26

    return "".join(alphabet[v] for v in pt)


def run_part_a2(
    ct: str = K4_CIPHERTEXT,
    cribs: dict[int, str] = CRIB_CHARS,
    max_lag: int = 10,
) -> dict:
    """Exhaustive PT 2-tap for 1 <= d1 < d2 <= 10 with exact window + full propagation."""
    mode_data = _precompute_mode_arrays(ct, cribs)
    tested = 0
    full_window_matches: list[PT2TapHit] = []
    block1_consistent_propagated = 0
    best_by_d2: dict[int, PT2TapHit | None] = {d2: None for d2 in range(2, max_lag + 1)}
    best_full_crib_hit: PT2TapHit | None = None
    best_lag7_hit: PT2TapHit | None = None

    for alpha_name, alphabet, mode, ct_vals, pt_vals, k_req in mode_data:
        pt_b1 = [pt_vals[pos] for pos in BLOCK1_POS]
        for d1 in range(1, max_lag):
            for d2 in range(d1 + 1, max_lag + 1):
                has_lag7 = (d1 == 7 or d2 == 7)
                b1_valid = [pos for pos in BLOCK1_POS if pos - d2 >= BLOCK1_START]
                b2_valid = [pos for pos in BLOCK2_POS if pos - d2 >= BLOCK2_START]
                all_valid = b1_valid + b2_valid
                n_b1 = len(b1_valid)
                n_all = len(all_valid)

                for s1, s2 in SIGNS:
                    tested += 26
                    res_b1 = [
                        (k_req[pos] - s1 * pt_vals[pos - d1] - s2 * pt_vals[pos - d2]) % 26
                        for pos in b1_valid
                    ]
                    res_b2 = [
                        (k_req[pos] - s1 * pt_vals[pos - d1] - s2 * pt_vals[pos - d2]) % 26
                        for pos in b2_valid
                    ]
                    counts = [0] * 26
                    best_c = 0
                    best_cnt = 0
                    for r in res_b1:
                        nv = counts[r] + 1
                        counts[r] = nv
                        if nv > best_cnt:
                            best_cnt = nv
                            best_c = r
                    for r in res_b2:
                        nv = counts[r] + 1
                        counts[r] = nv
                        if nv > best_cnt:
                            best_cnt = nv
                            best_c = r

                    # Check if block 1 is 100% consistent for some c_b1
                    b1_is_exact = (len(set(res_b1)) == 1)
                    if b1_is_exact:
                        c_b1 = res_b1[0]
                        block1_consistent_propagated += 1
                        pt_full = propagate_pt_2tap_from_block1(
                            ct_vals, pt_b1, alphabet, mode, d1, d2, s1, s2, c_b1
                        )
                        fc, _ = check_cribs(pt_full)
                        ioc_f = index_of_coincidence(pt_full)
                        win_m = counts[c_b1]
                        hit = PT2TapHit(
                            window_matches=win_m,
                            window_total=n_all,
                            window_ratio=win_m / n_all,
                            full_cribs=fc,
                            alpha_name=alpha_name,
                            mode=mode,
                            d1=d1,
                            d2=d2,
                            s1=s1,
                            s2=s2,
                            c=c_b1,
                            ioc_full=ioc_f,
                            pt_full=pt_full,
                        )
                        if win_m == n_all:
                            full_window_matches.append(hit)
                        if best_full_crib_hit is None or (fc, win_m) > (
                            best_full_crib_hit.full_cribs,
                            best_full_crib_hit.window_matches,
                        ):
                            best_full_crib_hit = hit

                    # Track best window match per d2
                    cur = best_by_d2[d2]
                    if cur is None or best_cnt > cur.window_matches:
                        pt_full = propagate_pt_2tap_from_block1(
                            ct_vals, pt_b1, alphabet, mode, d1, d2, s1, s2, best_c
                        )
                        fc, _ = check_cribs(pt_full)
                        hit = PT2TapHit(
                            window_matches=best_cnt,
                            window_total=n_all,
                            window_ratio=best_cnt / n_all,
                            full_cribs=fc,
                            alpha_name=alpha_name,
                            mode=mode,
                            d1=d1,
                            d2=d2,
                            s1=s1,
                            s2=s2,
                            c=best_c,
                            ioc_full=index_of_coincidence(pt_full),
                            pt_full=pt_full,
                        )
                        best_by_d2[d2] = hit
                        if best_full_crib_hit is None or (fc, best_cnt) > (
                            best_full_crib_hit.full_cribs,
                            best_full_crib_hit.window_matches,
                        ):
                            best_full_crib_hit = hit

                    if has_lag7:
                        if best_lag7_hit is None or (best_cnt / n_all, best_cnt) > (
                            best_lag7_hit.window_ratio,
                            best_lag7_hit.window_matches,
                        ):
                            pt_full = propagate_pt_2tap_from_block1(
                                ct_vals, pt_b1, alphabet, mode, d1, d2, s1, s2, best_c
                            )
                            fc, _ = check_cribs(pt_full)
                            best_lag7_hit = PT2TapHit(
                                window_matches=best_cnt,
                                window_total=n_all,
                                window_ratio=best_cnt / n_all,
                                full_cribs=fc,
                                alpha_name=alpha_name,
                                mode=mode,
                                d1=d1,
                                d2=d2,
                                s1=s1,
                                s2=s2,
                                c=best_c,
                                ioc_full=index_of_coincidence(pt_full),
                                pt_full=pt_full,
                            )

    return {
        "tested": tested,
        "block1_consistent_propagated": block1_consistent_propagated,
        "full_window_matches": full_window_matches,
        "best_by_d2": best_by_d2,
        "best_full_crib_hit": best_full_crib_hit,
        "best_lag7_hit": best_lag7_hit,
    }


# =============================================================================
# Part A3: Mixed PT + CT 2-Tap (d1 = 1..10, d2 = 1..20)
# =============================================================================

@dataclass
class Mixed2TapHit:
    window_matches: int
    window_total: int
    window_ratio: float
    full_cribs: int
    alpha_name: str
    mode: str
    d1: int
    d2: int
    s1: int
    s2: int
    c: int
    ioc_tail: float
    pt_tail: str


def propagate_mixed_2tap_from_block1(
    ct_vals: list[int],
    pt_block1: list[int],  # positions 21..33
    alphabet: str,
    mode: str,
    d1: int,
    d2: int,
    s1: int,
    s2: int,
    c: int,
) -> tuple[str, str]:
    """Propagate mixed PT+CT 2-tap forward (21+d1..96) and backward from the d1-char seed."""
    n = len(ct_vals)
    pt = [0] * n
    # Only seed the minimal d1-character state at positions 21..21+d1-1
    for offset in range(d1):
        pt[BLOCK1_START + offset] = pt_block1[offset]

    # Forward from 21+d1..n-1 (genuinely decrypts rest of EASTNORTHEAST and all of BERLINCLOCK)
    for i in range(BLOCK1_START + d1, n):
        k_val = (s1 * pt[i - d1] + s2 * ct_vals[i - d2] + c) % 26
        pt[i] = _decrypt_val(ct_vals[i], k_val, mode)

    # Backward from 20 down to max(0, d2 - d1)
    min_pos = max(0, d2 - d1)
    for pos in range(BLOCK1_START - 1, min_pos - 1, -1):
        i = pos + d1
        k_req = _required_key(ct_vals[i], pt[i], mode)
        pt[pos] = (s1 * (k_req - s2 * ct_vals[i - d2] - c)) % 26

    full = "".join(alphabet[v] for v in pt)
    return full, full[min_pos:]


def run_part_a3(
    ct: str = K4_CIPHERTEXT,
    cribs: dict[int, str] = CRIB_CHARS,
    max_d1: int = 10,
    max_d2: int = 20,
) -> dict:
    """Exhaustive Mixed PT+CT 2-tap for d1 = 1..10, d2 = 1..20."""
    mode_data = _precompute_mode_arrays(ct, cribs)
    tested = 0
    block1_consistent_propagated = 0
    full_window_matches: list[Mixed2TapHit] = []
    best_by_d1: dict[int, Mixed2TapHit | None] = {d1: None for d1 in range(1, max_d1 + 1)}
    best_full_crib_hit: Mixed2TapHit | None = None
    best_lag7_hit: Mixed2TapHit | None = None

    for alpha_name, alphabet, mode, ct_vals, pt_vals, k_req in mode_data:
        pt_b1 = [pt_vals[pos] for pos in BLOCK1_POS]
        for d1 in range(1, max_d1 + 1):
            b1_valid = [pos for pos in BLOCK1_POS if pos - d1 >= BLOCK1_START]
            b2_valid = [pos for pos in BLOCK2_POS if pos - d1 >= BLOCK2_START]
            n_all = len(b1_valid) + len(b2_valid)
            pt_b1_d1 = [pt_vals[pos - d1] for pos in b1_valid]
            pt_b2_d1 = [pt_vals[pos - d1] for pos in b2_valid]
            k_b1 = [k_req[pos] for pos in b1_valid]
            k_b2 = [k_req[pos] for pos in b2_valid]

            for d2 in range(1, max_d2 + 1):
                has_lag7 = (d1 == 7 or d2 == 7)
                ct_b1_d2 = [ct_vals[pos - d2] for pos in b1_valid]
                ct_b2_d2 = [ct_vals[pos - d2] for pos in b2_valid]

                for s1, s2 in SIGNS:
                    tested += 26
                    res_b1 = [
                        (k_b1[k] - s1 * pt_b1_d1[k] - s2 * ct_b1_d2[k]) % 26
                        for k in range(len(b1_valid))
                    ]
                    res_b2 = [
                        (k_b2[k] - s1 * pt_b2_d1[k] - s2 * ct_b2_d2[k]) % 26
                        for k in range(len(b2_valid))
                    ]
                    counts = [0] * 26
                    best_c = 0
                    best_cnt = 0
                    for r in res_b1:
                        nv = counts[r] + 1
                        counts[r] = nv
                        if nv > best_cnt:
                            best_cnt = nv
                            best_c = r
                    for r in res_b2:
                        nv = counts[r] + 1
                        counts[r] = nv
                        if nv > best_cnt:
                            best_cnt = nv
                            best_c = r

                    # If block 1 is 100% consistent, propagate forward to verify BERLINCLOCK
                    if len(set(res_b1)) == 1:
                        c_b1 = res_b1[0]
                        block1_consistent_propagated += 1
                        full_pt, tail_pt = propagate_mixed_2tap_from_block1(
                            ct_vals, pt_b1, alphabet, mode, d1, d2, s1, s2, c_b1
                        )
                        fc, _ = check_cribs(full_pt)
                        win_m = counts[c_b1]
                        hit = Mixed2TapHit(
                            window_matches=win_m,
                            window_total=n_all,
                            window_ratio=win_m / n_all,
                            full_cribs=fc,
                            alpha_name=alpha_name,
                            mode=mode,
                            d1=d1,
                            d2=d2,
                            s1=s1,
                            s2=s2,
                            c=c_b1,
                            ioc_tail=index_of_coincidence(tail_pt),
                            pt_tail=full_pt,
                        )
                        if win_m == n_all:
                            full_window_matches.append(hit)
                        if best_full_crib_hit is None or (fc, win_m) > (
                            best_full_crib_hit.full_cribs,
                            best_full_crib_hit.window_matches,
                        ):
                            best_full_crib_hit = hit

                    cur = best_by_d1[d1]
                    if cur is None or best_cnt > cur.window_matches:
                        full_pt, tail_pt = propagate_mixed_2tap_from_block1(
                            ct_vals, pt_b1, alphabet, mode, d1, d2, s1, s2, best_c
                        )
                        fc, _ = check_cribs(full_pt)
                        hit = Mixed2TapHit(
                            window_matches=best_cnt,
                            window_total=n_all,
                            window_ratio=best_cnt / n_all,
                            full_cribs=fc,
                            alpha_name=alpha_name,
                            mode=mode,
                            d1=d1,
                            d2=d2,
                            s1=s1,
                            s2=s2,
                            c=best_c,
                            ioc_tail=index_of_coincidence(tail_pt),
                            pt_tail=full_pt,
                        )
                        best_by_d1[d1] = hit
                        if best_full_crib_hit is None or (fc, best_cnt) > (
                            best_full_crib_hit.full_cribs,
                            best_full_crib_hit.window_matches,
                        ):
                            best_full_crib_hit = hit

                    if has_lag7:
                        if best_lag7_hit is None or (best_cnt / n_all, best_cnt) > (
                            best_lag7_hit.window_ratio,
                            best_lag7_hit.window_matches,
                        ):
                            full_pt, tail_pt = propagate_mixed_2tap_from_block1(
                                ct_vals, pt_b1, alphabet, mode, d1, d2, s1, s2, best_c
                            )
                            fc, _ = check_cribs(full_pt)
                            best_lag7_hit = Mixed2TapHit(
                                window_matches=best_cnt,
                                window_total=n_all,
                                window_ratio=best_cnt / n_all,
                                full_cribs=fc,
                                alpha_name=alpha_name,
                                mode=mode,
                                d1=d1,
                                d2=d2,
                                s1=s1,
                                s2=s2,
                                c=best_c,
                                ioc_tail=index_of_coincidence(tail_pt),
                                pt_tail=full_pt,
                            )

    return {
        "tested": tested,
        "block1_consistent_propagated": block1_consistent_propagated,
        "full_window_matches": full_window_matches,
        "best_by_d1": best_by_d1,
        "best_full_crib_hit": best_full_crib_hit,
        "best_lag7_hit": best_lag7_hit,
    }


# =============================================================================
# Part B: 2-Stage Homophonic Masking + Outer Polyalphabetic
# =============================================================================

@dataclass
class HomophonicHit:
    family: str
    alpha_name: str
    mode: str
    key_desc: str
    homophonic_score: int  # 24 - char_conflicts (24 == 0 conflicts)
    char_conflicts: int
    pair_conflicts: int
    distinct_int_on_cribs: int
    ioc_int: float
    implied_pt_chi2: float
    max_excess_ratio: float
    int_text: str


def evaluate_homophonic_uniqueness(
    int_vals: list[int],
    crib_pos: tuple[int, ...],
    crib_pt_chars: tuple[str, ...],
) -> tuple[int, int, int, int]:
    """Return (homophonic_score, char_conflicts, pair_conflicts, distinct_int_syms)."""
    sym_to_pt: dict[int, dict[str, int]] = {}
    for pos, p_ch in zip(crib_pos, crib_pt_chars):
        y = int_vals[pos]
        d = sym_to_pt.get(y)
        if d is None:
            sym_to_pt[y] = {p_ch: 1}
        else:
            d[p_ch] = d.get(p_ch, 0) + 1

    score = 0
    pair_conflicts = 0
    for d in sym_to_pt.values():
        if len(d) == 1:
            score += next(iter(d.values()))
        else:
            vals = list(d.values())
            tot = sum(vals)
            score += max(vals)
            # Pairs with different PT letters
            pair_conflicts += (tot * tot - sum(v * v for v in vals)) // 2

    char_conflicts = len(crib_pos) - score
    return score, char_conflicts, pair_conflicts, len(sym_to_pt)


def analyze_homophonic_english_fit(
    int_vals: list[int],
    alphabet: str,
    crib_pos: tuple[int, ...],
    crib_pt_chars: tuple[str, ...],
) -> tuple[float, float, float]:
    """For a 0-conflict intermediate text, evaluate IoC and homophonic English fit.

    Returns (ioc_int, chi2_implied_pt, max_excess_ratio).
    In a true homophonic English cipher:
      - Each crib PT letter p has a set of observed INT homophones S(p).
      - The total occurrences in the 97-char INT of symbols in S(p) cannot exceed
        the true count of p in the 97-char plaintext (so obs_frac / eng_frac should
        not be wildly > 1, especially for rare letters like K, B, C, H).
      - Chi-squared is computed over the 13 crib PT letters + 1 bucket for remaining
        13 English letters.
    """
    n = len(int_vals)
    int_text = "".join(alphabet[v] for v in int_vals)
    ioc_int = index_of_coincidence(int_text)

    counts_all = Counter(int_vals)
    pt_to_syms: dict[str, set[int]] = {}
    for pos, p_ch in zip(crib_pos, crib_pt_chars):
        pt_to_syms.setdefault(p_ch, set()).add(int_vals[pos])

    chi2 = 0.0
    max_excess_ratio = 0.0
    assigned_total = 0
    covered_eng_pct = 0.0
    for p_ch, syms in pt_to_syms.items():
        obs = sum(counts_all[s] for s in syms)
        assigned_total += obs
        eng_pct = ENGLISH_FREQ[p_ch]
        covered_eng_pct += eng_pct
        exp = n * (eng_pct / 100.0)
        chi2 += ((obs - exp) ** 2) / exp
        ratio = obs / exp
        if ratio > max_excess_ratio:
            max_excess_ratio = ratio

    rem_obs = n - assigned_total
    rem_exp = n * ((100.0 - covered_eng_pct) / 100.0)
    if rem_exp > 0:
        chi2 += ((rem_obs - rem_exp) ** 2) / rem_exp

    return ioc_int, chi2, max_excess_ratio


def _peel_periodic(ct_vals: list[int], key_vals: list[int], mode: str) -> list[int]:
    klen = len(key_vals)
    if mode == "vigenere":
        return [(ct_vals[i] - key_vals[i % klen]) % 26 for i in range(len(ct_vals))]
    if mode == "beaufort":
        return [(key_vals[i % klen] - ct_vals[i]) % 26 for i in range(len(ct_vals))]
    if mode == "variant":
        return [(ct_vals[i] + key_vals[i % klen]) % 26 for i in range(len(ct_vals))]
    raise ValueError(f"Unknown mode: {mode}")


def run_part_b(
    ct: str = K4_CIPHERTEXT,
    cribs: dict[int, str] = CRIB_CHARS,
) -> dict:
    """Test 2-stage Homophonic + Outer Vigenere/Beaufort/Variant/Quagmire."""
    crib_pos = tuple(sorted(cribs.keys()))
    crib_pt_chars = tuple(cribs[pos] for pos in crib_pos)

    # Baseline: raw K4 CT without any outer layer
    std_idx = _alpha_index(STD_ALPHABET)
    raw_vals = [std_idx[ch] for ch in ct]
    raw_score, raw_c_conf, raw_p_conf, raw_dist = evaluate_homophonic_uniqueness(
        raw_vals, crib_pos, crib_pt_chars
    )

    b1_tested_unshifted = 0
    b1_tested_all_offsets = 0
    b2_tested_quagmire = 0
    b3_tested_short_per = 0

    best_b1: HomophonicHit | None = None
    best_b2: HomophonicHit | None = None
    best_b3: HomophonicHit | None = None
    zero_conflict_hits: list[HomophonicHit] = []

    def _record(
        family: str,
        alpha_name: str,
        alphabet: str,
        mode: str,
        key_desc: str,
        int_vals: list[int],
        score: int,
        c_conf: int,
        p_conf: int,
        dist: int,
    ) -> HomophonicHit:
        ioc_int, chi2, max_ex = analyze_homophonic_english_fit(
            int_vals, alphabet, crib_pos, crib_pt_chars
        )
        return HomophonicHit(
            family=family,
            alpha_name=alpha_name,
            mode=mode,
            key_desc=key_desc,
            homophonic_score=score,
            char_conflicts=c_conf,
            pair_conflicts=p_conf,
            distinct_int_on_cribs=dist,
            ioc_int=ioc_int,
            implied_pt_chi2=chi2,
            max_excess_ratio=max_ex,
            int_text="".join(alphabet[v] for v in int_vals),
        )

    # B1: 72 Kryptos keywords x all phase offsets x (STD, KRYPTOS) x (Vig, Beau, Var)
    for alpha_name, alphabet in ALPHABETS:
        idx = _alpha_index(alphabet)
        ct_vals = [idx[ch] for ch in ct]
        for kw in KRYPTOS_KEYWORDS:
            kw_vals = [idx[ch] for ch in kw]
            klen = len(kw_vals)
            for offset in range(klen):
                rot_vals = kw_vals[offset:] + kw_vals[:offset]
                for mode in MODES:
                    b1_tested_all_offsets += 1
                    if offset == 0:
                        b1_tested_unshifted += 1
                    int_vals = _peel_periodic(ct_vals, rot_vals, mode)
                    score, c_conf, p_conf, dist = evaluate_homophonic_uniqueness(
                        int_vals, crib_pos, crib_pt_chars
                    )
                    if c_conf == 0:
                        hit = _record(
                            "B1_keyword", alpha_name, alphabet, mode,
                            f"{kw}@{offset}", int_vals, score, c_conf, p_conf, dist
                        )
                        zero_conflict_hits.append(hit)
                        if best_b1 is None or (hit.homophonic_score, -hit.pair_conflicts) > (
                            best_b1.homophonic_score, -best_b1.pair_conflicts
                        ):
                            best_b1 = hit
                    elif best_b1 is None or (score, -p_conf) > (
                        best_b1.homophonic_score, -best_b1.pair_conflicts
                    ):
                        best_b1 = _record(
                            "B1_keyword", alpha_name, alphabet, mode,
                            f"{kw}@{offset}", int_vals, score, c_conf, p_conf, dist
                        )

    # B2: Quagmire III (16 keyed alphabets x 72 keywords x Vig/Beau/Var, offset 0)
    for a_kw in QUAGMIRE_ALPHA_KEYWORDS:
        alphabet = make_keyed_alphabet(a_kw)
        idx = _alpha_index(alphabet)
        ct_vals = [idx[ch] for ch in ct]
        for kw in KRYPTOS_KEYWORDS:
            kw_vals = [idx[ch] for ch in kw]
            for mode in MODES:
                b2_tested_quagmire += 1
                int_vals = _peel_periodic(ct_vals, kw_vals, mode)
                score, c_conf, p_conf, dist = evaluate_homophonic_uniqueness(
                    int_vals, crib_pos, crib_pt_chars
                )
                if c_conf == 0:
                    hit = _record(
                        "B2_quagmire3", f"Q3({a_kw})", alphabet, mode,
                        kw, int_vals, score, c_conf, p_conf, dist
                    )
                    zero_conflict_hits.append(hit)
                    if best_b2 is None or (hit.homophonic_score, -hit.pair_conflicts) > (
                        best_b2.homophonic_score, -best_b2.pair_conflicts
                    ):
                        best_b2 = hit
                elif best_b2 is None or (score, -p_conf) > (
                    best_b2.homophonic_score, -best_b2.pair_conflicts
                ):
                    best_b2 = _record(
                        "B2_quagmire3", f"Q3({a_kw})", alphabet, mode,
                        kw, int_vals, score, c_conf, p_conf, dist
                    )

    # B3: Exhaustive arbitrary periodic outer keys for p = 2, 3, 4 (fixing k[0] = 0
    # since adding a constant to all k[r] is a bijection on INT and preserves uniqueness).
    # Fast crib-only evaluation first, full INT reconstruction only on new best or 0-conflict.
    crib_pt_ids = [ord(ch) - 65 for ch in crib_pt_chars]
    b3_effective_total = 0

    for alpha_name, alphabet in ALPHABETS:
        idx = _alpha_index(alphabet)
        ct_vals = [idx[ch] for ch in ct]
        ct_crib = [ct_vals[pos] for pos in crib_pos]
        for mode in MODES:
            # For beaufort: y = (k - c) mod 26; for vig: y = (c - k) mod 26; for var: y = (c + k) mod 26
            # Notice: in vig, replacing k by -k gives var, so testing all k in 0..25 covers both,
            # and in beaufort, y = -(c - k) mod 26 is a bijection of vig!
            # Wait: negating y (y -> -y mod 26) is ALSO a bijection on INT, so Beaufort has
            # the EXACT same homophonic conflict structure as Vigenere (with k -> k)!
            # Still, we test all 3 modes explicitly for exact accounting & clear reporting.
            for p in (2, 3, 4):
                pos_mod = [pos % p for pos in crib_pos]
                # Pre-split crib indices by residue class
                # Actually, fast direct loop over k[1..p-1]
                if p == 2:
                    key_iter = ((0, k1) for k1 in range(26))
                    b3_effective_total += 26 * 26
                elif p == 3:
                    key_iter = ((0, k1, k2) for k1 in range(26) for k2 in range(26))
                    b3_effective_total += 26 ** 3
                else:
                    key_iter = (
                        (0, k1, k2, k3)
                        for k1 in range(26)
                        for k2 in range(26)
                        for k3 in range(26)
                    )
                    b3_effective_total += 26 ** 4

                if mode == "vigenere":
                    sign_c, sign_k = 1, -1
                elif mode == "beaufort":
                    sign_c, sign_k = -1, 1
                else:
                    sign_c, sign_k = 1, 1

                # Precompute signed ct at cribs
                sc_crib = [(sign_c * c) % 26 for c in ct_crib]
                best_b3_score = best_b3.homophonic_score if best_b3 else -1

                for ktuple in key_iter:
                    b3_tested_short_per += 1
                    # Fast conflict check: map y -> first seen pt_id; count conflicts
                    seen_pt = [-1] * 26
                    has_conflict = False
                    # Quick exact 0-conflict filter first
                    for j in range(24):
                        y = (sc_crib[j] + sign_k * ktuple[pos_mod[j]]) % 26
                        pid = crib_pt_ids[j]
                        prev = seen_pt[y]
                        if prev == -1:
                            seen_pt[y] = pid
                        elif prev != pid:
                            has_conflict = True
                            break

                    if not has_conflict:
                        int_vals = _peel_periodic(ct_vals, list(ktuple), mode)
                        score, c_conf, p_conf, dist = evaluate_homophonic_uniqueness(
                            int_vals, crib_pos, crib_pt_chars
                        )
                        key_str = "".join(alphabet[v] for v in ktuple)
                        hit = _record(
                            f"B3_per{p}", alpha_name, alphabet, mode,
                            f"{key_str}(p={p})", int_vals, score, c_conf, p_conf, dist
                        )
                        zero_conflict_hits.append(hit)
                        if best_b3 is None or hit.homophonic_score > best_b3.homophonic_score:
                            best_b3 = hit
                            best_b3_score = hit.homophonic_score
                    elif best_b3_score < 23:
                        # Only compute full score if we haven't already found 23 or 24
                        # Fast upper-bound or full eval
                        int_vals = _peel_periodic(ct_vals, list(ktuple), mode)
                        score, c_conf, p_conf, dist = evaluate_homophonic_uniqueness(
                            int_vals, crib_pos, crib_pt_chars
                        )
                        if best_b3 is None or (score, -p_conf) > (
                            best_b3.homophonic_score, -best_b3.pair_conflicts
                        ):
                            key_str = "".join(alphabet[v] for v in ktuple)
                            best_b3 = _record(
                                f"B3_per{p}", alpha_name, alphabet, mode,
                                f"{key_str}(p={p})", int_vals, score, c_conf, p_conf, dist
                            )
                            best_b3_score = best_b3.homophonic_score

    # B4: Exhaustive periodic outer keys for p = 5 across STD & KRYPTOS.
    # Mathematically, for homophonic uniqueness (y_i == y_j), Variant(k) == Vigenere(-k)
    # and Beaufort(k) == -Vigenere(k) (negation is a bijection), and shifting all k[r] by c
    # is a bijection. Thus testing Vigenere with k[0] = 0 over all 26^4 tuples exhaustively
    # covers ALL 6 modes x 26^5 = 71,288,256 keys!
    b4_tested_eq = 0
    b4_effective_total = 0
    b4_zero_hits: list[HomophonicHit] = []
    pos_mod5 = [pos % 5 for pos in crib_pos]
    for alpha_name, alphabet in ALPHABETS:
        idx = _alpha_index(alphabet)
        ct_vals = [idx[ch] for ch in ct]
        ct_crib = [ct_vals[pos] for pos in crib_pos]
        b4_effective_total += 3 * (26 ** 5)
        for k1 in range(26):
            for k2 in range(26):
                for k3 in range(26):
                    for k4 in range(26):
                        b4_tested_eq += 1
                        kt = (0, k1, k2, k3, k4)
                        seen_pt = [-1] * 26
                        conflict = False
                        for j in range(24):
                            y = (ct_crib[j] - kt[pos_mod5[j]]) % 26
                            pid = crib_pt_ids[j]
                            prev = seen_pt[y]
                            if prev == -1:
                                seen_pt[y] = pid
                            elif prev != pid:
                                conflict = True
                                break
                        if not conflict:
                            int_vals = _peel_periodic(ct_vals, list(kt), "vigenere")
                            score, c_conf, p_conf, dist = evaluate_homophonic_uniqueness(
                                int_vals, crib_pos, crib_pt_chars
                            )
                            key_str = "".join(alphabet[v] for v in kt)
                            hit = _record(
                                "B4_per5", alpha_name, alphabet, "vig/beau/var",
                                f"{key_str}(p=5)", int_vals, score, c_conf, p_conf, dist
                            )
                            b4_zero_hits.append(hit)

    # Algebraic obstruction check: any period p dividing (j - i) for a crib pair (i, j)
    # with CT[i] == CT[j] and PT[i] != PT[j] is mathematically IMPOSSIBLE for ANY
    # Homophonic + Periodic Outer Polyalphabetic cipher (all alphabets/modes/Quagmire I-IV).
    blocked_periods: set[int] = set()
    obstruction_pairs: list[tuple[int, int, str, str, str]] = []
    for a_i in range(len(crib_pos)):
        for b_i in range(a_i + 1, len(crib_pos)):
            i, j = crib_pos[a_i], crib_pos[b_i]
            if ct[i] == ct[j] and crib_pt_chars[a_i] != crib_pt_chars[b_i]:
                obstruction_pairs.append((i, j, ct[i], crib_pt_chars[a_i], crib_pt_chars[b_i]))
                diff = j - i
                for d in range(1, diff + 1):
                    if diff % d == 0:
                        blocked_periods.add(d)

    zero_conflict_hits.sort(key=lambda h: (h.implied_pt_chi2, h.max_excess_ratio))
    b4_zero_hits.sort(key=lambda h: (h.implied_pt_chi2, h.max_excess_ratio))
    return {
        "raw_k4": (raw_score, raw_c_conf, raw_p_conf, raw_dist),
        "blocked_periods": sorted(blocked_periods),
        "obstruction_pairs": obstruction_pairs,
        "b1_tested_unshifted": b1_tested_unshifted,
        "b1_tested_all_offsets": b1_tested_all_offsets,
        "b2_tested_quagmire": b2_tested_quagmire,
        "b3_tested_short_per": b3_tested_short_per,
        "b3_effective_total": b3_effective_total,
        "b4_tested_eq": b4_tested_eq,
        "b4_effective_total": b4_effective_total,
        "best_b1": best_b1,
        "best_b2": best_b2,
        "best_b3": best_b3,
        "zero_conflict_hits": zero_conflict_hits,
        "b4_zero_hits": b4_zero_hits,
    }


# =============================================================================
# Synthetic Roundtrip Verification Tests
# =============================================================================

def run_synthetic_tests() -> None:
    """Verify all solvers on synthetic ground-truth instances with K4 cribs."""
    rng = random.Random(39039)
    # Build a 97-char synthetic English-like plaintext containing the exact K4 cribs
    eng_letters = list(ENGLISH_FREQ.keys())
    eng_weights = [ENGLISH_FREQ[ch] for ch in eng_letters]
    pt_list = rng.choices(eng_letters, weights=eng_weights, k=N)
    for pos, ch in CRIB_CHARS.items():
        pt_list[pos] = ch
    syn_pt = "".join(pt_list)

    # 1. Verify A1 (CT 2-tap with lag 7, periodic base p = 3, KRYPTOS Beaufort)
    alpha = KRYPTOS_ALPHABET
    idx = _alpha_index(alpha)
    pt_vals = [idx[ch] for ch in syn_pt]
    d1, d2, s1, s2 = 3, 7, 1, -1
    base = (5, 14, 21)
    ct_vals = [0] * N
    for i in range(N):
        if i >= d2:
            k_val = (base[i % 3] + s1 * ct_vals[i - d1] + s2 * ct_vals[i - d2]) % 26
        else:
            k_val = base[i % 3]
        ct_vals[i] = _encrypt_val(pt_vals[i], k_val, "beaufort")
    syn_ct_a1 = "".join(alpha[v] for v in ct_vals)
    res_a1 = run_part_a1(syn_ct_a1, CRIB_CHARS, max_lag=8, max_period=3)
    hit_p3 = res_a1["per_best_by_p"][3]
    assert hit_p3 is not None and hit_p3.score == 24, f"A1 roundtrip failed: {hit_p3}"
    assert hit_p3.pt_preview[d2:] == syn_pt[d2:], "A1 decrypted tail mismatch"

    # 2. Verify A2 (PT 2-tap with lag 7, STD Vigenere)
    alpha2 = STD_ALPHABET
    idx2 = _alpha_index(alpha2)
    pt_vals2 = [idx2[ch] for ch in syn_pt]
    d1, d2, s1, s2, c = 2, 7, -1, 1, 11
    ct_vals2 = [0] * N
    for i in range(N):
        if i >= d2:
            k_val = (s1 * pt_vals2[i - d1] + s2 * pt_vals2[i - d2] + c) % 26
        else:
            k_val = c
        ct_vals2[i] = _encrypt_val(pt_vals2[i], k_val, "vigenere")
    syn_ct_a2 = "".join(alpha2[v] for v in ct_vals2)
    res_a2 = run_part_a2(syn_ct_a2, CRIB_CHARS, max_lag=8)
    assert res_a2["best_full_crib_hit"] is not None
    assert res_a2["best_full_crib_hit"].full_cribs == 24, (
        f"A2 roundtrip failed: {res_a2['best_full_crib_hit']}"
    )
    assert res_a2["best_full_crib_hit"].pt_full[d2:] == syn_pt[d2:], "A2 propagation mismatch"

    # 3. Verify A3 (Mixed PT+CT 2-tap with d1=4, d2=7, KRYPTOS Variant)
    alpha3 = KRYPTOS_ALPHABET
    idx3 = _alpha_index(alpha3)
    pt_vals3 = [idx3[ch] for ch in syn_pt]
    d1, d2, s1, s2, c = 4, 7, 1, 1, 19
    ct_vals3 = [0] * N
    for i in range(N):
        p_tap = pt_vals3[i - d1] if i >= d1 else 0
        c_tap = ct_vals3[i - d2] if i >= d2 else 0
        k_val = (s1 * p_tap + s2 * c_tap + c) % 26
        ct_vals3[i] = _encrypt_val(pt_vals3[i], k_val, "variant")
    syn_ct_a3 = "".join(alpha3[v] for v in ct_vals3)
    res_a3 = run_part_a3(syn_ct_a3, CRIB_CHARS, max_d1=5, max_d2=8)
    assert res_a3["best_full_crib_hit"] is not None
    assert res_a3["best_full_crib_hit"].full_cribs == 24, (
        f"A3 roundtrip failed: {res_a3['best_full_crib_hit']}"
    )

    # 4. Verify Part B (Homophonic masking + outer KRYPTOS Vigenere with PALIMPSEST)
    # Build a valid homophonic map (1-to-many for E/T/A/O, 1-to-1 for others)
    # Using a simple partition of 26 symbols where E gets 2 symbols, rest get 1 (drop Z)
    hom_map: dict[str, list[str]] = {
        "E": ["A", "Z"],
    }
    pool = [ch for ch in STD_ALPHABET if ch not in ("A", "Z")]
    other_pt = [ch for ch in STD_ALPHABET if ch not in ("E", "Z")]
    for p_ch, sym in zip(other_pt, pool):
        hom_map[p_ch] = [sym]
    hom_map["Z"] = ["Z"]  # won't appear in cribs
    syn_pt_noz = "".join("E" if ch == "Z" else ch for ch in syn_pt)
    int_chars = [rng.choice(hom_map[ch]) for ch in syn_pt_noz]
    # Outer layer: KRYPTOS Vigenere with PALIMPSEST
    k_idx = _alpha_index(KRYPTOS_ALPHABET)
    kw_vals = [k_idx[ch] for ch in "PALIMPSEST"]
    syn_ct_b = "".join(
        KRYPTOS_ALPHABET[(k_idx[int_chars[i]] + kw_vals[i % len(kw_vals)]) % 26]
        for i in range(N)
    )
    # Peel it back and verify 0 conflicts
    peeled = _peel_periodic([k_idx[ch] for ch in syn_ct_b], kw_vals, "vigenere")
    score, c_conf, p_conf, _dist = evaluate_homophonic_uniqueness(
        peeled, CRIB_POSITIONS, tuple(CRIB_CHARS[p] for p in CRIB_POSITIONS)
    )
    assert score == 24 and c_conf == 0 and p_conf == 0, (
        f"Part B roundtrip failed: score={score}, c_conf={c_conf}, p_conf={p_conf}"
    )
    print("[PASS] Synthetic roundtrip tests (A1, A2, A3, B) all passed 24/24.")


# =============================================================================
# Main Execution & Reporting
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Experiment H39: 2-Tap Non-Adjacent Feedback (incl. Lag 7) & 2-Stage Homophonic")
    print("=" * 78)

    run_synthetic_tests()
    t_syn = time.perf_counter()
    print(f"Synthetic verification time: {t_syn - t0:.2f}s\n")

    # --- Part A1 ---
    t_a1_0 = time.perf_counter()
    res_a1 = run_part_a1()
    t_a1 = time.perf_counter() - t_a1_0

    cb = res_a1["const_best"]
    cl7 = res_a1["const_lag7_best"]
    print("-" * 78)
    print(f"[Part A1] CT 2-Tap (1 <= d1 < d2 <= 20, 6 modes) -- {t_a1:.2f}s")
    print(f"  Constant offset (p=1): {res_a1['const_tested']:,} configs tested")
    print(
        f"    Overall best : {cb.score}/24 | {cb.alpha_name}/{cb.mode} "
        f"d=({cb.d1},{cb.d2}) s=({cb.s1:+d},{cb.s2:+d}) c={cb.base[0]} | "
        f"IoC={cb.ioc_valid:.4f}"
    )
    print(
        f"    Lag-7 best   : {cl7.score}/24 | {cl7.alpha_name}/{cl7.mode} "
        f"d=({cl7.d1},{cl7.d2}) s=({cl7.s1:+d},{cl7.s2:+d}) c={cl7.base[0]} | "
        f"IoC={cl7.ioc_valid:.4f}"
    )
    print(f"  Periodic base (p=2..8): exact search over {res_a1['per_effective_keys_total']:,} effective keys")
    for p in range(2, 9):
        hb = res_a1["per_best_by_p"][p]
        hl7 = res_a1["per_lag7_by_p"][p]
        print(
            f"    p={p}: best={hb.score}/24 ({hb.alpha_name}/{hb.mode} d=({hb.d1},{hb.d2}) "
            f"s=({hb.s1:+d},{hb.s2:+d}) IoC={hb.ioc_valid:.4f}) | "
            f"lag7={hl7.score}/24 (d=({hl7.d1},{hl7.d2}) IoC={hl7.ioc_valid:.4f})"
        )

    # --- Part A2 ---
    t_a2_0 = time.perf_counter()
    res_a2 = run_part_a2()
    t_a2 = time.perf_counter() - t_a2_0

    a2_best = res_a2["best_full_crib_hit"]
    a2_l7 = res_a2["best_lag7_hit"]
    print("\n" + "-" * 78)
    print(f"[Part A2] PT 2-Tap (1 <= d1 < d2 <= 10, 6 modes) -- {t_a2:.2f}s")
    print(
        f"  Tested: {res_a2['tested']:,} configs | "
        f"Block-1 exact propagated: {res_a2['block1_consistent_propagated']} | "
        f"Full window matches (both blocks): {len(res_a2['full_window_matches'])}"
    )
    for d2 in range(2, 11):
        h = res_a2["best_by_d2"][d2]
        print(
            f"    d2={d2:2d} (N_valid={h.window_total:2d}): "
            f"win={h.window_matches:2d}/{h.window_total:2d} ({h.window_ratio:.2f}) | "
            f"full_cribs={h.full_cribs:2d}/24 | {h.alpha_name}/{h.mode} "
            f"d=({h.d1},{h.d2}) s=({h.s1:+d},{h.s2:+d}) c={h.c:2d} | IoC={h.ioc_full:.4f}"
        )
    print(
        f"  Best full-propagated cribs: {a2_best.full_cribs}/24 "
        f"(win={a2_best.window_matches}/{a2_best.window_total}, "
        f"{a2_best.alpha_name}/{a2_best.mode} d=({a2_best.d1},{a2_best.d2}) "
        f"s=({a2_best.s1:+d},{a2_best.s2:+d}) c={a2_best.c}, IoC={a2_best.ioc_full:.4f})"
    )
    print(
        f"  Best lag-7 PT 2-tap: win={a2_l7.window_matches}/{a2_l7.window_total}, "
        f"full_cribs={a2_l7.full_cribs}/24 ({a2_l7.alpha_name}/{a2_l7.mode} "
        f"d=({a2_l7.d1},{a2_l7.d2}) s=({a2_l7.s1:+d},{a2_l7.s2:+d}) c={a2_l7.c}, "
        f"IoC={a2_l7.ioc_full:.4f})"
    )

    # --- Part A3 ---
    t_a3_0 = time.perf_counter()
    res_a3 = run_part_a3()
    t_a3 = time.perf_counter() - t_a3_0

    a3_best = res_a3["best_full_crib_hit"]
    a3_l7 = res_a3["best_lag7_hit"]
    print("\n" + "-" * 78)
    print(f"[Part A3] Mixed PT+CT 2-Tap (d1=1..10, d2=1..20, 6 modes) -- {t_a3:.2f}s")
    print(
        f"  Tested: {res_a3['tested']:,} configs | "
        f"Block-1 exact propagated: {res_a3['block1_consistent_propagated']} | "
        f"Full window matches (both blocks): {len(res_a3['full_window_matches'])}"
    )
    for d1 in range(1, 11):
        h = res_a3["best_by_d1"][d1]
        print(
            f"    d1={d1:2d} (N_valid={h.window_total:2d}): "
            f"win={h.window_matches:2d}/{h.window_total:2d} ({h.window_ratio:.2f}) | "
            f"full_cribs={h.full_cribs:2d}/24 | {h.alpha_name}/{h.mode} "
            f"d=({h.d1},{h.d2}) s=({h.s1:+d},{h.s2:+d}) c={h.c:2d} | IoC={h.ioc_tail:.4f}"
        )
    print(
        f"  Best full-propagated cribs: {a3_best.full_cribs}/24 "
        f"(win={a3_best.window_matches}/{a3_best.window_total}, "
        f"{a3_best.alpha_name}/{a3_best.mode} d=({a3_best.d1},{a3_best.d2}) "
        f"s=({a3_best.s1:+d},{a3_best.s2:+d}) c={a3_best.c}, IoC={a3_best.ioc_tail:.4f})"
    )
    print(
        f"  Best lag-7 Mixed 2-tap: win={a3_l7.window_matches}/{a3_l7.window_total}, "
        f"full_cribs={a3_l7.full_cribs}/24 ({a3_l7.alpha_name}/{a3_l7.mode} "
        f"d=({a3_l7.d1},{a3_l7.d2}) s=({a3_l7.s1:+d},{a3_l7.s2:+d}) c={a3_l7.c}, "
        f"IoC={a3_l7.ioc_tail:.4f})"
    )

    # --- Part B ---
    t_b_0 = time.perf_counter()
    res_b = run_part_b()
    t_b = time.perf_counter() - t_b_0

    raw_s, raw_cc, raw_pc, raw_d = res_b["raw_k4"]
    print("\n" + "-" * 78)
    print(f"[Part B] 2-Stage Homophonic Masking + Outer Polyalphabetic -- {t_b:.2f}s")
    print(
        f"  Raw K4 baseline (no outer layer): homophonic_score={raw_s}/24 "
        f"(char_conflicts={raw_cc}, pair_conflicts={raw_pc}, distinct_ct_on_cribs={raw_d})"
    )
    bp_le25 = [p for p in res_b["blocked_periods"] if p <= 25]
    print(
        f"  Algebraically IMPOSSIBLE outer periods (p<=25, {len(res_b['obstruction_pairs'])} same-CT/diff-PT pairs): "
        f"{bp_le25}"
    )
    print(
        f"  B1 (72 keywords x all offsets x 6 modes): "
        f"{res_b['b1_tested_unshifted']:,} unshifted / {res_b['b1_tested_all_offsets']:,} total"
    )
    b1 = res_b["best_b1"]
    print(
        f"    B1 best: {b1.homophonic_score}/24 (conflicts={b1.char_conflicts}, "
        f"pairs={b1.pair_conflicts}, distinct={b1.distinct_int_on_cribs}) | "
        f"{b1.alpha_name}/{b1.mode} key={b1.key_desc} | IoC={b1.ioc_int:.4f}"
    )
    print(
        f"  B2 (Quagmire III: 16 keyed alphabets x 72 keywords x 3 modes): "
        f"{res_b['b2_tested_quagmire']:,} tested"
    )
    b2 = res_b["best_b2"]
    print(
        f"    B2 best: {b2.homophonic_score}/24 (conflicts={b2.char_conflicts}, "
        f"pairs={b2.pair_conflicts}, distinct={b2.distinct_int_on_cribs}) | "
        f"{b2.alpha_name}/{b2.mode} key={b2.key_desc} | IoC={b2.ioc_int:.4f}"
    )
    print(
        f"  B3 (Exhaustive periodic p=2..4 mod global shift x 6 modes): "
        f"{res_b['b3_tested_short_per']:,} eq-classes ({res_b['b3_effective_total']:,} effective keys)"
    )
    b3 = res_b["best_b3"]
    print(
        f"    B3 best: {b3.homophonic_score}/24 (conflicts={b3.char_conflicts}, "
        f"pairs={b3.pair_conflicts}, distinct={b3.distinct_int_on_cribs}) | "
        f"{b3.alpha_name}/{b3.mode} key={b3.key_desc} | IoC={b3.ioc_int:.4f}"
    )

    z_hits = res_b["zero_conflict_hits"]
    print(f"  Total 0-conflict (24/24) homophonic candidates across B1+B2+B3: {len(z_hits)}")
    for h in z_hits[:10]:
        print(
            f"    [0-CONFLICT] {h.family} {h.alpha_name}/{h.mode} key={h.key_desc} | "
            f"distinct={h.distinct_int_on_cribs} | IoC_int={h.ioc_int:.4f} | "
            f"implied_PT_chi2={h.implied_pt_chi2:.1f} | max_excess={h.max_excess_ratio:.2f}x"
        )

    b4_hits = res_b["b4_zero_hits"]
    print(
        f"  B4 (Exhaustive periodic p=5 mod shift & sign, STD+KRYPTOS): "
        f"{res_b['b4_tested_eq']:,} eq-classes ({res_b['b4_effective_total']:,} effective keys) -> "
        f"{len(b4_hits)} zero-conflict hits (expected random ~38)"
    )
    for h in b4_hits[:5]:
        print(
            f"    [B4 0-CONFLICT] {h.alpha_name} key={h.key_desc} | "
            f"distinct={h.distinct_int_on_cribs}/24 | IoC_int={h.ioc_int:.4f} | "
            f"implied_PT_chi2={h.implied_pt_chi2:.1f} | max_excess={h.max_excess_ratio:.2f}x"
        )

    total_explicit = (
        res_a1["const_tested"]
        + sum(res_a1["per_combos_by_p"].values())
        + res_a2["tested"]
        + res_a3["tested"]
        + res_b["b1_tested_all_offsets"]
        + res_b["b2_tested_quagmire"]
        + res_b["b3_tested_short_per"]
        + res_b["b4_tested_eq"]
    )
    total_time = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"SUMMARY (Total elapsed: {total_time:.2f}s)")
    print(f"  Explicit evaluations : {total_explicit:,}")
    print(
        f"  Effective keyspace   : "
        f"A1_per={res_a1['per_effective_keys_total']:,} + "
        f"B3_per={res_b['b3_effective_total']:,} + "
        f"B4_per5={res_b['b4_effective_total']:,} + "
        f"direct={res_a1['const_tested'] + res_a2['tested'] + res_a3['tested'] + res_b['b1_tested_all_offsets'] + res_b['b2_tested_quagmire']:,}"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
