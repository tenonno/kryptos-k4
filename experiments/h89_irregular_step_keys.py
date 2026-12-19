"""Experiment H89: Irregular-Step / Non-Periodic Key Schedules.

Pure cryptanalysis experiment for Kryptos K4.

Models non-periodic / irregular-step polyalphabetic key schedules that completely
evade periodic Index of Coincidence and autocorrelation:

  Part A: Sculpture Physical Row-Reset & Row-Shift Schedules
    - Row layouts: [4, 31, 31, 31] (splits at 4, 35, 66), [31, 31, 31, 4]
      (splits at 31, 62, 93), and uniform widths w = 7..31.
    - Modes:
      (A1) Key resets to index 0 at every row boundary.
      (A2) Key advances by an extra shift s in 0..25 at every row boundary
           (both additive alphabet shift per row and pointer jump per row,
           with and without row reset).
      (A3) Per-row independent cyclic rotation of the keyword OR arbitrary
           independent per-row additive shifts (s0, s1, s2, s3).
    - Tested across ~85 Kryptos keywords AND exact arbitrary periodic keys
      p = 1..10 (STD & KRYPTOS x Vig/Beau/Var).

  Part B: K2 Coordinate Digit-Driven Step Schedules
    - Encodings of K2 coordinates (38°57'6.5"N, 77°8'44"W) and Berlin
      coordinates (52°31'16"N, 13°24'48"E), forward & reversed, all cyclic
      starting phases:
      (B1) Gronsfeld/numeric direct shifts & cumulative sum mod 26 (alone,
           with global shift 0..25, and added to Kryptos keywords).
      (B2) Digit-controlled keyword pointer jumps (idx += d_i, before/after).
      (B3) Digit-controlled variable run-length / block-hold.
      (B4) Coordinate digits as key-reset intervals.
    - Tested with Kryptos keyword bank AND exact arbitrary periodic keys
      p = 1..12 (STD & KRYPTOS x Vig/Beau/Var).

  Part C: Weltzeituhr 24-City Timezone Sequence, Berlin Clock Lamp Counts &
          Mathematical Sequences
    - Primes, prime gaps, Fibonacci, Triangular, Squares;
      Weltzeituhr 24-facet offsets (0..23, 1..24, reversed, half-hour offsets,
      all 24 starting phases);
      Berlin Clock (Mengenlehreuhr) lamp-count sequences across all 1440
      starting minutes (1-min & 5-min steps, total lamps & 4-row lamp cycle).
    - Driving additive shifts, pointer jumps, and variable run-lengths x
      Kryptos keyword bank (+ exact periodic p = 1..10) x STD/KRYPTOS x
      Vig/Beau/Var.

  Part D: Interrupted-Key / Letter-Triggered Reset
    - Key resets to position 0 whenever ciphertext (reset-after & reset-before,
      single letter T in A..Z + multi-letter sets) or plaintext (reset-after,
      T in A..Z) hits trigger T x Kryptos keyword bank (+ exact periodic
      p = 1..12 for CT triggers) x STD/KRYPTOS x Vig/Beau/Var.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is on sys.path when run as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import ENGLISH_FREQ, index_of_coincidence  # noqa: E402

N = len(K4_CIPHERTEXT)
assert N == 97

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES = ("vigenere", "beaufort", "variant")

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
N_CRIB = len(CRIB_POS)
assert N_CRIB == 24

KEYWORDS: list[str] = list(
    dict.fromkeys(
        [
            "KRYPTOS",
            "PALIMPSEST",
            "ABSCISSA",
            "BERLIN",
            "CLOCK",
            "BERLINCLOCK",
            "WELTZEITUHR",
            "EAST",
            "NORTHEAST",
            "EASTNORTHEAST",
            "LANGLEY",
            "CIA",
            "SANBORN",
            "SCHEIDT",
            "WEBSTER",
            "SHADOW",
            "LIGHT",
            "ILLUSION",
            "IQLUSION",
            "UNDERGROUND",
            "LUCID",
            "MEMORY",
            "LAYER",
            "TWO",
            "FOUR",
            "COMPASS",
            "MAGNETIC",
            "LODESTONE",
            "EGYPT",
            "CARTER",
            "TUTANKHAMUN",
            "HOWARD",
            "TOMB",
            "PHARAOH",
            "PYRAMID",
            "DESPERATELY",
            "SLOWLY",
            "PASSAGE",
            "DEBRIS",
            "DOORWAY",
            "TREMBLING",
            "CANDLE",
            "WONDERFUL",
            "THINGS",
            "VIRTUALLY",
            "INVISIBLE",
            "DIGETAL",
            "INTERPRETATU",
            "COORDINATES",
            "LATITUDE",
            "LONGITUDE",
            "THIRTYEIGHT",
            "FIFTYSEVEN",
            "SEVENTYSEVEN",
            "FORTYFOUR",
            "ALEX",
            "ALEXANDERPLATZ",
            "ZEIT",
            "UHR",
            "MENGENLEHREUHR",
            "ENIGMA",
            "VIGENERE",
            "BEAUFORT",
            "QUAGMIRE",
            "CIPHER",
            "SECRET",
            "CODE",
            "MATRIX",
            "COPPER",
            "SCREEN",
            "SCULPTURE",
            "MORSE",
            "SOS",
            "LUCIDMEMORY",
            "SHADOWFORCES",
            "TISYOURPOSITION",
            "VIRTUALLYINVISIBLE",
            "KRYPTOSX",
            "PALIMPSESTX",
            "ABSCISSAX",
            "EQUINOX",
            "SOLSTICE",
            "MERIDIAN",
            "AZIMUTH",
            "BEARING",
            "VECTOR",
            "HORIZON",
        ]
    )
)


# ---------------------------------------------------------------------------
# Core numeric helpers
# ---------------------------------------------------------------------------


def text_to_arr(text: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in text], dtype=np.int16)


def arr_to_text(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v) % 26] for v in arr)


def required_crib_keys(
    ct_arr: np.ndarray,
    crib_pt_arr: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Return required key values K_req[0..23] at CRIB_POS."""
    c = ct_arr[CRIB_POS]
    if mode == "vigenere":
        return (c - crib_pt_arr) % 26
    if mode == "beaufort":
        return (c + crib_pt_arr) % 26
    if mode == "variant":
        return (crib_pt_arr - c) % 26
    raise ValueError(f"Unknown mode: {mode}")


def decrypt_with_keystream(
    ct_arr: np.ndarray,
    keystream: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "vigenere":
        return (ct_arr - keystream) % 26
    if mode == "beaufort":
        return (keystream - ct_arr) % 26
    if mode == "variant":
        return (ct_arr + keystream) % 26
    raise ValueError(f"Unknown mode: {mode}")


def encrypt_with_keystream(
    pt_arr: np.ndarray,
    keystream: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "vigenere":
        return (pt_arr + keystream) % 26
    if mode == "beaufort":
        return (keystream - pt_arr) % 26
    if mode == "variant":
        return (pt_arr - keystream) % 26
    raise ValueError(f"Unknown mode: {mode}")


def fast_ioc(arr: np.ndarray) -> float:
    counts = np.bincount(arr % 26, minlength=26)
    n = int(arr.size)
    if n < 2:
        return 0.0
    return float(np.sum(counts * (counts - 1))) / (n * (n - 1))


def build_alphabet_log_freq(alphabet: str) -> np.ndarray:
    return np.array(
        [math.log(ENGLISH_FREQ[ch] / 100.0) for ch in alphabet],
        dtype=np.float64,
    )


def exact_periodic_best_crib(
    slots_crib: np.ndarray,
    k_req: np.ndarray,
    p: int,
    offset_crib: np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
    """Exact max crib score over all 26^p periodic keys for given crib slots.

    Returns (best_score, key_vec[0..p-1]) where unconstrained slots are set to -1.
    """
    vals = (k_req - offset_crib) % 26 if offset_crib is not None else k_req
    key = np.full(p, -1, dtype=np.int16)
    score = 0
    for s in range(p):
        mask = slots_crib == s
        if not np.any(mask):
            continue
        sub = vals[mask]
        counts = np.bincount(sub, minlength=26)
        best_v = int(np.argmax(counts))
        key[s] = best_v
        score += int(counts[best_v])
    return score, key


def complete_and_score_exact_key(
    ct_arr: np.ndarray,
    slots_full: np.ndarray,
    key_partial: np.ndarray,
    mode: str,
    alphabet: str,
    log_freq: np.ndarray,
    offset_full: np.ndarray | None = None,
) -> tuple[str, float]:
    """Fill unconstrained key slots (-1) by English monogram MLE, return (pt, ioc)."""
    key = key_partial.copy()
    p = len(key)
    for s in range(p):
        if key[s] >= 0:
            continue
        pos = np.where(slots_full == s)[0]
        if pos.size == 0:
            key[s] = 0
            continue
        c_sub = ct_arr[pos]
        off_sub = offset_full[pos] if offset_full is not None else 0
        best_ll = -1e18
        best_v = 0
        for v in range(26):
            k_sub = (v + off_sub) % 26
            if mode == "vigenere":
                p_sub = (c_sub - k_sub) % 26
            elif mode == "beaufort":
                p_sub = (k_sub - c_sub) % 26
            else:
                p_sub = (c_sub + k_sub) % 26
            ll = float(np.sum(log_freq[p_sub]))
            if ll > best_ll:
                best_ll = ll
                best_v = v
        key[s] = best_v

    ks = key[slots_full]
    if offset_full is not None:
        ks = (ks + offset_full) % 26
    pt_arr = decrypt_with_keystream(ct_arr, ks, mode)
    return arr_to_text(pt_arr, alphabet), fast_ioc(pt_arr)


@dataclass
class Hit:
    part: str
    crib_score: int
    ioc: float
    desc: str
    plaintext: str = ""


class Tracker:
    """Tracks total tested hypotheses, best crib score, best IoC, and top hits."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.tested: int = 0
        self.crib_best: int = 0
        self.kw_crib_best: int = 0
        self.best_ioc: float = 0.0
        self.best_crib_hit: Hit | None = None
        self.best_kw_hit: Hit | None = None
        self.best_ioc_hit: Hit | None = None
        self.promising: list[Hit] = []

    def record(
        self,
        crib_score: int,
        ioc: float,
        desc: str,
        plaintext: str = "",
        count: int = 1,
        is_exact_free: bool = False,
    ) -> None:
        self.tested += count
        if crib_score > self.crib_best or (
            crib_score == self.crib_best
            and (self.best_crib_hit is None or ioc > self.best_crib_hit.ioc)
        ):
            self.crib_best = crib_score
            self.best_crib_hit = Hit(self.label, crib_score, ioc, desc, plaintext)
        if not is_exact_free and (
            crib_score > self.kw_crib_best
            or (
                crib_score == self.kw_crib_best
                and (self.best_kw_hit is None or ioc > self.best_kw_hit.ioc)
            )
        ):
            self.kw_crib_best = crib_score
            self.best_kw_hit = Hit(self.label, crib_score, ioc, desc, plaintext)
        if ioc > self.best_ioc:
            self.best_ioc = ioc
            self.best_ioc_hit = Hit(self.label, crib_score, ioc, desc, plaintext)
        if crib_score >= 16 or (crib_score >= 12 and ioc >= 0.055):
            self.promising.append(Hit(self.label, crib_score, ioc, desc, plaintext))


# ---------------------------------------------------------------------------
# Precomputed structures for fast scanning
# ---------------------------------------------------------------------------


def precompute_context(ct: str = K4_CIPHERTEXT) -> dict[str, Any]:
    ct_arrs: dict[str, np.ndarray] = {}
    crib_pt_arrs: dict[str, np.ndarray] = {}
    k_reqs: dict[tuple[str, str], np.ndarray] = {}
    kw_arrs: dict[str, list[np.ndarray]] = {}
    log_freqs: dict[str, np.ndarray] = {}

    for alpha_name, alpha in ALPHABETS.items():
        ct_arr = text_to_arr(ct, alpha)
        idx = {ch: i for i, ch in enumerate(alpha)}
        crib_pt = np.array([idx[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16)
        ct_arrs[alpha_name] = ct_arr
        crib_pt_arrs[alpha_name] = crib_pt
        log_freqs[alpha_name] = build_alphabet_log_freq(alpha)
        kw_arrs[alpha_name] = [text_to_arr(kw, alpha) for kw in KEYWORDS]
        for mode in MODES:
            k_reqs[(alpha_name, mode)] = required_crib_keys(ct_arr, crib_pt, mode)

    return {
        "ct_arrs": ct_arrs,
        "crib_pt_arrs": crib_pt_arrs,
        "k_reqs": k_reqs,
        "kw_arrs": kw_arrs,
        "log_freqs": log_freqs,
    }


def eval_keyword_batch_with_slots(
    ctx: dict[str, Any],
    tracker: Tracker,
    slots_full: np.ndarray,
    desc_prefix: str,
    offset_full: np.ndarray | None = None,
    ioc_threshold: int = 8,
) -> None:
    """Evaluate all ~85 keywords x 2 alphabets x 3 modes for a given slot/offset map."""
    slots_crib = slots_full[CRIB_POS]
    off_crib = offset_full[CRIB_POS] if offset_full is not None else None

    for alpha_name, alpha in ALPHABETS.items():
        ct_arr = ctx["ct_arrs"][alpha_name]
        kws = ctx["kw_arrs"][alpha_name]
        # Build (num_kw, 24) key values at crib positions
        n_kw = len(kws)
        kw_crib = np.empty((n_kw, N_CRIB), dtype=np.int16)
        for ki, kw in enumerate(kws):
            kw_crib[ki] = kw[slots_crib % len(kw)]
        if off_crib is not None:
            kw_crib = (kw_crib + off_crib[None, :]) % 26

        for mode in MODES:
            k_req = ctx["k_reqs"][(alpha_name, mode)]
            scores = np.sum(kw_crib == k_req[None, :], axis=1)
            max_idx = int(np.argmax(scores))
            max_sc = int(scores[max_idx])
            tracker.tested += n_kw

            if max_sc >= tracker.kw_crib_best or max_sc >= ioc_threshold:
                # Compute full plaintext & IoC for top keyword(s)
                cand_indices = np.where(scores >= max(max_sc - 1, ioc_threshold))[0]
                if max_idx not in cand_indices:
                    cand_indices = np.append(cand_indices, max_idx)
                for ki in cand_indices:
                    sc = int(scores[ki])
                    kw = kws[ki]
                    ks = kw[slots_full % len(kw)]
                    if offset_full is not None:
                        ks = (ks + offset_full) % 26
                    pt_arr = decrypt_with_keystream(ct_arr, ks, mode)
                    ioc = fast_ioc(pt_arr)
                    pt_str = arr_to_text(pt_arr, alpha) if sc >= 10 else ""
                    tracker.record(
                        sc,
                        ioc,
                        f"{desc_prefix} kw={KEYWORDS[ki]} {alpha_name}/{mode}",
                        pt_str,
                        count=0,
                    )


def eval_exact_periodic_with_slots(
    ctx: dict[str, Any],
    tracker: Tracker,
    slots_full_by_p: dict[int, np.ndarray],
    desc_prefix: str,
    offset_full: np.ndarray | None = None,
    ioc_threshold: int = 12,
) -> None:
    """Evaluate exact arbitrary periodic keys for each p in slots_full_by_p."""
    off_crib = offset_full[CRIB_POS] if offset_full is not None else None
    for p, slots_full in slots_full_by_p.items():
        slots_crib = slots_full[CRIB_POS]
        for alpha_name, alpha in ALPHABETS.items():
            ct_arr = ctx["ct_arrs"][alpha_name]
            log_freq = ctx["log_freqs"][alpha_name]
            for mode in MODES:
                k_req = ctx["k_reqs"][(alpha_name, mode)]
                sc, key_partial = exact_periodic_best_crib(
                    slots_crib, k_req, p, off_crib
                )
                tracker.tested += 1
                if sc >= tracker.crib_best or sc >= ioc_threshold:
                    pt_str, ioc = complete_and_score_exact_key(
                        ct_arr,
                        slots_full,
                        key_partial,
                        mode,
                        alpha,
                        log_freq,
                        offset_full,
                    )
                    tracker.record(
                        sc,
                        ioc,
                        f"{desc_prefix} exact_p={p} {alpha_name}/{mode}",
                        pt_str if sc >= 14 else "",
                        count=0,
                        is_exact_free=True,
                    )


# ---------------------------------------------------------------------------
# Row layout helpers (Part A)
# ---------------------------------------------------------------------------


def make_row_arrays(row_lengths: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (row_id[0..96], pos_in_row[0..96])."""
    row_id = np.empty(N, dtype=np.int32)
    pos_in_row = np.empty(N, dtype=np.int32)
    idx = 0
    for r, length in enumerate(row_lengths):
        end = min(N, idx + length)
        for j in range(idx, end):
            row_id[j] = r
            pos_in_row[j] = j - idx
        idx = end
        if idx >= N:
            break
    assert idx == N
    return row_id, pos_in_row


def uniform_row_lengths(w: int) -> list[int]:
    out: list[int] = []
    rem = N
    while rem > 0:
        take = min(w, rem)
        out.append(take)
        rem -= take
    return out


def run_part_a(ctx: dict[str, Any]) -> Tracker:
    """Part A: Sculpture Physical Row-Reset & Row-Shift Schedules."""
    tracker = Tracker("Part A (Row-Reset & Row-Shift)")
    idx_full = np.arange(N, dtype=np.int32)

    layouts: list[tuple[str, list[int]]] = [
        ("phys_4_31_31_31", [4, 31, 31, 31]),
        ("phys_31_31_31_4", [31, 31, 31, 4]),
    ] + [(f"unif_w{w}", uniform_row_lengths(w)) for w in range(7, 32)]

    # A1 & A2: Row reset, extra additive shift per row, and pointer jump per row
    for lname, rlens in layouts:
        row_id, pos_in_row = make_row_arrays(rlens)
        is_phys = lname.startswith("phys_")

        # (A1) Pure row reset: slot = pos_in_row % p
        eval_keyword_batch_with_slots(
            ctx, tracker, pos_in_row, f"A1_reset[{lname}]"
        )
        slots_by_p = {p: pos_in_row % p for p in range(1, 11)}
        eval_exact_periodic_with_slots(
            ctx, tracker, slots_by_p, f"A1_reset[{lname}]", ioc_threshold=14
        )

        # (A2a) Extra additive shift s in 1..25 per row boundary (continuous & reset)
        for s in range(1, 26):
            off = (row_id * s) % 26
            eval_keyword_batch_with_slots(
                ctx, tracker, idx_full, f"A2_add_cont[{lname},s={s}]", off
            )
            eval_keyword_batch_with_slots(
                ctx, tracker, pos_in_row, f"A2_add_rst[{lname},s={s}]", off
            )
            if is_phys or s in (1, 2, 3, 4, 5, 7, 13):
                eval_exact_periodic_with_slots(
                    ctx,
                    tracker,
                    {p: idx_full % p for p in range(1, 11)},
                    f"A2_add_cont[{lname},s={s}]",
                    off,
                    ioc_threshold=15,
                )
                eval_exact_periodic_with_slots(
                    ctx,
                    tracker,
                    slots_by_p,
                    f"A2_add_rst[{lname},s={s}]",
                    off,
                    ioc_threshold=15,
                )

        # (A2b) Extra pointer jump s in 1..25 per row boundary
        for s in range(1, 26):
            jumped = idx_full + row_id * s
            eval_keyword_batch_with_slots(
                ctx, tracker, jumped, f"A2_jump[{lname},s={s}]"
            )
            if is_phys or s <= 10:
                eval_exact_periodic_with_slots(
                    ctx,
                    tracker,
                    {p: jumped % p for p in range(1, 11) if s < p},
                    f"A2_jump[{lname},s={s}]",
                    ioc_threshold=15,
                )

    # (A3) Independent per-row cyclic rotations & independent per-row shifts
    # on physical 4-row layouts [4,31,31,31] and [31,31,31,4]
    for lname, rlens in [
        ("phys_4_31_31_31", [4, 31, 31, 31]),
        ("phys_31_31_31_4", [31, 31, 31, 4]),
    ]:
        row_id, pos_in_row = make_row_arrays(rlens)
        row_crib = row_id[CRIB_POS]
        crib_rows = sorted(set(int(r) for r in row_crib))
        assert len(crib_rows) == 3  # rows (1,2,3) or (0,1,2)
        r0, r1, r2 = crib_rows

        # A3a: For each Kryptos keyword, exact optimal independent per-row
        # cyclic rotation AND exact optimal independent per-row additive shift.
        for alpha_name, alpha in ALPHABETS.items():
            ct_arr = ctx["ct_arrs"][alpha_name]
            kws = ctx["kw_arrs"][alpha_name]
            for mode in MODES:
                k_req = ctx["k_reqs"][(alpha_name, mode)]
                for ki, kw in enumerate(kws):
                    L = len(kw)
                    # Independent cyclic rotation per row (equivalent to all L^3)
                    best_rots = [0, 0, 0, 0]
                    tot_rot = 0
                    for r in crib_rows:
                        mask = row_crib == r
                        p_sub = pos_in_row[CRIB_POS[mask]]
                        kr_sub = k_req[mask]
                        rots = (p_sub[None, :] + np.arange(L)[:, None]) % L
                        sc_r = np.sum(kw[rots] == kr_sub[None, :], axis=1)
                        br = int(np.argmax(sc_r))
                        best_rots[r] = br
                        tot_rot += int(sc_r[br])
                    tracker.tested += L ** 3
                    if tot_rot >= tracker.crib_best or tot_rot >= 12:
                        ks = np.array(
                            [kw[(pos_in_row[i] + best_rots[row_id[i]]) % L] for i in range(N)],
                            dtype=np.int16,
                        )
                        pt_arr = decrypt_with_keystream(ct_arr, ks, mode)
                        ioc = fast_ioc(pt_arr)
                        tracker.record(
                            tot_rot,
                            ioc,
                            f"A3_indep_rot[{lname}] kw={KEYWORDS[ki]} rots={best_rots} {alpha_name}/{mode}",
                            arr_to_text(pt_arr, alpha) if tot_rot >= 12 else "",
                            count=0,
                        )

                    # Independent additive shift per row (continuous & reset)
                    for base_name, base_idx in (("cont", idx_full), ("rst", pos_in_row)):
                        best_sh = [0, 0, 0, 0]
                        tot_sh = 0
                        for r in crib_rows:
                            mask = row_crib == r
                            kw_sub = kw[base_idx[CRIB_POS[mask]] % L]
                            kr_sub = k_req[mask]
                            diffs = (kr_sub - kw_sub) % 26
                            cnts = np.bincount(diffs, minlength=26)
                            bs = int(np.argmax(cnts))
                            best_sh[r] = bs
                            tot_sh += int(cnts[bs])
                        tracker.tested += 26 ** 3
                        if tot_sh >= tracker.crib_best or tot_sh >= 12:
                            ks = np.array(
                                [(kw[base_idx[i] % L] + best_sh[row_id[i]]) % 26 for i in range(N)],
                                dtype=np.int16,
                            )
                            pt_arr = decrypt_with_keystream(ct_arr, ks, mode)
                            ioc = fast_ioc(pt_arr)
                            tracker.record(
                                tot_sh,
                                ioc,
                                f"A3_indep_shift_{base_name}[{lname}] kw={KEYWORDS[ki]} sh={best_sh} {alpha_name}/{mode}",
                                arr_to_text(pt_arr, alpha) if tot_sh >= 12 else "",
                                count=0,
                            )

        # A3b: Exact arbitrary periodic key p = 1..10 with arbitrary independent
        # per-row shifts (s0, s1, s2, s3) — WLOG fix shift of r0 to 0, sweep all
        # 26x26 = 676 relative shifts (d1, d2) for rows r1, r2.
        m1 = row_crib == r1
        m2 = row_crib == r2
        d1_grid = np.repeat(np.arange(26, dtype=np.int16), 26)  # (676,)
        d2_grid = np.tile(np.arange(26, dtype=np.int16), 26)  # (676,)
        off_mat = np.zeros((676, N_CRIB), dtype=np.int16)
        off_mat[:, m1] = d1_grid[:, None]
        off_mat[:, m2] = d2_grid[:, None]

        for base_name, base_idx in (("cont", idx_full), ("rst", pos_in_row)):
            for p in range(1, 11):
                slots_full = base_idx % p
                slots_crib = slots_full[CRIB_POS]
                slot_indices = [np.where(slots_crib == s)[0] for s in range(p)]
                non_empty = [si for si in slot_indices if si.size > 0]

                for alpha_name, alpha in ALPHABETS.items():
                    ct_arr = ctx["ct_arrs"][alpha_name]
                    log_freq = ctx["log_freqs"][alpha_name]
                    for mode in MODES:
                        k_req = ctx["k_reqs"][(alpha_name, mode)]
                        vals = (k_req[None, :] - off_mat) % 26  # (676, 24)
                        tot_scores = np.zeros(676, dtype=np.int16)
                        for si in non_empty:
                            sub = vals[:, si]  # (676, k)
                            if si.size == 1:
                                tot_scores += 1
                            elif si.size == 2:
                                tot_scores += 1 + (sub[:, 0] == sub[:, 1]).astype(np.int16)
                            else:
                                # Count matches against each column value
                                eq = sub[:, :, None] == sub[:, None, :]
                                tot_scores += eq.sum(axis=2).max(axis=1).astype(np.int16)
                        tracker.tested += 676
                        best_pair = int(np.argmax(tot_scores))
                        best_sc = int(tot_scores[best_pair])
                        if best_sc >= tracker.crib_best or best_sc >= 18:
                            d1 = int(d1_grid[best_pair])
                            d2 = int(d2_grid[best_pair])
                            off_full = np.zeros(N, dtype=np.int16)
                            off_full[row_id == r1] = d1
                            off_full[row_id == r2] = d2
                            _, key_partial = exact_periodic_best_crib(
                                slots_crib, k_req, p, off_full[CRIB_POS]
                            )
                            pt_str, ioc = complete_and_score_exact_key(
                                ct_arr,
                                slots_full,
                                key_partial,
                                mode,
                                alpha,
                                log_freq,
                                off_full,
                            )
                            tracker.record(
                                best_sc,
                                ioc,
                                f"A3_exact_p={p}_{base_name}[{lname}] d=({d1},{d2}) {alpha_name}/{mode}",
                                pt_str if best_sc >= 18 else "",
                                count=0,
                                is_exact_free=True,
                            )

        # A3c: Exact arbitrary periodic key p = 2..10 with arbitrary independent
        # per-row cyclic rotations (WLOG r0 rot = 0, sweep r1, r2 in 0..p-1)
        for p in range(2, 11):
            for rot1 in range(p):
                for rot2 in range(p):
                    slots_full = pos_in_row.copy()
                    slots_full[row_id == r1] += rot1
                    slots_full[row_id == r2] += rot2
                    slots_full = slots_full % p
                    eval_exact_periodic_with_slots(
                        ctx,
                        tracker,
                        {p: slots_full},
                        f"A3_exact_rot[{lname},r=({rot1},{rot2})]",
                        ioc_threshold=18,
                    )

    return tracker


# ---------------------------------------------------------------------------
# Sequence schedule builders (Parts B & C)
# ---------------------------------------------------------------------------


def build_jump_slots(seq: np.ndarray, advance_before: bool = False) -> np.ndarray:
    """Return integer pointer positions ptr[0..96] where ptr advances by seq[i]."""
    if advance_before:
        return np.cumsum(seq, dtype=np.int64)
    out = np.empty(N, dtype=np.int64)
    out[0] = 0
    out[1:] = np.cumsum(seq[:-1], dtype=np.int64)
    return out


def build_runlength_slots(seq_cycle: list[int], phase: int, zero_as: int = 0) -> np.ndarray:
    """Return key-index slots[0..96] where key index k is held for d_k chars."""
    L = len(seq_cycle)
    out = np.empty(N, dtype=np.int32)
    pos = 0
    k_idx = 0
    step = 0
    while pos < N:
        d = seq_cycle[(phase + step) % L]
        step += 1
        run = d if d > 0 else zero_as
        if run <= 0:
            k_idx += 1
            if step > N * 4:
                break
            continue
        end = min(N, pos + run)
        out[pos:end] = k_idx
        pos = end
        k_idx += 1
    return out


def build_reset_interval_slots(seq_cycle: list[int], phase: int) -> np.ndarray:
    """Return key-index slots[0..96] resetting to 0 after each interval d_k."""
    L = len(seq_cycle)
    out = np.empty(N, dtype=np.int32)
    pos = 0
    step = 0
    while pos < N:
        d = seq_cycle[(phase + step) % L]
        step += 1
        seg = d if d > 0 else 10
        end = min(N, pos + seg)
        out[pos:end] = np.arange(end - pos, dtype=np.int32)
        pos = end
    return out


def run_part_b(ctx: dict[str, Any]) -> Tracker:
    """Part B: K2 & Berlin Coordinate Digit-Driven Step Schedules."""
    tracker = Tracker("Part B (K2/Berlin Coord Schedules)")
    idx_full = np.arange(N, dtype=np.int32)

    k2_digits = [3, 8, 5, 7, 6, 5, 7, 7, 8, 4, 4]
    k2_digits_zero = [3, 8, 5, 7, 0, 6, 5, 7, 7, 0, 8, 4, 4]
    k2_nums = [38, 57, 6, 5, 77, 8, 44]
    k2_nums65 = [38, 57, 65, 77, 8, 44]
    berlin_digits = [5, 2, 3, 1, 1, 6, 1, 3, 2, 4, 4, 8]
    berlin_nums = [52, 31, 16, 13, 24, 48]

    coord_seqs: list[tuple[str, list[int]]] = [
        ("k2_digits", k2_digits),
        ("k2_digits_rev", list(reversed(k2_digits))),
        ("k2_digits0", k2_digits_zero),
        ("k2_digits0_rev", list(reversed(k2_digits_zero))),
        ("k2_nums", k2_nums),
        ("k2_nums_rev", list(reversed(k2_nums))),
        ("k2_nums65", k2_nums65),
        ("k2_nums65_rev", list(reversed(k2_nums65))),
        ("berlin_digits", berlin_digits),
        ("berlin_digits_rev", list(reversed(berlin_digits))),
        ("berlin_nums", berlin_nums),
        ("berlin_nums_rev", list(reversed(berlin_nums))),
    ]

    for sname, seq_cycle in coord_seqs:
        L = len(seq_cycle)
        for phase in range(L):
            seq = np.array(
                [seq_cycle[(phase + i) % L] for i in range(N)], dtype=np.int32
            )
            seq_mod = (seq % 26).astype(np.int16)
            cum_mod = (np.cumsum(seq) % 26).astype(np.int16)

            # (B1) Gronsfeld / numeric shifts directly & cumulative sum mod 26
            # Test alone (with all 26 global shifts) AND added to all Kryptos keywords
            for b1_name, ks_base in (("direct", seq_mod), ("cumsum", cum_mod)):
                ks_crib = ks_base[CRIB_POS]
                for alpha_name, alpha in ALPHABETS.items():
                    ct_arr = ctx["ct_arrs"][alpha_name]
                    for mode in MODES:
                        k_req = ctx["k_reqs"][(alpha_name, mode)]
                        diffs = (k_req - ks_crib) % 26
                        cnts = np.bincount(diffs, minlength=26)
                        bs = int(np.argmax(cnts))
                        sc = int(cnts[bs])
                        tracker.tested += 26
                        if sc >= tracker.crib_best or sc >= 8:
                            ks = (ks_base + bs) % 26
                            pt_arr = decrypt_with_keystream(ct_arr, ks, mode)
                            ioc = fast_ioc(pt_arr)
                            tracker.record(
                                sc,
                                ioc,
                                f"B1_{b1_name}[{sname},ph={phase},sh={bs}] {alpha_name}/{mode}",
                                arr_to_text(pt_arr, alpha) if sc >= 10 else "",
                                count=0,
                            )
                # Combined with Kryptos keywords
                eval_keyword_batch_with_slots(
                    ctx,
                    tracker,
                    idx_full,
                    f"B1_{b1_name}_kw[{sname},ph={phase}]",
                    ks_base,
                )

            # (B2) Digit controls keyword pointer jump (idx += d_i)
            for adv_before, tag in ((False, "after"), (True, "before")):
                j_slots = build_jump_slots(seq, advance_before=adv_before)
                eval_keyword_batch_with_slots(
                    ctx, tracker, j_slots, f"B2_jump_{tag}[{sname},ph={phase}]"
                )
                eval_exact_periodic_with_slots(
                    ctx,
                    tracker,
                    {p: (j_slots % p).astype(np.int32) for p in range(1, 13)},
                    f"B2_jump_{tag}[{sname},ph={phase}]",
                    ioc_threshold=15,
                )

            # (B3) Digit controls variable run-length / block-hold
            zero_modes = [(0, "z0"), (1, "z1")] if 0 in seq_cycle else [(1, "")]
            for z_val, z_tag in zero_modes:
                rl_slots = build_runlength_slots(seq_cycle, phase, zero_as=z_val)
                eval_keyword_batch_with_slots(
                    ctx,
                    tracker,
                    rl_slots,
                    f"B3_runlen{z_tag}[{sname},ph={phase}]",
                )
                eval_exact_periodic_with_slots(
                    ctx,
                    tracker,
                    {p: rl_slots % p for p in range(1, 13)},
                    f"B3_runlen{z_tag}[{sname},ph={phase}]",
                    ioc_threshold=15,
                )

            # (B4) Coordinate digits as key-reset intervals
            rst_slots = build_reset_interval_slots(seq_cycle, phase)
            eval_keyword_batch_with_slots(
                ctx, tracker, rst_slots, f"B4_reset_int[{sname},ph={phase}]"
            )
            eval_exact_periodic_with_slots(
                ctx,
                tracker,
                {p: rst_slots % p for p in range(1, 13)},
                f"B4_reset_int[{sname},ph={phase}]",
                ioc_threshold=15,
            )

    return tracker


# ---------------------------------------------------------------------------
# Mathematical, Weltzeituhr & Berlin Clock sequences (Part C)
# ---------------------------------------------------------------------------


def first_n_primes(n: int) -> list[int]:
    primes: list[int] = []
    cand = 2
    while len(primes) < n:
        is_p = True
        for p in primes:
            if p * p > cand:
                break
            if cand % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(cand)
        cand += 1
    return primes


def build_math_and_weltzeituhr_seqs() -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    primes = first_n_primes(N + 12)
    prime_gaps = [primes[i + 1] - primes[i] for i in range(N + 10)]

    fib = [1, 1]
    while len(fib) < N + 12:
        fib.append(fib[-1] + fib[-2])
    fib_mod26 = [x % 26 for x in fib]

    tri = [(k * (k + 1)) // 2 for k in range(1, N + 13)]
    sq = [k * k for k in range(1, N + 13)]

    base_math = [
        ("primes", primes),
        ("prime_gaps", prime_gaps),
        ("fib_mod26", fib_mod26),
        ("triangular", tri),
        ("squares", sq),
    ]
    for name, seq in base_math:
        for off in range(6):
            arr = np.array(seq[off : off + N], dtype=np.int32)
            out.append((f"{name}_off{off}", arr))

    # Weltzeituhr 24-facet timezone sequences (all 24 starting phases)
    w_0_23 = list(range(24))
    w_1_24 = list(range(1, 25))
    w_rev = list(range(23, -1, -1))
    # Half-hour timezone offsets in 30-min units (0..47 mod 26) & canonical 24 facets + half-hour zones
    w_half = [
        0, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14,
        16, 18, 19, 20, 22, 24, 26, 28, 30, 32, 34, 36,
    ]
    for wname, cyc in [
        ("welt_0_23", w_0_23),
        ("welt_1_24", w_1_24),
        ("welt_rev", w_rev),
        ("welt_half30m", w_half),
    ]:
        L = len(cyc)
        for ph in range(L):
            arr = np.array([cyc[(ph + i) % L] for i in range(N)], dtype=np.int32)
            out.append((f"{wname}_ph{ph}", arr))

    return out


def berlin_clock_total_lamps() -> np.ndarray:
    """Return total lit lamps (0..23) for every minute m in 0..1439."""
    m = np.arange(1440, dtype=np.int32)
    h = m // 60
    mi = m % 60
    return (h // 5) + (h % 5) + (mi // 5) + (mi % 5)


def run_part_c(ctx: dict[str, Any]) -> Tracker:
    """Part C: Weltzeituhr, Berlin Clock & Mathematical Sequences."""
    tracker = Tracker("Part C (Weltzeituhr/BerlinClock/Math)")
    idx_full = np.arange(N, dtype=np.int32)

    # C1: Mathematical & Weltzeituhr sequences
    seqs = build_math_and_weltzeituhr_seqs()
    for sname, seq in seqs:
        seq_mod = (seq % 26).astype(np.int16)

        # Additive shift + keywords
        eval_keyword_batch_with_slots(
            ctx, tracker, idx_full, f"C_add[{sname}]", seq_mod
        )
        # Direct numeric shift (with global shift 0..25)
        ks_crib = seq_mod[CRIB_POS]
        for alpha_name, alpha in ALPHABETS.items():
            ct_arr = ctx["ct_arrs"][alpha_name]
            for mode in MODES:
                k_req = ctx["k_reqs"][(alpha_name, mode)]
                diffs = (k_req - ks_crib) % 26
                cnts = np.bincount(diffs, minlength=26)
                bs = int(np.argmax(cnts))
                sc = int(cnts[bs])
                tracker.tested += 26
                if sc >= tracker.crib_best or sc >= 8:
                    pt_arr = decrypt_with_keystream(ct_arr, (seq_mod + bs) % 26, mode)
                    tracker.record(
                        sc,
                        fast_ioc(pt_arr),
                        f"C_direct[{sname},sh={bs}] {alpha_name}/{mode}",
                        arr_to_text(pt_arr, alpha) if sc >= 10 else "",
                        count=0,
                    )

        # Pointer jump
        j_slots = build_jump_slots(seq, advance_before=False)
        eval_keyword_batch_with_slots(ctx, tracker, j_slots, f"C_jump[{sname}]")
        eval_exact_periodic_with_slots(
            ctx,
            tracker,
            {p: (j_slots % p).astype(np.int32) for p in range(1, 11)},
            f"C_jump[{sname}]",
            ioc_threshold=15,
        )

        # Variable run-length (clamp 0 -> 1, mod 13 + 1 for large math sequences)
        rl_cyc = [int(v % 13) + 1 if v > 24 else max(1, int(v)) for v in seq]
        rl_slots = build_runlength_slots(rl_cyc, 0, zero_as=1)
        eval_keyword_batch_with_slots(ctx, tracker, rl_slots, f"C_runlen[{sname}]")

    # C2: Berlin Clock lamp-count sequences across ALL 1440 start minutes
    # Vectorized over all 1440 start minutes for speed!
    lamps = berlin_clock_total_lamps()  # (1440,)
    t_idx = np.arange(N, dtype=np.int32)
    m0 = np.arange(1440, dtype=np.int32)[:, None]

    for step_min in (1, 5):
        # seq_mat: (1440, 97)
        seq_mat = lamps[(m0 + step_min * t_idx[None, :]) % 1440]
        seq_crib = seq_mat[:, CRIB_POS].astype(np.int16)  # (1440, 24)

        # Pointer-jump matrix: cumsum advance-after (1440, 97)
        jump_mat = np.zeros((1440, N), dtype=np.int32)
        jump_mat[:, 1:] = np.cumsum(seq_mat[:, :-1], axis=1)
        jump_crib = jump_mat[:, CRIB_POS]  # (1440, 24)

        for alpha_name, alpha in ALPHABETS.items():
            ct_arr = ctx["ct_arrs"][alpha_name]
            kws = ctx["kw_arrs"][alpha_name]
            for mode in MODES:
                k_req = ctx["k_reqs"][(alpha_name, mode)]

                # 1) Direct Berlin Clock lamp shift + global shift 0..25
                diffs = (k_req[None, :] - seq_crib) % 26  # (1440, 24)
                # Max frequency per row
                best_sc_all = np.zeros(1440, dtype=np.int16)
                best_sh_all = np.zeros(1440, dtype=np.int16)
                for v in range(26):
                    cnt = np.sum(diffs == v, axis=1).astype(np.int16)
                    better = cnt > best_sc_all
                    best_sc_all[better] = cnt[better]
                    best_sh_all[better] = v
                tracker.tested += 1440 * 26
                top_m = int(np.argmax(best_sc_all))
                top_sc = int(best_sc_all[top_m])
                if top_sc >= tracker.crib_best or top_sc >= 9:
                    ks = (seq_mat[top_m] + int(best_sh_all[top_m])) % 26
                    pt_arr = decrypt_with_keystream(ct_arr, ks, mode)
                    tracker.record(
                        top_sc,
                        fast_ioc(pt_arr),
                        f"C_bclock_dir[step={step_min},m0={top_m},sh={int(best_sh_all[top_m])}] {alpha_name}/{mode}",
                        arr_to_text(pt_arr, alpha) if top_sc >= 10 else "",
                        count=0,
                    )

                # 2) Additive shift + Kryptos keyword bank (vectorized over 1440)
                # target_seq = (k_req - kw[CRIB_POS % L]) % 26 -> compare with seq_crib
                for ki, kw in enumerate(kws):
                    L = len(kw)
                    kw_c = kw[CRIB_POS % L]
                    target = (k_req - kw_c) % 26
                    scores_add = np.sum(seq_crib == target[None, :], axis=1)
                    bm = int(np.argmax(scores_add))
                    bsc = int(scores_add[bm])
                    tracker.tested += 1440
                    if bsc >= tracker.crib_best or bsc >= 9:
                        ks = (kw[idx_full % L] + seq_mat[bm]) % 26
                        pt_arr = decrypt_with_keystream(ct_arr, ks, mode)
                        tracker.record(
                            bsc,
                            fast_ioc(pt_arr),
                            f"C_bclock_add[step={step_min},m0={bm}] kw={KEYWORDS[ki]} {alpha_name}/{mode}",
                            arr_to_text(pt_arr, alpha) if bsc >= 10 else "",
                            count=0,
                        )

                    # 3) Pointer jump + Kryptos keyword bank (vectorized over 1440)
                    kw_j = kw[jump_crib % L]
                    scores_j = np.sum(kw_j == k_req[None, :], axis=1)
                    bm_j = int(np.argmax(scores_j))
                    bsc_j = int(scores_j[bm_j])
                    tracker.tested += 1440
                    if bsc_j >= tracker.crib_best or bsc_j >= 9:
                        ks = kw[jump_mat[bm_j] % L]
                        pt_arr = decrypt_with_keystream(ct_arr, ks, mode)
                        tracker.record(
                            bsc_j,
                            fast_ioc(pt_arr),
                            f"C_bclock_jump[step={step_min},m0={bm_j}] kw={KEYWORDS[ki]} {alpha_name}/{mode}",
                            arr_to_text(pt_arr, alpha) if bsc_j >= 10 else "",
                            count=0,
                        )

        # 4) Variable run-length for every 15-min start time (96 start times)
        for m_start in range(0, 1440, 15):
            rl_cyc = [max(1, int(v)) for v in seq_mat[m_start]]
            rl_slots = build_runlength_slots(rl_cyc, 0, zero_as=1)
            eval_keyword_batch_with_slots(
                ctx,
                tracker,
                rl_slots,
                f"C_bclock_runlen[step={step_min},m0={m_start}]",
            )

    return tracker


# ---------------------------------------------------------------------------
# Interrupted-Key / Letter-Triggered Reset (Part D)
# ---------------------------------------------------------------------------


def build_ct_trigger_slots(
    ct_text: str, trigger_set: set[str], reset_before: bool = False
) -> np.ndarray:
    slots = np.empty(N, dtype=np.int32)
    ptr = 0
    for i, ch in enumerate(ct_text):
        if reset_before and ch in trigger_set:
            ptr = 0
        slots[i] = ptr
        if not reset_before and ch in trigger_set:
            ptr = 0
        else:
            ptr += 1
    return slots


def run_part_d(ctx: dict[str, Any], ct_text: str = K4_CIPHERTEXT) -> Tracker:
    """Part D: Interrupted-Key / Letter-Triggered Reset (CT & PT triggers)."""
    tracker = Tracker("Part D (Letter-Triggered Reset)")

    # D1: Ciphertext-triggered reset (all 26 single letters + canonical sets)
    trigger_sets: list[tuple[str, set[str]]] = [(ch, {ch}) for ch in STD_ALPHABET] + [
        ("VOWELS", set("AEIOU")),
        ("KRYPTOS", set("KRYPTOS")),
        ("XY", {"X", "Y"}),
        ("KQ", {"K", "Q"}),
    ]

    for tname, tset in trigger_sets:
        for reset_before, rtag in ((False, "after"), (True, "before")):
            slots = build_ct_trigger_slots(ct_text, tset, reset_before=reset_before)
            eval_keyword_batch_with_slots(
                ctx, tracker, slots, f"D1_ct_trig_{rtag}[T={tname}]"
            )
            eval_exact_periodic_with_slots(
                ctx,
                tracker,
                {p: slots % p for p in range(1, 13)},
                f"D1_ct_trig_{rtag}[T={tname}]",
                ioc_threshold=15,
            )

    # D2: Plaintext-triggered reset (reset-after when P[i] == T for T in A..Z)
    # Vectorized over all 26 triggers simultaneously per keyword!
    trig_vals = np.arange(26, dtype=np.int16)
    for alpha_name, alpha in ALPHABETS.items():
        ct_arr = ctx["ct_arrs"][alpha_name]
        crib_pt = ctx["crib_pt_arrs"][alpha_name]
        kws = ctx["kw_arrs"][alpha_name]

        for mode in MODES:
            for ki, kw in enumerate(kws):
                L = len(kw)
                pt_mat = np.empty((26, N), dtype=np.int16)
                ptr = np.zeros(26, dtype=np.int32)
                for i in range(N):
                    k_val = kw[ptr % L]
                    c_i = ct_arr[i]
                    if mode == "vigenere":
                        p_val = (c_i - k_val) % 26
                    elif mode == "beaufort":
                        p_val = (k_val - c_i) % 26
                    else:
                        p_val = (c_i + k_val) % 26
                    pt_mat[:, i] = p_val
                    hit = p_val == trig_vals
                    ptr = np.where(hit, 0, ptr + 1)

                scores = np.sum(pt_mat[:, CRIB_POS] == crib_pt[None, :], axis=1)
                tracker.tested += 26
                bt = int(np.argmax(scores))
                bsc = int(scores[bt])
                if bsc >= tracker.crib_best or bsc >= 8:
                    ioc = fast_ioc(pt_mat[bt])
                    tracker.record(
                        bsc,
                        ioc,
                        f"D2_pt_trig_after[T={alpha[bt]}] kw={KEYWORDS[ki]} {alpha_name}/{mode}",
                        arr_to_text(pt_mat[bt], alpha) if bsc >= 10 else "",
                        count=0,
                    )

    return tracker


# ---------------------------------------------------------------------------
# Synthetic Self-Test
# ---------------------------------------------------------------------------


def run_synthetic_self_test() -> bool:
    """Verify 24/24 recovery on synthetic irregular-step ciphers."""
    # Construct a 97-char synthetic plaintext with exact K4 cribs
    base = list(
        "BETWEENSUBTLESHADINGANDTHEABSENCEOFLIGHTLIESTHENUANCEOFIQLUSION"
        "ITWASTOTALLYINVISIBLEHOWSTHATPOSSIB"
    )[:N]
    assert len(base) == N
    for pos, ch in CRIB_CHARS.items():
        base[pos] = ch
    synth_pt = "".join(base)
    assert check_cribs(synth_pt) == (24, 24)

    # Test 1: Physical Row-Reset [4, 31, 31, 31] + Vigenere (ABSCISSA, KRYPTOS)
    alpha1 = KRYPTOS_ALPHABET
    pt1_arr = text_to_arr(synth_pt, alpha1)
    kw1_arr = text_to_arr("ABSCISSA", alpha1)
    _, pos_in_row = make_row_arrays([4, 31, 31, 31])
    ks1 = kw1_arr[pos_in_row % len(kw1_arr)]
    ct1 = arr_to_text(encrypt_with_keystream(pt1_arr, ks1, "vigenere"), alpha1)

    ctx1 = precompute_context(ct1)
    tr1_kw = Tracker("SelfTest1_KW")
    eval_keyword_batch_with_slots(ctx1, tr1_kw, pos_in_row, "ST1_row_reset")
    tr1_ex = Tracker("SelfTest1_Exact")
    eval_exact_periodic_with_slots(
        ctx1, tr1_ex, {8: pos_in_row % 8}, "ST1_row_reset_exact"
    )

    ok1 = (
        tr1_kw.crib_best == 24
        and tr1_kw.best_crib_hit is not None
        and tr1_kw.best_crib_hit.plaintext == synth_pt
        and tr1_ex.crib_best == 24
    )

    # Test 2: K2-coordinate variable-step Vigenere (PALIMPSEST, STD)
    alpha2 = STD_ALPHABET
    pt2_arr = text_to_arr(synth_pt, alpha2)
    kw2_arr = text_to_arr("PALIMPSEST", alpha2)
    k2_digits = [3, 8, 5, 7, 6, 5, 7, 7, 8, 4, 4]
    seq2 = np.array([k2_digits[i % len(k2_digits)] for i in range(N)], dtype=np.int32)
    j_slots2 = build_jump_slots(seq2, advance_before=False)
    ks2 = kw2_arr[j_slots2 % len(kw2_arr)]
    ct2 = arr_to_text(encrypt_with_keystream(pt2_arr, ks2, "vigenere"), alpha2)

    ctx2 = precompute_context(ct2)
    tr2_kw = Tracker("SelfTest2_KW")
    eval_keyword_batch_with_slots(ctx2, tr2_kw, j_slots2, "ST2_k2_jump")
    tr2_ex = Tracker("SelfTest2_Exact")
    eval_exact_periodic_with_slots(
        ctx2, tr2_ex, {10: (j_slots2 % 10).astype(np.int32)}, "ST2_k2_jump_exact"
    )

    ok2 = (
        tr2_kw.crib_best == 24
        and tr2_kw.best_crib_hit is not None
        and tr2_kw.best_crib_hit.plaintext == synth_pt
        and tr2_ex.crib_best == 24
    )

    # Test 3: Ciphertext-triggered reset (T='K', BERLIN, STD, Beaufort)
    alpha3 = STD_ALPHABET
    pt3_arr = text_to_arr(synth_pt, alpha3)
    kw3_arr = text_to_arr("BERLIN", alpha3)
    # Build causal CT-triggered encryption
    ct3_arr = np.empty(N, dtype=np.int16)
    ptr = 0
    k_idx = alpha3.index("K")
    for i in range(N):
        k_val = kw3_arr[ptr % len(kw3_arr)]
        c_val = (k_val - pt3_arr[i]) % 26
        ct3_arr[i] = c_val
        if c_val == k_idx:
            ptr = 0
        else:
            ptr += 1
    ct3 = arr_to_text(ct3_arr, alpha3)
    ctx3 = precompute_context(ct3)
    slots3 = build_ct_trigger_slots(ct3, {"K"}, reset_before=False)
    tr3_kw = Tracker("SelfTest3_KW")
    eval_keyword_batch_with_slots(ctx3, tr3_kw, slots3, "ST3_ct_trig")
    ok3 = (
        tr3_kw.crib_best == 24
        and tr3_kw.best_crib_hit is not None
        and tr3_kw.best_crib_hit.plaintext == synth_pt
    )

    print("=== Synthetic Self-Test ===")
    print(
        f"  [1] Phys Row-Reset [4,31,31,31] + Vig (ABSCISSA/KRYPTOS): "
        f"kw={tr1_kw.crib_best}/24, exact_p8={tr1_ex.crib_best}/24 -> {'PASS' if ok1 else 'FAIL'}"
    )
    print(
        f"  [2] K2-Coord Variable-Step + Vig (PALIMPSEST/STD):       "
        f"kw={tr2_kw.crib_best}/24, exact_p10={tr2_ex.crib_best}/24 -> {'PASS' if ok2 else 'FAIL'}"
    )
    print(
        f"  [3] CT-Triggered Reset (T=K, BERLIN/STD/Beaufort):       "
        f"kw={tr3_kw.crib_best}/24 -> {'PASS' if ok3 else 'FAIL'}"
    )
    return ok1 and ok2 and ok3


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    assert run_synthetic_self_test(), "Synthetic self-test failed!"

    ctx = precompute_context(K4_CIPHERTEXT)

    trackers: list[Tracker] = []
    for name, fn in [
        ("Part A", lambda: run_part_a(ctx)),
        ("Part B", lambda: run_part_b(ctx)),
        ("Part C", lambda: run_part_c(ctx)),
        ("Part D", lambda: run_part_d(ctx)),
    ]:
        ts = time.perf_counter()
        tr = fn()
        dt = time.perf_counter() - ts
        trackers.append(tr)
        print(f"\n--- {tr.label} ({dt:.2f}s) ---")
        print(
            f"  tested={tr.tested:,} | crib_best={tr.crib_best}/24 "
            f"(kw_best={tr.kw_crib_best}/24) | best_ioc={tr.best_ioc:.4f}"
        )
        if tr.best_crib_hit:
            h = tr.best_crib_hit
            print(f"  Best crib: {h.crib_score}/24 (IoC={h.ioc:.4f}) | {h.desc}")
            if h.plaintext:
                print(f"    PT: {h.plaintext}")
        if tr.best_kw_hit and tr.best_kw_hit != tr.best_crib_hit:
            h = tr.best_kw_hit
            print(f"  Best kw:   {h.crib_score}/24 (IoC={h.ioc:.4f}) | {h.desc}")
        if tr.best_ioc_hit and tr.best_ioc_hit != tr.best_crib_hit:
            h = tr.best_ioc_hit
            print(f"  Best IoC:  {h.ioc:.4f} (crib={h.crib_score}/24) | {h.desc}")

    total_tested = sum(t.tested for t in trackers)
    global_crib_best = max(t.crib_best for t in trackers)
    global_kw_best = max(t.kw_crib_best for t in trackers)
    global_best_ioc = max(t.best_ioc for t in trackers)
    elapsed = time.perf_counter() - t0

    print("\n=== H89 Summary ===")
    print(f"Total tested:    {total_tested:,}")
    print(f"Global crib:     {global_crib_best}/24 (keyword-bank best: {global_kw_best}/24)")
    print(f"Global best IoC: {global_best_ioc:.4f}")
    print(f"Elapsed:         {elapsed:.2f}s")

    # Check if any candidate achieved 24/24 or >= 16/24 with English-like IoC >= 0.055
    strong_hits = [
        h
        for t in trackers
        for h in t.promising
        if h.crib_score == 24 or (h.crib_score >= 16 and h.ioc >= 0.055)
    ]
    status = "promising" if strong_hits else "ruled_out"
    print(f"Recommended status: {status} (strong_hits={len(strong_hits)})")


if __name__ == "__main__":
    main()
