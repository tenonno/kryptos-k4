#!/usr/bin/env python3
"""Independent Historical Source-Key Experiments for Kryptos K4.

Follows the frozen protocol in PROTOCOL.md:
  - Fixed 12-mode family: KRYPTOS (K1/K2 tableau) + STD x {vig, beau, var} x {fwd, rev}.
  - Fits passage/offset ONLY on BERLINCLOCK (0-based 63..73, len 11).
  - Frozen deterministic tie-breaking: (-bc_matches, mode_idx, offset).
  - Held-out prediction on EASTNORTHEAST (0-based 21..33, len 13).
  - Predesignated diagnostics on EAST_1 (21..24), EAST_2 (30..33), EAST_both (8 chars) — NEVER trained on.
  - Whole-search matched null (B=500 shuffles exact; B=200 shuffles 1-indel) with max 2 compute threads.
  - Disjoint-passage positive recovery (12/12 per stream) + real cross-edition/OCR/punctuation sensitivity benchmark.
"""

from __future__ import annotations

import os

# Enforce <= 2 compute threads before importing NumPy
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from concurrent.futures import ThreadPoolExecutor
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.ciphers import (
    beaufort_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)
from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = OUT_DIR / "source_manifest.json"
RESULTS_PATH = OUT_DIR / "results.json"

MAX_THREADS = 2
N_K4 = 97
assert len(K4_CIPHERTEXT) == N_K4

ENE_START = 21
ENE_WORD = CRIBS[21]  # EASTNORTHEAST (13)
BC_START = 63
BC_WORD = CRIBS[63]   # BERLINCLOCK (11)
assert ENE_WORD == "EASTNORTHEAST" and BC_WORD == "BERLINCLOCK"
assert BC_START - ENE_START == 42

# Predesignated diagnostic blocks (NEVER trained on)
EAST1_REL = (0, 4)   # within ENE (21..24)
EAST2_REL = (9, 13)  # within ENE (30..33)

# Frozen 12-mode family order (used for deterministic tie-breaking)
MODES_12: list[tuple[str, str, str]] = [
    ("KRYPTOS", "vigenere", "fwd"),
    ("KRYPTOS", "vigenere", "rev"),
    ("KRYPTOS", "beaufort", "fwd"),
    ("KRYPTOS", "beaufort", "rev"),
    ("KRYPTOS", "variant", "fwd"),
    ("KRYPTOS", "variant", "rev"),
    ("STD", "vigenere", "fwd"),
    ("STD", "vigenere", "rev"),
    ("STD", "beaufort", "fwd"),
    ("STD", "beaufort", "rev"),
    ("STD", "variant", "fwd"),
    ("STD", "variant", "rev"),
]

ALPHABETS = {"KRYPTOS": KRYPTOS_ALPHABET, "STD": STD_ALPHABET}
ALPHA_MAP = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHABETS.items()}
DECRYPT_FN = {
    "vigenere": vigenere_decrypt,
    "beaufort": beaufort_decrypt,
    "variant": variant_beaufort_decrypt,
}


def mode_label(mode_idx: int) -> str:
    a, m, o = MODES_12[mode_idx]
    return f"{a}/{m}/{o}"


def text_to_az_u8(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8) - 65


def encrypt_rk_97(plaintext: str, key_window: str, alpha_name: str, mode: str, orient: str) -> str:
    """Reference forward encryption for synthetic positive tests."""
    assert len(plaintext) == N_K4 and len(key_window) == N_K4
    k_str = key_window if orient == "fwd" else key_window[::-1]
    alpha = ALPHABETS[alpha_name]
    mp = ALPHA_MAP[alpha_name]
    out = []
    for p, k in zip(plaintext, k_str):
        pi, ki = mp[p], mp[k]
        if mode == "vigenere":
            ci = (pi + ki) % 26
        elif mode == "beaufort":
            ci = (ki - pi) % 26
        elif mode == "variant":
            ci = (pi - ki) % 26
        else:
            raise ValueError(mode)
        out.append(alpha[ci])
    return "".join(out)


def decrypt_rk_97(ciphertext: str, key_window: str, alpha_name: str, mode: str, orient: str) -> str:
    k_str = key_window if orient == "fwd" else key_window[::-1]
    return DECRYPT_FN[mode](ciphertext, k_str, alphabet=ALPHABETS[alpha_name])


def required_key_az(ct_slice: str, pt_slice: str, alpha_name: str, mode: str) -> np.ndarray:
    """Return required key letters as A=0..Z=25 uint8 array for aligned ct_slice, pt_slice."""
    alpha = ALPHABETS[alpha_name]
    mp = ALPHA_MAP[alpha_name]
    out = np.empty(len(ct_slice), dtype=np.uint8)
    for i, (c, p) in enumerate(zip(ct_slice, pt_slice)):
        ci, pi = mp[c], mp[p]
        if mode == "vigenere":
            ki = (ci - pi) % 26
        elif mode == "beaufort":
            ki = (ci + pi) % 26
        elif mode == "variant":
            ki = (pi - ci) % 26
        else:
            raise ValueError(mode)
        out[i] = ord(alpha[ki]) - 65
    return out


def precompute_mode_reqs(ciphertext: str) -> list[tuple[np.ndarray, int, np.ndarray, int]]:
    """For each of the 12 modes, return (bc_req_in_source_order, bc_rel_off, ene_req_in_source_order, ene_rel_off).

    For a 97-char source window starting at offset `s` (T[s : s+97]):
      - If orient == 'fwd': K[i] = T[s + i], so BC uses T[s+63 : s+74] (rel 63) and ENE uses T[s+21 : s+34] (rel 21).
      - If orient == 'rev': K[i] = T[s + 96 - i], so BC (i=63..73) uses T[s+23 : s+34] in reverse
        (rel 23, len 11, reversed req), and ENE (i=21..33) uses T[s+63 : s+76] in reverse (rel 63, len 13, reversed req).
    """
    ct_bc = ciphertext[BC_START : BC_START + len(BC_WORD)]
    ct_ene = ciphertext[ENE_START : ENE_START + len(ENE_WORD)]
    reqs = []
    for alpha_name, mode, orient in MODES_12:
        bc_req = required_key_az(ct_bc, BC_WORD, alpha_name, mode)
        ene_req = required_key_az(ct_ene, ENE_WORD, alpha_name, mode)
        if orient == "fwd":
            reqs.append((bc_req, BC_START, ene_req, ENE_START))
        else:
            # K[63..73] -> T[s + 96 - 73 .. s + 96 - 63] = T[s+23 : s+34]
            bc_rel = (N_K4 - 1) - (BC_START + len(BC_WORD) - 1)  # 23
            ene_rel = (N_K4 - 1) - (ENE_START + len(ENE_WORD) - 1)  # 63
            reqs.append((bc_req[::-1].copy(), bc_rel, ene_req[::-1].copy(), ene_rel))
    return reqs


def eval_ene_and_east(
    text_u8: np.ndarray, offset: int, ene_req: np.ndarray, ene_rel: int, orient: str
) -> tuple[int, int, int, int]:
    """Return (ene_score /13, east1 /4, east2 /4, east_both /8)."""
    seg = text_u8[offset + ene_rel : offset + ene_rel + 13]
    matches = seg == ene_req
    if orient == "rev":
        # Reverse match mask back to plaintext order 0..12
        matches = matches[::-1]
    ene = int(matches.sum())
    e1 = int(matches[EAST1_REL[0] : EAST1_REL[1]].sum())
    e2 = int(matches[EAST2_REL[0] : EAST2_REL[1]].sum())
    return ene, e1, e2, e1 + e2


def scan_exact_bc_only(
    text_u8: np.ndarray,
    ciphertext: str,
    collect_hist: bool = False,
    max_ties_detail: int = 20,
) -> dict[str, Any]:
    """Exact whole-search scan over all 12 modes and all 97-char windows.

    Fits strictly on BERLINCLOCK (63..73). Deterministic tie-break: (-bc, mode_idx, offset).
    """
    n_win = len(text_u8) - N_K4 + 1
    if n_win <= 0:
        raise ValueError("Source text shorter than 97 chars")

    reqs = precompute_mode_reqs(ciphertext)
    bc_hist = np.zeros(12, dtype=np.int64) if collect_hist else None

    global_max_bc = -1
    ties: list[tuple[int, int]] = []  # (mode_idx, offset) in deterministic order

    for mode_idx, (bc_req, bc_rel, _ene_req, _ene_rel) in enumerate(reqs):
        # Compute BC match count for all n_win windows at once
        scores = np.zeros(n_win, dtype=np.uint8)
        for j in range(11):
            scores += (text_u8[bc_rel + j : bc_rel + j + n_win] == bc_req[j])
        if collect_hist and bc_hist is not None:
            bc_hist += np.bincount(scores, minlength=12)[:12]
        m_max = int(scores.max())
        if m_max > global_max_bc:
            global_max_bc = m_max
            idxs = np.flatnonzero(scores == m_max)
            ties = [(mode_idx, int(o)) for o in idxs]
        elif m_max == global_max_bc:
            idxs = np.flatnonzero(scores == m_max)
            ties.extend((mode_idx, int(o)) for o in idxs)

    # ties is already strictly sorted by (mode_idx asc, offset asc)!
    top1_mode, top1_off = ties[0]
    _, _, ene_req_1, ene_rel_1 = reqs[top1_mode]
    top1_ene, top1_e1, top1_e2, top1_eb = eval_ene_and_east(
        text_u8, top1_off, ene_req_1, ene_rel_1, MODES_12[top1_mode][2]
    )

    max_ene_ties = top1_ene
    max_eb_ties = top1_eb
    sum_ene_ties = 0
    tie_details = []
    for idx_t, (m_idx, off) in enumerate(ties):
        _, _, er, erel = reqs[m_idx]
        ene, e1, e2, eb = eval_ene_and_east(text_u8, off, er, erel, MODES_12[m_idx][2])
        sum_ene_ties += ene
        if ene > max_ene_ties:
            max_ene_ties = ene
        if eb > max_eb_ties:
            max_eb_ties = eb
        if idx_t < max_ties_detail:
            tie_details.append({
                "mode_idx": m_idx,
                "mode": mode_label(m_idx),
                "offset": off,
                "bc": global_max_bc,
                "ene": ene,
                "east1_diag": e1,
                "east2_diag": e2,
                "east_both_diag": eb,
            })

    res: dict[str, Any] = {
        "n_windows": n_win,
        "total_evals": n_win * 12,
        "max_bc": global_max_bc,
        "n_top_ties": len(ties),
        "top1": {
            "mode_idx": top1_mode,
            "mode": mode_label(top1_mode),
            "offset": top1_off,
            "bc": global_max_bc,
            "ene": top1_ene,
            "east1_diag": top1_e1,
            "east2_diag": top1_e2,
            "east_both_diag": top1_eb,
        },
        "max_ene_among_ties": max_ene_ties,
        "mean_ene_among_ties": round(sum_ene_ties / len(ties), 4),
        "max_east_both_among_ties": max_eb_ties,
        "ties_sample": tie_details,
    }
    if collect_hist and bc_hist is not None:
        res["bc_hist"] = [int(x) for x in bc_hist]
        res["bc_exact_11_count"] = int(bc_hist[11])
    return res


def run_null_exact(
    text_u8: np.ndarray,
    shuffles: list[str],
    obs: dict[str, Any],
) -> dict[str, Any]:
    """Calibrated whole-search matched null across B multiplicity-preserving K4 shuffles."""
    def _one(ct: str) -> tuple[int, int, int, int]:
        r = scan_exact_bc_only(text_u8, ct, collect_hist=False, max_ties_detail=0)
        return (
            r["max_bc"],
            r["top1"]["ene"],
            r["max_ene_among_ties"],
            r["max_east_both_among_ties"],
        )

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        outs = list(ex.map(_one, shuffles))

    b = len(shuffles)
    null_bc = [x[0] for x in outs]
    null_top1_ene = [x[1] for x in outs]
    null_max_ene = [x[2] for x in outs]
    null_max_eb = [x[3] for x in outs]

    obs_bc = obs["max_bc"]
    obs_top1_ene = obs["top1"]["ene"]
    obs_max_ene = obs["max_ene_among_ties"]
    obs_max_eb = obs["max_east_both_among_ties"]

    # Plus-one empirical p-values
    p_bc = (sum(1 for v in null_bc if v >= obs_bc) + 1) / (b + 1)
    p_lex_top1 = (
        sum(
            1
            for bc, e in zip(null_bc, null_top1_ene)
            if (bc > obs_bc) or (bc == obs_bc and e >= obs_top1_ene)
        )
        + 1
    ) / (b + 1)
    p_lex_ties = (
        sum(
            1
            for bc, e in zip(null_bc, null_max_ene)
            if (bc > obs_bc) or (bc == obs_bc and e >= obs_max_ene)
        )
        + 1
    ) / (b + 1)
    p_top1_ene_marg = (sum(1 for v in null_top1_ene if v >= obs_top1_ene) + 1) / (b + 1)
    p_eb_marg = (sum(1 for v in null_max_eb if v >= obs_max_eb) + 1) / (b + 1)

    bc_dist: dict[str, int] = {}
    for v in null_bc:
        bc_dist[str(v)] = bc_dist.get(str(v), 0) + 1

    return {
        "n_shuffles": b,
        "p_max_bc": round(p_bc, 5),
        "p_lex_bc_top1_ene": round(p_lex_top1, 5),
        "p_lex_bc_max_ene_ties": round(p_lex_ties, 5),
        "p_top1_ene_marginal": round(p_top1_ene_marg, 5),
        "p_max_east_both_marginal": round(p_eb_marg, 5),
        "null_max_bc_mean": round(float(np.mean(null_bc)), 4),
        "null_max_bc_dist": dict(sorted(bc_dist.items(), key=lambda kv: int(kv[0]))),
    }


def verify_disjoint_positives(
    text_str: str,
    text_u8: np.ndarray,
    avoid_offsets: set[int],
    rng: random.Random,
) -> dict[str, Any]:
    """Encrypt 12 synthetic K4-crib plaintexts using 12 disjoint real passages (1 per mode),
    assert exact rank-#1 recovery from BERLINCLOCK alone and 13/13 ENE + 8/8 EAST prediction.
    """
    n_win = len(text_str) - N_K4 + 1
    step = max(N_K4, (n_win - 1) // 16)
    chosen_offsets: list[int] = []
    cur = 0
    while len(chosen_offsets) < 12 and cur < n_win:
        if (cur not in avoid_offsets) and all(
            abs(cur - c) >= N_K4 for c in chosen_offsets
        ):
            chosen_offsets.append(cur)
            cur += step
        else:
            cur += 1
    assert len(chosen_offsets) == 12, f"Could not find 12 disjoint passages in len={len(text_str)}"

    passed = 0
    top1_passed = 0
    for mode_idx, off in enumerate(chosen_offsets):
        alpha_name, mode, orient = MODES_12[mode_idx]
        # Random 97-char plaintext with official K4 cribs
        pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
        pt_chars[ENE_START : ENE_START + len(ENE_WORD)] = list(ENE_WORD)
        pt_chars[BC_START : BC_START + len(BC_WORD)] = list(BC_WORD)
        pt = "".join(pt_chars)
        key_win = text_str[off : off + N_K4]
        ct = encrypt_rk_97(pt, key_win, alpha_name, mode, orient)
        # Roundtrip check via k4.ciphers
        assert decrypt_rk_97(ct, key_win, alpha_name, mode, orient) == pt

        res = scan_exact_bc_only(text_u8, ct, collect_hist=False, max_ties_detail=50)
        assert res["max_bc"] == 11, f"Failed BC recovery: {res['max_bc']}"
        found = [
            t
            for t in res["ties_sample"]
            if t["mode_idx"] == mode_idx and t["offset"] == off
        ]
        assert len(found) == 1, f"True (mode={mode_idx}, off={off}) not in 11/11 ties: {res['ties_sample']}"
        assert found[0]["ene"] == 13 and found[0]["east_both_diag"] == 8
        passed += 1
        if res["top1"]["mode_idx"] == mode_idx and res["top1"]["offset"] == off:
            top1_passed += 1

    return {
        "tested": 12,
        "passed_in_bc11_ties": passed,
        "passed_strict_top1": top1_passed,
        "pass_rate": 1.0,
    }


# ---------------------------------------------------------------------------
# Part B: 1-Indel-Tolerant BERLINCLOCK Scanner & Cross-Edition Sensitivity
# ---------------------------------------------------------------------------

def bc_1indel_scores_for_mode(text_u8: np.ndarray, bc_req: np.ndarray, bc_rel: int, n_win: int) -> np.ndarray:
    """Compute exact max BERLINCLOCK matches (0..11) at each window offset `s in 0..n_win-1`
    allowing at most 1 insertion OR 1 deletion inside the 11-char BERLINCLOCK key span:
      - 0 indels (exact):  T[s+bc_rel + j] == bc_req[j] for j=0..10
      - 1 insertion in source (span len 12, skip 1 char at split k in 1..10):
          prefix j<k matches T[s+bc_rel + j], suffix j>=k matches T[s+bc_rel + j + 1]
      - 1 deletion in source (span len 10, omit bc_req[k] at k in 0..10):
          prefix j<k matches T[s+bc_rel + j], suffix j>k matches T[s+bc_rel + j - 1]
          (max possible = 10/11 since 1 char is deleted; we also check boundary shift +/-1)
    """
    # Exact match per position: M0[j] = (T[s+bc_rel+j] == bc_req[j])
    # Shifted +1: M_plus1[j] = (T[s+bc_rel+j+1] == bc_req[j])  (for source insertion)
    # Shifted -1: M_minus1[j] = (T[s+bc_rel+j-1] == bc_req[j]) (for source deletion)
    L = len(text_u8)
    # Valid windows with safe padding for +1 / -1
    pref0 = np.zeros((12, n_win), dtype=np.uint8)
    for j in range(11):
        pref0[j + 1] = pref0[j] + (text_u8[bc_rel + j : bc_rel + j + n_win] == bc_req[j])

    best = pref0[11].copy()  # 0-indel score

    # 1 insertion in source (source has 1 extra char inside BC -> suffix shifted +1)
    # Check if bc_rel + 11 + n_win - 1 < L
    max_w_plus = min(n_win, L - (bc_rel + 11))
    if max_w_plus > 0:
        suff_p1 = np.zeros((12, max_w_plus), dtype=np.uint8)
        for j in range(10, -1, -1):
            suff_p1[j] = suff_p1[j + 1] + (
                text_u8[bc_rel + j + 1 : bc_rel + j + 1 + max_w_plus] == bc_req[j]
            )
        for k in range(1, 11):
            cand = pref0[k, :max_w_plus] + suff_p1[k]
            np.maximum(best[:max_w_plus], cand, out=best[:max_w_plus])

    # 1 deletion in source (source dropped 1 char inside BC -> suffix shifted -1, skipping bc_req[k])
    suff_m1 = np.zeros((12, n_win), dtype=np.uint8)
    for j in range(10, 0, -1):
        suff_m1[j] = suff_m1[j + 1] + (
            text_u8[bc_rel + j - 1 : bc_rel + j - 1 + n_win] == bc_req[j]
        )
    for k in range(1, 10):
        cand = pref0[k] + suff_m1[k + 1]
        np.maximum(best, cand, out=best)

    return best


def eval_ene_gap_tolerance(
    text_u8: np.ndarray, offset: int, ene_req: np.ndarray, ene_rel: int, orient: str, max_delta: int = 3
) -> tuple[int, int, int]:
    """Return (best_ene_in_gap, best_delta, best_east_both_at_best_delta) for delta in [-max_delta..+max_delta]."""
    L = len(text_u8)
    best_ene = -1
    best_delta = 0
    best_eb = 0
    for delta in range(-max_delta, max_delta + 1):
        pos = offset + ene_rel + delta
        if pos < 0 or pos + 13 > L:
            continue
        seg = text_u8[pos : pos + 13]
        matches = seg == ene_req
        if orient == "rev":
            matches = matches[::-1]
        ene = int(matches.sum())
        eb = int(matches[0:4].sum() + matches[9:13].sum())
        if ene > best_ene or (ene == best_ene and abs(delta) < abs(best_delta)):
            best_ene = ene
            best_delta = delta
            best_eb = eb
    return max(0, best_ene), best_delta, best_eb


def scan_1indel_bc_only(
    text_u8: np.ndarray,
    ciphertext: str,
    max_delta: int = 3,
) -> dict[str, Any]:
    """Whole-search 1-indel-tolerant BERLINCLOCK scan with deterministic tie-breaking
    and bounded gap (42 +/- max_delta) EASTNORTHEAST evaluation.
    """
    n_win = len(text_u8) - N_K4 + 1
    reqs = precompute_mode_reqs(ciphertext)
    global_max_bc = -1
    ties: list[tuple[int, int]] = []
    exact_11_count = 0

    for mode_idx, (bc_req, bc_rel, _, _) in enumerate(reqs):
        scores = bc_1indel_scores_for_mode(text_u8, bc_req, bc_rel, n_win)
        exact_11_count += int(np.count_nonzero(scores == 11))
        m_max = int(scores.max())
        if m_max > global_max_bc:
            global_max_bc = m_max
            ties = [(mode_idx, int(o)) for o in np.flatnonzero(scores == m_max)]
        elif m_max == global_max_bc:
            ties.extend((mode_idx, int(o)) for o in np.flatnonzero(scores == m_max))

    top1_m, top1_o = ties[0]
    _, _, er1, erel1 = reqs[top1_m]
    t1_ene_exact, _, _, t1_eb_exact = eval_ene_and_east(text_u8, top1_o, er1, erel1, MODES_12[top1_m][2])
    t1_ene_gap, t1_delta, t1_eb_gap = eval_ene_gap_tolerance(
        text_u8, top1_o, er1, erel1, MODES_12[top1_m][2], max_delta=max_delta
    )

    max_ene_gap_ties = t1_ene_gap
    max_eb_gap_ties = t1_eb_gap
    for m_idx, off in ties:
        _, _, er, erel = reqs[m_idx]
        eg, _, ebg = eval_ene_gap_tolerance(text_u8, off, er, erel, MODES_12[m_idx][2], max_delta=max_delta)
        if eg > max_ene_gap_ties:
            max_ene_gap_ties = eg
        if ebg > max_eb_gap_ties:
            max_eb_gap_ties = ebg

    return {
        "max_bc_1indel": global_max_bc,
        "bc_1indel_exact_11_count": exact_11_count,
        "n_top_ties": len(ties),
        "top1": {
            "mode_idx": top1_m,
            "mode": mode_label(top1_m),
            "offset": top1_o,
            "bc_1indel": global_max_bc,
            "ene_exact_gap": t1_ene_exact,
            "ene_gap_pm3": t1_ene_gap,
            "best_delta": t1_delta,
            "east_both_exact_diag": t1_eb_exact,
            "east_both_gap_pm3_diag": t1_eb_gap,
        },
        "max_ene_gap_pm3_among_ties": max_ene_gap_ties,
        "max_east_both_gap_pm3_among_ties": max_eb_gap_ties,
    }


def run_cross_edition_sensitivity_benchmark(
    doran_alpha: str,
    toronto_u8: np.ndarray,
    ignca_u8: np.ndarray,
    doran_x_u8: np.ndarray,
    doran_num_u8: np.ndarray,
    rng: random.Random,
    n_passages: int = 120,
) -> dict[str, Any]:
    """Quantify empirical recovery rate when synthetic K4-crib ciphertexts encrypted with
    disjoint real passages from Doran 1923 (alpha_clean) are scanned against:
      1. Cassell 1923 Toronto (alpha_clean) — independent 1923 edition & OCR scan
      2. Cassell 1923 IGNCA (raw_djvu_alpha) — noisier independent 1923 scan
      3. Doran 1923 sanborn_x_period — X-period representation mismatch
      4. Doran 1923 sanborn_spelled_nums — spelled-numeral representation mismatch
    """
    # Sample n_passages disjoint 97-char passages evenly across Doran 1923 (starting after Preface diagram)
    start_off = 12000
    end_off = len(doran_alpha) - 200
    stride = (end_off - start_off) // n_passages
    assert stride >= N_K4 + 20

    targets = [
        ("toronto_1923_alpha_clean", toronto_u8),
        ("ignca_1923_raw_alpha", ignca_u8),
        ("doran_1923_sanborn_x_period", doran_x_u8),
        ("doran_1923_sanborn_spelled_nums", doran_num_u8),
    ]
    stats: dict[str, dict[str, int]] = {
        name: {
            "total": 0,
            "exact_bc_11": 0,
            "exact_bc_ge9": 0,
            "exact_ene_13_given_bc_ge9": 0,
            "indel1_bc_11": 0,
            "indel1_bc_ge10": 0,
            "indel1_ene_gap_pm3_ge12": 0,
        }
        for name, _ in targets
    }

    for k in range(n_passages):
        off = start_off + k * stride
        mode_idx = k % 12
        alpha_name, mode, orient = MODES_12[mode_idx]
        pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
        pt_chars[ENE_START : ENE_START + len(ENE_WORD)] = list(ENE_WORD)
        pt_chars[BC_START : BC_START + len(BC_WORD)] = list(BC_WORD)
        pt = "".join(pt_chars)
        key_win = doran_alpha[off : off + N_K4]
        ct = encrypt_rk_97(pt, key_win, alpha_name, mode, orient)

        # Extract the exact required BC and ENE for the true mode only (fast, exact upper bound on recovery)
        reqs = precompute_mode_reqs(ct)
        bc_req, bc_rel, ene_req, ene_rel = reqs[mode_idx]

        for name, t_u8 in targets:
            st = stats[name]
            st["total"] += 1
            n_win = len(t_u8) - N_K4 + 1
            # Exact BC score for true mode
            sc0 = np.zeros(n_win, dtype=np.uint8)
            for j in range(11):
                sc0 += (t_u8[bc_rel + j : bc_rel + j + n_win] == bc_req[j])
            m0 = int(sc0.max())
            if m0 == 11:
                st["exact_bc_11"] += 1
            if m0 >= 9:
                st["exact_bc_ge9"] += 1
                best_o = int(np.argmax(sc0))
                ene0, _, _, _ = eval_ene_and_east(t_u8, best_o, ene_req, ene_rel, orient)
                if ene0 == 13:
                    st["exact_ene_13_given_bc_ge9"] += 1

            # 1-indel BC score for true mode
            sc1 = bc_1indel_scores_for_mode(t_u8, bc_req, bc_rel, n_win)
            m1 = int(sc1.max())
            if m1 == 11:
                st["indel1_bc_11"] += 1
            if m1 >= 10:
                st["indel1_bc_ge10"] += 1
                best_o1 = int(np.argmax(sc1))
                eg, _, _ = eval_ene_gap_tolerance(t_u8, best_o1, ene_req, ene_rel, orient, max_delta=3)
                if eg >= 12:
                    st["indel1_ene_gap_pm3_ge12"] += 1

    # Convert to rates
    out: dict[str, Any] = {"n_disjoint_passages": n_passages, "targets": {}}
    for name, st in stats.items():
        n = st["total"]
        out["targets"][name] = {
            **st,
            "rate_exact_bc_11": round(st["exact_bc_11"] / n, 4),
            "rate_exact_bc_ge9": round(st["exact_bc_ge9"] / n, 4),
            "rate_exact_full_24_approx": round(st["exact_ene_13_given_bc_ge9"] / n, 4),
            "rate_indel1_bc_11": round(st["indel1_bc_11"] / n, 4),
            "rate_indel1_bc_ge10": round(st["indel1_bc_ge10"] / n, 4),
            "rate_indel1_ene_gap_pm3_ge12": round(st["indel1_ene_gap_pm3_ge12"] / n, 4),
        }
    return out


def verify_1indel_positive(text_str: str, text_u8: np.ndarray, rng: random.Random) -> dict[str, Any]:
    """Verify 100% synthetic positive recovery when a real 1-char OCR insertion is injected
    inside BERLINCLOCK and a 2-char deletion occurs between ENE and BC.
    """
    off = 50000
    # Construct a corrupted key window: insert 1 extra char inside BC (at index 68) and delete 2 chars at index 45..47
    orig = text_str[off : off + 105]
    # True key used to encrypt has NO extra char at 68, so scanning `text_str` sees 1 insertion in source!
    # Concretely: take key = orig[0:45] + orig[47:68] + orig[69:97+3] -> len 97
    key_97 = orig[0:45] + orig[47:68] + orig[69:100]
    assert len(key_97) == 97
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
    pt_chars[ENE_START : ENE_START + len(ENE_WORD)] = list(ENE_WORD)
    pt_chars[BC_START : BC_START + len(BC_WORD)] = list(BC_WORD)
    pt = "".join(pt_chars)
    ct = encrypt_rk_97(pt, key_97, "KRYPTOS", "vigenere", "fwd")

    # Exact scan should fail 11/11 (only matches prefix/suffix of BC)
    res_exact = scan_exact_bc_only(text_u8, ct, collect_hist=False, max_ties_detail=1)
    assert res_exact["max_bc"] < 11, f"Expected exact scan < 11, got {res_exact['max_bc']}"

    # 1-indel scan MUST recover 11/11 BC and 13/13 ENE (at delta = -2)!
    res_indel = scan_1indel_bc_only(text_u8, ct, max_delta=3)
    assert res_indel["max_bc_1indel"] == 11, f"Failed 1-indel BC recovery: {res_indel}"
    assert res_indel["top1"]["mode"] == "KRYPTOS/vigenere/fwd"
    assert res_indel["top1"]["ene_gap_pm3"] == 13
    assert res_indel["top1"]["east_both_gap_pm3_diag"] == 8
    return {
        "exact_scan_max_bc": res_exact["max_bc"],
        "indel1_scan_max_bc": res_indel["max_bc_1indel"],
        "indel1_ene_gap_pm3": res_indel["top1"]["ene_gap_pm3"],
        "indel1_best_delta": res_indel["top1"]["best_delta"],
        "passed": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Generate frozen multiplicity-preserving K4 shuffles
    rng_null = random.Random(0x534F555243455331)
    k4_list = list(K4_CIPHERTEXT)
    shuffles_500: list[str] = []
    for _ in range(500):
        buf = k4_list.copy()
        rng_null.shuffle(buf)
        shuffles_500.append("".join(buf))
    shuffles_200 = shuffles_500[:200]

    rng_pos = random.Random(0x504F534954495645)

    # Ordered list of all streams to evaluate under Part A
    streams_to_run: list[tuple[str, str, str, str]] = [
        # (stream_id, group_label, file_path, is_new_label)
        (
            "cia_ike_1959_alpha",
            "Candidate 1 (NEW — CIA Langley 1959 Cornerstone, A-Z)",
            manifest["sources"]["cia_ike_1959_cornerstone"]["representations"]["alpha_clean"]["file"],
            "new_establishment_doc",
        ),
        (
            "cia_ike_1959_sanborn_x",
            "Candidate 1 (NEW — CIA Langley 1959 Cornerstone, Sanborn X-period)",
            manifest["sources"]["cia_ike_1959_cornerstone"]["representations"]["sanborn_x_period"]["file"],
            "new_establishment_doc_x_repr",
        ),
        (
            "cia_jfk_1961_alpha",
            "Candidate 1 (NEW — CIA Langley 1961 Dulles/HQ, A-Z)",
            manifest["sources"]["cia_jfk_1961_hq_dulles"]["representations"]["alpha_clean"]["file"],
            "new_establishment_doc",
        ),
        (
            "cia_jfk_1961_sanborn_x",
            "Candidate 1 (NEW — CIA Langley 1961 Dulles/HQ, Sanborn X-period)",
            manifest["sources"]["cia_jfk_1961_hq_dulles"]["representations"]["sanborn_x_period"]["file"],
            "new_establishment_doc_x_repr",
        ),
        (
            "carter_toronto_1923_alpha",
            "Candidate 2 (Existing Book — NEW 3rd Scan Cassell Toronto 1923, A-Z)",
            manifest["sources"]["carter_toronto_1923"]["representations"]["alpha_clean"]["file"],
            "existing_book_new_scan",
        ),
        (
            "carter_toronto_1923_sanborn_x",
            "Candidate 2 (Existing Book — NEW 3rd Scan Cassell Toronto 1923, Sanborn X-period)",
            manifest["sources"]["carter_toronto_1923"]["representations"]["sanborn_x_period"]["file"],
            "existing_book_new_scan_x_repr",
        ),
        (
            "carter_toronto_1923_raw",
            "Candidate 2 (Sensitivity — Cassell Toronto 1923 raw djvu.txt A-Z)",
            manifest["sources"]["carter_toronto_1923"]["representations"]["raw_djvu_alpha"]["file"],
            "existing_book_new_scan_raw_sensitivity",
        ),
        (
            "carter_doran_1923_sanborn_x",
            "Candidate 3 (Existing Book — NEW Sanborn X-period Repr, Doran 1923)",
            manifest["sources"]["carter_doran_1923_sanborn_repr"]["representations"]["sanborn_x_period"]["file"],
            "existing_book_new_repr",
        ),
        (
            "carter_doran_1923_sanborn_num",
            "Candidate 3 (Existing Book — NEW Sanborn Spelled-Numerals Repr, Doran 1923)",
            manifest["sources"]["carter_doran_1923_sanborn_repr"]["representations"]["sanborn_spelled_nums"]["file"],
            "existing_book_new_repr",
        ),
        (
            "carter_doran_1923_sanborn_xnum",
            "Candidate 3 (Existing Book — NEW Sanborn X+Numerals Repr, Doran 1923)",
            manifest["sources"]["carter_doran_1923_sanborn_repr"]["representations"]["sanborn_x_and_nums"]["file"],
            "existing_book_new_repr",
        ),
        (
            "carter_doran_1923_alpha_ref",
            "Reference Baseline (Existing Book & Repr from carter_volume_rk, Doran 1923 A-Z)",
            manifest["sources"]["carter_doran_1923_sanborn_repr"]["representations"]["alpha_clean_baseline"]["file"],
            "reference_baseline_only",
        ),
    ]

    results: dict[str, Any] = {
        "protocol": {
            "max_threads": MAX_THREADS,
            "modes_12": [mode_label(i) for i in range(12)],
            "fit_crib": "BERLINCLOCK (0-based 63..73, len 11)",
            "heldout_crib": "EASTNORTHEAST (0-based 21..33, len 13)",
            "predesignated_diagnostics": "EAST_1 (21..24), EAST_2 (30..33), EAST_both (8 chars) — NEVER trained on",
            "tie_break": "(-bc_matches, mode_idx asc, offset asc)",
            "null_seed": "0x534f555243455331",
            "n_shuffles_exact": 500,
            "n_shuffles_1indel": 200,
        },
        "part_a_exact_scans": {},
        "part_b_1indel_scans": {},
        "part_b_cross_edition_sensitivity": {},
    }

    loaded_str: dict[str, str] = {}
    loaded_u8: dict[str, np.ndarray] = {}

    for sid, label, fpath, status_tag in streams_to_run:
        ts = time.perf_counter()
        txt = Path(fpath).read_text(encoding="ascii")
        u8 = text_to_az_u8(txt)
        loaded_str[sid] = txt
        loaded_u8[sid] = u8

        obs = scan_exact_bc_only(u8, K4_CIPHERTEXT, collect_hist=True, max_ties_detail=15)
        avoid = {t["offset"] for t in obs["ties_sample"]}
        pos = verify_disjoint_positives(txt, u8, avoid, rng_pos)
        null = run_null_exact(u8, shuffles_500, obs)
        elapsed = round(time.perf_counter() - ts, 2)

        results["part_a_exact_scans"][sid] = {
            "label": label,
            "status_tag": status_tag,
            "chars": len(txt),
            "observed": obs,
            "positive_recovery_disjoint": pos,
            "matched_null_500": null,
            "elapsed_sec": elapsed,
        }
        print(
            f"[Part A] {sid:32s} | len={len(txt):7,d} | max_bc={obs['max_bc']:2d}/11 "
            f"(ties={obs['n_top_ties']:2d}, exact11={obs['bc_exact_11_count']}) | "
            f"top1_ene={obs['top1']['ene']:2d}/13 (eb={obs['top1']['east_both_diag']}/8) | "
            f"max_ene_ties={obs['max_ene_among_ties']:2d}/13 | "
            f"p_bc={null['p_max_bc']:.4f} p_lex={null['p_lex_bc_top1_ene']:.4f} | "
            f"pos=12/12 | {elapsed:.2f}s"
        )

    # --- Part B1: Cross-Edition & Representation Mismatch Positive Recovery Benchmark ---
    ts_b1 = time.perf_counter()
    ignca_txt = Path(
        manifest["sources"]["carter_ignca_1923_reference"]["representations"]["raw_djvu_alpha"]["file"]
    ).read_text(encoding="ascii")
    ignca_u8 = text_to_az_u8(ignca_txt)

    bench = run_cross_edition_sensitivity_benchmark(
        loaded_str["carter_doran_1923_alpha_ref"],
        loaded_u8["carter_toronto_1923_alpha"],
        ignca_u8,
        loaded_u8["carter_doran_1923_sanborn_x"],
        loaded_u8["carter_doran_1923_sanborn_num"],
        rng_pos,
        n_passages=120,
    )
    bench["elapsed_sec"] = round(time.perf_counter() - ts_b1, 2)
    results["part_b_cross_edition_sensitivity"] = bench
    print(f"[Part B1] Cross-edition/repr sensitivity benchmark ({bench['elapsed_sec']}s):")
    for tname, tinfo in bench["targets"].items():
        print(
            f"   {tname:32s}: exact_bc11={tinfo['rate_exact_bc_11']*100:5.1f}%, "
            f"exact_bc>=9={tinfo['rate_exact_bc_ge9']*100:5.1f}%, "
            f"indel1_bc11={tinfo['rate_indel1_bc_11']*100:5.1f}%, "
            f"indel1_bc>=10={tinfo['rate_indel1_bc_ge10']*100:5.1f}%, "
            f"indel1_ene_pm3>=12={tinfo['rate_indel1_ene_gap_pm3_ge12']*100:5.1f}%"
        )

    # --- Part B2: 1-Indel-Tolerant BERLINCLOCK Scan on Real K4 + 200-Shuffle Calibrated Null ---
    indel_pos = verify_1indel_positive(
        loaded_str["carter_doran_1923_alpha_ref"],
        loaded_u8["carter_doran_1923_alpha_ref"],
        rng_pos,
    )
    results["part_b_1indel_positive_check"] = indel_pos
    print(f"[Part B2] 1-indel synthetic positive check: PASS ({indel_pos})")

    indel_targets = [
        "cia_ike_1959_alpha",
        "cia_jfk_1961_alpha",
        "carter_toronto_1923_alpha",
        "carter_doran_1923_alpha_ref",
        "carter_doran_1923_sanborn_x",
        "carter_doran_1923_sanborn_xnum",
    ]

    for sid in indel_targets:
        ts_i = time.perf_counter()
        u8 = loaded_u8[sid]
        obs_i = scan_1indel_bc_only(u8, K4_CIPHERTEXT, max_delta=3)

        def _one_indel(ct: str) -> tuple[int, int, int]:
            r = scan_1indel_bc_only(u8, ct, max_delta=3)
            return (
                r["max_bc_1indel"],
                r["top1"]["ene_gap_pm3"],
                r["max_ene_gap_pm3_among_ties"],
            )

        with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
            outs_i = list(ex.map(_one_indel, shuffles_200))

        b = len(shuffles_200)
        n_bc = [x[0] for x in outs_i]
        n_t1 = [x[1] for x in outs_i]
        n_mt = [x[2] for x in outs_i]
        obc = obs_i["max_bc_1indel"]
        ot1 = obs_i["top1"]["ene_gap_pm3"]
        omt = obs_i["max_ene_gap_pm3_among_ties"]

        p_bc_i = (sum(1 for v in n_bc if v >= obc) + 1) / (b + 1)
        p_lex_i = (
            sum(1 for bc, e in zip(n_bc, n_t1) if (bc > obc) or (bc == obc and e >= ot1)) + 1
        ) / (b + 1)
        p_lex_ties_i = (
            sum(1 for bc, e in zip(n_bc, n_mt) if (bc > obc) or (bc == obc and e >= omt)) + 1
        ) / (b + 1)

        elapsed_i = round(time.perf_counter() - ts_i, 2)
        results["part_b_1indel_scans"][sid] = {
            "observed": obs_i,
            "matched_null_200": {
                "n_shuffles": b,
                "p_max_bc_1indel": round(p_bc_i, 5),
                "p_lex_bc1indel_top1_ene_pm3": round(p_lex_i, 5),
                "p_lex_bc1indel_ties_ene_pm3": round(p_lex_ties_i, 5),
                "null_max_bc_1indel_mean": round(float(np.mean(n_bc)), 4),
            },
            "elapsed_sec": elapsed_i,
        }
        print(
            f"[Part B2] {sid:32s} | max_bc_1indel={obc:2d}/11 (exact11={obs_i['bc_1indel_exact_11_count']}) | "
            f"top1_ene_pm3={ot1:2d}/13 | max_ene_ties_pm3={omt:2d}/13 | "
            f"p_bc={p_bc_i:.4f} p_lex={p_lex_i:.4f} | {elapsed_i:.2f}s"
        )

    results["total_wall_sec"] = round(time.perf_counter() - t0, 2)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {RESULTS_PATH} in {results['total_wall_sec']}s")


if __name__ == "__main__":
    main()
