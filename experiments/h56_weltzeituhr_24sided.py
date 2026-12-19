"""Experiment H56: Alexanderplatz Weltzeituhr (24-Sided World Clock) Cryptographic Models.

Jim Sanborn explicitly referenced the Alexanderplatz World Clock (Urania-Weltzeituhr,
East Berlin, erected Sept 30, 1969, designed by Erich John): a 24-sided rotating
cylinder representing 24 time zones (UTC-12..UTC+11) with an inner rotating 24-hour
ring and ~148 engraved city names. Notably, len(K4) = 97 = 4 * 24 + 1.

Models tested:
  A. 24-Sided Rotating Cylinder Transposition (4x24+1 & 1+4x24) + periodic Sub (p=1..15)
     - Structured linear ring rotations (r0 + step*r) mod 24 (CW & CCW)
     - Independent 4-ring rotations (structured timezone offsets + sampled)
     - Both Sub->Trans and Trans->Sub, STD & KRYPTOS alphabets, Vig/Beau/Var
  B. 24-Hour Rotating Ring Shift Keystreams
     - (h0 + s*i) mod 24 and (h0 + s*(i // k)) mod 24 for k=1..12, offsets 0..2
     - Standalone and combined with short periodic keywords (p=2..10)
  C. Weltzeituhr Facet City Names & Historical Keywords
     - Vig/Beau/Var/Quagmire III/Quagmire IV/Autokey/Columnar
     - 2-stage combinations: Columnar + Quagmire III (and reverse order)
  D. 24-Facet City-Initials 24-Char Keys (CW & CCW, 24 starting hours, 6 modes + Q3/Autokey)
"""

from __future__ import annotations

import itertools
import random
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

# Ensure repo root is importable when run directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    autokey_vigenere_decrypt,
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
    quagmire3_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)
from k4.stats import ENGLISH_FREQ

# ---------------------------------------------------------------------------
# Core constants & vectorized helpers
# ---------------------------------------------------------------------------

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # shape (24,)
CRIB_CHARS_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]

ALPHABETS = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}
ENGLISH_LOG_PROB_BY_ALPHA = {
    name: np.array(
        [np.log(ENGLISH_FREQ[ch] / 100.0) for ch in alpha],
        dtype=np.float64,
    )
    for name, alpha in ALPHABETS.items()
}

CT_ARR = {
    name: np.array([ALPHA_IDX[name][ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    for name in ALPHABETS
}
CRIB_PT_ARR = {
    name: np.array([ALPHA_IDX[name][ch] for ch in CRIB_CHARS_LIST], dtype=np.int16)
    for name in ALPHABETS
}

MODES = ("vig", "beau", "var")


def _req_key_vec(c_vals: np.ndarray, p_vals: np.ndarray, mode: str) -> np.ndarray:
    """Compute required key values (mod 26) for decrypting c_vals -> p_vals."""
    if mode == "vig":
        return (c_vals - p_vals) % 26
    if mode == "beau":
        return (c_vals + p_vals) % 26
    if mode == "var":
        return (p_vals - c_vals) % 26
    raise ValueError(f"Unknown mode: {mode}")


def _decrypt_with_key_arr(
    c_vals: np.ndarray,
    k_vals: np.ndarray,
    alpha_name: str,
    mode: str,
) -> str:
    """Decrypt integer ciphertext array using integer key array."""
    if mode == "vig":
        p_vals = (c_vals - k_vals) % 26
    elif mode == "beau":
        p_vals = (k_vals - c_vals) % 26
    elif mode == "var":
        p_vals = (c_vals + k_vals) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(v)] for v in p_vals)


def _best_periodic_crib_scores_batch(
    k_req: np.ndarray,
    residues: np.ndarray,
    period: int,
) -> np.ndarray:
    """Exact max crib score over all 26^period keys for a batch of M items.

    k_req: shape (M, 24), values in 0..25
    residues: shape (24,) or (M, 24), values in 0..period-1
    Returns: shape (M,) int16 max crib match count (0..24)
    """
    m = k_req.shape[0]
    scores = np.zeros(m, dtype=np.int16)
    if residues.ndim == 1:
        for r in range(period):
            mask = residues == r
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            if cnt == 1:
                scores += 1
                continue
            sub = k_req[:, mask]  # (M, cnt)
            # Count occurrences of each of 26 values along axis=1
            # Vectorized equality: sub[:, :, None] == np.arange(26) -> (M, cnt, 26)
            # For small cnt (typically 2..6), direct bincount via one-hot is very fast.
            counts = np.zeros((m, 26), dtype=np.int16)
            for j in range(cnt):
                counts[np.arange(m), sub[:, j]] += 1
            scores += counts.max(axis=1)
    else:
        # residues shape (M, 24)
        row_idx = np.arange(m)
        for r in range(period):
            counts = np.zeros((m, 26), dtype=np.int16)
            in_r = residues == r  # (M, 24)
            for j in range(24):
                active = in_r[:, j]
                if np.any(active):
                    counts[row_idx[active], k_req[active, j]] += 1
            scores += counts.max(axis=1)
    return scores


def _reconstruct_best_periodic_plaintext(
    ct_vals: np.ndarray,
    perm: np.ndarray,
    inv_perm: np.ndarray,
    alpha_name: str,
    mode: str,
    period: int,
    order: str,
    crib_pt_vals: np.ndarray | None = None,
) -> tuple[str, int, list[int]]:
    """Reconstruct best plaintext for a (perm, alpha, mode, period, order) candidate.

    Unconstrained key residues are chosen by maximizing English monogram log-likelihood.
    """
    if crib_pt_vals is None:
        crib_pt_vals = CRIB_PT_ARR[alpha_name]
    logp = ENGLISH_LOG_PROB_BY_ALPHA[alpha_name]

    if order == "Sub->Trans":
        # Decrypt: undo trans first -> S[j] = ct_vals[perm[j]], then P[j] = Dec(S[j], K[j % p])
        s_vals = ct_vals[perm]
        k_req = _req_key_vec(s_vals[CRIB_POS], crib_pt_vals, mode)
        res_crib = CRIB_POS % period
        key = [0] * period
        for r in range(period):
            idxs = np.where(res_crib == r)[0]
            if len(idxs) > 0:
                vals, cnts = np.unique(k_req[idxs], return_counts=True)
                key[r] = int(vals[np.argmax(cnts)])
            else:
                coset = s_vals[r::period]
                best_k, best_ll = 0, -1e18
                for kv in range(26):
                    if mode == "vig":
                        pv = (coset - kv) % 26
                    elif mode == "beau":
                        pv = (kv - coset) % 26
                    else:
                        pv = (coset + kv) % 26
                    ll = float(logp[pv].sum())
                    if ll > best_ll:
                        best_ll = ll
                        best_k = kv
                key[r] = best_k
        k_full = np.array([key[i % period] for i in range(N)], dtype=np.int16)
        pt = _decrypt_with_key_arr(s_vals, k_full, alpha_name, mode)
    elif order == "Trans->Sub":
        # Decrypt: T[j] = Dec(ct_vals[j], K[j % p]), then P[i] = T[perm[i]]
        # So P[i] uses ct_vals[perm[i]] and key residue perm[i] % period.
        ct_at_pt = ct_vals[perm]
        k_req = _req_key_vec(ct_at_pt[CRIB_POS], crib_pt_vals, mode)
        res_crib = perm[CRIB_POS] % period
        key = [0] * period
        for r in range(period):
            idxs = np.where(res_crib == r)[0]
            if len(idxs) > 0:
                vals, cnts = np.unique(k_req[idxs], return_counts=True)
                key[r] = int(vals[np.argmax(cnts)])
            else:
                coset = ct_vals[r::period]
                best_k, best_ll = 0, -1e18
                for kv in range(26):
                    if mode == "vig":
                        pv = (coset - kv) % 26
                    elif mode == "beau":
                        pv = (kv - coset) % 26
                    else:
                        pv = (coset + kv) % 26
                    ll = float(logp[pv].sum())
                    if ll > best_ll:
                        best_ll = ll
                        best_k = kv
                key[r] = best_k
        k_full = np.array([key[j % period] for j in range(N)], dtype=np.int16)
        if mode == "vig":
            t_vals = (ct_vals - k_full) % 26
        elif mode == "beau":
            t_vals = (k_full - ct_vals) % 26
        else:
            t_vals = (ct_vals + k_full) % 26
        p_vals = t_vals[perm]
        alpha = ALPHABETS[alpha_name]
        pt = "".join(alpha[int(v)] for v in p_vals)
    else:
        raise ValueError(f"Unknown order: {order}")

    matched, _ = check_cribs(pt)
    return pt, matched, key


# ---------------------------------------------------------------------------
# Model A: 24-Sided Rotating Cylinder Transposition (4x24 + 1 / 1 + 4x24)
# ---------------------------------------------------------------------------

def build_cylinder_perm(
    shifts: tuple[int, int, int, int],
    read_mode: str,
    anchor: str,
) -> np.ndarray:
    """Build a 97-char permutation for a 4-ring x 24-facet Weltzeituhr cylinder.

    In the 96-char cylinder body:
      cell(ring r in 0..3, facet f in 0..23) = 24 * r + f.
    Rotating ring r by shifts[r] maps facet f -> (f + shifts[r]) % 24.
    read_mode:
      - 'facets_cw':  for f in 0..23: for r in 0..3
      - 'facets_ccw': for f in 23..0: for r in 0..3
      - 'rings_cw':   for r in 0..3:  for f in 0..23
      - 'rings_ccw':  for r in 0..3:  for f in 23..0
    anchor:
      - 'end':   body at 0..95, fixed extra char at 96
      - 'start': fixed extra char at 0, body at 1..96
    """
    offset = 0 if anchor == "end" else 1
    body: list[int] = []
    if read_mode == "facets_cw":
        for f in range(24):
            for r in range(4):
                body.append(offset + 24 * r + ((f + shifts[r]) % 24))
    elif read_mode == "facets_ccw":
        for f in range(23, -1, -1):
            for r in range(4):
                body.append(offset + 24 * r + ((f + shifts[r]) % 24))
    elif read_mode == "rings_cw":
        for r in range(4):
            sh = shifts[r]
            base = offset + 24 * r
            for f in range(24):
                body.append(base + ((f + sh) % 24))
    elif read_mode == "rings_ccw":
        for r in range(4):
            sh = shifts[r]
            base = offset + 24 * r
            for f in range(23, -1, -1):
                body.append(base + ((f + sh) % 24))
    else:
        raise ValueError(f"Unknown read_mode: {read_mode}")

    if anchor == "end":
        perm = body + [96]
    else:
        perm = [0] + body
    return np.array(perm, dtype=np.int32)


def run_model_a() -> dict:
    """Run Model A: 24-Sided Rotating Cylinder Transposition + periodic Sub (p=1..15)."""
    t0 = time.perf_counter()
    unique_perms: dict[bytes, tuple[np.ndarray, str]] = {}

    def _add_perm(p: np.ndarray, desc: str) -> None:
        key = p.tobytes()
        if key not in unique_perms:
            unique_perms[key] = (p, desc)
        inv = np.empty_like(p)
        inv[p] = np.arange(N, dtype=np.int32)
        inv_key = inv.tobytes()
        if inv_key not in unique_perms:
            unique_perms[inv_key] = (inv, desc + "|inv")

    # A1. Structured linear ring rotations: shift[r] = (r0 + step * r) % 24
    # Covers both CW (+step) and CCW (24 - step).
    for anchor in ("end", "start"):
        for read_mode in ("facets_cw", "facets_ccw", "rings_cw", "rings_ccw"):
            for r0 in range(24):
                for step in range(24):
                    shifts = tuple((r0 + step * r) % 24 for r in range(4))
                    p = build_cylinder_perm(shifts, read_mode, anchor)
                    _add_perm(p, f"lin({r0},{step})|{read_mode}|{anchor}")

    # A2. Independent 4-ring rotations: curated Weltzeituhr time-zone offsets
    # UTC+0 London, UTC+1 Berlin/Paris, UTC+2 Cairo, UTC+3 Moscow,
    # UTC+9 Tokyo, UTC-5(19) Washington/NY, UTC-4(20) EDT, UTC-1(23) Azores
    tz_offsets = (0, 1, 2, 3, 9, 19, 20, 23)
    for shifts in itertools.product(tz_offsets, repeat=4):
        for read_mode in ("facets_cw", "rings_cw"):
            p = build_cylinder_perm(shifts, read_mode, "end")
            _add_perm(p, f"tz{shifts}|{read_mode}|end")

    # Explicit named 4-city combinations + Weltzeituhr historical dates
    named_shifts = [
        (1, 19, 2, 3),    # Berlin, Washington, Cairo, Moscow (UTC mod 24)
        (1, 5, 2, 3),     # Berlin, Washington(abs), Cairo, Moscow
        (1, 0, 3, 9),     # Berlin, London, Moscow, Tokyo
        (0, 1, 2, 3),     # London, Berlin, Cairo, Moscow
        (19, 0, 1, 3),    # Washington, London, Berlin, Moscow
        (19, 1, 2, 9),    # Washington, Berlin, Cairo, Tokyo
        (1, 2, 3, 9),     # Berlin, Cairo, Moscow, Tokyo
        (19, 20, 1, 2),   # EST, EDT, CET, CEST
        (1, 9, 6, 9),     # 1969 (Weltzeituhr erection)
        (1, 9, 8, 9),     # 1989 (Wall fall)
        (1, 9, 9, 0),     # 1990 (Kryptos dedication)
        (3, 0, 9, 6),     # 30.09.69
        (9, 11, 8, 9),    # 9 Nov 89
    ]
    for shifts in named_shifts:
        for anchor in ("end", "start"):
            for read_mode in ("facets_cw", "facets_ccw", "rings_cw", "rings_ccw"):
                p = build_cylinder_perm(shifts, read_mode, anchor)
                _add_perm(p, f"named{shifts}|{read_mode}|{anchor}")

    # A3. Sampled independent 4-ring rotations (deterministic seed)
    rng = random.Random(56)
    for _ in range(1500):
        shifts = (rng.randrange(24), rng.randrange(24), rng.randrange(24), rng.randrange(24))
        for read_mode in ("facets_cw", "rings_cw"):
            p = build_cylinder_perm(shifts, read_mode, "end")
            _add_perm(p, f"rand{shifts}|{read_mode}|end")

    perm_list = [v[0] for v in unique_perms.values()]
    desc_list = [v[1] for v in unique_perms.values()]
    perms_arr = np.stack(perm_list, axis=0)  # (M, 97)
    m = perms_arr.shape[0]
    perm_crib_idx = perms_arr[:, CRIB_POS]  # (M, 24)

    tested = 0
    best_overall = {"score": -1, "score_p1_8": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_p1_8 = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_p9_15 = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    exact_hits: list[dict] = []

    for alpha_name in ("STD", "KRYPTOS"):
        ct_arr = CT_ARR[alpha_name]
        crib_pt = CRIB_PT_ARR[alpha_name]
        # ct values at crib positions after permutation: shape (M, 24)
        ct_at_crib = ct_arr[perm_crib_idx]

        for mode in MODES:
            k_req = _req_key_vec(ct_at_crib, crib_pt[None, :], mode)  # (M, 24)

            for period in range(1, 16):
                # Order 1: Sub -> Trans (residue is CRIB_POS % period)
                res_st = CRIB_POS % period
                scores_st = _best_periodic_crib_scores_batch(k_req, res_st, period)
                tested += m

                # Order 2: Trans -> Sub (residue is perm_crib_idx % period)
                res_ts = perm_crib_idx % period
                scores_ts = _best_periodic_crib_scores_batch(k_req, res_ts, period)
                tested += m

                for order, scores in (("Sub->Trans", scores_st), ("Trans->Sub", scores_ts)):
                    max_idx = int(np.argmax(scores))
                    max_sc = int(scores[max_idx])

                    # Check for exact 24/24 hits
                    if max_sc == 24:
                        hit_indices = np.where(scores == 24)[0]
                        for hi in hit_indices[:5]:
                            p_vec = perms_arr[int(hi)]
                            inv_vec = np.empty_like(p_vec)
                            inv_vec[p_vec] = np.arange(N, dtype=np.int32)
                            pt, chk, key = _reconstruct_best_periodic_plaintext(
                                ct_arr, p_vec, inv_vec, alpha_name, mode, period, order
                            )
                            ioc = index_of_coincidence(pt)
                            exact_hits.append({
                                "score": chk,
                                "ioc": ioc,
                                "desc": f"{desc_list[int(hi)]}|{alpha_name}|{mode}|p={period}|{order}",
                                "pt": pt,
                            })

                    bucket = best_p1_8 if period <= 8 else best_p9_15
                    if max_sc > bucket["score"]:
                        p_vec = perms_arr[max_idx]
                        inv_vec = np.empty_like(p_vec)
                        inv_vec[p_vec] = np.arange(N, dtype=np.int32)
                        pt, chk, _ = _reconstruct_best_periodic_plaintext(
                            ct_arr, p_vec, inv_vec, alpha_name, mode, period, order
                        )
                        ioc = index_of_coincidence(pt)
                        bucket.update({
                            "score": chk,
                            "ioc": ioc,
                            "desc": f"{desc_list[max_idx]}|{alpha_name}|{mode}|p={period}|{order}",
                            "pt": pt,
                        })

                    if max_sc > best_overall["score"]:
                        p_vec = perms_arr[max_idx]
                        inv_vec = np.empty_like(p_vec)
                        inv_vec[p_vec] = np.arange(N, dtype=np.int32)
                        pt, chk, _ = _reconstruct_best_periodic_plaintext(
                            ct_arr, p_vec, inv_vec, alpha_name, mode, period, order
                        )
                        ioc = index_of_coincidence(pt)
                        best_overall.update({
                            "score": chk,
                            "ioc": ioc,
                            "desc": f"{desc_list[max_idx]}|{alpha_name}|{mode}|p={period}|{order}",
                            "pt": pt,
                        })

    elapsed = time.perf_counter() - t0
    return {
        "model": "A_Cylinder24x4+1",
        "unique_perms": m,
        "tested": tested,
        "best_overall": best_overall,
        "best_p1_8": best_p1_8,
        "best_p9_15": best_p9_15,
        "exact_hits": exact_hits,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Model B: 24-Hour Rotating Ring Shift Keystreams
# ---------------------------------------------------------------------------

def run_model_b() -> dict:
    """Run Model B: 24-hour rotating ring shift keystreams (standalone + p=2..10)."""
    t0 = time.perf_counter()

    # Build all (h0, s, step_len, offset) ring keystreams at the 24 crib positions
    # h0 in 0..23, s in 0..23 (covers CW & CCW), step_len in 1..12, offset in 0..2
    meta: list[tuple[int, int, int, int]] = []
    ring_crib_list: list[np.ndarray] = []

    for step_len in range(1, 13):
        blocks = CRIB_POS // step_len  # (24,)
        for s in range(24):
            sb = s * blocks
            for h0 in range(24):
                base24 = (h0 + sb) % 24
                for offset in (0, 1, 2):
                    ring_crib_list.append(((base24 + offset) % 26).astype(np.int16))
                    meta.append((h0, s, step_len, offset))

    ring_crib = np.stack(ring_crib_list, axis=0)  # (M, 24), M = 20736
    m = ring_crib.shape[0]

    def _full_ring_key(h0: int, s: int, step_len: int, offset: int) -> np.ndarray:
        idx = np.arange(N, dtype=np.int32)
        return (((h0 + s * (idx // step_len)) % 24 + offset) % 26).astype(np.int16)

    tested_standalone = 0
    tested_periodic = 0
    best_standalone = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_p2_6 = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_p7_10 = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    exact_hits: list[dict] = []

    for alpha_name in ("STD", "KRYPTOS"):
        ct_arr = CT_ARR[alpha_name]
        ct_crib = ct_arr[CRIB_POS]
        crib_pt = CRIB_PT_ARR[alpha_name]
        logp = ENGLISH_LOG_PROB_BY_ALPHA[alpha_name]

        for mode in MODES:
            k_req_1d = _req_key_vec(ct_crib, crib_pt, mode)  # (24,)

            # 1) Standalone: exact match between ring_crib and k_req_1d
            matches = (ring_crib == k_req_1d[None, :]).sum(axis=1)
            tested_standalone += m
            max_idx = int(np.argmax(matches))
            max_sc = int(matches[max_idx])
            if max_sc > best_standalone["score"]:
                h0, s, step_len, offset = meta[max_idx]
                k_full = _full_ring_key(h0, s, step_len, offset)
                pt = _decrypt_with_key_arr(ct_arr, k_full, alpha_name, mode)
                chk, _ = check_cribs(pt)
                best_standalone.update({
                    "score": chk,
                    "ioc": index_of_coincidence(pt),
                    "desc": f"ring(h0={h0},s={s},k={step_len},off={offset})|{alpha_name}|{mode}",
                    "pt": pt,
                })

            # 2) Combined with short periodic keyword p=2..10:
            # k_total[i] = (K[i % p] + sign * k_ring[i]) % 26
            # => K[i % p] = (k_req[i] - sign * k_ring[i]) % 26
            for sign_label, sign in (("+", 1), ("-", -1)):
                k_res = (k_req_1d[None, :] - sign * ring_crib) % 26  # (M, 24)
                for period in range(2, 11):
                    res = CRIB_POS % period
                    scores = _best_periodic_crib_scores_batch(k_res, res, period)
                    tested_periodic += m
                    max_idx = int(np.argmax(scores))
                    max_sc = int(scores[max_idx])

                    bucket = best_p2_6 if period <= 6 else best_p7_10
                    if max_sc > bucket["score"] or max_sc == 24:
                        h0, s, step_len, offset = meta[max_idx]
                        k_ring_full = _full_ring_key(h0, s, step_len, offset)
                        # Reconstruct optimal periodic key
                        k_res_row = k_res[max_idx]
                        key = [0] * period
                        for r in range(period):
                            idxs = np.where(res == r)[0]
                            if len(idxs) > 0:
                                vals, cnts = np.unique(k_res_row[idxs], return_counts=True)
                                key[r] = int(vals[np.argmax(cnts)])
                            else:
                                pos_r = np.arange(r, N, period)
                                best_k, best_ll = 0, -1e18
                                for kv in range(26):
                                    kt = (kv + sign * k_ring_full[pos_r]) % 26
                                    if mode == "vig":
                                        pv = (ct_arr[pos_r] - kt) % 26
                                    elif mode == "beau":
                                        pv = (kt - ct_arr[pos_r]) % 26
                                    else:
                                        pv = (ct_arr[pos_r] + kt) % 26
                                    ll = float(logp[pv].sum())
                                    if ll > best_ll:
                                        best_ll = ll
                                        best_k = kv
                                key[r] = best_k
                        k_per_full = np.array([key[i % period] for i in range(N)], dtype=np.int16)
                        k_tot = (k_per_full + sign * k_ring_full) % 26
                        pt = _decrypt_with_key_arr(ct_arr, k_tot, alpha_name, mode)
                        chk, _ = check_cribs(pt)
                        ioc = index_of_coincidence(pt)
                        desc = (
                            f"ring(h0={h0},s={s},k={step_len},off={offset})"
                            f"{sign_label}per(p={period})|{alpha_name}|{mode}"
                        )
                        if max_sc == 24:
                            exact_hits.append({"score": chk, "ioc": ioc, "desc": desc, "pt": pt})
                        if chk > bucket["score"]:
                            bucket.update({"score": chk, "ioc": ioc, "desc": desc, "pt": pt})

    elapsed = time.perf_counter() - t0
    return {
        "model": "B_24HourRingKeystream",
        "tested_standalone": tested_standalone,
        "tested_periodic": tested_periodic,
        "tested": tested_standalone + tested_periodic,
        "best_standalone": best_standalone,
        "best_p2_6": best_p2_6,
        "best_p7_10": best_p7_10,
        "exact_hits": exact_hits,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Model C: Weltzeituhr Facet City Names & Historical Keywords
# ---------------------------------------------------------------------------

WELTZEITUHR_KEYWORDS = [
    "WELTZEITUHR",
    "URANIAWELTZEITUHR",
    "URANIA",
    "ALEXANDERPLATZ",
    "ERICHJOHN",
    "BERLIN",
    "EASTBERLIN",
    "OSTBERLIN",
    "BERLINCLOCK",
    "WORLDCLOCK",
    "TIMEZONE",
    "ZEITZONE",
    "WASHINGTON",
    "LANGLEY",
    "CAIRO",
    "KAIRO",
    "MOSCOW",
    "MOSKAU",
    "LONDON",
    "PARIS",
    "NEWYORK",
    "TOKYO",
    "TOKIO",
    "GREENWICH",
    "MERIDIAN",
    "SOLARSYSTEM",
    "PLANETEN",
    "REUNIFICATION",
    "WIEDERVEREINIGUNG",
    "NOVEMBERFOUR",
    "NOVEMBERNINE",
    "19690930",
]

EXTRA_KRYPTOS_KEYWORDS = ["KRYPTOS", "PALIMPSEST", "ABSCISSA"]


def columnar_key_order(key: str) -> list[int]:
    """Return column read order (indices 0..w-1 sorted by (key[col], col))."""
    return [i for i, _ in sorted(enumerate(key), key=lambda kv: (kv[1], kv[0]))]


def columnar_encrypt(text: str, key: str) -> str:
    """Standard incomplete columnar transposition encryption."""
    w = len(key)
    order = columnar_key_order(key)
    out: list[str] = []
    for col in order:
        out.append(text[col::w])
    return "".join(out)


def columnar_decrypt(text: str, key: str) -> str:
    """Inverse of standard incomplete columnar transposition."""
    n = len(text)
    w = len(key)
    full_rows, rem = divmod(n, w)
    order = columnar_key_order(key)
    cols: dict[int, str] = {}
    pos = 0
    for col in order:
        col_len = full_rows + (1 if col < rem else 0)
        cols[col] = text[pos : pos + col_len]
        pos += col_len
    out: list[str] = []
    for r in range(full_rows + (1 if rem else 0)):
        for col in range(w):
            if r < len(cols[col]):
                out.append(cols[col][r])
    return "".join(out)


def quagmire4_decrypt(
    ciphertext: str,
    key: str,
    pt_alphabet: str,
    ct_alphabet: str,
    indicator: str = "A",
) -> str:
    """Decrypt Quagmire IV: keyed PT alphabet, keyed CT alphabet, periodic key."""
    pt_idx = {ch: i for i, ch in enumerate(pt_alphabet)}
    ct_idx = {ch: i for i, ch in enumerate(ct_alphabet)}
    ind_pos = pt_idx[indicator]
    shifts = [(ct_idx[ch] - ind_pos) % 26 for ch in key]
    p = len(shifts)
    return "".join(
        pt_alphabet[(ct_idx[c] - shifts[i % p]) % 26]
        for i, c in enumerate(ciphertext)
    )


def autokey_decrypt_general(
    ciphertext: str,
    primer_vals: list[int],
    alphabet: str,
    mode: str,
    ciphertext_autokey: bool,
) -> str:
    """General autokey decryption for Vig/Beau/Var with integer primer values."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    ks = list(primer_vals)
    out: list[str] = []
    for i, ch in enumerate(ciphertext):
        cv = idx[ch]
        kv = ks[i]
        if mode == "vig":
            pv = (cv - kv) % 26
        elif mode == "beau":
            pv = (kv - cv) % 26
        else:
            pv = (cv + kv) % 26
        out.append(alphabet[pv])
        ks.append(cv if ciphertext_autokey else pv)
    return "".join(out)


def _key_to_vals(kw: str, alpha_name: str) -> list[int]:
    """Convert alphabetic or numeric keyword into mod-26 shift values."""
    if kw.isdigit():
        return [int(d) for d in kw]
    idx = ALPHA_IDX[alpha_name]
    return [idx[ch] for ch in kw]


def run_model_c() -> dict:
    """Run Model C: Weltzeituhr Facet City Names & Historical Keywords."""
    t0 = time.perf_counter()
    tested = 0
    best_single = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_two_stage = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_ioc_cand = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}

    def _eval(pt: str, desc: str, bucket: dict) -> None:
        nonlocal tested
        tested += 1
        sc, _ = check_cribs(pt)
        ioc = index_of_coincidence(pt)
        if sc > bucket["score"] or (sc == bucket["score"] and ioc > bucket["ioc"]):
            bucket.update({"score": sc, "ioc": ioc, "desc": desc, "pt": pt})
        if ioc > best_ioc_cand["ioc"]:
            best_ioc_cand.update({"score": sc, "ioc": ioc, "desc": desc, "pt": pt})

    # C1. Single-stage tests for all Weltzeituhr keywords
    for kw in WELTZEITUHR_KEYWORDS:
        is_alpha = kw.isalpha()

        # Vig / Beau / Var over STD & KRYPTOS
        for alpha_name in ("STD", "KRYPTOS"):
            ct_arr = CT_ARR[alpha_name]
            kv = _key_to_vals(kw, alpha_name)
            k_full = np.array([kv[i % len(kv)] for i in range(N)], dtype=np.int16)
            for mode in MODES:
                pt = _decrypt_with_key_arr(ct_arr, k_full, alpha_name, mode)
                _eval(pt, f"sub|{kw}|{alpha_name}|{mode}", best_single)

            # Autokey (PT & CT, Vig/Beau/Var)
            for mode in MODES:
                for ct_auto in (False, True):
                    pt = autokey_decrypt_general(
                        K4_CIPHERTEXT, kv, ALPHABETS[alpha_name], mode, ct_auto
                    )
                    ak_tag = "ctAK" if ct_auto else "ptAK"
                    _eval(pt, f"{ak_tag}|{kw}|{alpha_name}|{mode}", best_single)

        # Quagmire III (all 26 indicators on KRYPTOS alphabet, and keyed(kw) with A/K)
        if is_alpha:
            for ind in KRYPTOS_ALPHABET:
                pt = quagmire3_decrypt(K4_CIPHERTEXT, kw, KRYPTOS_ALPHABET, ind)
                _eval(pt, f"Q3(KRYPTOS,ind={ind})|{kw}", best_single)

            kw_alpha = make_keyed_alphabet(kw)
            for ind in ("A", "K", kw[0]):
                pt = quagmire3_decrypt(K4_CIPHERTEXT, kw, kw_alpha, ind)
                _eval(pt, f"Q3({kw}_alpha,ind={ind})|{kw}", best_single)

            # Quagmire IV: PT=KRYPTOS, CT=keyed(kw) and vice versa
            for ind in ("A", "K"):
                pt1 = quagmire4_decrypt(K4_CIPHERTEXT, kw, KRYPTOS_ALPHABET, kw_alpha, ind)
                _eval(pt1, f"Q4(KRYPTOS,{kw},ind={ind})|{kw}", best_single)
                pt2 = quagmire4_decrypt(K4_CIPHERTEXT, kw, kw_alpha, KRYPTOS_ALPHABET, ind)
                _eval(pt2, f"Q4({kw},KRYPTOS,ind={ind})|{kw}", best_single)
                # Also with KRYPTOS as periodic key
                pt3 = quagmire4_decrypt(K4_CIPHERTEXT, "KRYPTOS", KRYPTOS_ALPHABET, kw_alpha, ind)
                _eval(pt3, f"Q4(KRYPTOS,{kw},ind={ind})|KRYPTOS", best_single)

        # Standalone Columnar (both decrypt and encrypt directions)
        _eval(columnar_decrypt(K4_CIPHERTEXT, kw), f"col_dec|{kw}", best_single)
        _eval(columnar_encrypt(K4_CIPHERTEXT, kw), f"col_enc|{kw}", best_single)

    # C2. 2-stage combinations: Columnar + Quagmire III (and Quagmire III + Columnar)
    alpha_kws = [kw for kw in WELTZEITUHR_KEYWORDS if kw.isalpha()] + EXTRA_KRYPTOS_KEYWORDS
    col_kws = WELTZEITUHR_KEYWORDS + EXTRA_KRYPTOS_KEYWORDS

    # Precompute columnar transforms of K4
    col_dec_cache = {ckw: columnar_decrypt(K4_CIPHERTEXT, ckw) for ckw in col_kws}
    col_enc_cache = {ckw: columnar_encrypt(K4_CIPHERTEXT, ckw) for ckw in col_kws}

    # Precompute Quagmire III (ind=K and ind=A) and STD Vigenere decryptions of K4
    q3_cache: dict[tuple[str, str], str] = {}
    for qkw in alpha_kws:
        q3_cache[(qkw, "K")] = quagmire3_decrypt(K4_CIPHERTEXT, qkw, KRYPTOS_ALPHABET, "K")
        q3_cache[(qkw, "A")] = quagmire3_decrypt(K4_CIPHERTEXT, qkw, KRYPTOS_ALPHABET, "A")
        q3_cache[(qkw, "STD_V")] = vigenere_decrypt(K4_CIPHERTEXT, qkw, STD_ALPHABET)
        q3_cache[(qkw, "STD_B")] = beaufort_decrypt(K4_CIPHERTEXT, qkw, STD_ALPHABET)

    for ckw in col_kws:
        c_dec = col_dec_cache[ckw]
        c_enc = col_enc_cache[ckw]
        for qkw in alpha_kws:
            # Order 1: undo Columnar first, then undo Q3/Sub
            for ind in ("K", "A"):
                _eval(
                    quagmire3_decrypt(c_dec, qkw, KRYPTOS_ALPHABET, ind),
                    f"col_dec({ckw})->Q3({qkw},ind={ind})",
                    best_two_stage,
                )
                _eval(
                    quagmire3_decrypt(c_enc, qkw, KRYPTOS_ALPHABET, ind),
                    f"col_enc({ckw})->Q3({qkw},ind={ind})",
                    best_two_stage,
                )
            _eval(
                vigenere_decrypt(c_dec, qkw, STD_ALPHABET),
                f"col_dec({ckw})->VigSTD({qkw})",
                best_two_stage,
            )
            _eval(
                beaufort_decrypt(c_dec, qkw, STD_ALPHABET),
                f"col_dec({ckw})->BeauSTD({qkw})",
                best_two_stage,
            )

            # Order 2: undo Q3/Sub first, then undo Columnar
            for tag in ("K", "A", "STD_V", "STD_B"):
                sub_pt = q3_cache[(qkw, tag)]
                _eval(
                    columnar_decrypt(sub_pt, ckw),
                    f"Sub({qkw},{tag})->col_dec({ckw})",
                    best_two_stage,
                )
                _eval(
                    columnar_encrypt(sub_pt, ckw),
                    f"Sub({qkw},{tag})->col_enc({ckw})",
                    best_two_stage,
                )

    elapsed = time.perf_counter() - t0
    best_overall = (
        best_single if best_single["score"] >= best_two_stage["score"] else best_two_stage
    )
    return {
        "model": "C_WeltzeituhrKeywords",
        "tested": tested,
        "best_single": best_single,
        "best_two_stage": best_two_stage,
        "best_overall": best_overall,
        "best_ioc": best_ioc_cand,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Model D: 24-Facet City-Initials 24-Char Keys
# ---------------------------------------------------------------------------

# 24 representative cities around the 24 time-zone facets of the Alexanderplatz
# Urania-Weltzeituhr, ordered UTC+0, UTC+1, ..., UTC+12, UTC-11, ..., UTC-1:
FACET_CITY_LISTS: dict[str, list[str]] = {
    # Primary German engravings on the Urania-Weltzeituhr
    "DE_PRIMARY": [
        "LONDON", "BERLIN", "KAIRO", "MOSKAU", "BAKU", "TASCHKENT",
        "ALMAATA", "BANGKOK", "PEKING", "TOKIO", "SYDNEY", "MAGADAN",
        "WELLINGTON", "APIA", "HONOLULU", "ANCHORAGE", "SANFRANCISCO", "DENVER",
        "MEXIKO", "NEWYORK", "CARACAS", "BUENOSAIRES", "FERNANDODENORONHA", "AZOREN",
    ],
    # English standard world-clock capitals
    "EN_CAPITALS": [
        "LONDON", "BERLIN", "CAIRO", "MOSCOW", "BAKU", "TASHKENT",
        "DHAKA", "BANGKOK", "BEIJING", "TOKYO", "SYDNEY", "NOUMEA",
        "WELLINGTON", "MIDWAY", "HONOLULU", "ANCHORAGE", "LOSANGELES", "DENVER",
        "CHICAGO", "WASHINGTON", "SANTIAGO", "RIODEJANEIRO", "SOUTHGEORGIA", "AZORES",
    ],
    # Cold War / Kryptos-themed representative cities per facet
    "COLDWAR_DE": [
        "GREENWICH", "BERLIN", "KAIRO", "MOSKAU", "TIFLIS", "KARATSCHI",
        "OMSK", "HANOI", "PEKING", "TOKIO", "WLADIWOSTOK", "MAGADAN",
        "AUCKLAND", "APIA", "HONOLULU", "FAIRBANKS", "LOSANGELES", "EDMONTON",
        "MEXIKO", "HAVANNA", "CARACAS", "BRASILIA", "GROENLAND", "KAPVERDEN",
    ],
    # Variant with Washington at UTC-5, Paris at UTC+1, Greenwich at UTC+0
    "EN_WASHINGTON": [
        "GREENWICH", "PARIS", "CAIRO", "MOSCOW", "DUBAI", "KARACHI",
        "OMSK", "JAKARTA", "BEIJING", "TOKYO", "SYDNEY", "MAGADAN",
        "AUCKLAND", "APIA", "HONOLULU", "ANCHORAGE", "VANCOUVER", "DENVER",
        "MEXICO", "WASHINGTON", "CARACAS", "BUENOSAIRES", "AZORES", "PRAIA",
    ],
    # Alternate German engravings (top-most cities on several facets)
    "DE_TOP": [
        "LONDON", "BERLIN", "ATHEN", "MOSKAU", "BAKU", "SWERDLOWSK",
        "ALMAATA", "NOWOSIBIRSK", "ULANBATOR", "PJOENGJANG", "WLADIWOSTOK", "MAGADAN",
        "PETROPAWLOWSK", "APIA", "HONOLULU", "ANCHORAGE", "SANFRANCISCO", "DENVER",
        "MEXIKO", "NEWYORK", "HALIFAX", "RIODEJANEIRO", "ATLANTIK", "AZOREN",
    ],
    # Berlin-centric English (Berlin at UTC+1, Cairo, Moscow, Washington)
    "EN_BERLIN": [
        "LONDON", "BERLIN", "CAIRO", "MOSCOW", "ADEN", "TASHKENT",
        "ALMATY", "BANGKOK", "PEKING", "TOKYO", "SYDNEY", "MAGADAN",
        "SUVA", "MIDWAY", "HONOLULU", "ANCHORAGE", "SANFRANCISCO", "DENVER",
        "CHICAGO", "NEWYORK", "HALIFAX", "BUENOSAIRES", "GREENLAND", "AZORES",
    ],
}


def run_model_d() -> dict:
    """Run Model D: 24-Facet City-Initials 24-Char Key (CW & CCW, 24 rotations, 6 modes + Q3/AK)."""
    t0 = time.perf_counter()
    tested = 0
    best = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}
    best_ioc = {"score": -1, "ioc": 0.0, "desc": "", "pt": ""}

    def _eval(pt: str, desc: str) -> None:
        nonlocal tested
        tested += 1
        sc, _ = check_cribs(pt)
        ioc = index_of_coincidence(pt)
        if sc > best["score"] or (sc == best["score"] and ioc > best["ioc"]):
            best.update({"score": sc, "ioc": ioc, "desc": desc, "pt": pt})
        if ioc > best_ioc["ioc"]:
            best_ioc.update({"score": sc, "ioc": ioc, "desc": desc, "pt": pt})

    # Precompute simple 4x24+1 cylinder permutations to also test cylinder + 24-city key
    cyl_perms = [
        ("none", None),
        ("cyl_fcw_end", build_cylinder_perm((0, 0, 0, 0), "facets_cw", "end")),
        ("cyl_fcw_start", build_cylinder_perm((0, 0, 0, 0), "facets_cw", "start")),
    ]

    for list_name, cities in FACET_CITY_LISTS.items():
        assert len(cities) == 24
        base_key = "".join(c[0] for c in cities)
        for direction, seq in (("CW", base_key), ("CCW", base_key[::-1])):
            for start_hr in range(24):
                rot_key = seq[start_hr:] + seq[:start_hr]
                # 6 standard modes (STD/KRYPTOS x Vig/Beau/Var)
                for alpha_name, alpha in ALPHABETS.items():
                    _eval(
                        vigenere_decrypt(K4_CIPHERTEXT, rot_key, alpha),
                        f"{list_name}|{direction}|h={start_hr}|{alpha_name}|vig",
                    )
                    _eval(
                        beaufort_decrypt(K4_CIPHERTEXT, rot_key, alpha),
                        f"{list_name}|{direction}|h={start_hr}|{alpha_name}|beau",
                    )
                    _eval(
                        variant_beaufort_decrypt(K4_CIPHERTEXT, rot_key, alpha),
                        f"{list_name}|{direction}|h={start_hr}|{alpha_name}|var",
                    )
                    # Autokey with 24-char primer
                    _eval(
                        autokey_vigenere_decrypt(K4_CIPHERTEXT, rot_key, alpha, False),
                        f"{list_name}|{direction}|h={start_hr}|{alpha_name}|ptAK",
                    )
                    _eval(
                        autokey_vigenere_decrypt(K4_CIPHERTEXT, rot_key, alpha, True),
                        f"{list_name}|{direction}|h={start_hr}|{alpha_name}|ctAK",
                    )

                # Quagmire III (indicator K and A)
                for ind in ("K", "A"):
                    _eval(
                        quagmire3_decrypt(K4_CIPHERTEXT, rot_key, KRYPTOS_ALPHABET, ind),
                        f"{list_name}|{direction}|h={start_hr}|Q3(ind={ind})",
                    )

                # Combined with basic 4x24+1 cylinder transposition
                for cname, perm in cyl_perms[1:]:
                    assert perm is not None
                    untrans = "".join(K4_CIPHERTEXT[i] for i in perm)
                    _eval(
                        vigenere_decrypt(untrans, rot_key, KRYPTOS_ALPHABET),
                        f"{list_name}|{direction}|h={start_hr}|{cname}|KRYPTOS|vig",
                    )
                    _eval(
                        vigenere_decrypt(untrans, rot_key, STD_ALPHABET),
                        f"{list_name}|{direction}|h={start_hr}|{cname}|STD|vig",
                    )

    elapsed = time.perf_counter() - t0
    return {
        "model": "D_24FacetCityInitials",
        "tested": tested,
        "best_overall": best,
        "best_ioc": best_ioc,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Synthetic Roundtrip Self-Tests
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    """Verify every model (A, B, C, D) achieves 24/24 crib recovery on synthetic ciphertexts."""
    # Construct a 97-char synthetic plaintext containing K4's exact cribs
    rng = random.Random(19690930)
    pt_chars = [STD_ALPHABET[rng.randrange(26)] for _ in range(N)]
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    synth_pt = "".join(pt_chars)
    assert check_cribs(synth_pt) == (24, 24)

    # --- Test A: 4x24+1 cylinder transposition + periodic Vigenere (Sub->Trans and Trans->Sub) ---
    shifts = (3, 7, 11, 15)  # r0=3, step=4
    perm = build_cylinder_perm(shifts, "facets_cw", "end")
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(N, dtype=np.int32)
    key_str = "BERLIN"  # p=6
    alpha_name = "KRYPTOS"
    alpha = ALPHABETS[alpha_name]
    idx = ALPHA_IDX[alpha_name]
    pt_vals = np.array([idx[c] for c in synth_pt], dtype=np.int16)
    k_vals = np.array([idx[key_str[i % len(key_str)]] for i in range(N)], dtype=np.int16)

    # Sub->Trans: S = Enc(P, K), C[perm[j]] = S[j] => S[j] = C[perm[j]]
    s_enc = (pt_vals + k_vals) % 26
    ct_st = np.empty_like(s_enc)
    ct_st[perm] = s_enc
    rec_pt_st, sc_st, _ = _reconstruct_best_periodic_plaintext(
        ct_st, perm, inv_perm, alpha_name, "vig", 6, "Sub->Trans"
    )
    assert sc_st == 24, f"Model A Sub->Trans self-test failed: {sc_st}/24"

    # Trans->Sub: T[perm[i]] = P[i], C[j] = Enc(T[j], K[j % p])
    t_enc = np.empty_like(pt_vals)
    t_enc[perm] = pt_vals
    ct_ts = (t_enc + k_vals) % 26
    rec_pt_ts, sc_ts, _ = _reconstruct_best_periodic_plaintext(
        ct_ts, perm, inv_perm, alpha_name, "vig", 6, "Trans->Sub"
    )
    assert sc_ts == 24, f"Model A Trans->Sub self-test failed: {sc_ts}/24"

    # --- Test B: 24-hour rotating ring shift (standalone & + periodic keyword p=5) ---
    h0, s, step_len, offset = 7, 5, 3, 1
    k_ring = (((h0 + s * (np.arange(N) // step_len)) % 24 + offset) % 26).astype(np.int16)
    ct_b1 = (pt_vals + k_ring) % 26
    rec_b1 = _decrypt_with_key_arr(ct_b1, k_ring, alpha_name, "vig")
    assert check_cribs(rec_b1) == (24, 24), "Model B standalone self-test failed"

    k_per5 = np.array([idx["CLOCK"[i % 5]] for i in range(N)], dtype=np.int16)
    ct_b2 = (pt_vals + (k_per5 + k_ring) % 26) % 26
    k_req_b2 = _req_key_vec(ct_b2[CRIB_POS], CRIB_PT_ARR[alpha_name], "vig")
    k_res_b2 = (k_req_b2 - k_ring[CRIB_POS]) % 26
    sc_b2 = int(_best_periodic_crib_scores_batch(k_res_b2[None, :], CRIB_POS % 5, 5)[0])
    assert sc_b2 == 24, f"Model B periodic self-test failed: {sc_b2}/24"

    # --- Test C: Columnar + Quagmire III and Quagmire IV roundtrip ---
    # Encrypt with Q3(KRYPTOS, key="URANIA", ind="K") then Columnar("WELTZEITUHR")
    ind_pos = idx["K"]
    q3_shifts = [(idx[ch] - ind_pos) % 26 for ch in "URANIA"]
    q3_ct = "".join(
        KRYPTOS_ALPHABET[(idx[c] + q3_shifts[i % len(q3_shifts)]) % 26]
        for i, c in enumerate(synth_pt)
    )
    col_q3_ct = columnar_encrypt(q3_ct, "WELTZEITUHR")
    rec_c = quagmire3_decrypt(columnar_decrypt(col_q3_ct, "WELTZEITUHR"), "URANIA", KRYPTOS_ALPHABET, "K")
    assert rec_c == synth_pt and check_cribs(rec_c) == (24, 24), "Model C 2-stage self-test failed"

    # Quagmire IV roundtrip
    ct_alpha = make_keyed_alphabet("ALEXANDERPLATZ")
    ct_idx = {ch: i for i, ch in enumerate(ct_alpha)}
    q4_shifts = [(ct_idx[ch] - idx["A"]) % 26 for ch in "BERLIN"]
    q4_ct = "".join(
        ct_alpha[(idx[c] + q4_shifts[i % len(q4_shifts)]) % 26]
        for i, c in enumerate(synth_pt)
    )
    rec_q4 = quagmire4_decrypt(q4_ct, "BERLIN", KRYPTOS_ALPHABET, ct_alpha, "A")
    assert rec_q4 == synth_pt, "Model C Quagmire IV self-test failed"

    # --- Test D: 24-Facet City-Initials 24-Char Key (rotated CCW) ---
    base24 = "".join(c[0] for c in FACET_CITY_LISTS["DE_PRIMARY"])[::-1]
    rot24 = base24[9:] + base24[:9]
    ct_d = "".join(
        STD_ALPHABET[(ALPHA_IDX["STD"][c] + ALPHA_IDX["STD"][rot24[i % 24]]) % 26]
        for i, c in enumerate(synth_pt)
    )
    rec_d = vigenere_decrypt(ct_d, rot24, STD_ALPHABET)
    assert rec_d == synth_pt and check_cribs(rec_d) == (24, 24), "Model D self-test failed"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    t_total = time.perf_counter()
    print("=== Experiment H56: Alexanderplatz Weltzeituhr (24-Sided World Clock) ===")
    run_self_tests()
    print("[OK] Synthetic roundtrip self-tests passed (A, B, C, D -> 24/24).")

    res_a = run_model_a()
    print(
        f"\n[Model A] 24-Sided Rotating Cylinder (4x24+1 / 1+4x24) + Periodic Sub (p=1..15)\n"
        f"  Unique perms : {res_a['unique_perms']:,}\n"
        f"  Evaluated    : {res_a['tested']:,} (exact over all 26^p keys per config)\n"
        f"  Best p=1..8  : {res_a['best_p1_8']['score']}/24 | IoC={res_a['best_p1_8']['ioc']:.4f} | {res_a['best_p1_8']['desc']}\n"
        f"  Best p=9..15 : {res_a['best_p9_15']['score']}/24 | IoC={res_a['best_p9_15']['ioc']:.4f} | {res_a['best_p9_15']['desc']}\n"
        f"  Exact 24/24  : {len(res_a['exact_hits'])}\n"
        f"  Time         : {res_a['elapsed']:.2f}s"
    )
    if res_a["exact_hits"]:
        for h in res_a["exact_hits"][:3]:
            print(f"    HIT: {h['score']}/24 IoC={h['ioc']:.4f} {h['desc']} -> {h['pt']}")

    res_b = run_model_b()
    print(
        f"\n[Model B] 24-Hour Rotating Ring Shift Keystreams\n"
        f"  Evaluated    : {res_b['tested']:,} (standalone={res_b['tested_standalone']:,}, +periodic={res_b['tested_periodic']:,})\n"
        f"  Standalone   : {res_b['best_standalone']['score']}/24 | IoC={res_b['best_standalone']['ioc']:.4f} | {res_b['best_standalone']['desc']}\n"
        f"  +Per p=2..6  : {res_b['best_p2_6']['score']}/24 | IoC={res_b['best_p2_6']['ioc']:.4f} | {res_b['best_p2_6']['desc']}\n"
        f"  +Per p=7..10 : {res_b['best_p7_10']['score']}/24 | IoC={res_b['best_p7_10']['ioc']:.4f} | {res_b['best_p7_10']['desc']}\n"
        f"  Exact 24/24  : {len(res_b['exact_hits'])}\n"
        f"  Time         : {res_b['elapsed']:.2f}s"
    )

    res_c = run_model_c()
    print(
        f"\n[Model C] Weltzeituhr Facet City Names & Historical Keywords\n"
        f"  Evaluated    : {res_c['tested']:,}\n"
        f"  Best Single  : {res_c['best_single']['score']}/24 | IoC={res_c['best_single']['ioc']:.4f} | {res_c['best_single']['desc']}\n"
        f"  Best 2-Stage : {res_c['best_two_stage']['score']}/24 | IoC={res_c['best_two_stage']['ioc']:.4f} | {res_c['best_two_stage']['desc']}\n"
        f"  Best IoC     : {res_c['best_ioc']['ioc']:.4f} ({res_c['best_ioc']['score']}/24) | {res_c['best_ioc']['desc']}\n"
        f"  Time         : {res_c['elapsed']:.2f}s"
    )

    res_d = run_model_d()
    print(
        f"\n[Model D] 24-Facet City-Initials 24-Char Keys (6 lists x CW/CCW x 24 hrs)\n"
        f"  Evaluated    : {res_d['tested']:,}\n"
        f"  Best Crib    : {res_d['best_overall']['score']}/24 | IoC={res_d['best_overall']['ioc']:.4f} | {res_d['best_overall']['desc']}\n"
        f"  Best IoC     : {res_d['best_ioc']['ioc']:.4f} ({res_d['best_ioc']['score']}/24) | {res_d['best_ioc']['desc']}\n"
        f"  Time         : {res_d['elapsed']:.2f}s"
    )

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"] + res_d["tested"]
    total_elapsed = time.perf_counter() - t_total
    print(
        f"\n=== H56 Summary ===\n"
        f"  Total evaluated : {total_tested:,}\n"
        f"  Total elapsed   : {total_elapsed:.2f}s\n"
        f"  Model A best    : p<=8 {res_a['best_p1_8']['score']}/24 (IoC={res_a['best_p1_8']['ioc']:.4f}), "
        f"p=9..15 {res_a['best_p9_15']['score']}/24 (IoC={res_a['best_p9_15']['ioc']:.4f})\n"
        f"  Model B best    : standalone {res_b['best_standalone']['score']}/24 (IoC={res_b['best_standalone']['ioc']:.4f}), "
        f"p<=6 {res_b['best_p2_6']['score']}/24 (IoC={res_b['best_p2_6']['ioc']:.4f}), "
        f"p=7..10 {res_b['best_p7_10']['score']}/24 (IoC={res_b['best_p7_10']['ioc']:.4f})\n"
        f"  Model C best    : {res_c['best_overall']['score']}/24 (IoC={res_c['best_overall']['ioc']:.4f})\n"
        f"  Model D best    : {res_d['best_overall']['score']}/24 (IoC={res_d['best_overall']['ioc']:.4f})"
    )


if __name__ == "__main__":
    main()
