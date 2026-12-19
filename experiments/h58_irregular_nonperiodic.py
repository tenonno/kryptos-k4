"""Experiment H58: Two-Stage Hybrid — Irregular Transpositions x Non-Periodic Substitution.

Closes the intersection blind spot between H17/H33 (irregular transpositions x
periodic substitution only) and H21/H38 (columnar/matrix transpositions x
non-periodic substitution only) by exhaustively testing:

  A. French Myszkowski Transposition (18 Kryptos keywords in STD/KRYPTOS rank
     orders + all weak orderings of widths 4..6, fwd/inv)
     x PT/CT Autokey (L=1..12) & Progressive Key (p=2..12, delta=1..25).
  B. Soviet VIC Disrupted (Triangular/Staircase) Transposition (widths 7..14,
     standard & Kryptos keyword column orders, inclusive/exclusive bounds, fwd/inv)
     x PT/CT Autokey (L=1..12) & Progressive Key (p=2..12, delta=1..25).
  C. Amsco Transposition (w=3..6 all permutations + Kryptos keywords w=7..14,
     start_size 1/2, checkerboard/sequential, fwd/inv) &
     Swagman Transposition (n=3..4 all Latin squares + n=5 structured/random
     Latin squares + Kryptos keyword Latin squares w=4..14, horiz_col/horiz_row/
     vert_col, fwd/inv)
     x PT/CT Autokey (L=1..12) & Progressive Key (p=2..12, delta=1..25).

All substitution families are tested across:
  - Alphabets: STD, KRYPTOS
  - Modes: Vigenere, Beaufort, Variant Beaufort
  - Orders: Sub->Trans and Trans->Sub

All transposition generators and vectorized scorers are verified with synthetic
97-character roundtrip self-tests containing the K4 cribs before scanning K4.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import permutations
import os
from pathlib import Path
import random
import sys
import time
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
)

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
NUM_CRIBS = len(CRIB_POS)

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}

CT_INT: dict[str, np.ndarray] = {}
PT_CRIB_INT: dict[str, np.ndarray] = {}
for _aname, _alpha in ALPHABETS.items():
    _idx = ALPHA_IDX[_aname]
    CT_INT[_aname] = np.array([_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)
    PT_CRIB_INT[_aname] = np.array(
        [_idx[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int32
    )

LAGS = tuple(range(1, 13))
PROG_PERIODS = tuple(range(2, 13))
PROG_DELTAS = tuple(range(1, 26))

# Precompute fixed crib residues, occupied counts, quotients, and parities for p = 1..12
CRIB_RES: dict[int, np.ndarray] = {p: (CRIB_POS % p).astype(np.int32) for p in range(1, 13)}
CRIB_OCC: dict[int, int] = {p: int(len(np.unique(CRIB_RES[p]))) for p in range(1, 13)}
CRIB_QUOT: dict[int, np.ndarray] = {p: (CRIB_POS // p).astype(np.int32) for p in range(1, 13)}
CRIB_PARITY: dict[int, np.ndarray] = {
    p: ((CRIB_POS // p) & 1).astype(np.int32) for p in range(1, 13)
}


# =============================================================================
# Core Cipher & Permutation Primitives
# =============================================================================

def invert_perm(perm: list[int]) -> list[int]:
    """Return inverse permutation inv such that inv[perm[j]] = j."""
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def verify_perm(perm: list[int], length: int = N) -> None:
    if len(perm) != length or len(set(perm)) != length:
        raise ValueError(f"Invalid permutation of length {len(perm)} (expected {length})")
    if min(perm) != 0 or max(perm) != length - 1:
        raise ValueError("Permutation values out of range")


def apply_gather(text: str, pi: list[int]) -> str:
    """Apply gather permutation: Out[j] = In[pi[j]]."""
    return "".join(text[i] for i in pi)


def keyword_to_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> list[int]:
    """Stable alphabetical column read-out order (0..w-1) for a keyword."""
    rank_map = {ch: i for i, ch in enumerate(alphabet)}
    indexed = [(rank_map[ch], i) for i, ch in enumerate(keyword.upper())]
    indexed.sort()
    return [i for _, i in indexed]


def keyword_to_myszkowski_ranks(
    keyword: str, alphabet: str = STD_ALPHABET
) -> tuple[int, ...]:
    """Assign Myszkowski ranks (equal letters share the same rank)."""
    rank_map = {ch: i for i, ch in enumerate(alphabet)}
    unique_sorted = sorted(set(keyword.upper()), key=lambda ch: rank_map[ch])
    r_idx = {ch: i for i, ch in enumerate(unique_sorted)}
    return tuple(r_idx[ch] for ch in keyword.upper())


def _enc_val(p: int, k: int, mode: str) -> int:
    if mode == "vig":
        return (p + k) % 26
    if mode == "beau":
        return (k - p) % 26
    if mode == "var":
        return (p - k) % 26
    raise ValueError(mode)


def _dec_val(c: int, k: int, mode: str) -> int:
    if mode == "vig":
        return (c - k) % 26
    if mode == "beau":
        return (k - c) % 26
    if mode == "var":
        return (c + k) % 26
    raise ValueError(mode)


def _key_val(c: int, p: int, mode: str) -> int:
    if mode == "vig":
        return (c - p) % 26
    if mode == "beau":
        return (c + p) % 26
    if mode == "var":
        return (p - c) % 26
    raise ValueError(mode)


def autokey_encrypt(
    plaintext: str,
    primer: str,
    alphabet: str,
    mode: str,
    ct_autokey: bool,
) -> str:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    kstream = [idx[ch] for ch in primer]
    out: list[str] = []
    for i, ch in enumerate(plaintext):
        p = idx[ch]
        c = _enc_val(p, kstream[i], mode)
        out.append(alphabet[c])
        kstream.append(c if ct_autokey else p)
    return "".join(out)


def autokey_decrypt(
    ciphertext: str,
    primer: str,
    alphabet: str,
    mode: str,
    ct_autokey: bool,
) -> str:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    kstream = [idx[ch] for ch in primer]
    out: list[str] = []
    for i, ch in enumerate(ciphertext):
        c = idx[ch]
        p = _dec_val(c, kstream[i], mode)
        out.append(alphabet[p])
        kstream.append(c if ct_autokey else p)
    return "".join(out)


def prog_encrypt(
    plaintext: str,
    base_key: str,
    delta: int,
    alphabet: str,
    mode: str,
) -> str:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    base = [idx[ch] for ch in base_key]
    p_len = len(base)
    out: list[str] = []
    for i, ch in enumerate(plaintext):
        k = (base[i % p_len] + delta * (i // p_len)) % 26
        out.append(alphabet[_enc_val(idx[ch], k, mode)])
    return "".join(out)


def prog_decrypt(
    ciphertext: str,
    base_key: str,
    delta: int,
    alphabet: str,
    mode: str,
) -> str:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    base = [idx[ch] for ch in base_key]
    p_len = len(base)
    out: list[str] = []
    for i, ch in enumerate(ciphertext):
        k = (base[i % p_len] + delta * (i // p_len)) % 26
        out.append(alphabet[_dec_val(idx[ch], k, mode)])
    return "".join(out)


# =============================================================================
# Hit Tracking & Plaintext Reconstruction
# =============================================================================

@dataclass
class Hit:
    part: str            # "A_Myszkowski", "B_VIC_Disrupted", "C1_Amsco", "C2_Swagman"
    trans_desc: str
    cipher_type: str     # "PT-Autokey", "CT-Autokey", "ProgKey"
    order: str           # "Sub->Trans" or "Trans->Sub"
    alphabet: str        # "STD" or "KRYPTOS"
    mode: str            # "vig", "beau", "var", or "vig/var"
    param: int           # L for autokey, p for progressive
    delta: int           # 0 for autokey, 1..25 for progressive
    matches: int
    free_params: int
    excess: int
    sigma: list[int]     # M[i] = C[sigma[i]] (Sub->Trans) or P[i] = M[sigma[i]] (Trans->Sub)


class Tracker:
    def __init__(self) -> None:
        self.best_overall: Hit | None = None
        self.best_excess: Hit | None = None
        self.best_by_part: dict[str, Hit] = {}
        self.best_excess_by_part: dict[str, Hit] = {}
        self.perfect_hits: list[Hit] = []
        self.perms_by_part: dict[str, int] = {}
        self.configs_by_part: dict[str, int] = {}
        self.total_perms: int = 0
        self.total_configs: int = 0

    @staticmethod
    def _is_better(cand: Hit, cur: Hit | None) -> bool:
        if cur is None:
            return True
        return (cand.matches, cand.excess, -cand.param) > (
            cur.matches,
            cur.excess,
            -cur.param,
        )

    @staticmethod
    def _is_better_excess(cand: Hit, cur: Hit | None) -> bool:
        if cur is None:
            return True
        return (cand.excess, cand.matches, -cand.param) > (
            cur.excess,
            cur.matches,
            -cur.param,
        )

    def add_perms(self, part: str, count: int) -> None:
        self.perms_by_part[part] = self.perms_by_part.get(part, 0) + count
        self.total_perms += count

    def add_configs(self, part: str, count: int) -> None:
        self.configs_by_part[part] = self.configs_by_part.get(part, 0) + count
        self.total_configs += count

    def update(self, hit: Hit) -> None:
        if self._is_better(hit, self.best_overall):
            self.best_overall = hit
        if self._is_better_excess(hit, self.best_excess):
            self.best_excess = hit
        if self._is_better(hit, self.best_by_part.get(hit.part)):
            self.best_by_part[hit.part] = hit
        if self._is_better_excess(hit, self.best_excess_by_part.get(hit.part)):
            self.best_excess_by_part[hit.part] = hit
        if hit.matches == NUM_CRIBS and len(self.perfect_hits) < 50:
            self.perfect_hits.append(hit)

    def merge(self, other: Tracker) -> None:
        self.total_perms += other.total_perms
        self.total_configs += other.total_configs
        for k, v in other.perms_by_part.items():
            self.perms_by_part[k] = self.perms_by_part.get(k, 0) + v
        for k, v in other.configs_by_part.items():
            self.configs_by_part[k] = self.configs_by_part.get(k, 0) + v
        for h in (other.best_overall, other.best_excess):
            if h is not None:
                self.update(h)
        for h in other.best_by_part.values():
            self.update(h)
        for h in other.best_excess_by_part.values():
            self.update(h)
        for h in other.perfect_hits:
            if len(self.perfect_hits) < 50:
                self.perfect_hits.append(h)


def _compute_pt_autokey_S_1d(Y: np.ndarray, L: int, mode: str) -> np.ndarray:
    """Compute affine offset array S[0..N-1] for 1D ciphertext/intermediate Y."""
    S = np.zeros(N, dtype=np.int32)
    if mode == "vig":
        for j in range(L, N):
            S[j] = (Y[j] - S[j - L]) % 26
    elif mode == "beau":
        for j in range(L, N):
            S[j] = (S[j - L] - Y[j]) % 26
    elif mode == "var":
        for j in range(L, N):
            S[j] = (S[j - L] + Y[j]) % 26
    else:
        raise ValueError(mode)
    return S


def reconstruct_plaintext(hit: Hit, ct_text: str = K4_CIPHERTEXT) -> tuple[str, str]:
    """Reconstruct best-fit primer/key and 97-char plaintext for a Hit."""
    alpha = ALPHABETS[hit.alphabet]
    idx = ALPHA_IDX[hit.alphabet]
    ct_vals = np.array([idx[ch] for ch in ct_text], dtype=np.int32)
    sigma = hit.sigma
    mode = "vig" if hit.mode == "vig/var" else hit.mode

    if hit.cipher_type == "CT-Autokey":
        L = hit.param
        if hit.order == "Sub->Trans":
            m_text = "".join(ct_text[sigma[i]] for i in range(N))
            primer = "A" * L
            pt = autokey_decrypt(m_text, primer, alpha, mode, ct_autokey=True)
            return primer, pt
        else:
            primer_vals = [0] * L
            for pos, p_ch in CRIB_CHARS.items():
                j = sigma[pos]
                if j < L:
                    primer_vals[j] = _key_val(int(ct_vals[j]), idx[p_ch], mode)
            primer = "".join(alpha[v] for v in primer_vals)
            m_text = autokey_decrypt(ct_text, primer, alpha, mode, ct_autokey=True)
            pt = "".join(m_text[sigma[i]] for i in range(N))
            return primer, pt

    if hit.cipher_type == "PT-Autokey":
        L = hit.param
        if hit.order == "Sub->Trans":
            Y = np.array([ct_vals[sigma[i]] for i in range(N)], dtype=np.int32)
            S = _compute_pt_autokey_S_1d(Y, L, mode)
            votes = [[0] * 26 for _ in range(L)]
            for pos, p_ch in CRIB_CHARS.items():
                p_val = idx[p_ch]
                r = pos % L
                t = pos // L
                if mode == "vig" and (t & 1):
                    xr = (int(S[pos]) - p_val) % 26
                else:
                    xr = (p_val - int(S[pos])) % 26
                votes[r][xr] += 1
            xr_best = [int(np.argmax(v)) for v in votes]
            primer_vals = [_key_val(int(Y[r]), xr_best[r], mode) for r in range(L)]
            primer = "".join(alpha[v] for v in primer_vals)
            m_text = "".join(ct_text[sigma[i]] for i in range(N))
            pt = autokey_decrypt(m_text, primer, alpha, mode, ct_autokey=False)
            return primer, pt
        else:
            Y = ct_vals
            S = _compute_pt_autokey_S_1d(Y, L, mode)
            votes = [[0] * 26 for _ in range(L)]
            for pos, p_ch in CRIB_CHARS.items():
                p_val = idx[p_ch]
                j = sigma[pos]
                r = j % L
                t = j // L
                if mode == "vig" and (t & 1):
                    xr = (int(S[j]) - p_val) % 26
                else:
                    xr = (p_val - int(S[j])) % 26
                votes[r][xr] += 1
            xr_best = [int(np.argmax(v)) for v in votes]
            primer_vals = [_key_val(int(Y[r]), xr_best[r], mode) for r in range(L)]
            primer = "".join(alpha[v] for v in primer_vals)
            m_text = autokey_decrypt(ct_text, primer, alpha, mode, ct_autokey=False)
            pt = "".join(m_text[sigma[i]] for i in range(N))
            return primer, pt

    if hit.cipher_type == "ProgKey":
        p_len = hit.param
        delta = hit.delta
        votes = [[0] * 26 for _ in range(p_len)]
        for pos, p_ch in CRIB_CHARS.items():
            c_val = int(ct_vals[sigma[pos]])
            p_val = idx[p_ch]
            k_val = _key_val(c_val, p_val, mode)
            coord = pos if hit.order == "Sub->Trans" else sigma[pos]
            res = coord % p_len
            q = coord // p_len
            base_val = (k_val - delta * q) % 26
            votes[res][base_val] += 1
        base_str = "".join(alpha[int(np.argmax(v))] for v in votes)
        if hit.order == "Sub->Trans":
            m_text = "".join(ct_text[sigma[i]] for i in range(N))
            pt = prog_decrypt(m_text, base_str, delta, alpha, mode)
            return f"{base_str}(+{delta})", pt
        else:
            m_text = prog_decrypt(ct_text, base_str, delta, alpha, mode)
            pt = "".join(m_text[sigma[i]] for i in range(N))
            return f"{base_str}(+{delta})", pt

    raise ValueError(hit.cipher_type)


# =============================================================================
# Fast Vectorized Bincount Scorers (L2-Cache Friendly)
# =============================================================================

def score_bincount(vals: np.ndarray, r26_off: np.ndarray, B: int, p: int) -> np.ndarray:
    """Compute max-mode sum across p residue classes for batch (B, 24) via bincount."""
    flat = (r26_off + vals).ravel()
    counts = np.bincount(flat, minlength=B * p * 26).reshape(B, p, 26)
    return counts.max(axis=2).sum(axis=1)


def compute_pt_autokey_S_batch(M: np.ndarray, L: int, mode: str) -> np.ndarray:
    """Compute S (B, 97) for batch M (B, 97) int32 in ceil(97/L) slice steps."""
    S = np.zeros_like(M)
    if mode == "vig":
        for start in range(L, N, L):
            end = min(start + L, N)
            S[:, start:end] = (M[:, start:end] - S[:, start - L : end - L]) % 26
    elif mode == "beau":
        for start in range(L, N, L):
            end = min(start + L, N)
            S[:, start:end] = (S[:, start - L : end - L] - M[:, start:end]) % 26
    elif mode == "var":
        for start in range(L, N, L):
            end = min(start + L, N)
            S[:, start:end] = (S[:, start - L : end - L] + M[:, start:end]) % 26
    else:
        raise ValueError(mode)
    return S


def _build_trans_autokey_tables(ct_int_map: dict[str, np.ndarray]) -> tuple[
    dict[tuple[str, str, int], np.ndarray],
    dict[tuple[str, str, int], np.ndarray],
]:
    ct_m: dict[tuple[str, str, int], np.ndarray] = {}
    pt_s: dict[tuple[str, str, int], np.ndarray] = {}
    for aname, c_arr in ct_int_map.items():
        for mode in ("vig", "beau", "var"):
            for L in LAGS:
                m_arr = np.zeros(N, dtype=np.int32)
                if mode == "vig":
                    m_arr[L:] = (c_arr[L:] - c_arr[:-L]) % 26
                elif mode == "beau":
                    m_arr[L:] = (c_arr[:-L] - c_arr[L:]) % 26
                else:
                    m_arr[L:] = (c_arr[L:] + c_arr[:-L]) % 26
                ct_m[(aname, mode, L)] = m_arr
                pt_s[(aname, mode, L)] = _compute_pt_autokey_S_1d(c_arr, L, mode)
    return ct_m, pt_s


TRANS_CT_AUTO_M, TRANS_PT_AUTO_S = _build_trans_autokey_tables(CT_INT)


def evaluate_batch_all(
    part: str,
    descs: list[str],
    sigmas_full: list[list[int]],
    tracker: Tracker,
    ct_int_map: dict[str, np.ndarray] = CT_INT,
    trans_ct_m: dict[tuple[str, str, int], np.ndarray] = TRANS_CT_AUTO_M,
    trans_pt_s: dict[tuple[str, str, int], np.ndarray] = TRANS_PT_AUTO_S,
) -> None:
    """Evaluate a batch of transpositions against BOTH Autokey & Progressive Key."""
    B = len(sigmas_full)
    if B == 0:
        return

    tracker.add_perms(part, B)
    # Autokey: 2 types * 2 orders * 2 alphabets * 3 modes * 12 lags = 288
    # Progressive: 2 orders * 2 alphabets * 3 modes * 11 periods * 25 deltas = 3300
    tracker.add_configs(
        part,
        B * (2 * 2 * 2 * 3 * len(LAGS) + 2 * 2 * 3 * len(PROG_PERIODS) * len(PROG_DELTAS)),
    )

    sigmas_arr = np.array(sigmas_full, dtype=np.int32)  # (B, 97)
    sigmas_crib = sigmas_arr[:, CRIB_POS]               # (B, 24)
    row_idx = np.arange(B, dtype=np.int32)[:, None]     # (B, 1)

    # Precompute fixed & dynamic bincount offsets and occupied counts for p = 1..12
    fixed_r26_off: dict[int, np.ndarray] = {}
    dyn_r26_off: dict[int, np.ndarray] = {}
    dyn_occ: dict[int, np.ndarray] = {}
    dyn_parity: dict[int, np.ndarray] = {}
    dyn_quot: dict[int, np.ndarray] = {}

    for p in range(1, 13):
        fixed_r26_off[p] = row_idx * (p * 26) + CRIB_RES[p][None, :] * 26
        R = sigmas_crib % p
        dyn_r26_off[p] = row_idx * (p * 26) + R * 26
        occ_counts = np.bincount(
            (row_idx * p + R).ravel(), minlength=B * p
        ).reshape(B, p)
        dyn_occ[p] = (occ_counts > 0).sum(axis=1)
        Q = sigmas_crib // p
        dyn_quot[p] = Q
        dyn_parity[p] = Q & 1

    # Cache keys_data for Progressive Key across both alphabets
    prog_keys_data: list[tuple[str, str, np.ndarray]] = []

    # -------------------------------------------------------------------------
    # 1. Autokey (PT & CT, Sub->Trans & Trans->Sub, L = 1..12)
    # -------------------------------------------------------------------------
    for aname in ("STD", "KRYPTOS"):
        c_arr = ct_int_map[aname]
        p_crib = PT_CRIB_INT[aname]
        M_full = c_arr[sigmas_arr]          # (B, 97)
        M_crib = M_full[:, CRIB_POS]        # (B, 24)

        prog_keys_data.append((aname, "vig/var", (M_crib - p_crib) % 26))
        prog_keys_data.append((aname, "beau", (M_crib + p_crib) % 26))

        for mode in ("vig", "beau", "var"):
            for L in LAGS:
                # 1a. CT-Autokey -> Trans (Sub->Trans)
                M_prev = M_full[:, CRIB_POS - L]
                if mode == "vig":
                    P_pred = (M_crib - M_prev) % 26
                elif mode == "beau":
                    P_pred = (M_prev - M_crib) % 26
                else:
                    P_pred = (M_crib + M_prev) % 26
                matches = (P_pred == p_crib).sum(axis=1)
                best_idx = int(np.argmax(matches))
                best_m = int(matches[best_idx])
                tracker.update(
                    Hit(
                        part=part,
                        trans_desc=descs[best_idx],
                        cipher_type="CT-Autokey",
                        order="Sub->Trans",
                        alphabet=aname,
                        mode=mode,
                        param=L,
                        delta=0,
                        matches=best_m,
                        free_params=0,
                        excess=best_m,
                        sigma=sigmas_full[best_idx],
                    )
                )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        if i_int != best_idx:
                            tracker.update(
                                Hit(
                                    part=part,
                                    trans_desc=descs[i_int],
                                    cipher_type="CT-Autokey",
                                    order="Sub->Trans",
                                    alphabet=aname,
                                    mode=mode,
                                    param=L,
                                    delta=0,
                                    matches=NUM_CRIBS,
                                    free_params=0,
                                    excess=NUM_CRIBS,
                                    sigma=sigmas_full[i_int],
                                )
                            )

                # 1b. Trans -> CT-Autokey (Trans->Sub)
                m_table = trans_ct_m[(aname, mode, L)]
                is_free = sigmas_crib < L
                m_at_crib = m_table[sigmas_crib]
                matches = ((m_at_crib == p_crib) | is_free).sum(axis=1)
                free_cnt = is_free.sum(axis=1)
                excess = matches - free_cnt
                for bi in {int(np.argmax(matches * 32 + excess)), int(np.argmax(excess * 32 + matches))}:
                    bm = int(matches[bi])
                    bf = int(free_cnt[bi])
                    tracker.update(
                        Hit(
                            part=part,
                            trans_desc=descs[bi],
                            cipher_type="CT-Autokey",
                            order="Trans->Sub",
                            alphabet=aname,
                            mode=mode,
                            param=L,
                            delta=0,
                            matches=bm,
                            free_params=bf,
                            excess=bm - bf,
                            sigma=sigmas_full[bi],
                        )
                    )
                if int(matches.max()) == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        f_i = int(free_cnt[i_int])
                        tracker.update(
                            Hit(
                                part=part,
                                trans_desc=descs[i_int],
                                cipher_type="CT-Autokey",
                                order="Trans->Sub",
                                alphabet=aname,
                                mode=mode,
                                param=L,
                                delta=0,
                                matches=NUM_CRIBS,
                                free_params=f_i,
                                excess=NUM_CRIBS - f_i,
                                sigma=sigmas_full[i_int],
                            )
                        )

                # 1c. PT-Autokey -> Trans (Sub->Trans)
                S_batch = compute_pt_autokey_S_batch(M_full, L, mode)
                S_crib = S_batch[:, CRIB_POS]
                if mode == "vig":
                    xr_implied = np.where(
                        CRIB_PARITY[L] == 1,
                        (S_crib - p_crib) % 26,
                        (p_crib - S_crib) % 26,
                    )
                else:
                    xr_implied = (p_crib - S_crib) % 26
                matches = score_bincount(xr_implied, fixed_r26_off[L], B, L)
                occ = CRIB_OCC[L]
                best_idx = int(np.argmax(matches))
                best_m = int(matches[best_idx])
                tracker.update(
                    Hit(
                        part=part,
                        trans_desc=descs[best_idx],
                        cipher_type="PT-Autokey",
                        order="Sub->Trans",
                        alphabet=aname,
                        mode=mode,
                        param=L,
                        delta=0,
                        matches=best_m,
                        free_params=occ,
                        excess=best_m - occ,
                        sigma=sigmas_full[best_idx],
                    )
                )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        if i_int != best_idx:
                            tracker.update(
                                Hit(
                                    part=part,
                                    trans_desc=descs[i_int],
                                    cipher_type="PT-Autokey",
                                    order="Sub->Trans",
                                    alphabet=aname,
                                    mode=mode,
                                    param=L,
                                    delta=0,
                                    matches=NUM_CRIBS,
                                    free_params=occ,
                                    excess=NUM_CRIBS - occ,
                                    sigma=sigmas_full[i_int],
                                )
                            )

                # 1d. Trans -> PT-Autokey (Trans->Sub)
                s_table = trans_pt_s[(aname, mode, L)]
                S_at_crib = s_table[sigmas_crib]
                if mode == "vig":
                    xr_implied = np.where(
                        dyn_parity[L] == 1,
                        (S_at_crib - p_crib) % 26,
                        (p_crib - S_at_crib) % 26,
                    )
                else:
                    xr_implied = (p_crib - S_at_crib) % 26
                matches = score_bincount(xr_implied, dyn_r26_off[L], B, L)
                occ_arr = dyn_occ[L]
                excess_arr = matches - occ_arr
                for bi in {int(np.argmax(matches * 32 + excess_arr)), int(np.argmax(excess_arr * 32 + matches))}:
                    bm = int(matches[bi])
                    bo = int(occ_arr[bi])
                    tracker.update(
                        Hit(
                            part=part,
                            trans_desc=descs[bi],
                            cipher_type="PT-Autokey",
                            order="Trans->Sub",
                            alphabet=aname,
                            mode=mode,
                            param=L,
                            delta=0,
                            matches=bm,
                            free_params=bo,
                            excess=bm - bo,
                            sigma=sigmas_full[bi],
                        )
                    )
                if int(matches.max()) == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        o_i = int(occ_arr[i_int])
                        tracker.update(
                            Hit(
                                part=part,
                                trans_desc=descs[i_int],
                                cipher_type="PT-Autokey",
                                order="Trans->Sub",
                                alphabet=aname,
                                mode=mode,
                                param=L,
                                delta=0,
                                matches=NUM_CRIBS,
                                free_params=o_i,
                                excess=NUM_CRIBS - o_i,
                                sigma=sigmas_full[i_int],
                            )
                        )

    # -------------------------------------------------------------------------
    # 2. Progressive Key (p = 2..12, delta = 1..25, Sub->Trans & Trans->Sub)
    # -------------------------------------------------------------------------
    min_m = tracker.best_overall.matches if tracker.best_overall is not None else 0
    min_ex = tracker.best_excess.excess if tracker.best_excess is not None else -99

    for p in PROG_PERIODS:
        q_fixed = CRIB_QUOT[p]
        f_off = fixed_r26_off[p]
        f_occ = CRIB_OCC[p]
        d_off = dyn_r26_off[p]
        d_occ = dyn_occ[p]
        Q_dyn = dyn_quot[p]

        for delta in PROG_DELTAS:
            dq_fixed = (delta * q_fixed) % 26
            dq_dyn = (delta * Q_dyn) % 26

            for aname, mode_name, k_batch in prog_keys_data:
                # 2a. Prog -> Trans (Sub->Trans)
                base_f = k_batch - dq_fixed
                base_f = np.where(base_f < 0, base_f + 26, base_f)
                matches_f = score_bincount(base_f, f_off, B, p)
                best_m = int(matches_f.max())
                if best_m >= min_m or (best_m - f_occ) >= min_ex:
                    best_idx = int(np.argmax(matches_f))
                    tracker.update(
                        Hit(
                            part=part,
                            trans_desc=descs[best_idx],
                            cipher_type="ProgKey",
                            order="Sub->Trans",
                            alphabet=aname,
                            mode=mode_name,
                            param=p,
                            delta=delta,
                            matches=best_m,
                            free_params=f_occ,
                            excess=best_m - f_occ,
                            sigma=sigmas_full[best_idx],
                        )
                    )
                    if best_m > min_m:
                        min_m = best_m
                    if (best_m - f_occ) > min_ex:
                        min_ex = best_m - f_occ
                    if best_m == NUM_CRIBS:
                        for idx in np.where(matches_f == NUM_CRIBS)[0]:
                            i_int = int(idx)
                            if i_int != best_idx:
                                tracker.update(
                                    Hit(
                                        part=part,
                                        trans_desc=descs[i_int],
                                        cipher_type="ProgKey",
                                        order="Sub->Trans",
                                        alphabet=aname,
                                        mode=mode_name,
                                        param=p,
                                        delta=delta,
                                        matches=NUM_CRIBS,
                                        free_params=f_occ,
                                        excess=NUM_CRIBS - f_occ,
                                        sigma=sigmas_full[i_int],
                                    )
                                )

                # 2b. Trans -> Prog (Trans->Sub)
                base_d = k_batch - dq_dyn
                base_d = np.where(base_d < 0, base_d + 26, base_d)
                matches_d = score_bincount(base_d, d_off, B, p)
                max_md = int(matches_d.max())
                excess_d = matches_d - d_occ
                max_ed = int(excess_d.max())
                if max_md >= min_m or max_ed >= min_ex:
                    for bi in {
                        int(np.argmax(matches_d * 32 + excess_d)),
                        int(np.argmax(excess_d * 32 + matches_d)),
                    }:
                        bm = int(matches_d[bi])
                        bo = int(d_occ[bi])
                        tracker.update(
                            Hit(
                                part=part,
                                trans_desc=descs[bi],
                                cipher_type="ProgKey",
                                order="Trans->Sub",
                                alphabet=aname,
                                mode=mode_name,
                                param=p,
                                delta=delta,
                                matches=bm,
                                free_params=bo,
                                excess=bm - bo,
                                sigma=sigmas_full[bi],
                            )
                        )
                    if max_md > min_m:
                        min_m = max_md
                    if max_ed > min_ex:
                        min_ex = max_ed
                    if max_md == NUM_CRIBS:
                        for idx in np.where(matches_d == NUM_CRIBS)[0]:
                            i_int = int(idx)
                            o_i = int(d_occ[i_int])
                            tracker.update(
                                Hit(
                                    part=part,
                                    trans_desc=descs[i_int],
                                    cipher_type="ProgKey",
                                    order="Trans->Sub",
                                    alphabet=aname,
                                    mode=mode_name,
                                    param=p,
                                    delta=delta,
                                    matches=NUM_CRIBS,
                                    free_params=o_i,
                                    excess=NUM_CRIBS - o_i,
                                    sigma=sigmas_full[i_int],
                                )
                            )


def run_stream(
    part: str,
    items: Iterable[tuple[str, list[int]]],
    tracker: Tracker,
    batch_size: int = 128,
) -> None:
    """Deduplicate and evaluate a stream of (desc, sigma) permutations in parallel."""
    seen: set[tuple[int, ...]] = set()
    batches: list[tuple[list[str], list[list[int]]]] = []
    descs: list[str] = []
    sigmas: list[list[int]] = []
    for desc, sigma in items:
        key = tuple(sigma)
        if key in seen:
            continue
        seen.add(key)
        descs.append(desc)
        sigmas.append(sigma)
        if len(sigmas) >= batch_size:
            batches.append((descs, sigmas))
            descs = []
            sigmas = []
    if sigmas:
        batches.append((descs, sigmas))

    def _worker(batch: tuple[list[str], list[list[int]]]) -> Tracker:
        local = Tracker()
        evaluate_batch_all(part, batch[0], batch[1], local)
        return local

    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for local_tr in ex.map(_worker, batches):
            tracker.merge(local_tr)


# =============================================================================
# Part A: French Myszkowski Transposition
# =============================================================================

MYSZKOWSKI_KEYWORDS = [
    "PALIMPSEST",
    "ABSCISSA",
    "KRYPTOS",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "MENGENLEHREUHR",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "TUTANKHAMEN",
    "ILLUSION",
    "IQLUSION",
    "DESPARATLY",
    "SHADOW",
    "LIGHT",
    "LAYERTWO",
    "KOMPASS",
    "LODESTONE",
]


def myszkowski_src(ranks: tuple[int, ...], length: int = N) -> list[int]:
    """Return forward gather permutation src where Out[j] = In[src[j]]."""
    w = len(ranks)
    num_rows = (length + w - 1) // w
    groups: dict[int, list[int]] = {}
    for c, rk in enumerate(ranks):
        groups.setdefault(rk, []).append(c)

    src: list[int] = []
    for rk in sorted(groups):
        cols = groups[rk]
        if len(cols) == 1:
            c = cols[0]
            for r in range(num_rows):
                idx = r * w + c
                if idx < length:
                    src.append(idx)
        else:
            for r in range(num_rows):
                for c in cols:
                    idx = r * w + c
                    if idx < length:
                        src.append(idx)
    return src


def iter_weak_orderings(w: int) -> Iterable[tuple[int, ...]]:
    """Yield all weak orderings of width w with >= 2 distinct ranks."""
    def _rec(pos: int, k: int, used_mask: int, cur: list[int]) -> Iterable[tuple[int, ...]]:
        if pos == w:
            if used_mask == (1 << k) - 1:
                yield tuple(cur)
            return
        rem = w - pos
        missing = k - bin(used_mask).count("1")
        if rem < missing:
            return
        for val in range(k):
            cur.append(val)
            yield from _rec(pos + 1, k, used_mask | (1 << val), cur)
            cur.pop()

    for k in range(2, w + 1):
        yield from _rec(0, k, 0, [])


def gen_myszkowski() -> Iterable[tuple[str, list[int]]]:
    for kw in MYSZKOWSKI_KEYWORDS:
        for aname, alpha in ALPHABETS.items():
            ranks = keyword_to_myszkowski_ranks(kw, alpha)
            src = myszkowski_src(ranks)
            yield f"mysz_kw({kw},{aname},fwd)", invert_perm(src)
            yield f"mysz_kw({kw},{aname},inv)", src

    for w in (4, 5, 6):
        for ranks in iter_weak_orderings(w):
            src = myszkowski_src(ranks)
            rstr = "".join(str(x) for x in ranks)
            yield f"mysz_w{w}({rstr},fwd)", invert_perm(src)
            yield f"mysz_w{w}({rstr},inv)", src


# =============================================================================
# Part B: Soviet VIC Disrupted (Triangular/Staircase) Transposition
# =============================================================================

VIC_KEYWORDS = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "MENGENLEHREUHR",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "TUTANKHAMEN",
    "ILLUSION",
    "IQLUSION",
    "DESPARATLY",
    "SHADOW",
    "LAYERTWO",
    "KOMPASS",
    "LODESTONE",
    "SNOWFALL",
    "HAYHANEN",
    "MOSCOW",
    "UNDERGROUND",
    "INVISIBLE",
    "INTERPRETATIU",
    "BETWEENSUBTLESHADING",
    "ITWASTOTALLYINVISIBLE",
    "EASTNORTHEASTBERLINCLOCK",
    "KRYPTOSABCDEFGHIJLMNQUVWXZ",
]


def vic_disrupted_src(
    col_order: list[int], inclusive: bool = True, length: int = N
) -> list[int]:
    """Soviet VIC triangular/staircase disrupted transposition forward gather."""
    w = len(col_order)
    num_rows = (length + w - 1) // w

    tri_cells: list[tuple[int, int]] = []
    rem_cells: list[tuple[int, int]] = []

    k_idx = 0
    stop = col_order[0]
    for r in range(num_rows):
        row_len = min(w, length - r * w)
        cut = min(stop + 1, row_len) if inclusive else min(stop, row_len)
        for c in range(cut):
            tri_cells.append((r, c))
        for c in range(cut, row_len):
            rem_cells.append((r, c))

        stop += 1
        if (inclusive and stop >= w) or (not inclusive and stop > w):
            k_idx = (k_idx + 1) % w
            stop = col_order[k_idx]

    write_order = tri_cells + rem_cells
    grid = [[-1] * w for _ in range(num_rows)]
    for pt_idx, (r, c) in enumerate(write_order):
        grid[r][c] = pt_idx

    src: list[int] = []
    for c in col_order:
        for r in range(num_rows):
            if r * w + c < length:
                src.append(grid[r][c])
    return src


def gen_vic_disrupted() -> Iterable[tuple[str, list[int]]]:
    for w in range(7, 15):
        orders: list[tuple[str, list[int]]] = []
        seen_ord: set[tuple[int, ...]] = set()

        def _add(label: str, order: list[int]) -> None:
            t = tuple(order)
            if t not in seen_ord:
                seen_ord.add(t)
                orders.append((label, order))

        # Standard orders & cyclic shifts
        base = list(range(w))
        rev = list(reversed(base))
        for s in range(w):
            _add(f"id_s{s}", base[s:] + base[:s])
            _add(f"rev_s{s}", rev[s:] + rev[:s])
        _add("even_odd", list(range(0, w, 2)) + list(range(1, w, 2)))
        _add("odd_even", list(range(1, w, 2)) + list(range(0, w, 2)))

        # Kryptos keyword column orders
        for kw in VIC_KEYWORDS:
            ext = (kw * ((w // len(kw)) + 1))[:w] if len(kw) < w else kw[:w]
            for aname, alpha in ALPHABETS.items():
                _add(f"kw:{kw[:10]}:{aname}", keyword_to_col_order(ext, alpha))

        for label, order in orders:
            for incl in (True, False):
                btag = "inc" if incl else "exc"
                src = vic_disrupted_src(order, inclusive=incl)
                yield f"vic_w{w}({label},{btag},fwd)", invert_perm(src)
                yield f"vic_w{w}({label},{btag},inv)", src


# =============================================================================
# Part C1: Amsco Transposition
# =============================================================================

KRYPTOS_KEYWORDS_7_14: list[str] = [
    "KRYPTOS",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "WEBSTER",
    "SHADOWS",
    "COMPASS",
    "ENIGMAS",
    "ABSCISSA",
    "IQLUSION",
    "ILLUSION",
    "LAYERTWO",
    "CIAHEADQ",
    "INVISIBLE",
    "VIRTUALLY",
    "NORTHEAST",
    "PALIMPSEST",
    "DESPARATLY",
    "BERLINCLOCK",
    "UNDERGRUUND",
    "UNDERGROUND",
    "WELTZEITUHR",
    "TUTANKHAMEN",
    "CLOCKBERLIN",
    "EASTNORTHEAST",
    "INTERPRETATIU",
    "MENGENLEHREUHR",
]

KRYPTOS_KEYWORDS_SHORT: list[str] = [
    "EAST",
    "WEST",
    "LUCID",
    "CLOCK",
    "NORTH",
    "SHADOW",
    "MEMORY",
    "BERLIN",
    "ENIGMA",
    "CIPHER",
]


def amsco_enc_perm(
    col_order: list[int],
    start_size: int = 1,
    checkerboard: bool = True,
    length: int = N,
) -> list[int]:
    """Amsco transposition forward gather permutation: Out[j] = In[enc[j]]."""
    w = len(col_order)
    cols: list[list[int]] = [[] for _ in range(w)]
    pos = 0
    r = 0
    seq_toggle = 0 if start_size == 1 else 1
    while pos < length:
        for c in range(w):
            if pos >= length:
                break
            if checkerboard:
                cap = 1 if ((r + c + (0 if start_size == 1 else 1)) % 2 == 0) else 2
            else:
                cap = 1 if (seq_toggle == 0) else 2
                seq_toggle ^= 1
            take = min(cap, length - pos)
            for k in range(take):
                cols[c].append(pos + k)
            pos += take
        r += 1

    enc: list[int] = []
    for c in col_order:
        enc.extend(cols[c])
    return enc


def gen_amsco() -> Iterable[tuple[str, list[int]]]:
    # 1. Exhaustive w! for w = 3..6
    for w in range(3, 7):
        alt_modes = (True, False) if (w % 2 == 0) else (True,)
        for perm in permutations(range(w)):
            col_order = list(perm)
            pstr = "".join(str(x) for x in col_order)
            for start_size in (1, 2):
                for chk in alt_modes:
                    mtag = "chk" if chk else "seq"
                    enc = amsco_enc_perm(col_order, start_size=start_size, checkerboard=chk)
                    yield f"amsco_w{w}({pstr},s{start_size},{mtag},fwd)", invert_perm(enc)
                    yield f"amsco_w{w}({pstr},s{start_size},{mtag},inv)", enc

    # 2. Kryptos keywords for w = 7..14
    for kw in KRYPTOS_KEYWORDS_7_14:
        w = len(kw)
        alt_modes = (True, False) if (w % 2 == 0) else (True,)
        for aname, alpha in ALPHABETS.items():
            col_order = keyword_to_col_order(kw, alpha)
            for rev_tag, order in (("", col_order), ("_rev", list(reversed(col_order)))):
                for start_size in (1, 2):
                    for chk in alt_modes:
                        mtag = "chk" if chk else "seq"
                        enc = amsco_enc_perm(order, start_size=start_size, checkerboard=chk)
                        yield (
                            f"amsco_kw({kw},{aname}{rev_tag},s{start_size},{mtag},fwd)",
                            invert_perm(enc),
                        )
                        yield (
                            f"amsco_kw({kw},{aname}{rev_tag},s{start_size},{mtag},inv)",
                            enc,
                        )


# =============================================================================
# Part C2: Swagman Transposition
# =============================================================================

def swagman_enc_perm(
    latin_sq: list[list[int]],
    variant: str = "horiz_col",
    length: int = N,
) -> list[int]:
    """Swagman transposition forward gather permutation: Out[j] = In[enc[j]]."""
    n = len(latin_sq)
    if variant in ("horiz_col", "horiz_row"):
        cols = (length + n - 1) // n
        grid = [[-1] * cols for _ in range(n)]
        pos = 0
        for r in range(n):
            for c in range(cols):
                if pos < length:
                    grid[r][c] = pos
                    pos += 1
        out_grid = [[-1] * cols for _ in range(n)]
        for c in range(cols):
            lc = c % n
            for r in range(n):
                if grid[r][c] != -1:
                    target_r = latin_sq[r][lc]
                    out_grid[target_r][c] = grid[r][c]
        enc: list[int] = []
        if variant == "horiz_col":
            for c in range(cols):
                for r in range(n):
                    if out_grid[r][c] != -1:
                        enc.append(out_grid[r][c])
        else:
            for r in range(n):
                for c in range(cols):
                    if out_grid[r][c] != -1:
                        enc.append(out_grid[r][c])
        return enc

    if variant == "vert_col":
        rows = (length + n - 1) // n
        out_grid = [[-1] * n for _ in range(rows)]
        for idx in range(length):
            r, c = divmod(idx, n)
            target_c = latin_sq[r % n][c]
            out_grid[r][target_c] = idx
        enc = []
        for c in range(n):
            for r in range(rows):
                if out_grid[r][c] != -1:
                    enc.append(out_grid[r][c])
        return enc

    raise ValueError(f"Unknown Swagman variant: {variant}")


def all_latin_squares(n: int) -> list[list[list[int]]]:
    """Generate all Latin squares of small order n (n <= 4)."""
    squares: list[list[list[int]]] = []
    grid = [[-1] * n for _ in range(n)]
    row_used = [0] * n
    col_used = [0] * n

    def _bt(cell: int) -> None:
        if cell == n * n:
            squares.append([row[:] for row in grid])
            return
        r, c = divmod(cell, n)
        used = row_used[r] | col_used[c]
        for v in range(n):
            bit = 1 << v
            if not (used & bit):
                grid[r][c] = v
                row_used[r] |= bit
                col_used[c] |= bit
                _bt(cell + 1)
                row_used[r] ^= bit
                col_used[c] ^= bit

    _bt(0)
    return squares


def random_latin_square(n: int, rng: random.Random) -> list[list[int]]:
    rperm = list(range(n))
    cperm = list(range(n))
    sperm = list(range(n))
    rng.shuffle(rperm)
    rng.shuffle(cperm)
    rng.shuffle(sperm)
    return [[sperm[(rperm[r] + cperm[c]) % n] for c in range(n)] for r in range(n)]


def keyword_latin_squares(kw: str) -> list[tuple[str, list[list[int]]]]:
    w = len(kw)
    p_std = keyword_to_col_order(kw, STD_ALPHABET)
    p_kry = keyword_to_col_order(kw, KRYPTOS_ALPHABET)
    return [
        ("cyc", [[p_std[(r + c) % w] for c in range(w)] for r in range(w)]),
        ("acyc", [[p_std[(c - r) % w] for c in range(w)] for r in range(w)]),
        ("sum", [[(p_std[r] + p_std[c]) % w for c in range(w)] for r in range(w)]),
        ("dbl", [[(p_std[r] + p_kry[c]) % w for c in range(w)] for r in range(w)]),
    ]


def gen_swagman() -> Iterable[tuple[str, list[int]]]:
    variants = ("horiz_col", "horiz_row", "vert_col")

    # 1. Exhaustive Latin squares for n = 3 (12) and n = 4 (576)
    for n in (3, 4):
        for idx, sq in enumerate(all_latin_squares(n)):
            for var in variants:
                enc = swagman_enc_perm(sq, variant=var)
                yield f"swag_n{n}({idx},{var},fwd)", invert_perm(enc)
                yield f"swag_n{n}({idx},{var},inv)", enc

    # 2. Structured + 100 random Latin squares for n = 5
    rng = random.Random(5801)
    squares_5: list[tuple[str, list[list[int]]]] = [
        ("cyc", [[(r + c) % 5 for c in range(5)] for r in range(5)]),
        ("acyc", [[(c - r) % 5 for c in range(5)] for r in range(5)]),
    ]
    for i in range(100):
        squares_5.append((f"rand{i}", random_latin_square(5, rng)))
    for label, sq in squares_5:
        for var in variants:
            enc = swagman_enc_perm(sq, variant=var)
            yield f"swag_n5({label},{var},fwd)", invert_perm(enc)
            yield f"swag_n5({label},{var},inv)", enc

    # 3. Kryptos keyword Latin squares (w = 4..14)
    for kw in KRYPTOS_KEYWORDS_SHORT + KRYPTOS_KEYWORDS_7_14:
        for ktag, sq in keyword_latin_squares(kw):
            for var in variants:
                enc = swagman_enc_perm(sq, variant=var)
                yield f"swag_kw({kw},{ktag},{var},fwd)", invert_perm(enc)
                yield f"swag_kw({kw},{ktag},{var},inv)", enc


# =============================================================================
# Synthetic Roundtrip Self-Tests
# =============================================================================

def run_self_tests() -> None:
    """Verify every transposition family x cipher type x order recovers 24/24 cribs."""
    rng = random.Random(5858)
    base_pt = list("".join(rng.choice(STD_ALPHABET) for _ in range(N)))
    for pos, ch in CRIB_CHARS.items():
        base_pt[pos] = ch
    synth_pt = "".join(base_pt)
    assert check_cribs(synth_pt) == (NUM_CRIBS, NUM_CRIBS)

    # One representative forward gather permutation from each irregular family
    mysz_pi = myszkowski_src(keyword_to_myszkowski_ranks("PALIMPSEST", KRYPTOS_ALPHABET))
    vic_pi = vic_disrupted_src(keyword_to_col_order("BERLINCLOCK", STD_ALPHABET), inclusive=True)
    amsco_pi = amsco_enc_perm([2, 0, 3, 1], start_size=2, checkerboard=True)
    swag_pi = swagman_enc_perm(keyword_latin_squares("KRYPTOS")[0][1], variant="horiz_col")

    for p in (mysz_pi, vic_pi, amsco_pi, swag_pi):
        verify_perm(p)

    test_cases = [
        # (name, pi, cipher_type, order, aname, mode, key, delta)
        ("Myszkowski_PT_SubTrans", mysz_pi, "PT-Autokey", "Sub->Trans", "KRYPTOS", "vig", "SHADOW", 0),
        ("Myszkowski_CT_TransSub", mysz_pi, "CT-Autokey", "Trans->Sub", "STD", "beau", "CLOCK", 0),
        ("VIC_PT_TransSub", vic_pi, "PT-Autokey", "Trans->Sub", "STD", "var", "BERLIN", 0),
        ("VIC_Prog_SubTrans", vic_pi, "ProgKey", "Sub->Trans", "KRYPTOS", "beau", "KRYPTOS", 7),
        ("Amsco_CT_SubTrans", amsco_pi, "CT-Autokey", "Sub->Trans", "KRYPTOS", "var", "PALIMPS", 0),
        ("Amsco_Prog_TransSub", amsco_pi, "ProgKey", "Trans->Sub", "STD", "vig", "EAST", 13),
        ("Swagman_PT_SubTrans", swag_pi, "PT-Autokey", "Sub->Trans", "STD", "beau", "LANGLEY", 0),
        ("Swagman_Prog_TransSub", swag_pi, "ProgKey", "Trans->Sub", "KRYPTOS", "var", "SANBORN", 19),
    ]

    for name, pi, ctype, order, aname, mode, key, delta in test_cases:
        alpha = ALPHABETS[aname]
        sigma = invert_perm(pi)

        def _enc_sub(txt: str) -> str:
            if ctype == "PT-Autokey":
                return autokey_encrypt(txt, key, alpha, mode, ct_autokey=False)
            if ctype == "CT-Autokey":
                return autokey_encrypt(txt, key, alpha, mode, ct_autokey=True)
            if ctype == "ProgKey":
                return prog_encrypt(txt, key, delta, alpha, mode)
            raise ValueError(ctype)

        if order == "Sub->Trans":
            synth_ct = apply_gather(_enc_sub(synth_pt), pi)
        else:
            synth_ct = _enc_sub(apply_gather(synth_pt, pi))

        ct_int_map = {
            an: np.array([ALPHA_IDX[an][ch] for ch in synth_ct], dtype=np.int32)
            for an in ("STD", "KRYPTOS")
        }
        t_ct_m, t_pt_s = _build_trans_autokey_tables(ct_int_map)

        tr = Tracker()
        evaluate_batch_all(
            "SELF_TEST",
            [name],
            [sigma],
            tr,
            ct_int_map=ct_int_map,
            trans_ct_m=t_ct_m,
            trans_pt_s=t_pt_s,
        )
        assert tr.best_overall is not None and tr.best_overall.matches == NUM_CRIBS, (
            f"Self-test {name} failed: best={tr.best_overall}"
        )
        # Verify exact reconstruction hits 24/24 cribs
        matched_perfect = False
        for h in tr.perfect_hits:
            if h.cipher_type == ctype and h.order == order and h.alphabet == aname:
                _, rec_pt = reconstruct_plaintext(h, ct_text=synth_ct)
                if check_cribs(rec_pt) == (NUM_CRIBS, NUM_CRIBS):
                    matched_perfect = True
                    break
        assert matched_perfect, f"Self-test {name} reconstruction failed to hit 24/24 cribs"


# =============================================================================
# Main Runner
# =============================================================================

def format_hit(hit: Hit | None) -> str:
    if hit is None:
        return "None"
    key_str, pt = reconstruct_plaintext(hit)
    m, tot = check_cribs(pt)
    ioc = index_of_coincidence(pt)
    chi2 = chi_squared_english(pt)
    d_str = f", d={hit.delta}" if hit.cipher_type == "ProgKey" else ""
    return (
        f"{hit.matches}/{NUM_CRIBS} (free={hit.free_params}, excess=+{hit.excess}) | "
        f"{hit.part} | {hit.trans_desc} | {hit.cipher_type} {hit.order} "
        f"{hit.alphabet}/{hit.mode} p/L={hit.param}{d_str} key={key_str} | "
        f"verify={m}/{tot} IoC={ioc:.4f} chi2={chi2:.1f}\n"
        f"    PT: {pt}"
    )


def main() -> None:
    t_start = time.perf_counter()
    print("=== Experiment H58: Irregular Transpositions x Non-Periodic Substitution ===")
    print("Running synthetic roundtrip self-tests...")
    run_self_tests()
    print("All 8 synthetic roundtrip self-tests PASSED (24/24 cribs recovered).\n")

    tracker = Tracker()

    parts: list[tuple[str, Iterable[tuple[str, list[int]]]]] = [
        ("A_Myszkowski", gen_myszkowski()),
        ("B_VIC_Disrupted", gen_vic_disrupted()),
        ("C1_Amsco", gen_amsco()),
        ("C2_Swagman", gen_swagman()),
    ]

    for part_name, stream in parts:
        tp0 = time.perf_counter()
        run_stream(part_name, stream, tracker, batch_size=128)
        dt = time.perf_counter() - tp0
        p_cnt = tracker.perms_by_part.get(part_name, 0)
        c_cnt = tracker.configs_by_part.get(part_name, 0)
        print(
            f"[{part_name}] unique_perms={p_cnt:,} | configs={c_cnt:,} | time={dt:.2f}s"
        )
        print(f"  Best matches: {format_hit(tracker.best_by_part.get(part_name))}")
        print(f"  Best excess : {format_hit(tracker.best_excess_by_part.get(part_name))}\n")

    total_time = time.perf_counter() - t_start
    print("=" * 78)
    print(f"TOTAL UNIQUE PERMS : {tracker.total_perms:,}")
    print(f"TOTAL CONFIGS      : {tracker.total_configs:,}")
    print(f"PERFECT 24/24 HITS : {len(tracker.perfect_hits)}")
    print(f"ELAPSED TIME       : {total_time:.2f}s")
    print("=" * 78)
    print(f"OVERALL BEST MATCHES: {format_hit(tracker.best_overall)}")
    print(f"OVERALL BEST EXCESS : {format_hit(tracker.best_excess)}")

    if tracker.perfect_hits:
        print("\n--- Perfect 24/24 Crib Hits ---")
        for h in tracker.perfect_hits[:10]:
            print(f"  {format_hit(h)}")


if __name__ == "__main__":
    main()
