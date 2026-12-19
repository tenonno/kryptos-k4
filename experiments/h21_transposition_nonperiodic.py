"""Experiment H21: Two-Stage Non-Periodic Hybrid (Transposition x Autokey / Progressive Key).

Closes the major blind spot left by H03/H11/H17 (which only paired transposition
with *periodic* substitution) by exhaustively testing:

  Part A: Columnar Transposition (w=2..7 all 5,912 permutations fwd+inv, plus
          Kryptos keywords w=8..14 fwd+inv) x Plaintext/Ciphertext Autokey
          (L=1..12, STD/KRYPTOS x Vigenere/Beaufort/Variant Beaufort, both orders:
          Autokey->Trans and Trans->Autokey).
  Part B: Columnar Transposition (w=2..7 + Kryptos keywords) x Progressive Key
          (K[i] = (base[i % p] + delta * (i // p)) mod 26, p=2..12, delta=1..25,
          STD/KRYPTOS x Vig/Beau/Var, both orders: Prog->Trans and Trans->Prog).
  Part C: K3-Style Matrix Rotations (98=7x14/14x7, 99=9x11/11x9, 100=10x10; all
          16 standard matrix routes, pad-end/pad-start, fwd/inv, plus K3-style
          double 90-degree rotations) x Autokey (L=1..12) & Progressive Key
          (p=2..12, delta=1..25).

All mathematical solvers are verified with roundtrip assertions on synthetic
97-character plaintexts containing the K4 cribs before scanning K4.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import random
import sys
import time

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
    monogram_log_likelihood,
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
    CT_INT[_aname] = np.array([_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    PT_CRIB_INT[_aname] = np.array(
        [_idx[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16
    )

LAGS = tuple(range(1, 13))
PROG_PERIODS = tuple(range(2, 13))
PROG_DELTAS = tuple(range(1, 26))

# Precompute residue groupings for fixed crib positions (Sub/Autokey/Prog -> Trans)
FIXED_GROUPS: dict[int, list[np.ndarray]] = {}
for _p in range(1, 13):
    _groups: list[np.ndarray] = []
    for _r in range(_p):
        _idxs = np.where((CRIB_POS % _p) == _r)[0]
        if len(_idxs) > 0:
            _groups.append(_idxs)
    FIXED_GROUPS[_p] = _groups

# Precompute quotient arrays CRIB_POS // p for p = 1..12
CRIB_QUOT: dict[int, np.ndarray] = {
    p: (CRIB_POS // p).astype(np.int16) for p in range(1, 13)
}
CRIB_PARITY: dict[int, np.ndarray] = {
    p: ((CRIB_POS // p) & 1).astype(np.int16) for p in range(1, 13)
}


# =============================================================================
# Core Cipher & Transposition Primitives (for roundtrip tests & reconstruction)
# =============================================================================

def invert_perm(perm: list[int]) -> list[int]:
    """Return inverse permutation inv such that inv[perm[j]] = j."""
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def apply_gather(text: str, pi: list[int]) -> str:
    """Apply gather permutation: Out[j] = In[pi[j]]."""
    return "".join(text[i] for i in pi)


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
# Hit Tracking & Full Plaintext Reconstruction
# =============================================================================

@dataclass
class Hit:
    part: str            # "A_Col_Autokey", "B_Col_Prog", "C_Matrix_Autokey", "C_Matrix_Prog"
    trans_desc: str
    cipher_type: str     # "PT-Autokey", "CT-Autokey", "ProgKey"
    order: str           # "Sub->Trans" or "Trans->Sub"
    alphabet: str        # "STD" or "KRYPTOS"
    mode: str            # "vig", "beau", "var", or "vig/var"
    param: int           # L for autokey, p for progressive
    delta: int           # 0 for autokey, 1..25 for progressive
    matches: int
    free_params: int     # occupied residues or free crib count
    excess: int          # matches - free_params
    sigma: list[int]     # 97-char mapping: M[i] = C[sigma[i]] (Sub->Trans) or P[i] = M[sigma[i]] (Trans->Sub)


class Tracker:
    def __init__(self) -> None:
        self.best_overall: Hit | None = None
        self.best_by_part: dict[str, Hit] = {}
        self.perfect_hits: list[Hit] = []
        self.configs_by_part: dict[str, int] = {}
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

    def add_configs(self, part: str, count: int) -> None:
        self.configs_by_part[part] = self.configs_by_part.get(part, 0) + count
        self.total_configs += count

    def update(self, hit: Hit) -> None:
        if self._is_better(hit, self.best_overall):
            self.best_overall = hit
        if self._is_better(hit, self.best_by_part.get(hit.part)):
            self.best_by_part[hit.part] = hit
        if hit.matches == NUM_CRIBS and len(self.perfect_hits) < 50:
            self.perfect_hits.append(hit)


def _compute_pt_autokey_S_1d(Y: np.ndarray, L: int, mode: str) -> np.ndarray:
    """Compute affine offset array S[0..N-1] for 1D ciphertext/intermediate Y."""
    S = np.zeros(N, dtype=np.int16)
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
    ct_vals = np.array([idx[ch] for ch in ct_text], dtype=np.int16)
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
            # Trans->Sub: choose primer[j] for j < L if a crib lands at j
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
            Y = np.array([ct_vals[sigma[i]] for i in range(N)], dtype=np.int16)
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
# Vectorized Scorers
# =============================================================================

def score_fixed_groups(vals_batch: np.ndarray, period: int) -> tuple[np.ndarray, int]:
    """Max mode sum across FIXED_GROUPS[period] for vals_batch (B, 24) int16 in 0..25."""
    groups = FIXED_GROUPS[period]
    B = vals_batch.shape[0]
    total = np.zeros(B, dtype=np.int16)
    for g in groups:
        k = len(g)
        if k == 1:
            total += 1
        elif k == 2:
            total += 1 + (vals_batch[:, g[0]] == vals_batch[:, g[1]])
        else:
            sub = vals_batch[:, g]  # (B, k)
            eq_counts = (sub[:, :, None] == sub[:, None, :]).sum(axis=2, dtype=np.int8)
            total += eq_counts.max(axis=1)
    return total, len(groups)


def score_dynamic_groups(
    vals_batch: np.ndarray,
    R: np.ndarray,
    masks: list[np.ndarray],
    occupied: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Max mode sum across dynamic residue classes R (B, 24) using precomputed masks."""
    B = vals_batch.shape[0]
    codes = R * 26 + vals_batch  # (B, 24) int16
    cc = (codes[:, :, None] == codes[:, None, :]).sum(axis=2, dtype=np.int8)
    total = np.zeros(B, dtype=np.int16)
    for mask in masks:
        total += np.where(mask, cc, 0).max(axis=1)
    return total, occupied


def compute_pt_autokey_S_batch(M: np.ndarray, L: int, mode: str) -> np.ndarray:
    """Compute S (B, 97) for batch M (B, 97) int16 in ceil(97/L) slice steps."""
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


# Precompute 1D tables for Trans -> Autokey (independent of transposition!)
TRANS_CT_AUTO_M: dict[tuple[str, str, int], np.ndarray] = {}
TRANS_PT_AUTO_S: dict[tuple[str, str, int], np.ndarray] = {}

def _build_trans_autokey_tables(ct_int_map: dict[str, np.ndarray]) -> tuple[
    dict[tuple[str, str, int], np.ndarray],
    dict[tuple[str, str, int], np.ndarray],
]:
    ct_m: dict[tuple[str, str, int], np.ndarray] = {}
    pt_s: dict[tuple[str, str, int], np.ndarray] = {}
    for aname, c_arr in ct_int_map.items():
        for mode in ("vig", "beau", "var"):
            for L in LAGS:
                # CT-Autokey: M[j] for j >= L
                m_arr = np.zeros(N, dtype=np.int16)
                if mode == "vig":
                    m_arr[L:] = (c_arr[L:] - c_arr[:-L]) % 26
                elif mode == "beau":
                    m_arr[L:] = (c_arr[:-L] - c_arr[L:]) % 26
                else:
                    m_arr[L:] = (c_arr[L:] + c_arr[:-L]) % 26
                ct_m[(aname, mode, L)] = m_arr

                # PT-Autokey: S[j]
                pt_s[(aname, mode, L)] = _compute_pt_autokey_S_1d(c_arr, L, mode)
    return ct_m, pt_s


TRANS_CT_AUTO_M, TRANS_PT_AUTO_S = _build_trans_autokey_tables(CT_INT)


def evaluate_autokey_batch(
    part: str,
    descs: list[str],
    sigmas_full: list[list[int]],
    tracker: Tracker,
    ct_int_map: dict[str, np.ndarray] = CT_INT,
    trans_ct_m: dict[tuple[str, str, int], np.ndarray] = TRANS_CT_AUTO_M,
    trans_pt_s: dict[tuple[str, str, int], np.ndarray] = TRANS_PT_AUTO_S,
) -> None:
    """Evaluate a batch of transpositions against PT/CT Autokey in both orders."""
    B = len(sigmas_full)
    if B == 0:
        return
    # 2 types (PT/CT) * 2 orders * 2 alphabets * 3 modes * 12 lags
    tracker.add_configs(part, B * 2 * 2 * 2 * 3 * len(LAGS))

    sigmas_arr = np.array(sigmas_full, dtype=np.int32)  # (B, 97)
    sigmas_crib = sigmas_arr[:, CRIB_POS]               # (B, 24)

    # Precompute dynamic residue masks for Trans -> PT-Autokey across L=1..12
    dyn_R: dict[int, np.ndarray] = {}
    dyn_masks: dict[int, list[np.ndarray]] = {}
    dyn_occ: dict[int, np.ndarray] = {}
    dyn_parity: dict[int, np.ndarray] = {}
    for L in LAGS:
        R = (sigmas_crib % L).astype(np.int16)
        masks = [R == r for r in range(L)]
        occ = np.zeros(B, dtype=np.int16)
        for m in masks:
            occ += m.any(axis=1)
        dyn_R[L] = R
        dyn_masks[L] = masks
        dyn_occ[L] = occ
        dyn_parity[L] = ((sigmas_crib // L) & 1).astype(np.int16)

    for aname in ("STD", "KRYPTOS"):
        c_arr = ct_int_map[aname]
        p_crib = PT_CRIB_INT[aname]         # (24,)
        M_full = c_arr[sigmas_arr]          # (B, 97)
        M_crib = M_full[:, CRIB_POS]        # (B, 24)

        for mode in ("vig", "beau", "var"):
            for L in LAGS:
                # -------------------------------------------------------------
                # 1. CT-Autokey -> Transposition (Order: Sub->Trans)
                # -------------------------------------------------------------
                M_prev = M_full[:, CRIB_POS - L]  # (B, 24)
                if mode == "vig":
                    P_pred = (M_crib - M_prev) % 26
                elif mode == "beau":
                    P_pred = (M_prev - M_crib) % 26
                else:
                    P_pred = (M_crib + M_prev) % 26
                matches = (P_pred == p_crib).sum(axis=1, dtype=np.int16)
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

                # -------------------------------------------------------------
                # 2. Transposition -> CT-Autokey (Order: Trans->Sub)
                # -------------------------------------------------------------
                m_table = trans_ct_m[(aname, mode, L)]
                is_free = sigmas_crib < L
                m_at_crib = m_table[sigmas_crib]
                matches = ((m_at_crib == p_crib) | is_free).sum(axis=1, dtype=np.int16)
                free_cnt = is_free.sum(axis=1, dtype=np.int16)
                excess = matches - free_cnt
                best_idx = int(np.argmax(matches * 32 + excess))
                best_m = int(matches[best_idx])
                best_free = int(free_cnt[best_idx])
                tracker.update(
                    Hit(
                        part=part,
                        trans_desc=descs[best_idx],
                        cipher_type="CT-Autokey",
                        order="Trans->Sub",
                        alphabet=aname,
                        mode=mode,
                        param=L,
                        delta=0,
                        matches=best_m,
                        free_params=best_free,
                        excess=best_m - best_free,
                        sigma=sigmas_full[best_idx],
                    )
                )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        if i_int != best_idx:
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

                # -------------------------------------------------------------
                # 3. PT-Autokey -> Transposition (Order: Sub->Trans)
                # -------------------------------------------------------------
                S_batch = compute_pt_autokey_S_batch(M_full, L, mode)
                S_crib = S_batch[:, CRIB_POS]  # (B, 24)
                if mode == "vig":
                    par = CRIB_PARITY[L]
                    xr_implied = np.where(
                        par == 1,
                        (S_crib - p_crib) % 26,
                        (p_crib - S_crib) % 26,
                    )
                else:
                    xr_implied = (p_crib - S_crib) % 26
                matches, occ = score_fixed_groups(xr_implied, L)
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

                # -------------------------------------------------------------
                # 4. Transposition -> PT-Autokey (Order: Trans->Sub)
                # -------------------------------------------------------------
                s_table = trans_pt_s[(aname, mode, L)]
                S_at_crib = s_table[sigmas_crib]  # (B, 24)
                if mode == "vig":
                    xr_implied = np.where(
                        dyn_parity[L] == 1,
                        (S_at_crib - p_crib) % 26,
                        (p_crib - S_at_crib) % 26,
                    )
                else:
                    xr_implied = (p_crib - S_at_crib) % 26
                matches, occ_arr = score_dynamic_groups(
                    xr_implied, dyn_R[L], dyn_masks[L], dyn_occ[L]
                )
                excess_arr = matches - occ_arr
                best_idx = int(np.argmax(matches * 32 + excess_arr))
                best_m = int(matches[best_idx])
                best_occ = int(occ_arr[best_idx])
                tracker.update(
                    Hit(
                        part=part,
                        trans_desc=descs[best_idx],
                        cipher_type="PT-Autokey",
                        order="Trans->Sub",
                        alphabet=aname,
                        mode=mode,
                        param=L,
                        delta=0,
                        matches=best_m,
                        free_params=best_occ,
                        excess=best_m - best_occ,
                        sigma=sigmas_full[best_idx],
                    )
                )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        if i_int != best_idx:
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


def evaluate_progressive_batch(
    part: str,
    descs: list[str],
    sigmas_full: list[list[int]],
    tracker: Tracker,
    ct_int_map: dict[str, np.ndarray] = CT_INT,
) -> None:
    """Evaluate a batch of transpositions against Progressive Key in both orders.

    Note: Variant Beaufort with (base, delta) is algebraically identical to
    Vigenere with (-base mod 26, -delta mod 26). Since delta sweeps 1..25 and
    base is optimized over all 0..25, testing 'vig/var' + 'beau' exhaustively
    covers all 3 modes (Vig/Beau/Var).
    """
    B = len(sigmas_full)
    if B == 0:
        return
    # 2 orders * 2 alphabets * 3 modes (vig/var/beau) * 11 periods * 25 deltas
    tracker.add_configs(
        part, B * 2 * 2 * 3 * len(PROG_PERIODS) * len(PROG_DELTAS)
    )

    sigmas_arr = np.array(sigmas_full, dtype=np.int32)
    sigmas_crib = sigmas_arr[:, CRIB_POS]  # (B, 24)

    # Precompute K_vig and K_beau for both alphabets
    keys_data: list[tuple[str, str, np.ndarray]] = []
    for aname in ("STD", "KRYPTOS"):
        c_mapped = ct_int_map[aname][sigmas_crib]  # (B, 24)
        p_crib = PT_CRIB_INT[aname]                # (24,)
        keys_data.append((aname, "vig/var", (c_mapped - p_crib) % 26))
        keys_data.append((aname, "beau", (c_mapped + p_crib) % 26))

    for p in PROG_PERIODS:
        # --- Order 1: Prog -> Trans (fixed crib positions) ---
        q_fixed = CRIB_QUOT[p]  # (24,)
        for aname, mode_name, k_batch in keys_data:
            for delta in PROG_DELTAS:
                base_implied = (k_batch - (delta * q_fixed)) % 26
                matches, occ = score_fixed_groups(base_implied, p)
                best_idx = int(np.argmax(matches))
                best_m = int(matches[best_idx])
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
                                    cipher_type="ProgKey",
                                    order="Sub->Trans",
                                    alphabet=aname,
                                    mode=mode_name,
                                    param=p,
                                    delta=delta,
                                    matches=NUM_CRIBS,
                                    free_params=occ,
                                    excess=NUM_CRIBS - occ,
                                    sigma=sigmas_full[i_int],
                                )
                            )

        # --- Order 2: Trans -> Prog (dynamic crib positions) ---
        R = (sigmas_crib % p).astype(np.int16)
        Q = (sigmas_crib // p).astype(np.int16)
        masks = [R == r for r in range(p)]
        occ_arr = np.zeros(B, dtype=np.int16)
        for m in masks:
            occ_arr += m.any(axis=1)

        for aname, mode_name, k_batch in keys_data:
            for delta in PROG_DELTAS:
                base_implied = (k_batch - (delta * Q)) % 26
                matches, _ = score_dynamic_groups(base_implied, R, masks, occ_arr)
                excess_arr = matches - occ_arr
                best_idx = int(np.argmax(matches * 32 + excess_arr))
                best_m = int(matches[best_idx])
                best_occ = int(occ_arr[best_idx])
                tracker.update(
                    Hit(
                        part=part,
                        trans_desc=descs[best_idx],
                        cipher_type="ProgKey",
                        order="Trans->Sub",
                        alphabet=aname,
                        mode=mode_name,
                        param=p,
                        delta=delta,
                        matches=best_m,
                        free_params=best_occ,
                        excess=best_m - best_occ,
                        sigma=sigmas_full[best_idx],
                    )
                )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        if i_int != best_idx:
                            o_i = int(occ_arr[i_int])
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


# =============================================================================
# Transposition Generators
# =============================================================================

KRYPTOS_KEYWORDS_8_14: list[str] = [
    # Length 8
    "ABSCISSA", "ILLUSION", "IQLUSION", "MAGNETIC", "VIRGINIA",
    "TREASURE", "POLYBIUS", "VIGENERE", "BEAUFORT", "QUESTION",
    "CHAMBERS", "LOCATION", "DESPERAT", "SHADOWED",
    # Length 9
    "NORTHEAST", "INVISIBLE", "ANTIPODES", "SCULPTURE", "COMPASSES",
    "LABYRINTH", "CLOCKWORK", "LODESTONE", "WORLDTIME",
    # Length 10
    "PALIMPSEST", "DESPARATLY", "PASSAGEWAY", "CIPHERTEXT",
    "ALEXANDRIA", "LONGITUDES", "BERLINWALL", "KRYPTOSKRY",
    # Length 11
    "BERLINCLOCK", "LUCIDMEMORY", "UNDERGROUND", "WELTZEITUHR",
    "TUTANKHAMUN", "COORDINATES", "INFORMATION",
    # Length 12
    "INTERPRETATU", "SHADOWFORCES", "HOWARDCARTER", "HIEROGLYPHIC",
    "SLOWLYDESPAR",
    # Length 13
    "EASTNORTHEAST", "VALLEYOFKINGS", "MAGNETICFIELD",
    # Length 14
    "ALEXANDERPLATZ", "KRYPTOSKRYPTOS", "BETWEENSHADOWS", "INVISIBLEFORCE",
]


def columnar_pi(width: int, col_order: tuple[int, ...], length: int = N) -> list[int]:
    """Standard incomplete columnar gather permutation: Out[j] = In[pi[j]]."""
    q, r = divmod(length, width)
    pi: list[int] = []
    for col in col_order:
        col_len = q + (1 if col < r else 0)
        for row in range(col_len):
            pi.append(row * width + col)
    return pi


def keyword_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> tuple[int, ...]:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return tuple(sorted(range(len(keyword)), key=lambda i: (idx[keyword[i]], i)))


def build_columnar_transpositions() -> tuple[list[str], list[list[int]]]:
    """Build all w=2..7 columnar permutations (fwd+inv) + Kryptos keywords w=8..14."""
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(desc: str, sigma: list[int]) -> None:
        t = tuple(sigma)
        if t not in seen:
            seen.add(t)
            descs.append(desc)
            sigmas.append(sigma)

    for w in range(2, 8):
        for perm in permutations(range(w)):
            pi = columnar_pi(w, perm)
            add(f"col_w{w}_fwd_{perm}", invert_perm(pi))
            add(f"col_w{w}_inv_{perm}", pi)

    for kw in KRYPTOS_KEYWORDS_8_14:
        for aname, alpha in ALPHABETS.items():
            order = keyword_col_order(kw, alpha)
            pi = columnar_pi(len(kw), order)
            add(f"kw_{kw}_{aname}_fwd", invert_perm(pi))
            add(f"kw_{kw}_{aname}_inv", pi)

    return descs, sigmas


def _spiral_coords(h: int, w: int, clockwise: bool = True) -> list[tuple[int, int]]:
    top, bottom, left, right = 0, h - 1, 0, w - 1
    coords: list[tuple[int, int]] = []
    if clockwise:
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                coords.append((top, c))
            top += 1
            for r in range(top, bottom + 1):
                coords.append((r, right))
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((bottom, c))
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, left))
                left += 1
    else:
        while top <= bottom and left <= right:
            for r in range(top, bottom + 1):
                coords.append((r, left))
            left += 1
            for c in range(left, right + 1):
                coords.append((bottom, c))
            bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    coords.append((r, right))
                right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    coords.append((top, c))
                top += 1
    return coords


def grid_routes(h: int, w: int) -> dict[str, list[tuple[int, int]]]:
    """Generate the 16 standard matrix routes/rotations for an h x w grid."""
    routes: dict[str, list[tuple[int, int]]] = {}
    routes["rot90_cw"] = [(r, c) for c in range(w) for r in range(h - 1, -1, -1)]
    routes["rot90_ccw"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h)]
    routes["rot180"] = [(r, c) for r in range(h - 1, -1, -1) for c in range(w - 1, -1, -1)]
    routes["col_tb_lr"] = [(r, c) for c in range(w) for r in range(h)]
    routes["col_bt_rl"] = [(r, c) for c in range(w - 1, -1, -1) for r in range(h - 1, -1, -1)]
    routes["snake_row_lr"] = [
        (r, c) for r in range(h) for c in (range(w) if r % 2 == 0 else range(w - 1, -1, -1))
    ]
    routes["snake_row_rl"] = [
        (r, c) for r in range(h) for c in (range(w - 1, -1, -1) if r % 2 == 0 else range(w))
    ]
    routes["snake_col_tb"] = [
        (r, c) for c in range(w) for r in (range(h) if c % 2 == 0 else range(h - 1, -1, -1))
    ]
    routes["snake_col_bt"] = [
        (r, c) for c in range(w) for r in (range(h - 1, -1, -1) if c % 2 == 0 else range(h))
    ]
    sp_cw = _spiral_coords(h, w, clockwise=True)
    sp_ccw = _spiral_coords(h, w, clockwise=False)
    routes["spiral_cw_in"] = sp_cw
    routes["spiral_ccw_in"] = sp_ccw
    routes["spiral_cw_out"] = list(reversed(sp_cw))
    routes["spiral_ccw_out"] = list(reversed(sp_ccw))
    diag1: list[tuple[int, int]] = []
    diag_zz: list[tuple[int, int]] = []
    for s in range(h + w - 1):
        d = [(r, s - r) for r in range(max(0, s - w + 1), min(h, s + 1))]
        diag1.extend(d)
        diag_zz.extend(d if s % 2 == 0 else reversed(d))
    routes["diag_tl_br"] = diag1
    routes["diag_zigzag"] = diag_zz
    diag2: list[tuple[int, int]] = []
    for diff in range(-(w - 1), h):
        for r in range(h):
            c = r - diff
            if 0 <= c < w:
                diag2.append((r, c))
    routes["diag_anti"] = diag2
    assert len(routes) == 16
    return routes


def route_pi(
    h: int,
    w: int,
    coords: list[tuple[int, int]],
    pad_pos: str = "end",
    length: int = N,
) -> list[int]:
    total = h * w
    pad = total - length
    cells = (
        list(range(length)) + [-1] * pad
        if pad_pos == "end"
        else [-1] * pad + list(range(length))
    )
    return [cells[r * w + c] for r, c in coords if cells[r * w + c] != -1]


def build_matrix_transpositions() -> tuple[list[str], list[list[int]]]:
    """Build all 16 routes for 98 (7x14, 14x7), 99 (9x11, 11x9), 100 (10x10)
    with pad-end/pad-start, fwd/inv, plus K3-style double 90-degree rotations."""
    shapes = [(7, 14), (14, 7), (9, 11), (11, 9), (10, 10)]
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(desc: str, pi: list[int]) -> None:
        inv = invert_perm(pi)
        for suffix, s in (("fwd", inv), ("inv", pi)):
            t = tuple(s)
            if t not in seen:
                seen.add(t)
                descs.append(f"{desc}_{suffix}")
                sigmas.append(s)

    for h, w in shapes:
        routes = grid_routes(h, w)
        for pad_pos in ("end", "start"):
            for rname, coords in routes.items():
                pi = route_pi(h, w, coords, pad_pos=pad_pos)
                add(f"grid_{h}x{w}_{pad_pos}_{rname}", pi)

    # K3-style double 90-degree rotations (paired grids of same size)
    paired = [
        ((7, 14), (14, 7)),
        ((9, 11), (11, 9)),
        ((10, 10), (10, 10)),
    ]
    for (h1, w1), (h2, w2) in paired:
        r1 = grid_routes(h1, w1)
        r2 = grid_routes(h2, w2)
        for pad_pos in ("end", "start"):
            for d1 in ("rot90_cw", "rot90_ccw"):
                pi1 = route_pi(h1, w1, r1[d1], pad_pos=pad_pos)
                for d2 in ("rot90_cw", "rot90_ccw"):
                    pi2 = route_pi(h2, w2, r2[d2], pad_pos=pad_pos)
                    comp = [pi1[j] for j in pi2]
                    add(f"k3dbl_{h1}x{w1}_{d1}__{h2}x{w2}_{d2}_{pad_pos}", comp)

    return descs, sigmas


# =============================================================================
# Synthetic Roundtrip Verification
# =============================================================================

def verify_roundtrips() -> None:
    """Verify all solvers and reconstructors on synthetic 97-char K4-crib plaintexts."""
    rng = random.Random(42)
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N)]
    for pos, ch in CRIB_CHARS.items():
        pt_chars[pos] = ch
    synth_pt = "".join(pt_chars)
    assert check_cribs(synth_pt) == (24, 24)

    pi = columnar_pi(7, (3, 0, 5, 1, 6, 2, 4))
    sigma = invert_perm(pi)

    # Test Autokey (PT & CT, Sub->Trans & Trans->Sub, STD & KRYPTOS, vig & beau & var)
    for aname in ("STD", "KRYPTOS"):
        alpha = ALPHABETS[aname]
        idx = ALPHA_IDX[aname]
        for mode in ("vig", "beau", "var"):
            for ct_auto in (False, True):
                ctype = "CT-Autokey" if ct_auto else "PT-Autokey"
                for L in (1, 5, 11):
                    primer = "".join(rng.choice(alpha) for _ in range(L))
                    for order in ("Sub->Trans", "Trans->Sub"):
                        if order == "Sub->Trans":
                            mid = autokey_encrypt(synth_pt, primer, alpha, mode, ct_auto)
                            ct = apply_gather(mid, pi)
                        else:
                            mid = apply_gather(synth_pt, pi)
                            ct = autokey_encrypt(mid, primer, alpha, mode, ct_auto)

                        ct_map = {
                            a: np.array([ALPHA_IDX[a][ch] for ch in ct], dtype=np.int16)
                            for a in ("STD", "KRYPTOS")
                        }
                        t_ct, t_pt = _build_trans_autokey_tables(ct_map)
                        tr = Tracker()
                        evaluate_autokey_batch(
                            "VERIFY", ["synth"], [sigma], tr, ct_map, t_ct, t_pt
                        )
                        found = [
                            h for h in tr.perfect_hits
                            if h.cipher_type == ctype
                            and h.order == order
                            and h.alphabet == aname
                            and h.mode == mode
                            and h.param == L
                        ]
                        assert len(found) == 1, (
                            f"Failed to detect synthetic {ctype} {order} {aname} {mode} L={L}"
                        )
                        _, rec_pt = reconstruct_plaintext(found[0], ct_text=ct)
                        assert check_cribs(rec_pt) == (24, 24), (
                            f"Reconstructed cribs mismatch for {ctype} {order} {aname} {mode} L={L}"
                        )
                        if not ct_auto and order == "Sub->Trans":
                            # PT-Autokey -> Trans with L <= 12 uniquely determines full PT
                            assert rec_pt == synth_pt, (
                                f"Full PT mismatch for PT-Autokey Sub->Trans {aname} {mode} L={L}"
                            )

    # Test Progressive Key (Sub->Trans & Trans->Sub, STD & KRYPTOS, vig & beau & var)
    for aname in ("STD", "KRYPTOS"):
        alpha = ALPHABETS[aname]
        for mode in ("vig", "beau", "var"):
            for p_len, delta in ((3, 7), (8, 19), (12, 25)):
                base = "".join(rng.choice(alpha) for _ in range(p_len))
                for order in ("Sub->Trans", "Trans->Sub"):
                    if order == "Sub->Trans":
                        mid = prog_encrypt(synth_pt, base, delta, alpha, mode)
                        ct = apply_gather(mid, pi)
                    else:
                        mid = apply_gather(synth_pt, pi)
                        ct = prog_encrypt(mid, base, delta, alpha, mode)

                    ct_map = {
                        a: np.array([ALPHA_IDX[a][ch] for ch in ct], dtype=np.int16)
                        for a in ("STD", "KRYPTOS")
                    }
                    tr = Tracker()
                    evaluate_progressive_batch("VERIFY", ["synth"], [sigma], tr, ct_map)
                    expected_mode = "beau" if mode == "beau" else "vig/var"
                    expected_delta = (26 - delta) % 26 if mode == "var" else delta
                    found = [
                        h for h in tr.perfect_hits
                        if h.order == order
                        and h.alphabet == aname
                        and h.mode == expected_mode
                        and h.param == p_len
                        and h.delta == expected_delta
                    ]
                    assert len(found) == 1, (
                        f"Failed to detect synthetic ProgKey {order} {aname} {mode} p={p_len} d={delta}"
                    )
                    _, rec_pt = reconstruct_plaintext(found[0], ct_text=ct)
                    assert check_cribs(rec_pt) == (24, 24), (
                        f"Reconstructed ProgKey cribs mismatch for {order} {aname} {mode}"
                    )


# =============================================================================
# Main Runner
# =============================================================================

def run_batched(
    fn,
    part: str,
    descs: list[str],
    sigmas: list[list[int]],
    tracker: Tracker,
    batch_size: int = 1024,
) -> None:
    for start in range(0, len(sigmas), batch_size):
        end = min(start + batch_size, len(sigmas))
        fn(part, descs[start:end], sigmas[start:end], tracker)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment H21: Two-Stage Non-Periodic Hybrid (Transposition x Autokey / Progressive Key) ===")

    # 1. Synthetic roundtrip assertions
    verify_roundtrips()
    t_ver = time.perf_counter()
    print(f"[OK] Synthetic roundtrip verification passed ({t_ver - t0:.2f}s)")

    tracker = Tracker()

    # Build transposition sets
    col_descs, col_sigmas = build_columnar_transpositions()
    mat_descs, mat_sigmas = build_matrix_transpositions()
    print(
        f"Transpositions prepared: Columnar (w=2..7 + keywords w=8..14, fwd+inv) = {len(col_sigmas):,} unique; "
        f"K3 Matrix Routes (98/99/100 + double rot) = {len(mat_sigmas):,} unique."
    )

    # Part A: Columnar x Autokey
    t_a0 = time.perf_counter()
    run_batched(evaluate_autokey_batch, "A_Col_Autokey", col_descs, col_sigmas, tracker, batch_size=1024)
    t_a1 = time.perf_counter()
    print(f"[Part A] Columnar x Autokey done in {t_a1 - t_a0:.2f}s "
          f"({tracker.configs_by_part.get('A_Col_Autokey', 0):,} configs)")

    # Part B: Columnar x Progressive Key
    t_b0 = time.perf_counter()
    run_batched(evaluate_progressive_batch, "B_Col_Prog", col_descs, col_sigmas, tracker, batch_size=1024)
    t_b1 = time.perf_counter()
    print(f"[Part B] Columnar x Progressive Key done in {t_b1 - t_b0:.2f}s "
          f"({tracker.configs_by_part.get('B_Col_Prog', 0):,} configs)")

    # Part C: K3 Matrix Routes x Autokey & Progressive Key
    t_c0 = time.perf_counter()
    run_batched(evaluate_autokey_batch, "C_Matrix_Autokey", mat_descs, mat_sigmas, tracker, batch_size=512)
    run_batched(evaluate_progressive_batch, "C_Matrix_Prog", mat_descs, mat_sigmas, tracker, batch_size=512)
    t_c1 = time.perf_counter()
    c_cfgs = (
        tracker.configs_by_part.get("C_Matrix_Autokey", 0)
        + tracker.configs_by_part.get("C_Matrix_Prog", 0)
    )
    print(f"[Part C] K3 Matrix Routes x Autokey & Progressive Key done in {t_c1 - t_c0:.2f}s "
          f"({c_cfgs:,} configs)")

    elapsed = time.perf_counter() - t0
    print("\n--- Summary by Part ---")
    for part_name in ("A_Col_Autokey", "B_Col_Prog", "C_Matrix_Autokey", "C_Matrix_Prog"):
        h = tracker.best_by_part.get(part_name)
        if h is None:
            continue
        key_str, pt = reconstruct_plaintext(h)
        m_chk, _ = check_cribs(pt)
        ioc = index_of_coincidence(pt)
        chi2 = chi_squared_english(pt)
        ll = monogram_log_likelihood(pt)
        delta_info = f" delta={h.delta}" if h.delta else ""
        print(
            f"  {part_name:17s} | crib={h.matches:2d}/24 (chk={m_chk:2d}, free={h.free_params:2d}, ex={h.excess:2d}) | "
            f"{h.cipher_type} {h.order} {h.alphabet} {h.mode} p/L={h.param}{delta_info} | "
            f"{h.trans_desc} | key={key_str} | IoC={ioc:.4f} chi2={chi2:.1f} ll={ll:.3f}"
        )

    print(f"\n24/24 Perfect Hits: {len(tracker.perfect_hits)}")
    print(f"Total Configurations Tested: {tracker.total_configs:,}")
    print(f"Total Elapsed Time: {elapsed:.2f}s")

    best = tracker.best_overall
    if best is not None:
        key_str, pt = reconstruct_plaintext(best)
        ioc = index_of_coincidence(pt)
        print("\n--- Overall Best Candidate ---")
        print(f"  Part:       {best.part}")
        print(f"  Cipher:     {best.cipher_type} ({best.order}, {best.alphabet}, {best.mode}, p/L={best.param}, delta={best.delta})")
        print(f"  Trans:      {best.trans_desc}")
        print(f"  Key/Primer: {key_str}")
        print(f"  Cribs:      {best.matches}/24 (free={best.free_params}, excess={best.excess})")
        print(f"  IoC:        {ioc:.4f}")
        print(f"  Plaintext:  {pt}")


if __name__ == "__main__":
    main()
