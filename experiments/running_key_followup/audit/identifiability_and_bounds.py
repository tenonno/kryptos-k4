"""Mathematical identifiability, exact small-toy oracle controls, relaxation
overfit demonstrations, and interpretable ambiguity lower bounds for K4
running-key cryptanalysis.

Strictly self-contained under experiments/running_key_followup/audit/.
Max threads: 1 (deterministic, exact).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom

# Ensure repo root is importable for k4 constants only
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import (
    beaufort_decrypt,
    recover_key_stream,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import ENGLISH_FREQ, index_of_coincidence, monogram_log_likelihood

AUDIT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = AUDIT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Exact K4 Implied Key Identifiability & Algebraic Equivalences
# ---------------------------------------------------------------------------

def tableau_encrypt_char(p_ch: str, k_ch: str, alphabet: str, mode: str, ind: int = 0) -> str:
    idx = {c: i for i, c in enumerate(alphabet)}
    p, k = idx[p_ch], (idx[k_ch] - ind) % 26
    if mode == "vigenere":
        c = (p + k) % 26
    elif mode == "beaufort":
        c = (k - p) % 26
    elif mode == "variant":
        c = (p - k) % 26
    else:
        raise ValueError(mode)
    return alphabet[c]


def tableau_recover_key_char(c_ch: str, p_ch: str, alphabet: str, mode: str, ind: int = 0) -> str:
    idx = {c: i for i, c in enumerate(alphabet)}
    c, p = idx[c_ch], idx[p_ch]
    if mode == "vigenere":
        k = (c - p + ind) % 26
    elif mode == "beaufort":
        k = (c + p + ind) % 26
    elif mode == "variant":
        k = (p - c + ind) % 26
    else:
        raise ValueError(mode)
    return alphabet[k]


def analyze_identifiability_and_equivalences() -> dict[str, Any]:
    """Verify exact 1-to-1 implied key recovery at K4 crib positions and prove
    algebraic equivalences under sign swaps, indicator offsets, and alphabet flips.
    """
    ene_ct = K4_CIPHERTEXT[21:34]
    ene_pt = CRIBS[21]
    bc_ct = K4_CIPHERTEXT[63:74]
    bc_pt = CRIBS[63]

    alphabets = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
    modes = ["vigenere", "beaufort", "variant"]

    k4_implied_keys: dict[str, Any] = {}
    for a_name, alpha in alphabets.items():
        for mode in modes:
            k_ene = "".join(tableau_recover_key_char(c, p, alpha, mode, 0) for c, p in zip(ene_ct, ene_pt))
            k_bc = "".join(tableau_recover_key_char(c, p, alpha, mode, 0) for c, p in zip(bc_ct, bc_pt))
            # Exact round-trip assertion
            assert "".join(tableau_encrypt_char(p, k, alpha, mode, 0) for p, k in zip(ene_pt, k_ene)) == ene_ct
            assert "".join(tableau_encrypt_char(p, k, alpha, mode, 0) for p, k in zip(bc_pt, k_bc)) == bc_ct
            # Verify uniqueness over all 26 possible key letters at each position
            for c, p, k_true in zip(ene_ct + bc_ct, ene_pt + bc_pt, k_ene + k_bc):
                solutions = [cand for cand in alpha if tableau_encrypt_char(p, cand, alpha, mode, 0) == c]
                assert solutions == [k_true], f"Non-unique key letter: {solutions}"

            k_24 = k_ene + k_bc
            k4_implied_keys[f"{a_name}/{mode}"] = {
                "ene_key_13": k_ene,
                "bc_key_11": k_bc,
                "ioc_24": round(index_of_coincidence(k_24), 6),
                "mono_ll_24": round(monogram_log_likelihood(k_24), 6),
            }

    # Verify algebraic equivalences exhaustively over all 26x26 (p, c) pairs
    equivalences: list[dict[str, Any]] = []

    for a_name, alpha in alphabets.items():
        idx = {c: i for i, c in enumerate(alpha)}
        # 1. Sign-swap: VarBeau(K) == Vig(-K mod 26)
        neg_map = {alpha[i]: alpha[(-i) % 26] for i in range(26)}
        for p in alpha:
            for c in alpha:
                kv = tableau_recover_key_char(c, p, alpha, "vigenere", 0)
                kr = tableau_recover_key_char(c, p, alpha, "variant", 0)
                assert kr == neg_map[kv]
        # Verify IoC invariance on K4
        ioc_v = k4_implied_keys[f"{a_name}/vigenere"]["ioc_24"]
        ioc_r = k4_implied_keys[f"{a_name}/variant"]["ioc_24"]
        assert abs(ioc_v - ioc_r) < 1e-12
        equivalences.append({
            "name": f"{a_name}: Vigenere <-> Variant Beaufort sign-swap",
            "relation": "phi_A(K_var) = -phi_A(K_vig) mod 26 (fixed involutive relabeling)",
            "preserves_ioc_and_repetitions": True,
            "preserves_english_ngrams": False,
            "verified_all_676_pairs": True,
            "k4_ioc_vig": ioc_v,
            "k4_ioc_var": ioc_r,
        })

        # 2. P <-> C swap: Vig(C, P) == Var(P, C); Beau(C, P) == Beau(P, C)
        for p in alpha:
            for c in alpha:
                assert tableau_recover_key_char(c, p, alpha, "vigenere", 0) == tableau_recover_key_char(p, c, alpha, "variant", 0)
                assert tableau_recover_key_char(c, p, alpha, "beaufort", 0) == tableau_recover_key_char(p, c, alpha, "beaufort", 0)
        equivalences.append({
            "name": f"{a_name}: Plaintext <-> Ciphertext swap",
            "relation": "Vig(C,P) = Var(P,C); Beau(C,P) = Beau(P,C) (Beaufort is self-inverse)",
            "verified_all_676_pairs": True,
        })

        # 3. Free indicator offset d in Z_26: Caesar shift in A-order
        offset_iocs = set()
        offset_lls = []
        for d in range(26):
            k_ene_d = "".join(tableau_recover_key_char(c, p, alpha, "vigenere", d) for c, p in zip(ene_ct, ene_pt))
            k_bc_d = "".join(tableau_recover_key_char(c, p, alpha, "vigenere", d) for c, p in zip(bc_ct, bc_pt))
            k_24_d = k_ene_d + k_bc_d
            offset_iocs.add(round(index_of_coincidence(k_24_d), 10))
            offset_lls.append((d, alpha[d], round(monogram_log_likelihood(k_24_d), 4), k_ene_d, k_bc_d))
        assert len(offset_iocs) == 1, "Indicator shift must preserve IoC identically"
        best_d = max(offset_lls, key=lambda x: x[2])
        equivalences.append({
            "name": f"{a_name}: Free Quagmire III indicator offset d in Z_26",
            "relation": "phi_A(K_d) = (phi_A(K_0) + d) mod 26 (26-fold equivalence class)",
            "orbit_size_single_offset": 26,
            "orbit_size_two_segment_offsets": 676,
            "preserves_ioc_and_repetitions": True,
            "preserves_english_ngrams": False,
            "k4_vig_best_indicator_shift_mono_ll": {
                "d": best_d[0],
                "indicator": best_d[1],
                "mono_ll_24": best_d[2],
                "ene_key_13": best_d[3],
                "bc_key_11": best_d[4],
            },
        })

        # 4. Alphabet reversal equivalence: A_rev[j] = A[25 - j]
        alpha_rev = alpha[::-1]
        for p in alpha:
            for c in alpha:
                # In A_rev, phi_rev(x) = 25 - phi(x).
                # Vig(A_rev): phi_rev(k) = (phi_rev(c) - phi_rev(p)) mod 26 = (phi(p) - phi(c)) mod 26
                # => phi(k) = 25 - (phi(p) - phi(c)) = (phi(c) - phi(p) - 1) mod 26 = phi(K_vig(A, ind=-1))
                k_rev_vig = tableau_recover_key_char(c, p, alpha_rev, "vigenere", 0)
                k_fwd_vig_m1 = tableau_recover_key_char(c, p, alpha, "vigenere", 25)
                assert k_rev_vig == k_fwd_vig_m1
                # Beau(A_rev): phi_rev(k) = (phi_rev(c) + phi_rev(p)) mod 26 = (24 - phi(c) - phi(p)) mod 26
                # => phi(k) = (phi(c) + phi(p) + 1) mod 26 = phi(K_beau(A, ind=+1))
                k_rev_beau = tableau_recover_key_char(c, p, alpha_rev, "beaufort", 0)
                k_fwd_beau_p1 = tableau_recover_key_char(c, p, alpha, "beaufort", 1)
                assert k_rev_beau == k_fwd_beau_p1
        equivalences.append({
            "name": f"{a_name}: Alphabet reversal A_rev",
            "relation": "Vig(A_rev, 0) == Vig(A, -1); Beau(A_rev, 0) == Beau(A, +1) identically",
            "verified_all_676_pairs": True,
        })

    # 5. Non-equivalence of STD vs KRYPTOS
    ioc_std_vig = k4_implied_keys["STD/vigenere"]["ioc_24"]
    ioc_kry_vig = k4_implied_keys["KRYPTOS/vigenere"]["ioc_24"]
    equivalences.append({
        "name": "STD vs KRYPTOS tableau non-equivalence",
        "relation": "phi_KRY o phi_STD^{-1} is non-affine on Z_26 => genuinely distinct shift streams",
        "preserves_ioc_and_repetitions": False,
        "k4_ioc_std_vig": ioc_std_vig,
        "k4_ioc_kry_vig": ioc_kry_vig,
    })

    return {
        "k4_implied_keys_24": k4_implied_keys,
        "algebraic_equivalences": equivalences,
    }


# ---------------------------------------------------------------------------
# 2. Exact Small-Toy Oracle Control (Exact Enumeration over Z_4^8)
# ---------------------------------------------------------------------------

def run_exact_small_toy_oracle() -> dict[str, Any]:
    """Exact enumeration on alphabet A={0,1,2,3}, length L=8, 4 crib positions
    (indices 1,2 and 5,6 — mimicking K4's two spaced crib blocks) and 4 hidden
    positions (0,3,4,7).

    Verifies:
      1. Fixed tableau uniquely identifies K at crib positions (1 exact solution).
      2. Hidden 4 positions have 4^4 = 256 unconstrained solutions.
      3. Even an exact Language Oracle knowing the exact stationary Markov-1
         distribution over A^8 retains exact positive posterior equivocation
         H(P_hid | C, P_crib) = H(P_hid | P_crib) + H(K_hid | K_crib) - H(C_hid | P_crib, K_crib).
    """
    # Markov-1 transition matrix over 4 symbols (redundant toy language, h_1 < log2(4)=2 bits)
    # Two regimes:
    #   Regime A (higher entropy h_1 ~ 1.35 bits > 1.0 = 0.5*log2(4)): 2*h_1 - log2(4) > 0 => GUARANTEED ambiguity
    #   Regime B (lower entropy h_1 ~ 0.72 bits < 1.0 = 0.5*log2(4)): 2*h_1 - log2(4) < 0 => oracle can narrow down, yet finite-length ambiguity remains
    regimes = {
        "high_entropy_2h_gt_logM": np.array([
            [0.50, 0.30, 0.15, 0.05],
            [0.10, 0.50, 0.30, 0.10],
            [0.15, 0.10, 0.50, 0.25],
            [0.25, 0.10, 0.05, 0.60],
        ], dtype=np.float64),
        "low_entropy_2h_lt_logM": np.array([
            [0.82, 0.12, 0.04, 0.02],
            [0.04, 0.82, 0.10, 0.04],
            [0.02, 0.04, 0.82, 0.12],
            [0.12, 0.02, 0.04, 0.82],
        ], dtype=np.float64),
    }

    crib_pos = [1, 2, 5, 6]
    hid_pos = [0, 3, 4, 7]
    # Fixed example crib values
    p_crib_vals = (0, 1, 2, 2)
    k_crib_vals = (1, 1, 0, 3)
    c_crib_vals = tuple((p + k) % 4 for p, k in zip(p_crib_vals, k_crib_vals))

    # Verify unique implied key at crib positions
    recovered_k_crib = tuple((c - p) % 4 for c, p in zip(c_crib_vals, p_crib_vals))
    assert recovered_k_crib == k_crib_vals

    all_4tuples = list(itertools.product(range(4), repeat=4))
    assert len(all_4tuples) == 256

    def seq_prob(full_seq: tuple[int, ...], pi: np.ndarray, T: np.ndarray) -> float:
        prob = float(pi[full_seq[0]])
        for i in range(len(full_seq) - 1):
            prob *= float(T[full_seq[i], full_seq[i + 1]])
        return prob

    def stitch(hid: tuple[int, ...], crib: tuple[int, ...]) -> tuple[int, ...]:
        arr = [0] * 8
        for idx, val in zip(hid_pos, hid):
            arr[idx] = val
        for idx, val in zip(crib_pos, crib):
            arr[idx] = val
        return tuple(arr)

    def entropy_bits(probs: np.ndarray) -> float:
        p = probs[probs > 0]
        return float(-np.sum(p * np.log2(p)))

    results: dict[str, Any] = {
        "alphabet_size": 4,
        "length": 8,
        "crib_positions": crib_pos,
        "hidden_positions": hid_pos,
        "unconstrained_hidden_solutions": 256,
        "crib_implied_key_unique": True,
        "regimes": {},
    }

    for r_name, T in regimes.items():
        # Stationary distribution via power iteration
        eigvals, eigvecs = np.linalg.eig(T.T)
        stat_idx = int(np.argmin(np.abs(eigvals - 1.0)))
        pi = np.real(eigvecs[:, stat_idx])
        pi = pi / np.sum(pi)

        # Entropy rate h_1 = -sum_i pi_i sum_j T_ij log2 T_ij
        h_rate = float(-np.sum(pi[:, None] * T * np.log2(T)))
        log_m = math.log2(4)

        # Conditional distributions P(P_hid | P_crib) and P(K_hid | K_crib)
        p_hid_weights = np.array([seq_prob(stitch(h, p_crib_vals), pi, T) for h in all_4tuples])
        p_hid_dist = p_hid_weights / np.sum(p_hid_weights)

        k_hid_weights = np.array([seq_prob(stitch(h, k_crib_vals), pi, T) for h in all_4tuples])
        k_hid_dist = k_hid_weights / np.sum(k_hid_weights)

        H_P_hid = entropy_bits(p_hid_dist)
        H_K_hid = entropy_bits(k_hid_dist)

        # Exact joint distribution over (P_hid, C_hid) since K_hid = (C_hid - P_hid) mod 4
        # Marginal distribution of C_hid (length 4 => 256 outcomes)
        c_probs = np.zeros(256, dtype=np.float64)
        cond_entropies = np.zeros(256, dtype=np.float64)
        top1_accs = np.zeros(256, dtype=np.float64)

        # Map 4-tuple to index 0..255
        idx_map = {t: i for i, t in enumerate(all_4tuples)}
        for ci, c_hid in enumerate(all_4tuples):
            # Posterior over p_hid given c_hid: P(p_hid) * P(k_hid = c_hid - p_hid)
            post_unnorm = np.zeros(256, dtype=np.float64)
            for pi_idx, p_hid in enumerate(all_4tuples):
                k_hid = tuple((c_hid[j] - p_hid[j]) % 4 for j in range(4))
                post_unnorm[pi_idx] = p_hid_dist[pi_idx] * k_hid_dist[idx_map[k_hid]]
            z = float(np.sum(post_unnorm))
            c_probs[ci] = z
            if z > 0:
                post = post_unnorm / z
                cond_entropies[ci] = entropy_bits(post)
                top1_accs[ci] = float(np.max(post))

        assert abs(np.sum(c_probs) - 1.0) < 1e-12
        H_C_hid = entropy_bits(c_probs)
        H_P_given_C_exact = float(np.sum(c_probs * cond_entropies))
        identity_rhs = H_P_hid + H_K_hid - H_C_hid
        assert abs(H_P_given_C_exact - identity_rhs) < 1e-11, (H_P_given_C_exact, identity_rhs)

        lower_bound_bits = max(0.0, H_P_hid + H_K_hid - 4.0 * log_m)
        bayes_opt_exact_acc = float(np.sum(c_probs * top1_accs))

        results["regimes"][r_name] = {
            "entropy_rate_h1_bits": round(h_rate, 6),
            "crossover_half_logM_bits": round(0.5 * log_m, 6),
            "2h1_minus_logM_bits_per_char": round(2 * h_rate - log_m, 6),
            "H_P_hid_given_crib_bits": round(H_P_hid, 6),
            "H_K_hid_given_crib_bits": round(H_K_hid, 6),
            "H_C_hid_given_crib_bits": round(H_C_hid, 6),
            "exact_equivocation_H_P_given_C_bits": round(H_P_given_C_exact, 6),
            "identity_check_abs_error": float(abs(H_P_given_C_exact - identity_rhs)),
            "interpretable_lower_bound_bits": round(lower_bound_bits, 6),
            "effective_ambiguous_plaintexts_2_pow_H": round(2.0 ** H_P_given_C_exact, 3),
            "bayes_optimal_exact_4char_recovery_prob": round(bayes_opt_exact_acc, 6),
        }

    return results


# ---------------------------------------------------------------------------
# 3. Relaxation Overfit Demonstrations (How Relaxing RK Can Fit Anything)
# ---------------------------------------------------------------------------

def run_relaxation_overfit_demos() -> dict[str, Any]:
    """Demonstrate 4 concrete relaxations where random noise or K4 fits English."""
    rng = random.Random(0xA0D17001)
    ene_ct = K4_CIPHERTEXT[21:34]
    ene_pt = CRIBS[21]
    bc_ct = K4_CIPHERTEXT[63:74]
    bc_pt = CRIBS[63]

    # Reference natural English monogram LL (expected value of sum p_a log p_a)
    eng_probs = np.array([ENGLISH_FREQ[c] / 100.0 for c in STD_ALPHABET])
    eng_expected_mono_ll = float(np.sum(eng_probs * np.log(eng_probs)))
    unif_expected_mono_ll = float(np.mean(np.log(eng_probs)))

    # Generate 20 multiplicity-preserving K4 shuffles
    shuffles: list[str] = []
    ct_list = list(K4_CIPHERTEXT)
    for _ in range(20):
        arr = ct_list.copy()
        rng.shuffle(arr)
        shuffles.append("".join(arr))

    # --- Relaxation 1: Free per-segment indicator offset (d1, d2 in Z_26, 676 combos) ---
    def best_free_segment_offset(ct97: str, alpha: str = KRYPTOS_ALPHABET) -> float:
        best_ene = max(
            monogram_log_likelihood("".join(tableau_recover_key_char(c, p, alpha, "vigenere", d)
                                            for c, p in zip(ct97[21:34], ene_pt)))
            for d in range(26)
        )
        best_bc = max(
            monogram_log_likelihood("".join(tableau_recover_key_char(c, p, alpha, "vigenere", d)
                                            for c, p in zip(ct97[63:74], bc_pt)))
            for d in range(26)
        )
        return (13 * best_ene + 11 * best_bc) / 24.0

    k4_base_ll = monogram_log_likelihood(
        "".join(tableau_recover_key_char(c, p, KRYPTOS_ALPHABET, "vigenere", 0)
                for c, p in zip(ene_ct + bc_ct, ene_pt + bc_pt))
    )
    k4_r1_ll = best_free_segment_offset(K4_CIPHERTEXT)
    shuf_base_lls = [
        monogram_log_likelihood(
            "".join(tableau_recover_key_char(c, p, KRYPTOS_ALPHABET, "vigenere", 0)
                    for c, p in zip(s[21:34] + s[63:74], ene_pt + bc_pt))
        )
        for s in shuffles
    ]
    shuf_r1_lls = [best_free_segment_offset(s) for s in shuffles]

    # --- Relaxation 2: Free key-alphabet permutation A_K in S_26 (Quagmire IV free key alpha) ---
    # Exact optimal monogram assignment: sort observed shift counts descending, assign to English
    # letters sorted by ENGLISH_FREQ descending.
    eng_sorted = sorted(STD_ALPHABET, key=lambda c: ENGLISH_FREQ[c], reverse=True)

    def best_free_key_alphabet_mono_ll(ct97: str, alpha: str = KRYPTOS_ALPHABET) -> tuple[float, str]:
        raw_k = "".join(tableau_recover_key_char(c, p, alpha, "vigenere", 0)
                        for c, p in zip(ct97[21:34] + ct97[63:74], ene_pt + bc_pt))
        counts = Counter(raw_k)
        # Assign most frequent observed key symbols to E, T, A, O, I, N, ...
        ranked_obs = [ch for ch, _ in counts.most_common()]
        mapping = {obs_ch: eng_sorted[i] for i, obs_ch in enumerate(ranked_obs)}
        mapped = "".join(mapping[ch] for ch in raw_k)
        return monogram_log_likelihood(mapped), mapped

    k4_r2_ll, k4_r2_str = best_free_key_alphabet_mono_ll(K4_CIPHERTEXT)
    shuf_r2_lls = [best_free_key_alphabet_mono_ll(s)[0] for s in shuffles]

    # --- Relaxation 3: Free non-contiguous subsequence ("skip-code") in a short 600-char English text ---
    # Take K1+K2+K3 combined English plaintext (~780 chars) as a tiny reference text!
    from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps
    tiny_text = decrypt_k1() + decrypt_k2() + decrypt_k3_steps()["plaintext"]
    tiny_text = "".join(c for c in tiny_text if c in STD_ALPHABET)

    def is_subsequence(needle: str, haystack: str) -> tuple[bool, int]:
        pos = -1
        for ch in needle:
            pos = haystack.find(ch, pos + 1)
            if pos == -1:
                return False, -1
        return True, pos

    k4_k24 = "".join(tableau_recover_key_char(c, p, KRYPTOS_ALPHABET, "vigenere", 0)
                     for c, p in zip(ene_ct + bc_ct, ene_pt + bc_pt))
    k4_subseq_ok, k4_subseq_end = is_subsequence(k4_k24, tiny_text)
    shuf_subseq_hits = 0
    for s in shuffles:
        sk = "".join(tableau_recover_key_char(c, p, KRYPTOS_ALPHABET, "vigenere", 0)
                     for c, p in zip(s[21:34] + s[63:74], ene_pt + bc_pt))
        ok, _ = is_subsequence(sk, tiny_text)
        shuf_subseq_hits += int(ok)

    # --- Relaxation 4: Unconstrained hidden-73 key (One-Time Pad equivalence on K4) ---
    # Two completely different 97-char grammatically valid English plaintexts both carrying
    # exact EASTNORTHEAST (21..33) and BERLINCLOCK (63..73) that decrypt from K4 identically.
    pt_a = (
        "THEHIDDENCHAMBERLIESX"          # 21 (0..20)
        "EASTNORTHEAST"                  # 13 (21..33)
        "OFTHEANCIENTMONUMENTBURIEDFAR"  # 29 (34..62)
        "BERLINCLOCK"                    # 11 (63..73)
        "SHOWSTHEHOURSOFDARKNESS"        # 23 (74..96)
    )
    pt_b = (
        "EVERYSECRETAGENTKNOWS"  # 21
        "EASTNORTHEAST"          # 13 -> 34
        "WASASIGNALUSEDNEARTHEDIVIDEDX"  # 29 -> 63
        "BERLINCLOCK"            # 11 -> 74
        "MARKINGTHEENDOFTHEWALLX"  # 23 -> 97
    )
    assert len(pt_a) == 97 and len(pt_b) == 97
    assert pt_a[21:34] == "EASTNORTHEAST" and pt_a[63:74] == "BERLINCLOCK"
    assert pt_b[21:34] == "EASTNORTHEAST" and pt_b[63:74] == "BERLINCLOCK"
    key_a = recover_key_stream(K4_CIPHERTEXT, pt_a, KRYPTOS_ALPHABET, "vigenere")
    key_b = recover_key_stream(K4_CIPHERTEXT, pt_b, KRYPTOS_ALPHABET, "vigenere")
    assert vigenere_decrypt(K4_CIPHERTEXT, key_a, KRYPTOS_ALPHABET) == pt_a
    assert vigenere_decrypt(K4_CIPHERTEXT, key_b, KRYPTOS_ALPHABET) == pt_b
    assert key_a[21:34] == key_b[21:34] and key_a[63:74] == key_b[63:74]

    return {
        "reference_english_expected_mono_ll": round(eng_expected_mono_ll, 4),
        "reference_uniform_expected_mono_ll": round(unif_expected_mono_ll, 4),
        "relaxation_1_free_per_segment_offset_676": {
            "k4_fixed_ll": round(k4_base_ll, 4),
            "k4_relaxed_ll": round(k4_r1_ll, 4),
            "shuffles_20_fixed_mean_ll": round(float(np.mean(shuf_base_lls)), 4),
            "shuffles_20_relaxed_mean_ll": round(float(np.mean(shuf_r1_lls)), 4),
            "shuffles_20_relaxed_exceeding_eng_expected": int(sum(x >= eng_expected_mono_ll for x in shuf_r1_lls)),
        },
        "relaxation_2_free_key_alphabet_S26": {
            "k4_relaxed_ll": round(k4_r2_ll, 4),
            "k4_relabeled_24": k4_r2_str,
            "shuffles_20_relaxed_mean_ll": round(float(np.mean(shuf_r2_lls)), 4),
            "shuffles_20_relaxed_min_ll": round(float(np.min(shuf_r2_lls)), 4),
            "shuffles_20_exceeding_eng_expected": int(sum(x >= eng_expected_mono_ll for x in shuf_r2_lls)),
        },
        "relaxation_3_free_subsequence_in_k123_text": {
            "haystack_name": "K1+K2+K3 combined plaintext",
            "haystack_len": len(tiny_text),
            "k4_24char_implied_key_found_as_subsequence": k4_subseq_ok,
            "k4_subsequence_end_index": k4_subseq_end,
            "shuffles_20_found_as_subsequence": f"{shuf_subseq_hits}/20",
        },
        "relaxation_4_unconstrained_hidden_73_otp_demo": {
            "tableau": "KRYPTOS/vigenere",
            "plaintext_A": pt_a,
            "plaintext_B": pt_b,
            "implied_key_A_cribs_equal_B": True,
            "implied_key_A": key_a,
            "implied_key_B": key_b,
            "hidden_73_hamming_distance_pt": sum(a != b for a, b in zip(pt_a, pt_b)),
        },
    }


# ---------------------------------------------------------------------------
# 4. Interpretable Ambiguity Lower Bounds (Information-Theoretic & Binomial)
# ---------------------------------------------------------------------------

def compute_ambiguity_bounds() -> dict[str, Any]:
    """Compute exact interpretable lower bounds on:
      (1) Hidden-73 plaintext equivocation under Markov-k language models,
      (2) Bookless detection error (Le Cam / Bretagnolle-Huber / Hellinger)
          from m in {11, 13, 24} characters under monogram distribution,
      (3) External-text identification false-alarm ambiguity vs corpus size N_eff.
    """
    log2_26 = math.log2(26)
    crossover = 0.5 * log2_26

    # (1) Hidden-73 equivocation bound for canonical English entropy rates h_k
    # (Will also be cross-checked with exact empirical h_0..h_3 from our disjoint training corpus)
    eng_p = np.array([ENGLISH_FREQ[c] / 100.0 for c in STD_ALPHABET], dtype=np.float64)
    h0_std = float(-np.sum(eng_p * np.log2(eng_p)))
    # Representative published/empirical English Markov entropy rates (bits/char):
    # h0=monogram (~4.18), h1=bigram (~3.56), h2=trigram (~2.95), h3=4-gram (~2.45), full_eng (~1.50)
    models_h = [
        ("monogram_h0_exact", h0_std),
        ("bigram_h1_typical", 3.56),
        ("trigram_h2_typical", 2.95),
        ("4gram_h3_typical", 2.45),
        ("full_english_shannon_1.5", 1.50),
    ]
    hidden_73_bounds = []
    for name, h in models_h:
        deficit_per_char = 2.0 * h - log2_26
        lb_bits = max(0.0, 73.0 * deficit_per_char)
        hidden_73_bounds.append({
            "model": name,
            "entropy_rate_h_bits": round(h, 4),
            "2h_minus_log2_26_bits_per_char": round(deficit_per_char, 4),
            "equivocation_lower_bound_73_bits": round(lb_bits, 2),
            "log10_ambiguous_plaintexts_lb": round(lb_bits * math.log10(2), 2),
            "unique_identification_possible_in_principle": deficit_per_char < 0,
        })

    # (2) Bookless detection lower bound (monogram IID English vs Uniform Z_26)
    # Exact per-char KL(P || U) and Bhattacharyya coefficient BC(P, U)
    unif_p = np.full(26, 1.0 / 26.0, dtype=np.float64)
    kl_1_nats = float(np.sum(eng_p * np.log(eng_p / unif_p)))
    bc_1 = float(np.sum(np.sqrt(eng_p * unif_p)))  # Bhattacharyya coeff = 1 - H^2_1

    bookless_iid_bounds = []
    for m in [11, 13, 24]:
        kl_m = m * kl_1_nats
        bc_m = bc_1 ** m
        # Bretagnolle-Huber: FPR + FNR >= 0.5 * exp(-KL(P||Q))
        bh_lb = 0.5 * math.exp(-kl_m)
        # Hellinger / Le Cam: FPR + FNR >= 1 - sqrt(1 - BC(P, Q)^2)
        hellinger_lb = 1.0 - math.sqrt(max(0.0, 1.0 - bc_m ** 2))
        bookless_iid_bounds.append({
            "m_chars": m,
            "kl_nats": round(kl_m, 4),
            "bhattacharyya_coeff": round(bc_m, 6),
            "bretagnolle_huber_min_fpr_plus_fnr": round(bh_lb, 6),
            "hellinger_min_fpr_plus_fnr": round(hellinger_lb, 6),
        })

    # (3) External-text identification false-alarm ambiguity table
    p_unif = 1.0 / 26.0
    p_eng_match = float(np.sum(eng_p ** 2))  # ~0.0655
    corpus_scales = [
        ("single_book_500k_x_1mode", 500_000),
        ("single_book_500k_x_12modes", 6_000_000),
        ("98books_52M_x_12modes", 631_232_280),
        ("60books_22M_x_552routes", 12_626_380_104),
    ]
    thresholds = [8, 10, 12, 14, 16, 18, 20, 24]
    external_id_table = []
    for scale_name, n_eff in corpus_scales:
        row: dict[str, Any] = {"scale": scale_name, "n_eff": n_eff, "expected_false_hits_unif": {}, "expected_false_hits_eng_match": {}}
        for t in thresholds:
            tail_u = float(binom.sf(t - 1, 24, p_unif))
            tail_e = float(binom.sf(t - 1, 24, p_eng_match))
            row["expected_false_hits_unif"][f"ge_{t}_of_24"] = float(f"{n_eff * tail_u:.3e}")
            row["expected_false_hits_eng_match"][f"ge_{t}_of_24"] = float(f"{n_eff * tail_e:.3e}")
        external_id_table.append(row)

    return {
        "log2_26_bits": round(log2_26, 6),
        "crossover_entropy_rate_bits_per_char": round(crossover, 6),
        "hidden_73_equivocation_bounds": hidden_73_bounds,
        "bookless_monogram_iid_error_lower_bounds": bookless_iid_bounds,
        "external_text_id_false_alarm_table": {
            "p_unif": round(p_unif, 6),
            "p_eng_coincidence": round(p_eng_match, 6),
            "scales": external_id_table,
        },
    }


def main() -> None:
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "experiments/running_key_followup/audit/identifiability_and_bounds.py",
        "identifiability": analyze_identifiability_and_equivalences(),
        "exact_small_toy_oracle": run_exact_small_toy_oracle(),
        "relaxation_overfit_demos": run_relaxation_overfit_demos(),
        "ambiguity_lower_bounds": compute_ambiguity_bounds(),
    }
    out_path = RESULTS_DIR / "identifiability_and_bounds.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    # Compact console summary
    print("=== K4 Implied Keys (24 chars) ===")
    for k, v in payload["identifiability"]["k4_implied_keys_24"].items():
        print(f"  {k:18s}: ENE={v['ene_key_13']}  BC={v['bc_key_11']}  IoC={v['ioc_24']:.4f}  monoLL={v['mono_ll_24']:.4f}")
    print("=== Exact Small-Toy Oracle (Z_4^8) ===")
    for r, v in payload["exact_small_toy_oracle"]["regimes"].items():
        print(f"  {r}: h1={v['entropy_rate_h1_bits']}  H(P|C)={v['exact_equivocation_H_P_given_C_bits']} bits  LB={v['interpretable_lower_bound_bits']} bits  BayesAcc={v['bayes_optimal_exact_4char_recovery_prob']}")
    print("=== Relaxation Overfit Demos ===")
    r1 = payload["relaxation_overfit_demos"]["relaxation_1_free_per_segment_offset_676"]
    r2 = payload["relaxation_overfit_demos"]["relaxation_2_free_key_alphabet_S26"]
    r3 = payload["relaxation_overfit_demos"]["relaxation_3_free_subsequence_in_k123_text"]
    print(f"  R1 free seg offsets: K4 {r1['k4_fixed_ll']} -> {r1['k4_relaxed_ll']}, shuf mean {r1['shuffles_20_fixed_mean_ll']} -> {r1['shuffles_20_relaxed_mean_ll']}")
    print(f"  R2 free key alpha  : K4 -> {r2['k4_relaxed_ll']} ({r2['k4_relabeled_24']}), shuf mean -> {r2['shuffles_20_relaxed_mean_ll']} ({r2['shuffles_20_exceeding_eng_expected']}/20 >= eng expected)")
    print(f"  R3 free subseq K123: K4={r3['k4_24char_implied_key_found_as_subsequence']}, shuffles={r3['shuffles_20_found_as_subsequence']}")


if __name__ == "__main__":
    main()
