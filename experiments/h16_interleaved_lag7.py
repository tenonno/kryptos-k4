"""Experiment H16: Multi-Channel Interleaved Ciphers & 7-Char Block Permutations for K4.

Motivated by H00's autocorrelation lag-7 spike (2.60x) and the two fixed points
(pos 32 even, pos 73 odd), this experiment exhaustively evaluates three
unconventional multi-channel families:

  A. Even/Odd 2-Channel Mixed Ciphers:
     Split K4 into even indices (49 chars, 11 crib chars) and odd indices
     (48 chars, 13 crib chars). Independently evaluate classical ciphers
     (Vigenere, Beaufort, Variant Beaufort, Plaintext/Ciphertext Autokey,
     Block-Progressive and Linear-Progressive Keys over STD & KRYPTOS,
     periods 1..12) on each channel and find the best mixed-cipher combination.

  B. Lag-7 (7-Channel) Independent Keystreams:
     Split K4 into 7 residue classes i % 7. Within each channel independently
     (over STD & KRYPTOS), test:
       1. Constant shift (Vig/Var, Beau)
       2. Progressive shift (a + b*t) mod 26 (Vig, Beau, Var)
       3. Lag-1 Plaintext Autokey & Ciphertext Autokey (Vig, Beau, Var)
       4. Affine substitution (a*P + b) mod 26 (gcd(a, 26) == 1)

  C. 7-Character Block Permutation (7! = 5,040) + Shift Models:
     Apply every p in S_7 within each 7-char block (handling the trailing
     6-char block via induced relative order), for both Perm->Sub and Sub->Perm,
     across STD & KRYPTOS x {Vig, Beau, Var}, combined with:
       1. Constant shift
       2. Block-dependent arbitrary shift (upper bound for any block-only shift)
       3. Block-progressive shift (a + d*block) mod 26
       4. Linear-progressive shift (a + d*pos) mod 26
       5. Periodic shifts (periods L = 1..12)
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
)

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
MODES: tuple[str, ...] = ("vig", "beau", "var")
CRIB_POSITIONS: list[int] = sorted(CRIB_CHARS.keys())
TOTAL_CRIBS: int = len(CRIB_POSITIONS)
VALID_AFFINE_A: tuple[int, ...] = tuple(a for a in range(1, 26) if np.gcd(a, 26) == 1)


def _char_to_idx(alphabet: str) -> dict[str, int]:
    return {ch: i for i, ch in enumerate(alphabet)}


def _req_key(c_val: int, p_val: int, mode: str) -> int:
    if mode == "vig":
        return (c_val - p_val) % 26
    if mode == "beau":
        return (c_val + p_val) % 26
    if mode == "var":
        return (p_val - c_val) % 26
    raise ValueError(mode)


def _decrypt_val(c_val: int, k_val: int, mode: str) -> int:
    if mode == "vig":
        return (c_val - k_val) % 26
    if mode == "beau":
        return (k_val - c_val) % 26
    if mode == "var":
        return (c_val + k_val) % 26
    raise ValueError(mode)


def _best_english_shift(vals: list[int], alphabet: str, mode: str) -> int:
    """Pick a shift k in 0..25 minimizing English chi-squared on `vals`."""
    if not vals:
        return 0
    best_k = 0
    best_chi = float("inf")
    for k in range(26):
        pt = "".join(alphabet[_decrypt_val(c, k, mode)] for c in vals)
        chi = chi_squared_english(pt)
        if chi < best_chi:
            best_chi = chi
            best_k = k
    return best_k


def _interleave(even_pt: str, odd_pt: str) -> str:
    out = [""] * len(K4_CIPHERTEXT)
    for t, ch in enumerate(even_pt):
        out[2 * t] = ch
    for t, ch in enumerate(odd_pt):
        out[2 * t + 1] = ch
    return "".join(out)


# =============================================================================
# PART A: Even/Odd 2-Channel Mixed Ciphers
# =============================================================================

def analyze_channel_part_a(
    ch_ct: str,
    ch_cribs: dict[int, str],
    max_period: int = 12,
) -> dict:
    """Exhaustively test classical cipher families on a single channel."""
    n = len(ch_ct)
    crib_ts = sorted(ch_cribs.keys())
    tested_models = 0
    tested_keys = 0

    best_by_period: dict[int, dict] = {}
    best_by_family: dict[str, dict] = {}
    overall_best: dict | None = None

    def _record(entry: dict) -> None:
        nonlocal overall_best
        p = entry["period"]
        fam = entry["family"]
        key_rank = (entry["matches"], -entry["dof"], entry["ioc"], -entry["chi2"])

        prev_p = best_by_period.get(p)
        if prev_p is None or key_rank > (prev_p["matches"], -prev_p["dof"], prev_p["ioc"], -prev_p["chi2"]):
            best_by_period[p] = entry

        prev_f = best_by_family.get(fam)
        if prev_f is None or key_rank > (prev_f["matches"], -prev_f["dof"], prev_f["ioc"], -prev_f["chi2"]):
            best_by_family[fam] = entry

        if overall_best is None or key_rank > (
            overall_best["matches"], -overall_best["dof"], overall_best["ioc"], -overall_best["chi2"]
        ):
            overall_best = entry

    for alpha_name, alphabet in ALPHABETS.items():
        c2i = _char_to_idx(alphabet)
        ct_vals = [c2i[c] for c in ch_ct]
        crib_pvals = {t: c2i[ch] for t, ch in ch_cribs.items()}

        for mode in MODES:
            req_k = {t: _req_key(ct_vals[t], crib_pvals[t], mode) for t in crib_ts}

            # 1. Periodic (Vig / Beau / Var)
            for p in range(1, max_period + 1):
                tested_models += 1
                tested_keys += 26 ** p
                key = [0] * p
                matches = 0
                for r in range(p):
                    r_ts = [t for t in crib_ts if t % p == r]
                    if r_ts:
                        cnt = Counter(req_k[t] for t in r_ts)
                        k_best, m = cnt.most_common(1)[0]
                        key[r] = k_best
                        matches += m
                    else:
                        r_vals = [ct_vals[t] for t in range(r, n, p)]
                        key[r] = _best_english_shift(r_vals, alphabet, mode)
                pt = "".join(alphabet[_decrypt_val(ct_vals[t], key[t % p], mode)] for t in range(n))
                _record({
                    "family": "periodic",
                    "alphabet": alpha_name,
                    "mode": mode,
                    "period": p,
                    "param": "".join(alphabet[k] for k in key),
                    "dof": p,
                    "matches": matches,
                    "total": len(crib_ts),
                    "pt": pt,
                    "ioc": index_of_coincidence(pt),
                    "chi2": chi_squared_english(pt),
                })

            # 2. Progressive Key (block-progressive & linear-progressive)
            for prog_type in ("prog_block", "prog_linear"):
                for p in range(1, max_period + 1):
                    best_d_matches = -1
                    best_d_entry: dict | None = None
                    for d in range(1, 26):  # d=0 already covered by periodic
                        tested_models += 1
                        tested_keys += 26 ** p
                        base = [0] * p
                        matches = 0
                        for r in range(p):
                            r_ts = [t for t in crib_ts if t % p == r]
                            if r_ts:
                                if prog_type == "prog_block":
                                    cnt = Counter((req_k[t] - d * (t // p)) % 26 for t in r_ts)
                                else:
                                    cnt = Counter((req_k[t] - d * t) % 26 for t in r_ts)
                                b_best, m = cnt.most_common(1)[0]
                                base[r] = b_best
                                matches += m
                            else:
                                base[r] = 0
                        if matches > best_d_matches:
                            # Fill unconstrained residues for fair IoC
                            for r in range(p):
                                if not any(t % p == r for t in crib_ts):
                                    # adjust vals by progressive offset
                                    best_b = 0
                                    best_chi = float("inf")
                                    for b_cand in range(26):
                                        chars = []
                                        for t in range(r, n, p):
                                            step = d * (t // p) if prog_type == "prog_block" else d * t
                                            k_val = (b_cand + step) % 26
                                            chars.append(alphabet[_decrypt_val(ct_vals[t], k_val, mode)])
                                        chi = chi_squared_english("".join(chars))
                                        if chi < best_chi:
                                            best_chi = chi
                                            best_b = b_cand
                                    base[r] = best_b
                            pt_chars = []
                            for t in range(n):
                                step = d * (t // p) if prog_type == "prog_block" else d * t
                                k_val = (base[t % p] + step) % 26
                                pt_chars.append(alphabet[_decrypt_val(ct_vals[t], k_val, mode)])
                            pt = "".join(pt_chars)
                            best_d_matches = matches
                            best_d_entry = {
                                "family": prog_type,
                                "alphabet": alpha_name,
                                "mode": mode,
                                "period": p,
                                "param": f"base={''.join(alphabet[b] for b in base)},d={d}",
                                "dof": p + 1,
                                "matches": matches,
                                "total": len(crib_ts),
                                "pt": pt,
                                "ioc": index_of_coincidence(pt),
                                "chi2": chi_squared_english(pt),
                            }
                    if best_d_entry is not None:
                        _record(best_d_entry)

            # 3. Ciphertext Autokey (primer length p = 1..12)
            for p in range(1, max_period + 1):
                tested_models += 1
                tested_keys += 26 ** p
                primer = [0] * p
                matches = 0
                for t in range(p):
                    if t in crib_pvals:
                        primer[t] = req_k[t]
                        matches += 1
                # t >= p: key is ct_vals[t - p]
                for t in crib_ts:
                    if t >= p:
                        p_dec = _decrypt_val(ct_vals[t], ct_vals[t - p], mode)
                        if p_dec == crib_pvals[t]:
                            matches += 1
                pt_chars = []
                for t in range(n):
                    k_val = primer[t] if t < p else ct_vals[t - p]
                    pt_chars.append(alphabet[_decrypt_val(ct_vals[t], k_val, mode)])
                pt = "".join(pt_chars)
                _record({
                    "family": "autokey_ct",
                    "alphabet": alpha_name,
                    "mode": mode,
                    "period": p,
                    "param": f"p={p}",
                    "dof": sum(1 for t in crib_ts if t < p),
                    "matches": matches,
                    "total": len(crib_ts),
                    "pt": pt,
                    "ioc": index_of_coincidence(pt),
                    "chi2": chi_squared_english(pt),
                })

            # 4. Plaintext Autokey (primer length p = 1..12)
            for p in range(1, max_period + 1):
                tested_models += 1
                tested_keys += 26 ** p
                primer = [0] * p
                total_m = 0
                for r in range(p):
                    best_m = -1
                    best_k0 = 0
                    best_chi = float("inf")
                    for k0 in range(26):
                        k_cur = k0
                        m = 0
                        chain_chars = []
                        for t in range(r, n, p):
                            p_val = _decrypt_val(ct_vals[t], k_cur, mode)
                            chain_chars.append(alphabet[p_val])
                            if t in crib_pvals and p_val == crib_pvals[t]:
                                m += 1
                            k_cur = p_val
                        if m > best_m:
                            best_m = m
                            best_k0 = k0
                            best_chi = chi_squared_english("".join(chain_chars))
                        elif m == best_m:
                            chi = chi_squared_english("".join(chain_chars))
                            if chi < best_chi:
                                best_chi = chi
                                best_k0 = k0
                    primer[r] = best_k0
                    total_m += best_m
                pt_vals = [0] * n
                for r in range(p):
                    k_cur = primer[r]
                    for t in range(r, n, p):
                        p_val = _decrypt_val(ct_vals[t], k_cur, mode)
                        pt_vals[t] = p_val
                        k_cur = p_val
                pt = "".join(alphabet[v] for v in pt_vals)
                _record({
                    "family": "autokey_pt",
                    "alphabet": alpha_name,
                    "mode": mode,
                    "period": p,
                    "param": "".join(alphabet[k] for k in primer),
                    "dof": p,
                    "matches": total_m,
                    "total": len(crib_ts),
                    "pt": pt,
                    "ioc": index_of_coincidence(pt),
                    "chi2": chi_squared_english(pt),
                })

    return {
        "tested_models": tested_models,
        "tested_keys": tested_keys,
        "best_by_period": best_by_period,
        "best_by_family": best_by_family,
        "overall_best": overall_best,
    }


def run_part_a() -> dict:
    even_ct = K4_CIPHERTEXT[0::2]
    odd_ct = K4_CIPHERTEXT[1::2]
    even_cribs = {i // 2: ch for i, ch in CRIB_CHARS.items() if i % 2 == 0}
    odd_cribs = {i // 2: ch for i, ch in CRIB_CHARS.items() if i % 2 == 1}

    even_res = analyze_channel_part_a(even_ct, even_cribs, max_period=12)
    odd_res = analyze_channel_part_a(odd_ct, odd_cribs, max_period=12)

    # Best combined overall (allowing different ciphers/periods on even vs odd)
    eb = even_res["overall_best"]
    ob = odd_res["overall_best"]
    combined_pt = _interleave(eb["pt"], ob["pt"])
    verified_matches, _ = check_cribs(combined_pt)
    assert verified_matches == eb["matches"] + ob["matches"]

    # Also compute best combined per max_period cap (p_even <= P, p_odd <= P)
    # and strictly non-overfitting (low-DoF: p <= 6 for periodic/autokey, p <= 5 for prog)
    by_cap: dict[int, dict] = {}
    for cap in range(1, 13):
        best_e = max(
            (even_res["best_by_period"][p] for p in range(1, cap + 1)),
            key=lambda x: (x["matches"], -x["dof"], x["ioc"], -x["chi2"]),
        )
        best_o = max(
            (odd_res["best_by_period"][p] for p in range(1, cap + 1)),
            key=lambda x: (x["matches"], -x["dof"], x["ioc"], -x["chi2"]),
        )
        pt = _interleave(best_e["pt"], best_o["pt"])
        m, _ = check_cribs(pt)
        by_cap[cap] = {
            "matches": m,
            "even": best_e,
            "odd": best_o,
            "pt": pt,
            "ioc": index_of_coincidence(pt),
            "chi2": chi_squared_english(pt),
        }

    # Best combined by family (even_fam == odd_fam and best mixed across families)
    fam_combos = {}
    for fam in ("periodic", "prog_block", "prog_linear", "autokey_ct", "autokey_pt"):
        fe = even_res["best_by_family"][fam]
        fo = odd_res["best_by_family"][fam]
        pt = _interleave(fe["pt"], fo["pt"])
        fam_combos[fam] = {
            "matches": fe["matches"] + fo["matches"],
            "even": fe,
            "odd": fo,
            "ioc": index_of_coincidence(pt),
            "chi2": chi_squared_english(pt),
        }

    return {
        "even_len": len(even_ct),
        "odd_len": len(odd_ct),
        "even_crib_count": len(even_cribs),
        "odd_crib_count": len(odd_cribs),
        "even_res": even_res,
        "odd_res": odd_res,
        "overall_matches": verified_matches,
        "overall_pt": combined_pt,
        "overall_ioc": index_of_coincidence(combined_pt),
        "overall_chi2": chi_squared_english(combined_pt),
        "by_cap": by_cap,
        "fam_combos": fam_combos,
        "tested_models": even_res["tested_models"] + odd_res["tested_models"],
    }


# =============================================================================
# PART B: Lag-7 (7-Channel) Independent Keystreams
# =============================================================================

def _reconstruct_lag7(channel_pts: list[str]) -> str:
    out = [""] * len(K4_CIPHERTEXT)
    for c, pt in enumerate(channel_pts):
        for t, ch in enumerate(pt):
            out[7 * t + c] = ch
    return "".join(out)


def run_part_b() -> dict:
    channels_ct = [K4_CIPHERTEXT[c::7] for c in range(7)]
    channels_cribs = [
        {i // 7: ch for i, ch in CRIB_CHARS.items() if i % 7 == c}
        for c in range(7)
    ]

    results: dict[str, dict] = {}
    total_tested = 0

    for alpha_name, alphabet in ALPHABETS.items():
        c2i = _char_to_idx(alphabet)
        ch_ct_vals = [[c2i[ch] for ch in ct] for ct in channels_ct]
        ch_crib_vals = [{t: c2i[ch] for t, ch in cr.items()} for cr in channels_cribs]

        # 1. Independent Constant Shift (per channel, testing Vig/Var + Beau)
        for mode_label, modes_sub in (("const_shift_vig_var", ("vig",)), ("const_shift_beau", ("beau",)), ("const_shift_mixed", ("vig", "beau"))):
            ch_pts = []
            ch_matches = []
            ch_params = []
            for c in range(7):
                best = (-1, float("-inf"), "", "")
                for mode in modes_sub:
                    for k in range(26):
                        total_tested += 1
                        pt_v = [_decrypt_val(v, k, mode) for v in ch_ct_vals[c]]
                        m = sum(1 for t, pv in ch_crib_vals[c].items() if pt_v[t] == pv)
                        pt_s = "".join(alphabet[v] for v in pt_v)
                        chi = -chi_squared_english(pt_s)
                        if (m, chi) > (best[0], best[1]):
                            best = (m, chi, pt_s, f"{mode}:{alphabet[k]}")
                ch_matches.append(best[0])
                ch_pts.append(best[2])
                ch_params.append(best[3])
            full_pt = _reconstruct_lag7(ch_pts)
            m_ver, _ = check_cribs(full_pt)
            assert m_ver == sum(ch_matches)
            results[f"{alpha_name}_{mode_label}"] = {
                "matches": m_ver,
                "per_ch": ch_matches,
                "params": ch_params,
                "ioc": index_of_coincidence(full_pt),
                "chi2": chi_squared_english(full_pt),
                "pt": full_pt,
            }

        # 2. Independent Progressive Shift (a + b*t) mod 26
        for mode in MODES:
            ch_pts = []
            ch_matches = []
            ch_params = []
            ch_perfect_counts = []
            for c in range(7):
                best = (-1, float("-inf"), "", "")
                perfect = 0
                crib_n = len(ch_crib_vals[c])
                for a in range(26):
                    for b in range(26):
                        total_tested += 1
                        pt_v = [_decrypt_val(v, (a + b * t) % 26, mode) for t, v in enumerate(ch_ct_vals[c])]
                        m = sum(1 for t, pv in ch_crib_vals[c].items() if pt_v[t] == pv)
                        if m == crib_n:
                            perfect += 1
                        if m >= best[0]:
                            pt_s = "".join(alphabet[v] for v in pt_v)
                            chi = -chi_squared_english(pt_s)
                            if (m, chi) > (best[0], best[1]):
                                best = (m, chi, pt_s, f"({a},{b})")
                ch_matches.append(best[0])
                ch_pts.append(best[2])
                ch_params.append(best[3])
                ch_perfect_counts.append(perfect)
            full_pt = _reconstruct_lag7(ch_pts)
            m_ver, _ = check_cribs(full_pt)
            assert m_ver == sum(ch_matches)
            results[f"{alpha_name}_prog_{mode}"] = {
                "matches": m_ver,
                "per_ch": ch_matches,
                "perfect_per_ch": ch_perfect_counts,
                "params": ch_params,
                "ioc": index_of_coincidence(full_pt),
                "chi2": chi_squared_english(full_pt),
                "pt": full_pt,
            }

        # 3a. Independent Lag-1 Ciphertext Autokey
        for mode in MODES:
            ch_pts = []
            ch_matches = []
            for c in range(7):
                total_tested += 1
                # primer at t=0 doesn't affect cribs (all crib t >= 3)
                pt_v = [_decrypt_val(ch_ct_vals[c][0], 0, mode)]
                for t in range(1, len(ch_ct_vals[c])):
                    pt_v.append(_decrypt_val(ch_ct_vals[c][t], ch_ct_vals[c][t - 1], mode))
                m = sum(1 for t, pv in ch_crib_vals[c].items() if pt_v[t] == pv)
                ch_matches.append(m)
                ch_pts.append("".join(alphabet[v] for v in pt_v))
            full_pt = _reconstruct_lag7(ch_pts)
            m_ver, _ = check_cribs(full_pt)
            assert m_ver == sum(ch_matches)
            results[f"{alpha_name}_autokey_ct_{mode}"] = {
                "matches": m_ver,
                "per_ch": ch_matches,
                "ioc": index_of_coincidence(full_pt),
                "chi2": chi_squared_english(full_pt),
                "pt": full_pt,
            }

        # 3b. Independent Lag-1 Plaintext Autokey
        for mode in MODES:
            ch_pts = []
            ch_matches = []
            ch_params = []
            for c in range(7):
                best = (-1, float("-inf"), "", "")
                for k0 in range(26):
                    total_tested += 1
                    pt_v = []
                    k_cur = k0
                    for v in ch_ct_vals[c]:
                        p_val = _decrypt_val(v, k_cur, mode)
                        pt_v.append(p_val)
                        k_cur = p_val
                    m = sum(1 for t, pv in ch_crib_vals[c].items() if pt_v[t] == pv)
                    if m >= best[0]:
                        pt_s = "".join(alphabet[v] for v in pt_v)
                        chi = -chi_squared_english(pt_s)
                        if (m, chi) > (best[0], best[1]):
                            best = (m, chi, pt_s, alphabet[k0])
                ch_matches.append(best[0])
                ch_pts.append(best[2])
                ch_params.append(best[3])
            full_pt = _reconstruct_lag7(ch_pts)
            m_ver, _ = check_cribs(full_pt)
            assert m_ver == sum(ch_matches)
            results[f"{alpha_name}_autokey_pt_{mode}"] = {
                "matches": m_ver,
                "per_ch": ch_matches,
                "params": ch_params,
                "ioc": index_of_coincidence(full_pt),
                "chi2": chi_squared_english(full_pt),
                "pt": full_pt,
            }

        # 4. Independent Affine Substitution: P = (a * C + b) mod 26 (equivalent to C = (a'*P + b') mod 26)
        ch_pts = []
        ch_matches = []
        ch_params = []
        ch_perfect_counts = []
        for c in range(7):
            best = (-1, float("-inf"), "", "")
            perfect = 0
            crib_n = len(ch_crib_vals[c])
            for a in VALID_AFFINE_A:
                for b in range(26):
                    total_tested += 1
                    pt_v = [(a * v + b) % 26 for v in ch_ct_vals[c]]
                    m = sum(1 for t, pv in ch_crib_vals[c].items() if pt_v[t] == pv)
                    if m == crib_n:
                        perfect += 1
                    if m >= best[0]:
                        pt_s = "".join(alphabet[v] for v in pt_v)
                        chi = -chi_squared_english(pt_s)
                        if (m, chi) > (best[0], best[1]):
                            best = (m, chi, pt_s, f"({a}C+{b})")
            ch_matches.append(best[0])
            ch_pts.append(best[2])
            ch_params.append(best[3])
            ch_perfect_counts.append(perfect)
        full_pt = _reconstruct_lag7(ch_pts)
        m_ver, _ = check_cribs(full_pt)
        assert m_ver == sum(ch_matches)
        results[f"{alpha_name}_affine"] = {
            "matches": m_ver,
            "per_ch": ch_matches,
            "perfect_per_ch": ch_perfect_counts,
            "params": ch_params,
            "ioc": index_of_coincidence(full_pt),
            "chi2": chi_squared_english(full_pt),
            "pt": full_pt,
        }

    return {
        "crib_counts_per_ch": [len(cr) for cr in channels_cribs],
        "results": results,
        "tested": total_tested,
    }


# =============================================================================
# PART C: 7-Character Block Permutation (7! = 5,040) + Shift Models
# =============================================================================

def _max_freq_per_row(arr: np.ndarray) -> np.ndarray:
    """Given (N, M) int array with values in 0..25, return (N,) max value frequency per row."""
    # (N, M, 26) boolean sum -> fast for N=5040, M<=24
    vals = np.arange(26, dtype=np.int16)
    return (arr[:, :, None] == vals[None, None, :]).sum(axis=1).max(axis=1)


def _max_freq_masked(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Given (N, M) int array and (N, M) or (1, M) bool mask, return (N,) max frequency among masked positions."""
    vals = np.arange(26, dtype=np.int16)
    eq = (arr[:, :, None] == vals[None, None, :]) & mask[:, :, None]
    return eq.sum(axis=1).max(axis=1)


def _decrypt_block7_candidate(
    q_perm: tuple[int, ...],
    alphabet: str,
    mode: str,
    order: str,
    key_fn,
) -> str:
    """Decrypt full 97-char K4 given q = p^{-1} (so P[7b+m] pairs with C[7b+q[m]])."""
    c2i = _char_to_idx(alphabet)
    ct_vals = [c2i[ch] for ch in K4_CIPHERTEXT]
    n = len(ct_vals)
    pt_vals = [0] * n
    # Full blocks 0..12
    for b in range(13):
        base = 7 * b
        for m in range(7):
            c_pos = base + q_perm[m]
            p_pos = base + m
            k_pos = c_pos if order == "Perm->Sub" else p_pos
            k_val = key_fn(b, k_pos)
            pt_vals[p_pos] = _decrypt_val(ct_vals[c_pos], k_val, mode)
    # Final 6-char block (b=13, pos 91..96): induced relative order on {0..5}
    # Map m in 0..5 to relative rank of q_perm[m] among {q_perm[0..5]}
    sub_q = [q_perm[m] for m in range(6)]
    sorted_vals = sorted(sub_q)
    rel_q = [sorted_vals.index(v) for v in sub_q]
    base = 91
    for m in range(6):
        c_pos = base + rel_q[m]
        p_pos = base + m
        k_pos = c_pos if order == "Perm->Sub" else p_pos
        k_val = key_fn(13, k_pos)
        pt_vals[p_pos] = _decrypt_val(ct_vals[c_pos], k_val, mode)
    return "".join(alphabet[v] for v in pt_vals)


def run_part_c() -> dict:
    # All 5,040 permutations q = p^{-1} in S_7
    all_q = np.array(list(permutations(range(7))), dtype=np.int16)  # (5040, 7)
    n_perms = all_q.shape[0]

    # Crib positions: 24 fixed (b, m) pairs
    p_pos = np.array(CRIB_POSITIONS, dtype=np.int16)  # (24,)
    b_arr = p_pos // 7  # (24,) -> values in {3, 4, 9, 10}
    m_arr = p_pos % 7   # (24,)

    # For each q in S_7, c_pos[i, u] = 7 * b_arr[u] + q[i, m_arr[u]]
    c_pos = (7 * b_arr[None, :] + all_q[:, m_arr]).astype(np.int16)  # (5040, 24)

    # Block slices in the 24-element crib array:
    # b=3: indices 0..6 (len 7), b=4: 7..12 (len 6), b=9: 13..19 (len 7), b=10: 20..23 (len 4)
    block_slices = [
        np.where(b_arr == 3)[0],
        np.where(b_arr == 4)[0],
        np.where(b_arr == 9)[0],
        np.where(b_arr == 10)[0],
    ]
    assert [len(s) for s in block_slices] == [7, 6, 7, 4]

    summary: dict[str, dict] = {}
    tested_configs = 0

    def _update(category: str, score: int, info: dict) -> None:
        prev = summary.get(category)
        if prev is None or score > prev["best_matches"]:
            summary[category] = {"best_matches": int(score), **info}

    for alpha_name, alphabet in ALPHABETS.items():
        c2i = _char_to_idx(alphabet)
        ct_arr = np.array([c2i[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
        pt_crib = np.array([c2i[CRIB_CHARS[pos]] for pos in CRIB_POSITIONS], dtype=np.int16)

        c_vals = ct_arr[c_pos]  # (5040, 24)

        for mode in MODES:
            if mode == "vig":
                k_req = (c_vals - pt_crib[None, :]) % 26
            elif mode == "beau":
                k_req = (c_vals + pt_crib[None, :]) % 26
            else:  # var
                k_req = (pt_crib[None, :] - c_vals) % 26

            # 1. Constant shift (Perm->Sub == Sub->Perm)
            tested_configs += n_perms
            scores = _max_freq_per_row(k_req)
            idx_best = int(np.argmax(scores))
            _update("constant_shift", int(scores[idx_best]), {
                "alphabet": alpha_name,
                "mode": mode,
                "order": "both",
                "q_perm": tuple(int(x) for x in all_q[idx_best]),
                "perfect_24": int((scores == 24).sum()),
            })

            # 2. Block-dependent arbitrary shift (upper bound for ANY block-only shift)
            tested_configs += n_perms
            b_scores = sum(_max_freq_per_row(k_req[:, sl]) for sl in block_slices)
            idx_best = int(np.argmax(b_scores))
            _update("block_arbitrary_shift", int(b_scores[idx_best]), {
                "alphabet": alpha_name,
                "mode": mode,
                "order": "both",
                "q_perm": tuple(int(x) for x in all_q[idx_best]),
                "perfect_24": int((b_scores == 24).sum()),
            })

            # 3. Block-progressive shift: K(b) = (a + d*b) mod 26, d in 0..25
            best_bp = -1
            best_bp_info = {}
            bp_24 = 0
            for d in range(26):
                tested_configs += n_perms
                adj = (k_req - d * b_arr[None, :]) % 26
                sc = _max_freq_per_row(adj)
                bp_24 += int((sc == 24).sum())
                m_sc = int(sc.max())
                if m_sc > best_bp:
                    idx_b = int(np.argmax(sc))
                    best_bp = m_sc
                    best_bp_info = {
                        "alphabet": alpha_name,
                        "mode": mode,
                        "order": "both",
                        "d": d,
                        "q_perm": tuple(int(x) for x in all_q[idx_b]),
                        "perfect_24": bp_24,
                    }
            best_bp_info["perfect_24"] = bp_24
            _update("block_progressive_shift", best_bp, best_bp_info)

            # 4. Linear-progressive shift: K(pos) = (a + d*pos) mod 26, d in 0..25
            for order, pos_arr in (("Perm->Sub", c_pos), ("Sub->Perm", p_pos[None, :])):
                best_lp = -1
                best_lp_info = {}
                lp_24 = 0
                for d in range(26):
                    tested_configs += n_perms
                    adj = (k_req - d * pos_arr) % 26
                    sc = _max_freq_per_row(adj)
                    lp_24 += int((sc == 24).sum())
                    m_sc = int(sc.max())
                    if m_sc > best_lp:
                        idx_b = int(np.argmax(sc))
                        best_lp = m_sc
                        best_lp_info = {
                            "alphabet": alpha_name,
                            "mode": mode,
                            "order": order,
                            "d": d,
                            "q_perm": tuple(int(x) for x in all_q[idx_b]),
                            "perfect_24": lp_24,
                        }
                best_lp_info["perfect_24"] = lp_24
                _update(f"linear_progressive_{order}", best_lp, best_lp_info)

            # 5. Periodic shift: L = 1..12, both Perm->Sub and Sub->Perm
            for order, pos_arr in (("Perm->Sub", c_pos), ("Sub->Perm", np.broadcast_to(p_pos[None, :], (n_perms, 24)))):
                for L in range(1, 13):
                    tested_configs += n_perms
                    rem = pos_arr % L
                    tot = np.zeros(n_perms, dtype=np.int16)
                    for r in range(L):
                        mask = (rem == r)
                        if mask.any():
                            tot += _max_freq_masked(k_req, mask)
                    idx_b = int(np.argmax(tot))
                    m_sc = int(tot[idx_b])
                    n_24 = int((tot == 24).sum())
                    cat = f"periodic_{order}_L{L}"
                    prev = summary.get(cat)
                    if prev is None or m_sc > prev["best_matches"]:
                        summary[cat] = {
                            "best_matches": m_sc,
                            "alphabet": alpha_name,
                            "mode": mode,
                            "order": order,
                            "L": L,
                            "q_perm": tuple(int(x) for x in all_q[idx_b]),
                            "perfect_24": n_24,
                        }
                    elif prev is not None:
                        prev["perfect_24"] += n_24

    # Evaluate IoC of best candidates in Part C
    # Especially check if any category hit 24/24 or high score
    for cat, info in summary.items():
        q_perm = info["q_perm"]
        alpha = ALPHABETS[info["alphabet"]]
        mode = info["mode"]
        c2i = _char_to_idx(alpha)
        ct_v = [c2i[ch] for ch in K4_CIPHERTEXT]

        if cat == "constant_shift":
            ks = [_req_key(ct_v[7 * (pos // 7) + q_perm[pos % 7]], c2i[CRIB_CHARS[pos]], mode) for pos in CRIB_POSITIONS]
            k_best = Counter(ks).most_common(1)[0][0]
            pt = _decrypt_block7_candidate(q_perm, alpha, mode, "Perm->Sub", lambda b, kp, kb=k_best: kb)
        elif cat == "block_progressive_shift":
            d = info["d"]
            ks = [(_req_key(ct_v[7 * (pos // 7) + q_perm[pos % 7]], c2i[CRIB_CHARS[pos]], mode) - d * (pos // 7)) % 26 for pos in CRIB_POSITIONS]
            a_best = Counter(ks).most_common(1)[0][0]
            pt = _decrypt_block7_candidate(q_perm, alpha, mode, "Perm->Sub", lambda b, kp, ab=a_best, dd=d: (ab + dd * b) % 26)
        elif cat.startswith("linear_progressive_"):
            order = info["order"]
            d = info["d"]
            ks = []
            for pos in CRIB_POSITIONS:
                c_p = 7 * (pos // 7) + q_perm[pos % 7]
                k_p = c_p if order == "Perm->Sub" else pos
                ks.append((_req_key(ct_v[c_p], c2i[CRIB_CHARS[pos]], mode) - d * k_p) % 26)
            a_best = Counter(ks).most_common(1)[0][0]
            pt = _decrypt_block7_candidate(q_perm, alpha, mode, order, lambda b, kp, ab=a_best, dd=d: (ab + dd * kp) % 26)
        elif cat.startswith("periodic_"):
            order = info["order"]
            L = info["L"]
            buckets: dict[int, list[int]] = {r: [] for r in range(L)}
            for pos in CRIB_POSITIONS:
                c_p = 7 * (pos // 7) + q_perm[pos % 7]
                k_p = c_p if order == "Perm->Sub" else pos
                buckets[k_p % L].append(_req_key(ct_v[c_p], c2i[CRIB_CHARS[pos]], mode))
            key = [Counter(buckets[r]).most_common(1)[0][0] if buckets[r] else 0 for r in range(L)]
            pt = _decrypt_block7_candidate(q_perm, alpha, mode, order, lambda b, kp, kk=key, ll=L: kk[kp % ll])
        else:
            # block_arbitrary_shift
            b_keys = {}
            for b in (3, 4, 9, 10):
                ks = [_req_key(ct_v[7 * b + q_perm[pos % 7]], c2i[CRIB_CHARS[pos]], mode) for pos in CRIB_POSITIONS if pos // 7 == b]
                b_keys[b] = Counter(ks).most_common(1)[0][0]
            pt = _decrypt_block7_candidate(q_perm, alpha, mode, "Perm->Sub", lambda b, kp, bk=b_keys: bk.get(b, 0))

        m_ver, _ = check_cribs(pt)
        assert m_ver == info["best_matches"], f"Mismatch in {cat}: {m_ver} vs {info['best_matches']}"
        info["ioc"] = index_of_coincidence(pt)
        info["chi2"] = chi_squared_english(pt)
        info["pt"] = pt

    return {
        "summary": summary,
        "tested_configs": tested_configs,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Experiment H16: Multi-Channel Interleaved (k=2, k=7) & 7-Char Block Perms")
    print("=" * 78)
    print(f"K4 length={len(K4_CIPHERTEXT)}, IoC={index_of_coincidence(K4_CIPHERTEXT):.4f}")

    # --- PART A ---
    t_a0 = time.perf_counter()
    res_a = run_part_a()
    t_a = time.perf_counter() - t_a0
    print(f"\n[PART A] Even/Odd 2-Channel Mixed Ciphers ({t_a:.2f}s, {res_a['tested_models']:,} models)")
    print(f"  Even channel: {res_a['even_len']} chars, {res_a['even_crib_count']} crib chars")
    print(f"  Odd  channel: {res_a['odd_len']} chars, {res_a['odd_crib_count']} crib chars")
    print("  Best combined by max period cap (p_even <= cap, p_odd <= cap):")
    for cap in range(1, 13):
        c = res_a["by_cap"][cap]
        e, o = c["even"], c["odd"]
        print(
            f"    cap<={cap:2d}: {c['matches']:2d}/24 "
            f"(E={e['matches']:2d}/11 {e['family']}/{e['alphabet']}/{e['mode']}/p={e['period']} | "
            f"O={o['matches']:2d}/13 {o['family']}/{o['alphabet']}/{o['mode']}/p={o['period']}) "
            f"IoC={c['ioc']:.4f} chi2={c['chi2']:.1f}"
        )
    print("  Best combined by single family (same family both channels):")
    for fam, fc in res_a["fam_combos"].items():
        print(
            f"    {fam:12s}: {fc['matches']:2d}/24 "
            f"(E={fc['even']['matches']:2d}/11 p={fc['even']['period']}, "
            f"O={fc['odd']['matches']:2d}/13 p={fc['odd']['period']}) "
            f"IoC={fc['ioc']:.4f} chi2={fc['chi2']:.1f}"
        )
    print(f"  Overall Part A Best: {res_a['overall_matches']}/24, IoC={res_a['overall_ioc']:.4f}, chi2={res_a['overall_chi2']:.1f}")
    print(f"    PT: {res_a['overall_pt']}")

    # --- PART B ---
    t_b0 = time.perf_counter()
    res_b = run_part_b()
    t_b = time.perf_counter() - t_b0
    print(f"\n[PART B] Lag-7 (7-Channel) Independent Keystreams ({t_b:.2f}s, {res_b['tested']:,} channel-configs)")
    print(f"  Crib chars per channel (i % 7 = 0..6): {res_b['crib_counts_per_ch']}")
    for name, info in sorted(res_b["results"].items(), key=lambda kv: (-kv[1]["matches"], -kv[1]["ioc"])):
        extra = ""
        if "perfect_per_ch" in info:
            extra = f" perfect_sols/ch={info['perfect_per_ch']}"
        print(
            f"    {name:26s}: {info['matches']:2d}/24 per_ch={info['per_ch']} "
            f"IoC={info['ioc']:.4f} chi2={info['chi2']:.1f}{extra}"
        )
    best_b_name, best_b = max(res_b["results"].items(), key=lambda kv: (kv[1]["matches"], kv[1]["ioc"]))
    print(f"  Overall Part B Best: {best_b_name} -> {best_b['matches']}/24, IoC={best_b['ioc']:.4f}, chi2={best_b['chi2']:.1f}")
    print(f"    PT: {best_b['pt']}")

    # --- PART C ---
    t_c0 = time.perf_counter()
    res_c = run_part_c()
    t_c = time.perf_counter() - t_c0
    print(f"\n[PART C] 7-Char Block Permutation (7! = 5,040) + Shifts ({t_c:.2f}s, {res_c['tested_configs']:,} perm-configs)")
    s_c = res_c["summary"]
    for cat in (
        "constant_shift",
        "block_arbitrary_shift",
        "block_progressive_shift",
        "linear_progressive_Perm->Sub",
        "linear_progressive_Sub->Perm",
    ):
        info = s_c[cat]
        print(
            f"    {cat:30s}: {info['best_matches']:2d}/24 "
            f"({info['alphabet']}/{info['mode']}/{info['order']} q={info['q_perm']} 24s={info['perfect_24']}) "
            f"IoC={info['ioc']:.4f} chi2={info['chi2']:.1f}"
        )
    print("  Periodic shifts (L=1..12) with 7-char block permutations:")
    for order in ("Perm->Sub", "Sub->Perm"):
        line = []
        for L in range(1, 13):
            info = s_c[f"periodic_{order}_L{L}"]
            line.append(f"L{L}={info['best_matches']:2d}(24s:{info['perfect_24']})")
        print(f"    {order:9s}: " + " ".join(line[:6]))
        print(f"    {'':9s}  " + " ".join(line[6:]))

    # Print details for any Part C model reaching >= 18/24
    high_c = [(cat, info) for cat, info in s_c.items() if info["best_matches"] >= 18]
    high_c.sort(key=lambda kv: (-kv[1]["best_matches"], -kv[1]["ioc"]))
    if high_c:
        print("  Top Part C candidates (>= 18/24):")
        for cat, info in high_c[:6]:
            print(
                f"    {cat:24s}: {info['best_matches']:2d}/24 "
                f"({info['alphabet']}/{info['mode']} q={info['q_perm']}) "
                f"IoC={info['ioc']:.4f} chi2={info['chi2']:.1f}"
            )
            print(f"      PT: {info['pt']}")

    elapsed = time.perf_counter() - t0
    print(f"\nTotal runtime: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
