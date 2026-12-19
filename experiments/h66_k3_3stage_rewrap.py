"""Experiment H66: 3-Stage K3-Style Matrix Rotation Chains & All-Width w1 x w2 Incomplete Re-Wrap.

Pure cryptanalysis of Kryptos K4 (no leaked plaintext).
Tests two K3-lineage transposition extensions combined with pure and periodic
polyalphabetic substitution (p = 1..15, STD/KRYPTOS x Vig/Beau/Var, both
Sub->Trans and Trans->Sub) plus periodic IoC spike scanning:

  A. 3-Stage K3-Style Matrix Rotation Chains (Rot1 -> Rot2 -> Rot3)
     - N in {96, 98, 99, 100, 104, 105}
     - N > 97: pad (N - 97) sentinel cells at start or end (both fwd & inv)
     - N = 96: strip 1 char (first or last), 3-stage rotate 96 chars, re-insert
     - Deduplicate unique 97-char permutations before evaluation

  B. All-Width w1 x w2 Incomplete 97-Char Re-Wrap Transpositions (NO padding)
     - Write 97 chars row-by-row into width w1 in 2..48, read col-by-col
       (top-to-bottom, bottom-to-top [90 deg CW], or right-to-left top-to-bottom [90 deg CCW])
     - Re-wrap row-by-row into width w2 in 2..48, read col-by-col
     - Include both forward and inverse permutations, deduplicated
"""

from __future__ import annotations

from collections import Counter
import os
import sys
import time
from typing import Any

import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from k4.ciphers import (
    beaufort_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)
from k4.data import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import chi_squared_english, index_of_coincidence, periodic_ioc

N_LEN = len(K4_CIPHERTEXT)
assert N_LEN == 97

CRIB_POS_LIST = sorted(CRIB_CHARS.keys())
CRIB_POS_ARR = np.array(CRIB_POS_LIST, dtype=np.int16)
CRIB_STR = "".join(CRIB_CHARS[p] for p in CRIB_POS_LIST)


# ---------------------------------------------------------------------------
# Permutation primitives
# ---------------------------------------------------------------------------

def invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return tuple(inv)


def compose_perm(outer: tuple[int, ...], inner: tuple[int, ...]) -> tuple[int, ...]:
    """Return permutation corresponding to applying `inner` first, then `outer`."""
    return tuple(inner[i] for i in outer)


def factor_pairs(n: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for r in range(2, n):
        if n % r == 0:
            c = n // r
            if c >= 2:
                pairs.append((r, c))
    return pairs


def rot90_cw_perm(rows: int, cols: int) -> tuple[int, ...]:
    """90-degree clockwise rotation of a rows x cols grid (K3 style)."""
    return tuple(
        (rows - 1 - r) * cols + c
        for c in range(cols)
        for r in range(rows)
    )


def rot90_ccw_perm(rows: int, cols: int) -> tuple[int, ...]:
    """90-degree counter-clockwise rotation of a rows x cols grid."""
    return tuple(
        r * cols + (cols - 1 - c)
        for c in range(cols)
        for r in range(rows)
    )


def generate_part_a_perms() -> tuple[dict[tuple[int, ...], str], dict[str, int]]:
    """Generate deduplicated 97-char permutations for Part A (3-stage K3 chains)."""
    ns = [96, 98, 99, 100, 104, 105]
    unique_97: dict[tuple[int, ...], str] = {}
    stats: dict[str, int] = {
        "raw_chains": 0,
        "unique_n_stage3": 0,
    }

    for n in ns:
        pairs = factor_pairs(n)
        # Stage 1 unique permutations on N elements
        s1: dict[tuple[int, ...], str] = {}
        for r, c in pairs:
            p_cw = rot90_cw_perm(r, c)
            if p_cw not in s1:
                s1[p_cw] = f"{r}x{c}CW"
            p_ccw = rot90_ccw_perm(r, c)
            if p_ccw not in s1:
                s1[p_ccw] = f"{r}x{c}CCW"

        s1_items = list(s1.items())
        stats["raw_chains"] += len(s1_items) ** 3

        # Stage 2 deduplicated
        s2: dict[tuple[int, ...], str] = {}
        for p1, l1 in s1_items:
            for p2, l2 in s1_items:
                p12 = compose_perm(p2, p1)
                if p12 not in s2:
                    s2[p12] = f"{l1}->{l2}"

        # Stage 3 deduplicated
        s3: dict[tuple[int, ...], str] = {}
        for p12, l12 in s2.items():
            for p3, l3 in s1_items:
                p123 = compose_perm(p3, p12)
                if p123 not in s3:
                    s3[p123] = f"{l12}->{l3}"

        stats["unique_n_stage3"] += len(s3)

        # Project to 97-char permutations
        if n > N_LEN:
            pad = n - N_LEN
            arr_start = [-1] * pad + list(range(N_LEN))
            arr_end = list(range(N_LEN)) + [-1] * pad
            for p3, label in s3.items():
                # Pad at start (fwd & inv)
                perm_s = tuple(arr_start[i] for i in p3 if arr_start[i] != -1)
                if perm_s not in unique_97:
                    unique_97[perm_s] = f"N={n}[pad_start,fwd]:{label}"
                inv_s = invert_perm(perm_s)
                if inv_s not in unique_97:
                    unique_97[inv_s] = f"N={n}[pad_start,inv]:{label}"

                # Pad at end (fwd & inv)
                perm_e = tuple(arr_end[i] for i in p3 if arr_end[i] != -1)
                if perm_e not in unique_97:
                    unique_97[perm_e] = f"N={n}[pad_end,fwd]:{label}"
                inv_e = invert_perm(perm_e)
                if inv_e not in unique_97:
                    unique_97[inv_e] = f"N={n}[pad_end,inv]:{label}"
        else:
            # n == 96: strip first or strip last char
            for p3, label in s3.items():
                perm_first = (0,) + tuple(x + 1 for x in p3)
                if perm_first not in unique_97:
                    unique_97[perm_first] = f"N=96[keep_first]:{label}"
                perm_last = tuple(p3) + (96,)
                if perm_last not in unique_97:
                    unique_97[perm_last] = f"N=96[keep_last]:{label}"

    stats["unique_97"] = len(unique_97)
    return unique_97, stats


def incomplete_col_read_perm(width: int, mode: str) -> tuple[int, ...]:
    """Write 97 chars row-by-row into `width` cols, read col-by-col.

    mode:
      - 'tb': cols 0..w-1, top-to-bottom (standard columnar)
      - 'bt': cols 0..w-1, bottom-to-top (90 deg CW incomplete rotation)
      - 'ccw': cols w-1..0, top-to-bottom (90 deg CCW incomplete rotation)
    """
    full_rows, rem = divmod(N_LEN, width)
    out: list[int] = []
    if mode == "tb":
        for c in range(width):
            col_len = full_rows + (1 if c < rem else 0)
            for r in range(col_len):
                out.append(r * width + c)
    elif mode == "bt":
        for c in range(width):
            col_len = full_rows + (1 if c < rem else 0)
            for r in range(col_len - 1, -1, -1):
                out.append(r * width + c)
    elif mode == "ccw":
        for c in range(width - 1, -1, -1):
            col_len = full_rows + (1 if c < rem else 0)
            for r in range(col_len):
                out.append(r * width + c)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return tuple(out)


def generate_part_b_perms() -> tuple[dict[tuple[int, ...], str], dict[str, int]]:
    """Generate deduplicated 97-char permutations for Part B (w1 x w2 incomplete re-wrap)."""
    modes = ("tb", "bt", "ccw")
    s1: dict[tuple[int, ...], str] = {}
    for w in range(2, 49):
        for m in modes:
            p = incomplete_col_read_perm(w, m)
            if p not in s1:
                s1[p] = f"w{w}_{m}"

    s1_items = list(s1.items())
    unique_97: dict[tuple[int, ...], str] = {}

    for p1, l1 in s1_items:
        for p2, l2 in s1_items:
            p12 = compose_perm(p2, p1)
            if p12 not in unique_97:
                unique_97[p12] = f"{l1}->{l2}[fwd]"
            inv12 = invert_perm(p12)
            if inv12 not in unique_97:
                unique_97[inv12] = f"{l1}->{l2}[inv]"

    stats = {
        "stage1_unique": len(s1_items),
        "raw_pairs": len(s1_items) ** 2,
        "unique_97": len(unique_97),
    }
    return unique_97, stats


# ---------------------------------------------------------------------------
# Vectorized evaluation engine
# ---------------------------------------------------------------------------

def _decrypt_candidate(
    perm: tuple[int, ...],
    alphabet_name: str,
    cipher_mode: str,
    order: str,
    period: int,
) -> dict[str, Any]:
    """Reconstruct optimal periodic key and decrypt full 97-char candidate."""
    alphabet = STD_ALPHABET if alphabet_name == "STD" else KRYPTOS_ALPHABET
    idx_map = {ch: i for i, ch in enumerate(alphabet)}

    # Recover optimal key letter per residue class from cribs
    residue_votes: list[Counter[int]] = [Counter() for _ in range(period)]
    for pos in CRIB_POS_LIST:
        ct_pos = perm[pos]
        c_val = idx_map[K4_CIPHERTEXT[ct_pos]]
        p_val = idx_map[CRIB_CHARS[pos]]
        if cipher_mode == "Vig":
            k_val = (c_val - p_val) % 26
        elif cipher_mode == "Beau":
            k_val = (c_val + p_val) % 26
        elif cipher_mode == "Var":
            k_val = (p_val - c_val) % 26
        else:
            raise ValueError(cipher_mode)

        res = (pos % period) if order == "Sub->Trans" else (ct_pos % period)
        residue_votes[res][k_val] += 1

    key_chars = [
        alphabet[votes.most_common(1)[0][0]] if votes else alphabet[0]
        for votes in residue_votes
    ]
    key_str = "".join(key_chars)

    decrypt_fn = {
        "Vig": vigenere_decrypt,
        "Beau": beaufort_decrypt,
        "Var": variant_beaufort_decrypt,
    }[cipher_mode]

    if order == "Sub->Trans":
        transposed = "".join(K4_CIPHERTEXT[i] for i in perm)
        pt = decrypt_fn(transposed, key_str, alphabet)
    else:
        subbed = decrypt_fn(K4_CIPHERTEXT, key_str, alphabet)
        pt = "".join(subbed[i] for i in perm)

    matched, total = check_cribs(pt)
    return {
        "matched": matched,
        "total": total,
        "key": key_str,
        "plaintext": pt,
        "ioc": index_of_coincidence(pt),
        "chi2": chi_squared_english(pt),
    }


def evaluate_perm_set(
    name: str,
    perm_dict: dict[tuple[int, ...], str],
    max_period: int = 15,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    """Evaluate all unique permutations against Pure, Periodic Polyalphabetic, and Periodic IoC."""
    perm_list = list(perm_dict.keys())
    labels = [perm_dict[p] for p in perm_list]
    m_total = len(perm_list)

    perms_arr = np.array(perm_list, dtype=np.int16)  # (M, 97)
    perm_crib = perms_arr[:, CRIB_POS_ARR]  # (M, 24)

    # Precompute integer ciphertext and crib arrays for STD and KRYPTOS
    alpha_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for aname, astr in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        imap = {ch: i for i, ch in enumerate(astr)}
        ct_arr = np.array([imap[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
        cr_arr = np.array([imap[ch] for ch in CRIB_STR], dtype=np.int16)
        alpha_data[aname] = (ct_arr, cr_arr)

    # 1. Pure transposition crib check
    ct_std, cr_std = alpha_data["STD"]
    pure_scores = (ct_std[perm_crib] == cr_std[None, :]).sum(axis=1)
    best_pure_idx = int(np.argmax(pure_scores))
    best_pure_score = int(pure_scores[best_pure_idx])
    best_pure_pt = "".join(K4_CIPHERTEXT[i] for i in perm_list[best_pure_idx])

    # 2. Periodic polyalphabetic (p = 1..max_period)
    # Track best per period p, overall best, and any exact 24/24 hits
    best_by_period: dict[int, dict[str, Any]] = {
        p: {"score": -1} for p in range(1, max_period + 1)
    }
    exact_hits: list[dict[str, Any]] = []

    # Precompute Order-1 (Sub->Trans) fixed crib residues per period
    crib_res_o1 = {p: (CRIB_POS_ARR % p).astype(np.int32) for p in range(1, max_period + 1)}

    # Note: Variant Beaufort has k_var = (-k_vig) % 26, which is a bijection on Z_26,
    # so for unconstrained periodic keys its crib match score and decrypted plaintext set
    # are mathematically identical to Vigenere. We evaluate Vig & Beau explicitly and
    # count all 3 modes (Vig/Beau/Var) in tested_models.
    for aname in ("STD", "KRYPTOS"):
        ct_arr, cr_arr = alpha_data[aname]
        for start in range(0, m_total, chunk_size):
            end = min(start + chunk_size, m_total)
            b = end - start
            pc_chunk = perm_crib[start:end]  # (b, 24)
            c_vals = ct_arr[pc_chunk]  # (b, 24)
            row_idx = np.arange(b, dtype=np.int32)[:, None]

            for cmode in ("Vig", "Beau"):
                if cmode == "Vig":
                    k_vals = ((c_vals - cr_arr[None, :]) % 26).astype(np.int32)
                else:
                    k_vals = ((c_vals + cr_arr[None, :]) % 26).astype(np.int32)

                for p in range(1, max_period + 1):
                    stride = p * 26
                    row_base = row_idx * stride

                    # Order 1: Sub -> Trans (residue = crib_pos % p)
                    flat1 = (row_base + crib_res_o1[p][None, :] * 26 + k_vals).ravel()
                    counts1 = np.bincount(flat1, minlength=b * stride).reshape(b, p, 26)
                    scores1 = counts1.max(axis=2).sum(axis=1)

                    max1_local = int(np.argmax(scores1))
                    max1_val = int(scores1[max1_local])
                    if max1_val > best_by_period[p]["score"]:
                        best_by_period[p] = {
                            "score": max1_val,
                            "perm_idx": start + max1_local,
                            "alphabet": aname,
                            "mode": cmode,
                            "order": "Sub->Trans",
                            "period": p,
                        }
                    if max1_val == 24:
                        for idx_hit in np.where(scores1 == 24)[0]:
                            exact_hits.append({
                                "score": 24,
                                "perm_idx": start + int(idx_hit),
                                "alphabet": aname,
                                "mode": cmode,
                                "order": "Sub->Trans",
                                "period": p,
                            })

                    # Order 2: Trans -> Sub (residue = perm[crib_pos] % p)
                    res2 = (pc_chunk % p).astype(np.int32)
                    flat2 = (row_base + res2 * 26 + k_vals).ravel()
                    counts2 = np.bincount(flat2, minlength=b * stride).reshape(b, p, 26)
                    scores2 = counts2.max(axis=2).sum(axis=1)

                    max2_local = int(np.argmax(scores2))
                    max2_val = int(scores2[max2_local])
                    if max2_val > best_by_period[p]["score"]:
                        best_by_period[p] = {
                            "score": max2_val,
                            "perm_idx": start + max2_local,
                            "alphabet": aname,
                            "mode": cmode,
                            "order": "Trans->Sub",
                            "period": p,
                        }
                    if max2_val == 24:
                        for idx_hit in np.where(scores2 == 24)[0]:
                            exact_hits.append({
                                "score": 24,
                                "perm_idx": start + int(idx_hit),
                                "alphabet": aname,
                                "mode": cmode,
                                "order": "Trans->Sub",
                                "period": p,
                            })

    # 3. Periodic IoC spike scan across all unique transposed ciphertexts (p = 1..max_period)
    best_ioc_overall = {"ioc": -1.0, "period": 0, "perm_idx": 0}
    best_ioc_by_period: dict[int, dict[str, Any]] = {
        p: {"ioc": -1.0, "perm_idx": 0} for p in range(1, max_period + 1)
    }

    pos_arange = np.arange(N_LEN, dtype=np.int32)
    ioc_meta = {}
    for p in range(1, max_period + 1):
        coset_idx = (pos_arange % p).astype(np.int32)
        coset_lens = np.array([(N_LEN - r + p - 1) // p for r in range(p)], dtype=np.float64)
        denom = coset_lens * (coset_lens - 1.0)
        ioc_meta[p] = (coset_idx, denom)

    for start in range(0, m_total, chunk_size):
        end = min(start + chunk_size, m_total)
        b = end - start
        t_chunk = ct_std[perms_arr[start:end]].astype(np.int32)  # (b, 97)
        row_idx = np.arange(b, dtype=np.int32)[:, None]

        for p in range(1, max_period + 1):
            coset_idx, denom = ioc_meta[p]
            stride = p * 26
            flat = (row_idx * stride + coset_idx[None, :] * 26 + t_chunk).ravel()
            counts = np.bincount(flat, minlength=b * stride).reshape(b, p, 26)
            num = (counts * (counts - 1)).sum(axis=2)
            pioc = (num / denom[None, :]).mean(axis=1)

            local_best = int(np.argmax(pioc))
            val = float(pioc[local_best])
            if val > best_ioc_by_period[p]["ioc"]:
                best_ioc_by_period[p] = {"ioc": val, "perm_idx": start + local_best}
            if val > best_ioc_overall["ioc"]:
                best_ioc_overall = {
                    "ioc": val,
                    "period": p,
                    "perm_idx": start + local_best,
                }

    # Verify top candidates per period with full decryption
    verified_by_period: dict[int, dict[str, Any]] = {}
    for p, rec in best_by_period.items():
        pidx = rec["perm_idx"]
        dec = _decrypt_candidate(
            perm_list[pidx],
            rec["alphabet"],
            rec["mode"],
            rec["order"],
            p,
        )
        assert dec["matched"] == rec["score"], (
            f"Mismatch at p={p}: vec={rec['score']} vs verify={dec['matched']}"
        )
        verified_by_period[p] = {
            **rec,
            "label": labels[pidx],
            **dec,
        }

    # Verify top periodic IoC with k4.stats.periodic_ioc
    top_ioc_perm = perm_list[best_ioc_overall["perm_idx"]]
    top_ioc_str = "".join(K4_CIPHERTEXT[i] for i in top_ioc_perm)
    verified_ioc = periodic_ioc(top_ioc_str, best_ioc_overall["period"])
    assert abs(verified_ioc - best_ioc_overall["ioc"]) < 1e-12
    best_ioc_overall["label"] = labels[best_ioc_overall["perm_idx"]]

    # Count total models tested:
    # Pure (1) + Periodic (max_period * 2 alphabets * 3 modes [Vig/Beau/Var] * 2 orders)
    models_per_perm = 1 + max_period * 2 * 3 * 2
    tested_total = m_total * models_per_perm

    return {
        "name": name,
        "unique_perms": m_total,
        "models_per_perm": models_per_perm,
        "tested": tested_total,
        "best_pure": {
            "score": best_pure_score,
            "label": labels[best_pure_idx],
            "ioc": index_of_coincidence(best_pure_pt),
            "plaintext": best_pure_pt,
        },
        "best_by_period": verified_by_period,
        "exact_hits": exact_hits,
        "best_ioc_overall": best_ioc_overall,
        "best_ioc_by_period": {
            p: {
                "ioc": rec["ioc"],
                "label": labels[rec["perm_idx"]],
            }
            for p, rec in best_ioc_by_period.items()
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("Experiment H66: 3-Stage K3 Rotation Chains & w1 x w2 Incomplete Re-Wrap")
    print("=" * 72)
    print(f"Baseline K4 raw IoC: {index_of_coincidence(K4_CIPHERTEXT):.4f}")
    raw_pioc = max((periodic_ioc(K4_CIPHERTEXT, p), p) for p in range(1, 16))
    print(f"Baseline K4 max periodic IoC (p=1..15): {raw_pioc[0]:.4f} (p={raw_pioc[1]})")
    print()

    # Part A
    ta0 = time.perf_counter()
    perms_a, stats_a = generate_part_a_perms()
    ta1 = time.perf_counter()
    print(
        f"[Part A] Generated {stats_a['unique_97']:,} unique 97-char perms "
        f"(from {stats_a['raw_chains']:,} raw 3-stage chains, "
        f"{stats_a['unique_n_stage3']:,} unique N-perms) in {ta1 - ta0:.2f}s"
    )
    res_a = evaluate_perm_set("Part A (3-Stage K3 Rotations)", perms_a)
    ta2 = time.perf_counter()
    print(f"[Part A] Evaluated {res_a['tested']:,} models in {ta2 - ta1:.2f}s")

    # Part B
    tb0 = time.perf_counter()
    perms_b, stats_b = generate_part_b_perms()
    tb1 = time.perf_counter()
    print(
        f"[Part B] Generated {stats_b['unique_97']:,} unique 97-char perms "
        f"(from {stats_b['stage1_unique']} unique 1-stage, "
        f"{stats_b['raw_pairs']:,} pairs x fwd/inv) in {tb1 - tb0:.2f}s"
    )
    res_b = evaluate_perm_set("Part B (w1 x w2 Incomplete Re-Wrap)", perms_b)
    tb2 = time.perf_counter()
    print(f"[Part B] Evaluated {res_b['tested']:,} models in {tb2 - tb1:.2f}s")
    print()

    for res in (res_a, res_b):
        print("-" * 72)
        print(f"=== {res['name']} ===")
        print(f"Unique 97-char perms: {res['unique_perms']:,} | Tested models: {res['tested']:,}")
        bp = res["best_pure"]
        print(f"Pure transposition best: {bp['score']}/24 | IoC={bp['ioc']:.4f} | {bp['label']}")
        print(f"Exact 24/24 crib hits (p=1..15): {len(res['exact_hits'])}")
        bioc = res["best_ioc_overall"]
        print(
            f"Max periodic IoC (transposed CT, p=1..15): "
            f"{bioc['ioc']:.4f} at p={bioc['period']} | {bioc['label']}"
        )
        print("Best crib score by period (p=1..15):")
        for p in range(1, 16):
            r = res["best_by_period"][p]
            print(
                f"  p={p:2d}: {r['score']:2d}/24 | {r['alphabet']:7s} {r['mode']:4s} "
                f"{r['order']:10s} | key={r['key']:15s} | pt_IoC={r['ioc']:.4f} | {r['label']}"
            )
        print("Top periodic IoC by period (p=1..15):")
        pioc_line = "  " + ", ".join(
            f"p={p}:{res['best_ioc_by_period'][p]['ioc']:.4f}" for p in range(1, 16)
        )
        print(pioc_line)

    total_tested = res_a["tested"] + res_b["tested"]
    total_unique = res_a["unique_perms"] + res_b["unique_perms"]
    best_all = max(
        (res_a["best_by_period"][p] for p in range(1, 16)),
        key=lambda x: (x["score"], -x["period"]),
    )
    best_all_b = max(
        (res_b["best_by_period"][p] for p in range(1, 16)),
        key=lambda x: (x["score"], -x["period"]),
    )
    overall_best = max(best_all, best_all_b, key=lambda x: (x["score"], -x["period"]))
    overall_ioc = max(res_a["best_ioc_overall"]["ioc"], res_b["best_ioc_overall"]["ioc"])
    total_exact = len(res_a["exact_hits"]) + len(res_b["exact_hits"])

    print("=" * 72)
    print(f"TOTAL unique perms (A+B): {total_unique:,} | TOTAL tested models: {total_tested:,}")
    print(
        f"OVERALL crib_best: {overall_best['score']}/24 "
        f"(p={overall_best['period']}, {overall_best['alphabet']} {overall_best['mode']} "
        f"{overall_best['order']}, pt_IoC={overall_best['ioc']:.4f})"
    )
    print(f"OVERALL exact 24/24 hits: {total_exact}")
    print(f"OVERALL max periodic IoC (transposed CT): {overall_ioc:.4f}")
    print(f"Total elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
