#!/usr/bin/env python3
"""Exact audit of ciphertext-driven single-trigger subset schedules (|S| in 1..5,
n in 3..8) on K4, with full optimized null (B=199 same-count shuffles) and
universal single preceding-letter table obstructions.

Run from project root with:
    python -m experiments.trigger_masks.trigger_mask_audit
"""

from __future__ import annotations

import os

# Strictly cap BLAS/OpenMP threads to <= 2 before importing NumPy.
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import math
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

import numpy as np

from k4.data import CRIBS, K4_CIPHERTEXT, STD_ALPHABET

CRIB1_START = 21  # 1-indexed 22..34 ("EASTNORTHEAST", len 13)
CRIB1_PT = CRIBS[21]
CRIB2_START = 63  # 1-indexed 64..74 ("BERLINCLOCK", len 11)
CRIB2_PT = CRIBS[63]

# Canonical ordered 24 crib positions: 0..12 = Crib 1 (21..33), 13..23 = Crib 2 (63..73)
CRIB_POSITIONS: list[int] = list(range(CRIB1_START, CRIB1_START + len(CRIB1_PT))) + list(
    range(CRIB2_START, CRIB2_START + len(CRIB2_PT))
)
CRIB_PT_24: str = CRIB1_PT + CRIB2_PT
TRAIN_SLICE = slice(13, 24)  # BERLINCLOCK (11 chars)
HOLDOUT_SLICE = slice(0, 13)  # EASTNORTHEAST (13 chars)

CARDINALITIES = [1, 2, 3, 4, 5]
TABLE_COUNTS = [3, 4, 5, 6, 7, 8]
ALPHA_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}


# ---------------------------------------------------------------------------
# Mask table construction (83,681 subsets of size 1..5)
# ---------------------------------------------------------------------------

def build_mask_matrix() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Return (M, size_slices) where M is (83681, 26) uint8 indicator matrix."""
    rows: list[np.ndarray] = []
    size_slices: list[tuple[int, int, int]] = []
    offset = 0
    for k in CARDINALITIES:
        count = math.comb(26, k)
        block = np.zeros((count, 26), dtype=np.uint8)
        for idx, comb in enumerate(combinations(range(26), k)):
            for c in comb:
                block[idx, c] = 1
        rows.append(block)
        size_slices.append((k, offset, offset + count))
        offset += count
    M = np.vstack(rows)
    assert M.shape == (83681, 26)
    return M, size_slices


def mask_row_to_str(row: np.ndarray) -> str:
    return "".join(STD_ALPHABET[i] for i in range(26) if row[i])


# ---------------------------------------------------------------------------
# Prefix-count matrix and cached interval tests
# ---------------------------------------------------------------------------

def prefix_counts_24(ct: str) -> np.ndarray:
    """Return P of shape (26, 24) uint8 where P[c, u] = count of letter c in ct[:CRIB_POSITIONS[u]]."""
    # Cumulative counts at every position 0..97
    cum = np.zeros((26, len(ct) + 1), dtype=np.uint8)
    for i, ch in enumerate(ct):
        cum[:, i + 1] = cum[:, i]
        cum[ALPHA_IDX[ch], i + 1] += 1
    return cum[:, CRIB_POSITIONS].copy()


def build_pair_structures(ct: str) -> dict:
    """Precompute conflict-pair and match-pair interval matrices for a given ciphertext."""
    P24 = prefix_counts_24(ct)  # (26, 24)
    ct24 = "".join(ct[pos] for pos in CRIB_POSITIONS)

    train_conflicts: list[tuple[int, int]] = []
    holdout_conflicts: list[tuple[int, int]] = []
    cross_conflicts: list[tuple[int, int]] = []

    # For holdout scoring: pairs (u in 0..12, v in 13..23) where ct24[u] == ct24[v]
    match_pairs_exact: list[tuple[int, int]] = []  # pt[u]==pt[v] and ct[u]==ct[v]
    match_pairs_bad_back: list[tuple[int, int]] = []  # ct[u]==ct[v] and pt[u]!=pt[v]

    for u in range(24):
        for v in range(u + 1, 24):
            p_eq = CRIB_PT_24[u] == CRIB_PT_24[v]
            c_eq = ct24[u] == ct24[v]
            if p_eq != c_eq:
                if u >= 13 and v >= 13:
                    train_conflicts.append((u, v))
                elif u < 13 and v < 13:
                    holdout_conflicts.append((u, v))
                else:
                    cross_conflicts.append((u, v))
            if u < 13 and v >= 13 and c_eq:
                if p_eq:
                    match_pairs_exact.append((u, v))
                else:
                    match_pairs_bad_back.append((u, v))

    def diff_matrix(pairs: list[tuple[int, int]]) -> np.ndarray:
        if not pairs:
            return np.zeros((26, 0), dtype=np.uint8)
        cols = [P24[:, v] - P24[:, u] for u, v in pairs]
        return np.stack(cols, axis=1).astype(np.uint8)

    return {
        "P24": P24,
        "ct24": ct24,
        "train_conflicts": train_conflicts,
        "holdout_conflicts": holdout_conflicts,
        "cross_conflicts": cross_conflicts,
        "D_train": diff_matrix(train_conflicts),
        "D_holdout": diff_matrix(holdout_conflicts),
        "D_cross": diff_matrix(cross_conflicts),
        "match_pairs_exact": match_pairs_exact,
        "match_pairs_bad_back": match_pairs_bad_back,
        "D_exact": diff_matrix(match_pairs_exact),
        "D_bad_back": diff_matrix(match_pairs_bad_back),
    }


def evaluate_ciphertext_vectorized(
    M: np.ndarray,
    ct: str,
    collect_schedules: bool = False,
    size_slices: list[tuple[int, int, int]] | None = None,
) -> dict:
    """Evaluate all 83,681 masks x 6 table counts (502,086 pairs) on ct."""
    st = build_pair_structures(ct)
    n_masks = M.shape[0]

    # Precompute interval count matrices once per ciphertext
    I_train = M @ st["D_train"] if st["D_train"].shape[1] else np.zeros((n_masks, 0), dtype=np.uint8)
    I_holdout = M @ st["D_holdout"] if st["D_holdout"].shape[1] else np.zeros((n_masks, 0), dtype=np.uint8)
    I_cross = M @ st["D_cross"] if st["D_cross"].shape[1] else np.zeros((n_masks, 0), dtype=np.uint8)
    I_exact = M @ st["D_exact"] if st["D_exact"].shape[1] else np.zeros((n_masks, 0), dtype=np.uint8)
    I_bad_back = M @ st["D_bad_back"] if st["D_bad_back"].shape[1] else np.zeros((n_masks, 0), dtype=np.uint8)

    V24 = (M @ st["P24"]) if collect_schedules else None

    exact_u_indices = [u for u, _ in st["match_pairs_exact"]]

    max_joint_forced_correct = 0
    max_train_zero_err_correct = 0
    total_joint_masks = 0
    total_train_masks = 0
    total_holdout_masks = 0

    per_size_n: list[dict] = []
    k4_survivor_examples: list[dict] = []
    joint_schedules_all: set[tuple[int, tuple[int, ...]]] = set()
    train_schedules_all_24: set[tuple[int, tuple[int, ...]]] = set()
    train_schedules_all_11: set[tuple[int, tuple[int, ...]]] = set()

    for n in TABLE_COUNTS:
        train_ok = ((I_train % n) != 0).all(axis=1) if I_train.shape[1] else np.ones(n_masks, dtype=bool)
        holdout_ok = ((I_holdout % n) != 0).all(axis=1) if I_holdout.shape[1] else np.ones(n_masks, dtype=bool)
        cross_ok = ((I_cross % n) != 0).all(axis=1) if I_cross.shape[1] else np.ones(n_masks, dtype=bool)
        joint_ok = train_ok & holdout_ok & cross_ok

        total_train_masks += int(train_ok.sum())
        total_holdout_masks += int(holdout_ok.sum())
        total_joint_masks += int(joint_ok.sum())

        # Compute forced_correct for jointly compatible masks
        joint_idx = np.flatnonzero(joint_ok)
        if joint_idx.size > 0 and I_exact.shape[1] > 0:
            hits = (I_exact[joint_idx] % n) == 0  # (m, num_exact_pairs)
            # Count distinct holdout positions u in 0..12 that are hit
            if len(set(exact_u_indices)) == len(exact_u_indices):
                scores = hits.sum(axis=1)
            else:
                u_unique = sorted(set(exact_u_indices))
                per_u = np.zeros((joint_idx.size, len(u_unique)), dtype=bool)
                for col_i, u in enumerate(exact_u_indices):
                    per_u[:, u_unique.index(u)] |= hits[:, col_i]
                scores = per_u.sum(axis=1)
            n_max_joint = int(scores.max())
            if n_max_joint > max_joint_forced_correct:
                max_joint_forced_correct = n_max_joint
        else:
            scores = np.zeros(joint_idx.size, dtype=np.int32)

        # Secondary score: train-compatible with zero backward errors
        train_idx = np.flatnonzero(train_ok)
        if train_idx.size > 0 and I_exact.shape[1] > 0:
            if I_bad_back.shape[1] > 0:
                zero_bad = ((I_bad_back[train_idx] % n) != 0).all(axis=1)
                cand_idx = train_idx[zero_bad]
            else:
                cand_idx = train_idx
            if cand_idx.size > 0:
                hits_t = (I_exact[cand_idx] % n) == 0
                if len(set(exact_u_indices)) == len(exact_u_indices):
                    t_scores = hits_t.sum(axis=1)
                else:
                    u_unique = sorted(set(exact_u_indices))
                    per_u = np.zeros((cand_idx.size, len(u_unique)), dtype=bool)
                    for col_i, u in enumerate(exact_u_indices):
                        per_u[:, u_unique.index(u)] |= hits_t[:, col_i]
                    t_scores = per_u.sum(axis=1)
                n_max_train = int(t_scores.max())
                if n_max_train > max_train_zero_err_correct:
                    max_train_zero_err_correct = n_max_train

        if collect_schedules and size_slices is not None:
            assert V24 is not None
            S24 = V24 % n  # (83681, 24)
            # Deduplicate train witnesses (11-pos and 24-pos schedules)
            for idx in train_idx:
                sched24 = tuple(int(x) for x in S24[idx])
                train_schedules_all_24.add((n, sched24))
                train_schedules_all_11.add((n, sched24[13:]))

            score_by_idx = {int(idx): int(sc) for idx, sc in zip(joint_idx, scores)}

            for k, lo, hi in size_slices:
                j_sub = joint_idx[(joint_idx >= lo) & (joint_idx < hi)]
                t_sub = int(train_ok[lo:hi].sum())
                h_sub = int(holdout_ok[lo:hi].sum())
                sched_groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
                rel_sched_groups: set[tuple[int, ...]] = set()
                max_sc_kn = 0
                for idx in j_sub:
                    sched24 = tuple(int(x) for x in S24[idx])
                    sched_groups[sched24].append(int(idx))
                    joint_schedules_all.add((n, sched24))
                    base = sched24[0]
                    rel_sched_groups.add(tuple((x - base) % n for x in sched24))
                    sc = score_by_idx[int(idx)]
                    if sc > max_sc_kn:
                        max_sc_kn = sc

                # Record representative examples for small surviving groups
                if len(j_sub) > 0 and len(k4_survivor_examples) < 12:
                    rep_sched = next(iter(sched_groups))
                    rep_idx = sched_groups[rep_sched][0]
                    k4_survivor_examples.append(
                        {
                            "size_k": k,
                            "tables_n": n,
                            "mask": mask_row_to_str(M[rep_idx]),
                            "group_size": len(sched_groups[rep_sched]),
                            "forced_correct": score_by_idx[rep_idx],
                            "schedule_24": list(rep_sched),
                        }
                    )

                per_size_n.append(
                    {
                        "size_k": k,
                        "tables_n": n,
                        "total_masks": hi - lo,
                        "train_compatible_masks": t_sub,
                        "holdout_compatible_masks": h_sub,
                        "joint_compatible_masks": int(j_sub.size),
                        "distinct_joint_schedules_24": len(sched_groups),
                        "distinct_joint_schedules_24_mod_shift": len(rel_sched_groups),
                        "max_forced_correct": max_sc_kn,
                    }
                )

    res = {
        "total_mask_table_pairs": n_masks * len(TABLE_COUNTS),
        "total_train_compatible_pairs": total_train_masks,
        "total_holdout_compatible_pairs": total_holdout_masks,
        "total_joint_compatible_pairs": total_joint_masks,
        "max_joint_forced_correct": max_joint_forced_correct,
        "max_train_zero_err_correct": max_train_zero_err_correct,
    }
    if collect_schedules:
        res["distinct_joint_schedules_24_total"] = len(joint_schedules_all)
        res["distinct_train_schedules_24_total"] = len(train_schedules_all_24)
        res["distinct_train_schedules_11_total"] = len(train_schedules_all_11)
        res["per_size_n"] = per_size_n
        res["survivor_examples"] = k4_survivor_examples
    return res


# ---------------------------------------------------------------------------
# Independent direct simulator + bijection checker (for validation)
# ---------------------------------------------------------------------------

def direct_bijection_check(ct: str, subset_chars: set[str], n: int) -> tuple[bool, bool, bool, int]:
    """Independent step-by-step post-update simulation + dict bijection check.

    Returns (train_ok, holdout_ok, joint_ok, forced_correct_if_joint).
    """
    phase = 0
    phases = []
    for ch in ct:
        phases.append(phase)
        if ch in subset_chars:
            phase = (phase + 1) % n

    def check_positions(positions: list[int], pt_str: str) -> tuple[bool, dict[tuple[int, str], str]]:
        fwd: dict[tuple[int, str], str] = {}
        bwd: dict[tuple[int, str], str] = {}
        for pos, p in zip(positions, pt_str, strict=True):
            t = phases[pos]
            c = ct[pos]
            if fwd.setdefault((t, p), c) != c:
                return False, bwd
            if bwd.setdefault((t, c), p) != p:
                return False, bwd
        return True, bwd

    c2_pos = list(range(CRIB2_START, CRIB2_START + len(CRIB2_PT)))
    c1_pos = list(range(CRIB1_START, CRIB1_START + len(CRIB1_PT)))
    train_ok, train_bwd = check_positions(c2_pos, CRIB2_PT)
    holdout_ok, _ = check_positions(c1_pos, CRIB1_PT)
    joint_ok, _ = check_positions(c2_pos + c1_pos, CRIB2_PT + CRIB1_PT)

    forced_correct = 0
    if joint_ok:
        for pos, p in zip(c1_pos, CRIB1_PT, strict=True):
            if train_bwd.get((phases[pos], ct[pos])) == p:
                forced_correct += 1
    return train_ok, holdout_ok, joint_ok, forced_correct


def validate_algorithms_and_generated_ciphers(
    M: np.ndarray, size_slices: list[tuple[int, int, int]]
) -> dict:
    """Validate:
    1. Exact equivalence between vectorized interval conflict-pair algorithm and
       independent direct step-by-step bijection checker on:
       - ALL 17,706 (S, n) pairs for k in 1..3,
       - ALL K4 jointly compatible masks for k in 4..5,
       - 2,000 randomly sampled (S, n) pairs for k in 4..5.
    2. 90 synthetic generated ciphers (3 trials x 5 sizes x 6 table counts) with
       post-update ciphertext-driven encryption/decryption round-trip and zero
       false exclusions under both algorithms.
    """
    st = build_pair_structures(K4_CIPHERTEXT)
    n_masks = M.shape[0]
    I_train = M @ st["D_train"]
    I_holdout = M @ st["D_holdout"]
    I_cross = M @ st["D_cross"]
    I_exact = M @ st["D_exact"]

    # 1. Cross-algorithm equivalence
    rng = Random(20261207)
    checked_pairs = 0
    mismatches = 0

    k123_end = size_slices[2][2]  # 26 + 325 + 2600 = 2951
    for n in TABLE_COUNTS:
        t_ok = ((I_train % n) != 0).all(axis=1)
        h_ok = ((I_holdout % n) != 0).all(axis=1)
        c_ok = ((I_cross % n) != 0).all(axis=1)
        j_ok = t_ok & h_ok & c_ok

        # All k=1..3 + all k=4..5 survivors + 350 random k=4..5 masks per n
        indices_to_check = set(range(k123_end))
        indices_to_check.update(int(i) for i in np.flatnonzero(j_ok) if i >= k123_end)
        for _ in range(350):
            indices_to_check.add(rng.randrange(k123_end, n_masks))

        for idx in indices_to_check:
            s_chars = {STD_ALPHABET[c] for c in range(26) if M[idx, c]}
            dt, dh, dj, dfc = direct_bijection_check(K4_CIPHERTEXT, s_chars, n)
            vfc = int(((I_exact[idx] % n) == 0).sum()) if j_ok[idx] and I_exact.shape[1] else 0
            if (dt != bool(t_ok[idx])) or (dh != bool(h_ok[idx])) or (dj != bool(j_ok[idx])) or (dj and dfc != vfc):
                mismatches += 1
            checked_pairs += 1

    assert mismatches == 0, f"Cross-algorithm mismatches: {mismatches}"

    # 2. Synthetic generated ciphers across all (k=1..5, n=3..8)
    syn_total = 0
    syn_roundtrip_ok = 0
    syn_direct_ok = 0
    syn_vec_ok = 0

    # Map subset frozenset -> row index in M
    for k, lo, hi in size_slices:
        for n in TABLE_COUNTS:
            for _ in range(3):
                syn_total += 1
                row_idx = rng.randrange(lo, hi)
                s_chars = {STD_ALPHABET[c] for c in range(26) if M[row_idx, c]}

                prefix = "".join(rng.choice(STD_ALPHABET) for _ in range(CRIB1_START))
                middle = "".join(rng.choice(STD_ALPHABET) for _ in range(CRIB2_START - (CRIB1_START + len(CRIB1_PT))))
                suffix = "".join(rng.choice(STD_ALPHABET) for _ in range(97 - (CRIB2_START + len(CRIB2_PT))))
                pt = prefix + CRIB1_PT + middle + CRIB2_PT + suffix

                tables = []
                inv_tables = []
                for _t in range(n):
                    perm = list(STD_ALPHABET)
                    rng.shuffle(perm)
                    tables.append(dict(zip(STD_ALPHABET, perm)))
                    inv_tables.append(dict(zip(perm, STD_ALPHABET)))

                # Encrypt (causal post-update)
                phase = 0
                ct_chars = []
                for p in pt:
                    c = tables[phase][p]
                    ct_chars.append(c)
                    if c in s_chars:
                        phase = (phase + 1) % n
                ct = "".join(ct_chars)

                # Decrypt (causal post-update)
                phase = 0
                pt_dec_chars = []
                for c in ct:
                    pt_dec_chars.append(inv_tables[phase][c])
                    if c in s_chars:
                        phase = (phase + 1) % n
                assert "".join(pt_dec_chars) == pt
                syn_roundtrip_ok += 1

                # Direct check
                _, _, dj, _ = direct_bijection_check(ct, s_chars, n)
                assert dj
                syn_direct_ok += 1

                # Vectorized interval conflict-pair check for this exact row
                st_syn = build_pair_structures(ct)
                row_vec = M[row_idx : row_idx + 1]
                ok_t = ((row_vec @ st_syn["D_train"]) % n != 0).all() if st_syn["D_train"].shape[1] else True
                ok_h = ((row_vec @ st_syn["D_holdout"]) % n != 0).all() if st_syn["D_holdout"].shape[1] else True
                ok_c = ((row_vec @ st_syn["D_cross"]) % n != 0).all() if st_syn["D_cross"].shape[1] else True
                assert bool(ok_t and ok_h and ok_c)
                syn_vec_ok += 1

    return {
        "cross_algorithm_checked_pairs": checked_pairs,
        "cross_algorithm_mismatches": mismatches,
        "synthetic_ciphers_total": syn_total,
        "synthetic_roundtrip_ok": syn_roundtrip_ok,
        "synthetic_direct_bijection_ok": syn_direct_ok,
        "synthetic_vectorized_conflict_pair_ok": syn_vec_ok,
    }


# ---------------------------------------------------------------------------
# Universal single preceding-letter keyed table obstructions
# ---------------------------------------------------------------------------

def universal_preceding_letter_obstructions() -> dict:
    """Verify universal obstructions for single preceding CT or PT letter keyed tables
    directly against k4.data, reporting both 0-indexed and 1-indexed positions.
    """
    cribs_list = [
        (pos, CRIB_PT_24[i], K4_CIPHERTEXT[pos])
        for i, pos in enumerate(CRIB_POSITIONS)
    ]
    pt_by_pos = {pos: p for pos, p, _ in cribs_list}

    # 1. Single preceding CT letter: table[i] = C[i-1]
    ct_obstructions = []
    for (p1, pt1, ct1), (p2, pt2, ct2) in combinations(cribs_list, 2):
        prev1 = K4_CIPHERTEXT[p1 - 1]
        prev2 = K4_CIPHERTEXT[p2 - 1]
        if prev1 == prev2 and ((pt1 == pt2) != (ct1 == ct2)):
            ct_obstructions.append(
                {
                    "zero_indexed_pair": [p1, p2],
                    "one_indexed_pair": [p1 + 1, p2 + 1],
                    "preceding_ct_letter": prev1,
                    "preceding_one_indexed_positions": [p1, p2],
                    "mapping_1": f"{pt1}->{ct1}",
                    "mapping_2": f"{pt2}->{ct2}",
                    "conflict_type": "forward_pt_collision" if pt1 == pt2 else "backward_ct_collision",
                }
            )

    # 2. Single preceding PT letter: table[i] = P[i-1] (only pairs where P[i-1] is inside cribs)
    pt_obstructions = []
    known_prev_pt = [
        (pos, p, c, pt_by_pos[pos - 1])
        for pos, p, c in cribs_list
        if (pos - 1) in pt_by_pos
    ]
    for (p1, pt1, ct1, prev1), (p2, pt2, ct2, prev2) in combinations(known_prev_pt, 2):
        if prev1 == prev2 and ((pt1 == pt2) != (ct1 == ct2)):
            pt_obstructions.append(
                {
                    "zero_indexed_pair": [p1, p2],
                    "one_indexed_pair": [p1 + 1, p2 + 1],
                    "preceding_pt_letter": prev1,
                    "preceding_one_indexed_positions": [p1, p2],
                    "mapping_1": f"{pt1}->{ct1}",
                    "mapping_2": f"{pt2}->{ct2}",
                    "conflict_type": "forward_pt_collision" if pt1 == pt2 else "backward_ct_collision",
                }
            )

    # Also record verified adjacent ciphertext doublets (checking 0-idx 25 vs 26 = 1-idx 26 vs 27)
    adjacent_doublets = []
    for (p1, pt1, ct1), (p2, pt2, ct2) in zip(cribs_list, cribs_list[1:]):
        if p2 == p1 + 1 and ct1 == ct2 and pt1 != pt2:
            adjacent_doublets.append(
                {
                    "zero_indexed_pair": [p1, p2],
                    "one_indexed_pair": [p1 + 1, p2 + 1],
                    "mapping_1": f"{pt1}->{ct1}",
                    "mapping_2": f"{pt2}->{ct2}",
                }
            )

    return {
        "preceding_ct_keyed_tables": ct_obstructions,
        "preceding_pt_keyed_tables": pt_obstructions,
        "adjacent_ct_doublets_in_cribs": adjacent_doublets,
    }


# ---------------------------------------------------------------------------
# Full optimized null (199 full same-count shuffles)
# ---------------------------------------------------------------------------

def run_full_optimized_null(M: np.ndarray, trials: int = 199, seed: int = 20261207) -> dict:
    rng = Random(seed)
    t0 = time.perf_counter()

    joint_forced_hist = Counter()
    train_zero_err_hist = Counter()
    joint_any_survivor_trials = 0
    joint_pair_counts: list[int] = []

    for _ in range(trials):
        chars = list(K4_CIPHERTEXT)
        rng.shuffle(chars)
        shuf = "".join(chars)
        r = evaluate_ciphertext_vectorized(M, shuf, collect_schedules=False)
        joint_forced_hist[r["max_joint_forced_correct"]] += 1
        train_zero_err_hist[r["max_train_zero_err_correct"]] += 1
        if r["total_joint_compatible_pairs"] > 0:
            joint_any_survivor_trials += 1
        joint_pair_counts.append(r["total_joint_compatible_pairs"])

    elapsed = time.perf_counter() - t0
    joint_pair_counts_sorted = sorted(joint_pair_counts)
    return {
        "seed": seed,
        "trials": trials,
        "denominator_trials_plus_1": trials + 1,
        "elapsed_seconds": round(elapsed, 2),
        "joint_forced_correct_histogram": {str(k): v for k, v in sorted(joint_forced_hist.items())},
        "train_zero_err_correct_histogram": {str(k): v for k, v in sorted(train_zero_err_hist.items())},
        "trials_with_any_joint_survivor": joint_any_survivor_trials,
        "joint_compatible_pairs_summary": {
            "min": joint_pair_counts_sorted[0],
            "median": joint_pair_counts_sorted[trials // 2],
            "mean": round(sum(joint_pair_counts) / trials, 2),
            "max": joint_pair_counts_sorted[-1],
        },
        "joint_pair_counts_raw": joint_pair_counts,
    }


def main() -> None:
    t_start = time.perf_counter()
    M, size_slices = build_mask_matrix()

    k4_res = evaluate_ciphertext_vectorized(M, K4_CIPHERTEXT, collect_schedules=True, size_slices=size_slices)
    val_res = validate_algorithms_and_generated_ciphers(M, size_slices)
    obs_res = universal_preceding_letter_obstructions()
    null_res = run_full_optimized_null(M, trials=199, seed=20261207)

    # Compute exact empirical p-values against B=199 full same-count shuffles (denominator = 200)
    B = null_res["trials"]
    denom = B + 1
    obs_jfc = k4_res["max_joint_forced_correct"]
    obs_tzc = k4_res["max_train_zero_err_correct"]
    obs_jpairs = k4_res["total_joint_compatible_pairs"]

    ge_jfc = sum(v for k, v in null_res["joint_forced_correct_histogram"].items() if int(k) >= obs_jfc)
    ge_tzc = sum(v for k, v in null_res["train_zero_err_correct_histogram"].items() if int(k) >= obs_tzc)
    ge_jpairs = sum(1 for x in null_res["joint_pair_counts_raw"] if x >= obs_jpairs)

    # Remove raw array from JSON to keep JSON compact
    null_compact = {k: v for k, v in null_res.items() if k != "joint_pair_counts_raw"}
    null_compact["k4_vs_null"] = {
        "k4_max_joint_forced_correct": obs_jfc,
        "null_ge_k4_joint_forced_correct": ge_jfc,
        "p_value_joint_forced_correct": (ge_jfc + 1) / denom,
        "k4_max_train_zero_err_correct": obs_tzc,
        "null_ge_k4_train_zero_err_correct": ge_tzc,
        "p_value_train_zero_err_correct": (ge_tzc + 1) / denom,
        "k4_total_joint_compatible_pairs": obs_jpairs,
        "null_ge_k4_joint_compatible_pairs": ge_jpairs,
        "p_value_joint_compatible_pairs": (ge_jpairs + 1) / denom,
        "denominator": denom,
    }

    output = {
        "scope": {
            "family": "ciphertext-driven single-trigger subset S (|S| in 1..5), post-update s[i+1]=(s[i]+1{C[i] in S}) mod n, n in 3..8, arbitrary independent bijective tables",
            "denominators": {
                "masks_by_size": {str(k): math.comb(26, k) for k in CARDINALITIES},
                "total_masks": 83681,
                "table_counts": TABLE_COUNTS,
                "total_mask_table_pairs": 83681 * len(TABLE_COUNTS),
                "crib_positions": 24,
                "train_positions_BERLINCLOCK": 11,
                "holdout_positions_EASTNORTHEAST": 13,
                "null_shuffles": B,
                "p_value_denominator": denom,
            },
            "predeclared_selection_and_score": {
                "train_block": "BERLINCLOCK (0-idx 63..73, 1-idx 64..74)",
                "holdout_block": "EASTNORTHEAST (0-idx 21..33, 1-idx 22..34)",
                "primary_score": "T_joint = max forced_correct on holdout over all jointly bijection-compatible (S, n) in the 502,086 space (0 if none)",
                "secondary_score": "T_train_zero_err = max holdout correct with zero backward errors over all train-compatible (S, n)",
                "deduplication": "Train and joint witnesses grouped by exact (n, 24-position schedule) and (n, 11-position train schedule)",
            },
            "threads_cap": 2,
            "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        },
        "k4_results": k4_res,
        "validation": val_res,
        "full_optimized_null": null_compact,
        "universal_preceding_letter_obstructions": obs_res,
    }

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "trigger_mask_audit_results.json"
    json_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print(f"TOTAL_ELAPSED: {output['scope']['total_elapsed_seconds']}s")
    print(
        f"K4_TOTALS: joint_pairs={k4_res['total_joint_compatible_pairs']}/502086, "
        f"distinct_joint_sched24={k4_res['distinct_joint_schedules_24_total']}, "
        f"train_pairs={k4_res['total_train_compatible_pairs']}/502086, "
        f"distinct_train_sched24={k4_res['distinct_train_schedules_24_total']}, "
        f"distinct_train_sched11={k4_res['distinct_train_schedules_11_total']}, "
        f"max_joint_forced_correct={obs_jfc}, max_train_zero_err_correct={obs_tzc}"
    )
    print("PER_SIZE_N (k, n, joint_masks/total, distinct_sched24, max_fc):")
    for r in k4_res["per_size_n"]:
        if r["joint_compatible_masks"] > 0 or r["size_k"] <= 2:
            print(
                f"  k={r['size_k']} n={r['tables_n']}: {r['joint_compatible_masks']}/{r['total_masks']} "
                f"(sched24={r['distinct_joint_schedules_24']}, mod_shift={r['distinct_joint_schedules_24_mod_shift']}, max_fc={r['max_forced_correct']})"
            )
    print("VALIDATION:", val_res)
    print("NULL_SUMMARY:", null_compact["k4_vs_null"])
    print("NULL_JFC_HIST:", null_compact["joint_forced_correct_histogram"])
    print("NULL_TZC_HIST:", null_compact["train_zero_err_correct_histogram"])
    print("NULL_JOINT_PAIR_SUMMARY:", null_compact["joint_compatible_pairs_summary"])
    print("OBSTRUCTIONS_CT:", obs_res["preceding_ct_keyed_tables"])
    print("OBSTRUCTIONS_PT:", obs_res["preceding_pt_keyed_tables"])
    print("WROTE:", json_path.name)


if __name__ == "__main__":
    main()
