"""Preregistered Experiment: Hand-Executable Group-Feedback Switching-Table Family for K4.

Follows experiments/group_feedback/SPEC.md strictly (720 preregistered rules, no post-hoc
grid expansion, no clock material, no leaked plaintext, no transposition, <= 2 cores).

Run from repo root:
    python experiments/group_feedback/run_group_feedback.py
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OMP (strictly <= 2 cores; runs deterministically on 1 core).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.sculpture_layout import CIPHER_PANEL_ROWS

OUT_DIR = Path(__file__).resolve().parent

N_LEN = len(K4_CIPHERTEXT)
assert N_LEN == 97

STD_IDX: dict[str, int] = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX: dict[str, int] = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}
VOWELS_5 = frozenset("AEIOU")
VOWELS_6 = frozenset("AEIOUY")

# Crib indices and integer-encoded plaintext letters (0..25 in STD_ALPHABET)
CRIB_POS: tuple[int, ...] = tuple(sorted(CRIB_CHARS.keys()))
ENE_POS: tuple[int, ...] = tuple(range(21, 34))  # EASTNORTHEAST (13)
BC_POS: tuple[int, ...] = tuple(range(63, 74))   # BERLINCLOCK (11)
assert CRIB_POS == ENE_POS + BC_POS
assert len(CRIB_POS) == 24

CRIB_PT_INT: dict[int, int] = {pos: STD_IDX[ch] for pos, ch in CRIB_CHARS.items()}
CRIB_PT_TUPLE: tuple[int, ...] = tuple(CRIB_PT_INT[pos] for pos in CRIB_POS)
ENE_PT_TUPLE: tuple[int, ...] = tuple(CRIB_PT_INT[pos] for pos in ENE_POS)
BC_PT_TUPLE: tuple[int, ...] = tuple(CRIB_PT_INT[pos] for pos in BC_POS)

# ---------------------------------------------------------------------------
# Preregistered Menu (SPEC.md Section 3)
# ---------------------------------------------------------------------------

SCHEMES: dict[str, list[tuple[int, int]]] = {
    "G5": [(5 * g, min(5 * g + 5, N_LEN)) for g in range(20)],
    "PL": [(0, 4), (4, 35), (35, 66), (66, 97)],
}

# Verify PL matches the exact physical sculpture panel rows 25..28
assert CIPHER_PANEL_ROWS[24][27:] == K4_CIPHERTEXT[0:4]
assert CIPHER_PANEL_ROWS[25] == K4_CIPHERTEXT[4:35]
assert CIPHER_PANEL_ROWS[26] == K4_CIPHERTEXT[35:66]
assert CIPHER_PANEL_ROWS[27] == K4_CIPHERTEXT[66:97]
assert sum(e - s for s, e in SCHEMES["G5"]) == N_LEN
assert sum(e - s for s, e in SCHEMES["PL"]) == N_LEN

TABLE_COUNTS: tuple[int, ...] = (3, 4, 5, 6, 7, 8)

MODES: tuple[str, ...] = (
    "const_add",
    "const_direct",
    "step_add_cont",
    "step_add_reset",
    "step_direct",
)

PROPERTIES: tuple[str, ...] = (
    "vowels_aeiou",
    "vowels_aeiouy",
    "distinct_count",
    "repeat_count",
    "first_rank_std",
    "last_rank_std",
    "first_rank_std1",
    "last_rank_std1",
    "first_rank_kry",
    "last_rank_kry",
    "sum_rank_std",
    "first_plus_last_std",
)

N_CONTROLS = 1000
CONTROL_SEED = 20261207
SYNTH_SEED = 19901103


# Precompute group membership (group_idx, offset_in_group) for every position 0..96
SCHEME_POS_META: dict[str, tuple[tuple[int, int], ...]] = {}
SCHEME_CRIB_META: dict[str, tuple[tuple[int, int], ...]] = {}
for _sname, _grps in SCHEMES.items():
    _meta = [None] * N_LEN
    for _gi, (_st, _en) in enumerate(_grps):
        for _k, _pos in enumerate(range(_st, _en)):
            _meta[_pos] = (_gi, _k)
    assert all(x is not None for x in _meta)
    SCHEME_POS_META[_sname] = tuple(_meta)  # type: ignore[arg-type]
    SCHEME_CRIB_META[_sname] = tuple(_meta[p] for p in CRIB_POS)  # type: ignore[misc]


def group_property(group_str: str, prop_name: str) -> int:
    """Compute integer property Delta(G) of a non-empty ciphertext group string."""
    if prop_name == "vowels_aeiou":
        return sum(1 for c in group_str if c in VOWELS_5)
    if prop_name == "vowels_aeiouy":
        return sum(1 for c in group_str if c in VOWELS_6)
    if prop_name == "distinct_count":
        return len(set(group_str))
    if prop_name == "repeat_count":
        return len(group_str) - len(set(group_str))
    if prop_name == "first_rank_std":
        return STD_IDX[group_str[0]]
    if prop_name == "last_rank_std":
        return STD_IDX[group_str[-1]]
    if prop_name == "first_rank_std1":
        return STD_IDX[group_str[0]] + 1
    if prop_name == "last_rank_std1":
        return STD_IDX[group_str[-1]] + 1
    if prop_name == "first_rank_kry":
        return KRY_IDX[group_str[0]]
    if prop_name == "last_rank_kry":
        return KRY_IDX[group_str[-1]]
    if prop_name == "sum_rank_std":
        return sum(STD_IDX[c] for c in group_str)
    if prop_name == "first_plus_last_std":
        return STD_IDX[group_str[0]] + STD_IDX[group_str[-1]]
    raise ValueError(f"Unknown property: {prop_name}")


def compute_all_group_deltas(ct: str, scheme: str) -> dict[str, list[int]]:
    """Precompute Delta(C_{G_g}) for g=0..K-2 for all 12 properties."""
    groups = SCHEMES[scheme]
    g_strs = [ct[st:en] for st, en in groups[:-1]]
    out: dict[str, list[int]] = {}
    for pname in PROPERTIES:
        out[pname] = [group_property(gs, pname) for gs in g_strs]
    return out


def compute_group_states(
    deltas: list[int],
    group_lens: list[int],
    M: int,
    mode: str,
    s0: int = 0,
) -> list[int]:
    """Compute group-start table state s_g for g=0..K-1."""
    k_groups = len(group_lens)
    states = [0] * k_groups
    states[0] = s0 % M
    if mode in ("const_add", "step_add_reset"):
        for g in range(1, k_groups):
            states[g] = (states[g - 1] + deltas[g - 1]) % M
    elif mode in ("const_direct", "step_direct"):
        for g in range(1, k_groups):
            states[g] = deltas[g - 1] % M
    elif mode == "step_add_cont":
        for g in range(1, k_groups):
            states[g] = (states[g - 1] + group_lens[g - 1] + deltas[g - 1]) % M
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return states


def compute_schedule(
    ct: str,
    scheme: str,
    M: int,
    mode: str,
    prop_name: str,
    s0: int = 0,
) -> list[int]:
    """Compute full 97-position table-index schedule t(0..96) from ciphertext."""
    groups = SCHEMES[scheme]
    group_lens = [en - st for st, en in groups]
    deltas = [group_property(ct[st:en], prop_name) for st, en in groups[:-1]]
    states = compute_group_states(deltas, group_lens, M, mode, s0=s0)
    is_step = mode.startswith("step_")
    sched = [0] * N_LEN
    for g, (st, en) in enumerate(groups):
        sg = states[g]
        if is_step:
            for k, pos in enumerate(range(st, en)):
                sched[pos] = (sg + k) % M
        else:
            for pos in range(st, en):
                sched[pos] = sg
    return sched


# ---------------------------------------------------------------------------
# Causal Forward Encryption & Inverse Decryption
# ---------------------------------------------------------------------------

def encrypt_group_feedback(
    pt: str,
    tables: list[str],
    scheme: str,
    mode: str,
    prop_name: str,
    s0: int = 0,
) -> str:
    """Causally encrypt plaintext group-by-group using ciphertext-group feedback."""
    M = len(tables)
    groups = SCHEMES[scheme]
    is_step = mode.startswith("step_")
    ct_chars = [""] * len(pt)
    prev_s = s0 % M
    prev_len = 0
    prev_ct_group = ""

    for g, (st, en) in enumerate(groups):
        if g == 0:
            sg = s0 % M
        else:
            delta = group_property(prev_ct_group, prop_name)
            if mode in ("const_add", "step_add_reset"):
                sg = (prev_s + delta) % M
            elif mode in ("const_direct", "step_direct"):
                sg = delta % M
            elif mode == "step_add_cont":
                sg = (prev_s + prev_len + delta) % M
            else:
                raise ValueError(mode)

        for k, pos in enumerate(range(st, en)):
            m = (sg + k) % M if is_step else sg
            ct_chars[pos] = tables[m][STD_IDX[pt[pos]]]

        prev_s = sg
        prev_len = en - st
        prev_ct_group = "".join(ct_chars[st:en])

    return "".join(ct_chars)


def decrypt_group_feedback(
    ct: str,
    tables: list[str],
    scheme: str,
    mode: str,
    prop_name: str,
    s0: int = 0,
) -> str:
    """Decrypt ciphertext using deterministic schedule from ciphertext groups."""
    M = len(tables)
    inv_tables: list[dict[str, str]] = [
        {c_ch: STD_ALPHABET[p_i] for p_i, c_ch in enumerate(tbl)}
        for tbl in tables
    ]
    sched = compute_schedule(ct, scheme, M, mode, prop_name, s0=s0)
    return "".join(inv_tables[sched[i]][ct[i]] for i in range(len(ct)))


# ---------------------------------------------------------------------------
# Exact Bijection Consistency & Bipartite Matching
# ---------------------------------------------------------------------------

def _max_bipartite_weight(pair_counts: dict[tuple[int, int], int]) -> int:
    """Exact maximum-weight bipartite matching for small observed (p, c) multiset."""
    x_to_edges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (x, y), w in pair_counts.items():
        x_to_edges[x].append((y, w))
    x_nodes = sorted(x_to_edges.keys())
    adj = [sorted(x_to_edges[x], key=lambda t: -t[1]) for x in x_nodes]
    n_x = len(x_nodes)

    suffix_max = [0] * (n_x + 1)
    for i in range(n_x - 1, -1, -1):
        suffix_max[i] = suffix_max[i + 1] + adj[i][0][1]

    best = 0
    used_y = 0  # 26-bit mask

    def dfs(idx: int, acc: int) -> None:
        nonlocal best, used_y
        if acc + suffix_max[idx] <= best:
            return
        if idx == n_x:
            if acc > best:
                best = acc
            return
        for y, w in adj[idx]:
            bit = 1 << y
            if not (used_y & bit):
                used_y |= bit
                dfs(idx + 1, acc + w)
                used_y ^= bit
        dfs(idx + 1, acc)

    dfs(0, 0)
    return best


@dataclass
class RuleEval:
    scheme: str
    M: int
    mode: str
    prop: str
    p_conflicts: int
    c_conflicts: int
    total_conflicts: int
    max_consistent_cribs: int
    compatible: bool
    repeated_exact_pairs: int
    cross_crib_agreements: int
    classification: str  # "contradiction", "compatible_unconstrained", "compatible_constrained"
    distinct_pairs_used: int
    free_table_entries: int
    witness: str | None
    bc_consistent: bool
    bc_conflicts: int
    bc_ene_h_dec: int
    bc_ene_d_dec: int
    bc_ene_h_enc: int
    bc_ene_d_enc: int
    bc_ene_h_any: int
    bc_ene_d_any: int
    crib_partition_key: str


def evaluate_rule_detailed(
    ct_crib_int: tuple[int, ...],
    crib_tables: tuple[int, ...],
    scheme: str,
    M: int,
    mode: str,
    prop: str,
) -> RuleEval:
    """Full exact evaluation of a single rule on the 24 cribs."""
    # Group crib entries by table
    by_table: list[list[tuple[int, int, int]]] = [[] for _ in range(M)]
    for idx_in_crib, m in enumerate(crib_tables):
        pos = CRIB_POS[idx_in_crib]
        by_table[m].append((pos, CRIB_PT_TUPLE[idx_in_crib], ct_crib_int[idx_in_crib]))

    p_conflicts = 0
    c_conflicts = 0
    repeated_exact = 0
    cross_crib_agree = 0
    max_consistent = 0
    distinct_pairs_used = 0
    witness: str | None = None

    for m, entries in enumerate(by_table):
        if not entries:
            continue
        k = len(entries)
        t_p_conf = 0
        t_c_conf = 0
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        for pos, p, c in entries:
            pair_counts[(p, c)] += 1
        distinct_pairs_used += len(pair_counts)

        for a in range(k):
            pos_a, pa, ca = entries[a]
            for b in range(a + 1, k):
                pos_b, pb, cb = entries[b]
                if pa == pb and ca == cb:
                    repeated_exact += 1
                    if (pos_a < 50) != (pos_b < 50):
                        cross_crib_agree += 1
                elif pa == pb and ca != cb:
                    t_p_conf += 1
                    if witness is None:
                        witness = (
                            f"table={m} P-conflict: pos {pos_a} "
                            f"({STD_ALPHABET[pa]}->{STD_ALPHABET[ca]}) vs pos {pos_b} "
                            f"({STD_ALPHABET[pb]}->{STD_ALPHABET[cb]})"
                        )
                elif ca == cb and pa != pb:
                    t_c_conf += 1
                    if witness is None:
                        witness = (
                            f"table={m} C-conflict: pos {pos_a} "
                            f"({STD_ALPHABET[pa]}->{STD_ALPHABET[ca]}) vs pos {pos_b} "
                            f"({STD_ALPHABET[pb]}->{STD_ALPHABET[cb]})"
                        )

        p_conflicts += t_p_conf
        c_conflicts += t_c_conf
        if t_p_conf == 0 and t_c_conf == 0:
            max_consistent += k
        else:
            max_consistent += _max_bipartite_weight(pair_counts)

    total_conflicts = p_conflicts + c_conflicts
    compatible = total_conflicts == 0
    if not compatible:
        classification = "contradiction"
    elif repeated_exact == 0:
        classification = "compatible_unconstrained"
    else:
        classification = "compatible_constrained"

    # Canonical partition key (invariant to table relabeling)
    relabel: dict[int, int] = {}
    canon = []
    for m in crib_tables:
        if m not in relabel:
            relabel[m] = len(relabel)
        canon.append(str(relabel[m]))
    part_key = "".join(canon)

    # BERLINCLOCK-trained forced EASTNORTHEAST predictions
    # ENE is indices 0..12 in CRIB_POS; BC is indices 13..23 in CRIB_POS
    bc_p_to_c: list[dict[int, int]] = [{} for _ in range(M)]
    bc_c_to_p: list[dict[int, int]] = [{} for _ in range(M)]
    bc_conflicts = 0
    for j in range(13, 24):
        m = crib_tables[j]
        p = CRIB_PT_TUPLE[j]
        c = ct_crib_int[j]
        if p in bc_p_to_c[m] and bc_p_to_c[m][p] != c:
            bc_conflicts += 1
        if c in bc_c_to_p[m] and bc_c_to_p[m][c] != p:
            bc_conflicts += 1
        bc_p_to_c[m][p] = c
        bc_c_to_p[m][c] = p

    bc_consistent = bc_conflicts == 0
    h_dec = d_dec = h_enc = d_enc = h_any = d_any = 0
    if bc_consistent:
        for i in range(13):
            m = crib_tables[i]
            p = CRIB_PT_TUPLE[i]
            c = ct_crib_int[i]
            in_ran = c in bc_c_to_p[m]
            in_dom = p in bc_p_to_c[m]
            if in_ran:
                d_dec += 1
                if bc_c_to_p[m][c] == p:
                    h_dec += 1
            if in_dom:
                d_enc += 1
                if bc_p_to_c[m][p] == c:
                    h_enc += 1
            if in_ran or in_dom:
                d_any += 1
                if in_ran and in_dom and bc_c_to_p[m][c] == p:
                    h_any += 1
        assert h_dec == h_enc == h_any

    return RuleEval(
        scheme=scheme,
        M=M,
        mode=mode,
        prop=prop,
        p_conflicts=p_conflicts,
        c_conflicts=c_conflicts,
        total_conflicts=total_conflicts,
        max_consistent_cribs=max_consistent,
        compatible=compatible,
        repeated_exact_pairs=repeated_exact,
        cross_crib_agreements=cross_crib_agree,
        classification=classification,
        distinct_pairs_used=distinct_pairs_used,
        free_table_entries=26 * M - distinct_pairs_used,
        witness=witness,
        bc_consistent=bc_consistent,
        bc_conflicts=bc_conflicts,
        bc_ene_h_dec=h_dec,
        bc_ene_d_dec=d_dec,
        bc_ene_h_enc=h_enc,
        bc_ene_d_enc=d_enc,
        bc_ene_h_any=h_any,
        bc_ene_d_any=d_any,
        crib_partition_key=part_key,
    )


def evaluate_pipeline_summary(ct: str) -> dict[str, Any]:
    """Fast whole-pipeline evaluation over all 720 rules (used for controls & K4)."""
    ct_crib_int = tuple(STD_IDX[ct[p]] for p in CRIB_POS)

    n_compatible = 0
    n_compat_constrained = 0
    n_compat_unconstrained = 0
    n_compat_g5 = 0
    n_compat_pl = 0
    n_compat_const = 0
    n_compat_step = 0
    max_rep_compat = 0
    max_cross_compat = 0
    max_consistent_all = 0

    n_bc_consistent = 0
    bc_total_h_dec = 0
    bc_total_d_dec = 0
    bc_total_d_enc = 0
    bc_total_d_any = 0
    bc_max_h_dec = 0

    for scheme, groups in SCHEMES.items():
        group_lens = [en - st for st, en in groups]
        crib_meta = SCHEME_CRIB_META[scheme]
        all_deltas = compute_all_group_deltas(ct, scheme)

        for prop in PROPERTIES:
            deltas = all_deltas[prop]
            for M in TABLE_COUNTS:
                for mode in MODES:
                    states = compute_group_states(deltas, group_lens, M, mode, s0=0)
                    is_step = mode.startswith("step_")
                    if is_step:
                        crib_tables = tuple((states[gi] + k) % M for gi, k in crib_meta)
                    else:
                        crib_tables = tuple(states[gi] for gi, _ in crib_meta)

                    # Fast check for full-crib compatibility & conflicts
                    p_to_c: list[dict[int, int]] = [{} for _ in range(M)]
                    c_to_p: list[dict[int, int]] = [{} for _ in range(M)]
                    has_conflict = False
                    for idx_c in range(24):
                        m = crib_tables[idx_c]
                        p = CRIB_PT_TUPLE[idx_c]
                        c = ct_crib_int[idx_c]
                        prev_c = p_to_c[m].get(p)
                        if prev_c is not None and prev_c != c:
                            has_conflict = True
                        else:
                            p_to_c[m][p] = c
                        prev_p = c_to_p[m].get(c)
                        if prev_p is not None and prev_p != p:
                            has_conflict = True
                        else:
                            c_to_p[m][c] = p

                    if not has_conflict:
                        n_compatible += 1
                        if scheme == "G5":
                            n_compat_g5 += 1
                        else:
                            n_compat_pl += 1
                        if is_step:
                            n_compat_step += 1
                        else:
                            n_compat_const += 1
                        max_consistent_all = 24

                        # Count repeated_exact_pairs and cross_crib_agreements
                        rep = 0
                        cross = 0
                        by_t: list[list[tuple[int, int, int]]] = [[] for _ in range(M)]
                        for idx_c in range(24):
                            by_t[crib_tables[idx_c]].append(
                                (idx_c, CRIB_PT_TUPLE[idx_c], ct_crib_int[idx_c])
                            )
                        for entries in by_t:
                            ln = len(entries)
                            if ln >= 2:
                                for a in range(ln):
                                    ia, pa, ca = entries[a]
                                    for b in range(a + 1, ln):
                                        ib, pb, cb = entries[b]
                                        if pa == pb and ca == cb:
                                            rep += 1
                                            if (ia < 13) != (ib < 13):
                                                cross += 1
                        if rep == 0:
                            n_compat_unconstrained += 1
                        else:
                            n_compat_constrained += 1
                            if rep > max_rep_compat:
                                max_rep_compat = rep
                            if cross > max_cross_compat:
                                max_cross_compat = cross
                    else:
                        # Compute exact max_consistent_cribs only if needed to update max_consistent_all
                        if max_consistent_all < 24:
                            by_t_pc: list[dict[tuple[int, int], int]] = [defaultdict(int) for _ in range(M)]
                            for idx_c in range(24):
                                by_t_pc[crib_tables[idx_c]][(CRIB_PT_TUPLE[idx_c], ct_crib_int[idx_c])] += 1
                            mc = 0
                            for pc in by_t_pc:
                                if pc:
                                    mc += _max_bipartite_weight(pc)
                            if mc > max_consistent_all:
                                max_consistent_all = mc

                    # BC-trained forced ENE predictions
                    bc_p2c: list[dict[int, int]] = [{} for _ in range(M)]
                    bc_c2p: list[dict[int, int]] = [{} for _ in range(M)]
                    bc_ok = True
                    for j in range(13, 24):
                        m = crib_tables[j]
                        p = CRIB_PT_TUPLE[j]
                        c = ct_crib_int[j]
                        prev_c = bc_p2c[m].get(p)
                        if prev_c is not None and prev_c != c:
                            bc_ok = False
                            break
                        prev_p = bc_c2p[m].get(c)
                        if prev_p is not None and prev_p != p:
                            bc_ok = False
                            break
                        bc_p2c[m][p] = c
                        bc_c2p[m][c] = p

                    if bc_ok:
                        n_bc_consistent += 1
                        h_dec = d_dec = d_enc = d_any = 0
                        for i in range(13):
                            m = crib_tables[i]
                            p = CRIB_PT_TUPLE[i]
                            c = ct_crib_int[i]
                            in_ran = c in bc_c2p[m]
                            in_dom = p in bc_p2c[m]
                            if in_ran:
                                d_dec += 1
                                if bc_c2p[m][c] == p:
                                    h_dec += 1
                            if in_dom:
                                d_enc += 1
                            if in_ran or in_dom:
                                d_any += 1
                        bc_total_h_dec += h_dec
                        bc_total_d_dec += d_dec
                        bc_total_d_enc += d_enc
                        bc_total_d_any += d_any
                        if h_dec > bc_max_h_dec:
                            bc_max_h_dec = h_dec

    return {
        "n_compatible": n_compatible,
        "n_compat_constrained": n_compat_constrained,
        "n_compat_unconstrained": n_compat_unconstrained,
        "n_compat_g5": n_compat_g5,
        "n_compat_pl": n_compat_pl,
        "n_compat_const": n_compat_const,
        "n_compat_step": n_compat_step,
        "max_rep_compat": max_rep_compat,
        "max_cross_compat": max_cross_compat,
        "max_consistent_all": max_consistent_all,
        "n_bc_consistent": n_bc_consistent,
        "bc_total_h_dec": bc_total_h_dec,
        "bc_total_d_dec": bc_total_d_dec,
        "bc_total_d_enc": bc_total_d_enc,
        "bc_total_d_any": bc_total_d_any,
        "bc_max_h_dec": bc_max_h_dec,
    }


# ---------------------------------------------------------------------------
# Synthetic Generated-Encryption Verification Suite
# ---------------------------------------------------------------------------

def _make_random_tables(rng: random.Random, M: int) -> list[str]:
    tables = []
    for _ in range(M):
        chars = list(STD_ALPHABET)
        rng.shuffle(chars)
        tables.append("".join(chars))
    return tables


def _make_synthetic_plaintext(rng: random.Random) -> str:
    chars = [rng.choice(STD_ALPHABET) for _ in range(N_LEN)]
    for pos, ch in CRIB_CHARS.items():
        chars[pos] = ch
    return "".join(chars)


def run_synthetic_verification() -> dict[str, Any]:
    """Verify exact roundtrip across all 720 rules and recovery on 30 planted encryptions."""
    rng = random.Random(SYNTH_SEED)

    # 1. Roundtrip verification across ALL 720 rules
    roundtrip_passed = 0
    for scheme in SCHEMES:
        for M in TABLE_COUNTS:
            tables = _make_random_tables(rng, M)
            for mode in MODES:
                for prop in PROPERTIES:
                    pt = _make_synthetic_plaintext(rng)
                    s0 = rng.randrange(M)
                    ct = encrypt_group_feedback(pt, tables, scheme, mode, prop, s0=s0)
                    dec = decrypt_group_feedback(ct, tables, scheme, mode, prop, s0=s0)
                    assert dec == pt, f"Roundtrip failed: {scheme}/{M}/{mode}/{prop}"
                    roundtrip_passed += 1
    assert roundtrip_passed == 720

    # 2. Recovery & BC->ENE prediction verification on 30 planted encryptions
    planted_cases = []
    for idx in range(30):
        scheme = "G5" if idx < 15 else "PL"
        M = TABLE_COUNTS[idx % len(TABLE_COUNTS)]
        mode = MODES[idx % len(MODES)]
        prop = PROPERTIES[idx % len(PROPERTIES)]
        s0 = rng.randrange(M)
        tables = _make_random_tables(rng, M)
        pt = _make_synthetic_plaintext(rng)
        ct = encrypt_group_feedback(pt, tables, scheme, mode, prop, s0=s0)

        # Evaluate the planted rule with s0=0 (testing exact s0-invariance!)
        sched = compute_schedule(ct, scheme, M, mode, prop, s0=0)
        ct_crib_int = tuple(STD_IDX[ct[p]] for p in CRIB_POS)
        crib_tables = tuple(sched[p] for p in CRIB_POS)
        ev = evaluate_rule_detailed(ct_crib_int, crib_tables, scheme, M, mode, prop)

        assert ev.compatible and ev.max_consistent_cribs == 24, (
            f"Planted rule failed compatibility: {ev}"
        )
        assert ev.bc_consistent, f"Planted rule failed BC consistency: {ev}"
        assert ev.bc_ene_h_dec == ev.bc_ene_d_dec == ev.bc_ene_d_enc == ev.bc_ene_d_any, (
            f"Planted rule had BC->ENE mismatch: {ev}"
        )

        # Also evaluate whole pipeline on this planted ciphertext to check discrimination
        pipe = evaluate_pipeline_summary(ct)
        planted_cases.append({
            "case": idx,
            "scheme": scheme,
            "M": M,
            "mode": mode,
            "prop": prop,
            "s0_used": s0,
            "planted_compatible": ev.compatible,
            "planted_classification": ev.classification,
            "planted_repeated_exact_pairs": ev.repeated_exact_pairs,
            "planted_cross_crib_agreements": ev.cross_crib_agreements,
            "planted_bc_ene_hits": ev.bc_ene_h_dec,
            "planted_bc_ene_denom": ev.bc_ene_d_dec,
            "pipeline_total_compatible": pipe["n_compatible"],
            "pipeline_constrained_compatible": pipe["n_compat_constrained"],
        })

    return {
        "roundtrip_passed": roundtrip_passed,
        "roundtrip_total": 720,
        "planted_cases_count": len(planted_cases),
        "planted_all_compatible": all(c["planted_compatible"] for c in planted_cases),
        "planted_total_bc_ene_hits": sum(c["planted_bc_ene_hits"] for c in planted_cases),
        "planted_total_bc_ene_denom": sum(c["planted_bc_ene_denom"] for c in planted_cases),
        "planted_cases": planted_cases,
    }


# ---------------------------------------------------------------------------
# Main K4 Evaluation & 1,000 Fixed-Composition Shuffled Controls
# ---------------------------------------------------------------------------

def run_k4_detailed() -> tuple[list[RuleEval], dict[str, Any]]:
    ct = K4_CIPHERTEXT
    ct_crib_int = tuple(STD_IDX[ct[p]] for p in CRIB_POS)
    evals: list[RuleEval] = []

    for scheme, groups in SCHEMES.items():
        group_lens = [en - st for st, en in groups]
        crib_meta = SCHEME_CRIB_META[scheme]
        all_deltas = compute_all_group_deltas(ct, scheme)
        for prop in PROPERTIES:
            deltas = all_deltas[prop]
            for M in TABLE_COUNTS:
                for mode in MODES:
                    states = compute_group_states(deltas, group_lens, M, mode, s0=0)
                    is_step = mode.startswith("step_")
                    if is_step:
                        crib_tables = tuple((states[gi] + k) % M for gi, k in crib_meta)
                    else:
                        crib_tables = tuple(states[gi] for gi, _ in crib_meta)
                    ev = evaluate_rule_detailed(ct_crib_int, crib_tables, scheme, M, mode, prop)
                    evals.append(ev)

    assert len(evals) == 720

    # Cross-check detailed vs fast summary!
    fast = evaluate_pipeline_summary(ct)
    assert fast["n_compatible"] == sum(1 for e in evals if e.compatible)
    assert fast["n_compat_constrained"] == sum(1 for e in evals if e.classification == "compatible_constrained")
    assert fast["n_compat_unconstrained"] == sum(1 for e in evals if e.classification == "compatible_unconstrained")
    assert fast["max_consistent_all"] == max(e.max_consistent_cribs for e in evals)
    assert fast["n_bc_consistent"] == sum(1 for e in evals if e.bc_consistent)
    assert fast["bc_total_h_dec"] == sum(e.bc_ene_h_dec for e in evals if e.bc_consistent)
    assert fast["bc_total_d_dec"] == sum(e.bc_ene_d_dec for e in evals if e.bc_consistent)
    assert fast["bc_total_d_enc"] == sum(e.bc_ene_d_enc for e in evals if e.bc_consistent)
    assert fast["bc_total_d_any"] == sum(e.bc_ene_d_any for e in evals if e.bc_consistent)
    assert fast["bc_max_h_dec"] == max((e.bc_ene_h_dec for e in evals if e.bc_consistent), default=0)

    return evals, fast


def run_shuffled_controls(k4_summary: dict[str, Any]) -> dict[str, Any]:
    rng = random.Random(CONTROL_SEED)
    base_chars = list(K4_CIPHERTEXT)
    base_comp = Counter(base_chars)

    metrics = [
        "n_compatible",
        "n_compat_constrained",
        "n_compat_unconstrained",
        "n_compat_g5",
        "n_compat_pl",
        "n_compat_const",
        "n_compat_step",
        "max_rep_compat",
        "max_cross_compat",
        "max_consistent_all",
        "n_bc_consistent",
        "bc_total_h_dec",
        "bc_total_d_dec",
        "bc_total_d_enc",
        "bc_total_d_any",
        "bc_max_h_dec",
    ]
    samples: dict[str, list[int]] = {m: [] for m in metrics}

    t0 = time.perf_counter()
    for _ in range(N_CONTROLS):
        shuf = base_chars.copy()
        rng.shuffle(shuf)
        ct_s = "".join(shuf)
        assert Counter(ct_s) == base_comp
        res = evaluate_pipeline_summary(ct_s)
        for m in metrics:
            samples[m].append(int(res[m]))
    elapsed = time.perf_counter() - t0

    summary: dict[str, Any] = {
        "n_controls": N_CONTROLS,
        "seed": CONTROL_SEED,
        "elapsed_sec": round(elapsed, 3),
        "metrics": {},
    }
    for m in metrics:
        arr = sorted(samples[m])
        k4_val = int(k4_summary[m])
        ge_count = sum(1 for v in arr if v >= k4_val)
        p_val = (1 + ge_count) / (N_CONTROLS + 1)
        summary["metrics"][m] = {
            "k4": k4_val,
            "ctrl_mean": round(sum(arr) / len(arr), 4),
            "ctrl_median": arr[len(arr) // 2],
            "ctrl_p95": arr[int(0.95 * len(arr))],
            "ctrl_max": arr[-1],
            "ctrl_min": arr[0],
            "ctrl_ge_k4": ge_count,
            "empirical_p_ge": round(p_val, 5),
        }

    return summary


def main() -> None:
    t_start = time.perf_counter()
    print("=== 1. Synthetic Generated-Encryption Verification ===")
    synth = run_synthetic_verification()
    print(
        f"Roundtrip: {synth['roundtrip_passed']}/{synth['roundtrip_total']} PASS | "
        f"Planted recovery: {synth['planted_cases_count']}/30 compatible={synth['planted_all_compatible']} | "
        f"Planted BC->ENE: {synth['planted_total_bc_ene_hits']}/{synth['planted_total_bc_ene_denom']}"
    )

    print("\n=== 2. K4 Preregistered 720-Rule Evaluation ===")
    k4_evals, k4_summary = run_k4_detailed()
    unique_partitions = len({e.crib_partition_key for e in k4_evals})
    print(f"Total rules: {len(k4_evals)} | Unique crib partitions: {unique_partitions}")
    print(json.dumps(k4_summary, indent=2))

    # Print breakdown by (scheme, mode) and M
    print("\n--- Breakdown by (scheme, mode) ---")
    for scheme in SCHEMES:
        for mode in MODES:
            sub = [e for e in k4_evals if e.scheme == scheme and e.mode == mode]
            n_comp = sum(1 for e in sub if e.compatible)
            n_con = sum(1 for e in sub if e.classification == "compatible_constrained")
            n_unc = sum(1 for e in sub if e.classification == "compatible_unconstrained")
            mx = max(e.max_consistent_cribs for e in sub)
            bc_ok = sum(1 for e in sub if e.bc_consistent)
            h_dec = sum(e.bc_ene_h_dec for e in sub if e.bc_consistent)
            d_dec = sum(e.bc_ene_d_dec for e in sub if e.bc_consistent)
            d_any = sum(e.bc_ene_d_any for e in sub if e.bc_consistent)
            print(
                f"{scheme:2s} {mode:15s}: compat={n_comp:2d} (con={n_con:2d}, unc={n_unc:2d}) "
                f"max_cribs={mx:2d}/24 | bc_ok={bc_ok:2d}/72 | BC->ENE dec={h_dec}/{d_dec} any={h_dec}/{d_any}"
            )

    print("\n--- Breakdown by M ---")
    for M in TABLE_COUNTS:
        sub = [e for e in k4_evals if e.M == M]
        n_comp = sum(1 for e in sub if e.compatible)
        n_con = sum(1 for e in sub if e.classification == "compatible_constrained")
        n_unc = sum(1 for e in sub if e.classification == "compatible_unconstrained")
        mx = max(e.max_consistent_cribs for e in sub)
        bc_ok = sum(1 for e in sub if e.bc_consistent)
        h_dec = sum(e.bc_ene_h_dec for e in sub if e.bc_consistent)
        d_dec = sum(e.bc_ene_d_dec for e in sub if e.bc_consistent)
        print(
            f"M={M}: compat={n_comp:2d} (con={n_con:2d}, unc={n_unc:2d}) "
            f"max_cribs={mx:2d}/24 | bc_ok={bc_ok:3d}/120 | BC->ENE dec={h_dec}/{d_dec}"
        )

    compat_rules = [e for e in k4_evals if e.compatible]
    print(f"\n--- Compatible K4 Rules ({len(compat_rules)}) ---")
    for e in compat_rules:
        print(
            f"  {e.scheme} M={e.M} {e.mode:14s} {e.prop:20s} | {e.classification:24s} "
            f"rep={e.repeated_exact_pairs} cross={e.cross_crib_agreements} "
            f"free={e.free_table_entries}/{26*e.M} | BC->ENE dec={e.bc_ene_h_dec}/{e.bc_ene_d_dec} "
            f"enc={e.bc_ene_h_enc}/{e.bc_ene_d_enc} any={e.bc_ene_h_any}/{e.bc_ene_d_any}"
        )

    print(f"\n=== 3. Running {N_CONTROLS} Whole-Pipeline Fixed-Composition Shuffled Controls ===")
    ctrl = run_shuffled_controls(k4_summary)
    print(f"Controls completed in {ctrl['elapsed_sec']}s")
    for m, st in ctrl["metrics"].items():
        print(
            f"  {m:24s}: K4={st['k4']:5d} | ctrl mean={st['ctrl_mean']:8.3f} "
            f"med={st['ctrl_median']:4d} p95={st['ctrl_p95']:4d} max={st['ctrl_max']:4d} "
            f"| p(>={st['k4']})={st['empirical_p_ge']:.5f}"
        )

    # Save full reproducible JSON results
    out_payload = {
        "spec_file": "experiments/group_feedback/SPEC.md",
        "k4_ciphertext": K4_CIPHERTEXT,
        "total_rules": len(k4_evals),
        "unique_crib_partitions": unique_partitions,
        "synthetic_verification": synth,
        "k4_summary": k4_summary,
        "k4_compatible_rules": [asdict(e) for e in compat_rules],
        "k4_all_rules": [asdict(e) for e in k4_evals],
        "shuffled_controls": ctrl,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 3),
    }
    results_path = OUT_DIR / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved full results to {results_path} (total {out_payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
